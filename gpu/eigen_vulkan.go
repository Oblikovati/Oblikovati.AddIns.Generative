// SPDX-License-Identifier: Apache-2.0

package gpu

import (
	"encoding/binary"

	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

// EigenKernel applies the mass or geometric-stiffness operator and one MGCG V-cycle on
// the Vulkan device. K x stays in float64 on the host: for a smooth mode its element
// forces nearly cancel, so the float32 product loses the digits that the residual
// A x - theta K x needs, and LOBPCG stalls on slender struts (#12). The dense
// Rayleigh-Ritz problem also needs float64 dot products on the host.
type EigenKernel struct {
	dev     *Device
	host    *cpu.EigenKernel
	pipes   solverPipelines
	nodal   PipelineHandle
	levels  []*gpuLevelBuffers
	field   cpu.NodalField
	cfg     cpu.SolveConfig
	bufs    eigenBuffers
	handles []BufferHandle
	tmp     []float32
}

type eigenBuffers struct{ basis, coef, in, out, scratch BufferHandle }

// NewEigenKernel uploads the multigrid hierarchy for unitModuli (peak 1) and the nodal
// operator field. Close must be called to release its device memory (#12).
//
//	kernel, err := dev.NewEigenKernel(grid, k0, unitModuli, cset, basis, field, cfg)
func (d *Device) NewEigenKernel(grid *voxel.BrickGrid, k0 cpu.Stiffness24, unitModuli []float64, cset *bc.ConstraintSet, basis *cpu.NodalBasis, field cpu.NodalField, cfg cpu.SolveConfig) (*EigenKernel, error) {
	ops, err := cpu.BuildHierarchyOperators(grid, k0, unitModuli, cset, max(cfg.MGLevels, 1))
	if err != nil {
		return nil, err
	}
	host, err := cpu.NewEigenKernel(ops, basis, field, cfg)
	if err != nil {
		return nil, err
	}
	k := &EigenKernel{dev: d, host: host, field: field, cfg: cfg}
	if err := k.open(ops, basis); err != nil {
		_ = k.Close()
		return nil, err
	}
	return k, nil
}

func (k *EigenKernel) open(ops []*cpu.LevelOperator, basis *cpu.NodalBasis) (err error) {
	if k.pipes, err = k.dev.ensureSolverPipelines(); err != nil {
		return err
	}
	if k.nodal, err = k.dev.cachedPipeline("mass_geo_matvec", 7, 12, massGeoMatvecSpv); err != nil {
		return err
	}
	if k.levels, err = k.dev.uploadHierarchy(ops); err != nil {
		return err
	}
	return k.allocate(basis)
}

func (k *EigenKernel) allocate(basis *cpu.NodalBasis) error {
	n := k.Dim()
	k.tmp = make([]float32, n)
	flat := make([]float32, 0, cpu.NodalBasisCount*64)
	for _, m := range basis {
		flat = append(flat, f64SliceToF32(m[:])...)
	}
	hs, err := k.dev.allocBatchSizes([]int{len(flat) * 4, len(k.field.Coef) * 4, n * 4, n * 4, n * 4})
	if err != nil {
		return err
	}
	k.handles = hs
	k.bufs = eigenBuffers{basis: hs[0], coef: hs[1], in: hs[2], out: hs[3], scratch: hs[4]}
	return k.dev.uploadFloat32Set([]f32Upload{{k.bufs.basis, flat}, {k.bufs.coef, f64SliceToF32(k.field.Coef)}})
}

// Dim returns the number of displacement DOFs.
//
//	n := kernel.Dim()
func (k *EigenKernel) Dim() int { return 3 * k.levels[0].numNodes }

// Project removes constrained displacement components from v in place.
//
//	kernel.Project(v)
func (k *EigenKernel) Project(v []float64) { k.levels[0].cpuOp.ApplyProjections(v) }

// ApplyStiffness computes y = K x in float64 on the host.
//
//	err := kernel.ApplyStiffness(x, y)
func (k *EigenKernel) ApplyStiffness(x, y []float64) error {
	return k.host.ApplyStiffness(x, y)
}

// ApplyNodal computes y = A x for the mass or geometric-stiffness field.
//
//	err := kernel.ApplyNodal(x, y)
func (k *EigenKernel) ApplyNodal(x, y []float64) error {
	err := k.roundTrip(x, y, func() error {
		return k.dev.SubmitBatch([]DispatchOp{k.nodalOp()}, DefaultSliceDispatches)
	})
	k.Project(y) // completes the coupled remote-constraint projection
	return err
}

// Precondition computes z = V(r), one 4-level multigrid V-cycle.
//
//	err := kernel.Precondition(r, z)
func (k *EigenKernel) Precondition(r, z []float64) error {
	return k.roundTrip(r, z, func() error {
		return k.dev.applyGPUPreconditioner(k.pipes, k.levels, k.bufs.in, k.bufs.out, k.bufs.scratch, k.cfg)
	})
}

// roundTrip scales src to unit peak so float32 keeps its full precision, runs the
// linear operator, and restores the scale.
func (k *EigenKernel) roundTrip(src, dst []float64, run func() error) error {
	peak := maxAbsSliceVal(src)
	if err := k.dev.UploadFloat32(k.bufs.in, scaleSliceToF32(src, 1/peak)); err != nil {
		return err
	}
	if err := run(); err != nil {
		return err
	}
	if err := k.dev.DownloadFloat32(k.bufs.out, k.tmp); err != nil {
		return err
	}
	for i, v := range k.tmp {
		dst[i] = float64(v) * peak
	}
	return nil
}

func (k *EigenKernel) nodalOp() DispatchOp {
	fine := k.levels[0]
	var pc [12]byte
	binary.LittleEndian.PutUint32(pc[0:4], uint32(fine.numNodes))
	binary.LittleEndian.PutUint32(pc[4:8], uint32(k.field.First))
	binary.LittleEndian.PutUint32(pc[8:12], uint32(k.field.Stride))
	return DispatchOp{
		Pipeline: k.nodal, Buffers: []BufferHandle{k.bufs.basis, fine.bufElems, k.bufs.coef, fine.bufNodeInc, fine.bufProj, k.bufs.in, k.bufs.out},
		PushConstants: pc[:], GroupX: uint32((fine.numNodes + 63) / 64), GroupY: 1, GroupZ: 1,
	}
}

// Close returns the kernel's device memory to the pool.
//
//	err := kernel.Close()
func (k *EigenKernel) Close() error {
	k.dev.freeHandles(k.handles)
	k.dev.freeLevelBuffers(k.levels)
	k.handles, k.levels = nil, nil
	k.dev.TrimIdleBuffers()
	return nil
}
