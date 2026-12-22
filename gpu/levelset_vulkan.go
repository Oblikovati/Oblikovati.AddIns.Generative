// SPDX-License-Identifier: Apache-2.0

package gpu

import (
	"encoding/binary"
	"math"

	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/voxel"
)

// eikonalRelaxations is even, so the result returns to the first ping-pong buffer. The
// longest upwind chain in the 4-cell band has fewer than 12 cells.
const eikonalRelaxations = 24

// levelSetCellFree marks a cell whose surface may be smoothed; the lower two bits hold
// the bound class (0 design, 1 Preserve, 2 Obstacle, 3 exterior).
const levelSetCellFree = 4

// LevelSetKernel runs the redistancing and Hamilton-Jacobi shaders of Stage B (#13).
type LevelSetKernel struct {
	dev              *Device
	dims             [3]int
	cells            int
	passes           int
	eikonal, advect  PipelineHandle
	handles          []BufferHandle
	phi, next, speed BufferHandle
	class, scratch   BufferHandle
	momentA, momentB BufferHandle
	frozen           BufferHandle
	tmp              []float32
}

var _ opt.LevelSetKernel = (*LevelSetKernel)(nil)

// NewLevelSetKernel is an opt.LevelSetConfig Kernel factory on this device (#13).
//
//	cfg.Kernel = dev.NewLevelSetKernel
func (d *Device) NewLevelSetKernel(lat *voxel.DenseLattice, curv *opt.SurfaceCurvature) (opt.LevelSetKernel, error) {
	k := &LevelSetKernel{dev: d, dims: lat.Dims, cells: lat.CellCount(), passes: curv.Passes(), tmp: make([]float32, lat.CellCount())}
	if err := k.open(packLevelSetCells(lat, curv)); err != nil {
		_ = k.Close()
		return nil, err
	}
	return k, nil
}

func (k *LevelSetKernel) open(class []uint32) (err error) {
	if k.eikonal, err = k.dev.cachedPipeline("eikonal_sweep", 5, 16, eikonalSweepSpv); err != nil {
		return err
	}
	if k.advect, err = k.dev.cachedPipeline("levelset_hj", 7, 24, levelsetHJSpv); err != nil {
		return err
	}
	n := 4 * k.cells
	if k.handles, err = k.dev.allocBatchSizes([]int{n, n, n, n, n, n, 2 * n, 2 * n}); err != nil {
		return err
	}
	h := k.handles
	k.phi, k.next, k.speed, k.class, k.scratch, k.frozen, k.momentA, k.momentB = h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]
	return k.dev.UploadUint32(k.class, class)
}

func packLevelSetCells(lat *voxel.DenseLattice, curv *opt.SurfaceCurvature) []uint32 {
	out := make([]uint32, lat.CellCount())
	for i := range out {
		switch {
		case lat.Flags[i] == voxel.FlagPreserve:
			out[i] = 1
		case lat.Flags[i] == voxel.FlagObstacle:
			out[i] = 2
		case lat.ElemOf[i] < 0:
			out[i] = 3
		}
		if curv.Free[i] {
			out[i] |= levelSetCellFree
		}
	}
	return out
}

func (k *LevelSetKernel) op(pipe PipelineHandle, mode uint32, params []float32, bufs ...BufferHandle) DispatchOp {
	pc := make([]byte, 16+4*len(params))
	for d, n := range k.dims {
		binary.LittleEndian.PutUint32(pc[4*d:], uint32(n))
	}
	binary.LittleEndian.PutUint32(pc[12:], mode)
	for i, p := range params {
		binary.LittleEndian.PutUint32(pc[16+4*i:], math.Float32bits(p))
	}
	return DispatchOp{Pipeline: pipe, Buffers: bufs, PushConstants: pc, GroupX: uint32((k.cells + 63) / 64), GroupY: 1, GroupZ: 1}
}

// Redistance solves |grad phi| = 1 around the zero level of implicit.
//
//	phi, err := kernel.Redistance(implicit)
func (k *LevelSetKernel) Redistance(implicit []float64) ([]float64, error) {
	if err := k.dev.UploadFloat32(k.phi, f64SliceToF32(implicit)); err != nil {
		return nil, err
	}
	sweep := func(mode uint32, in, out BufferHandle) DispatchOp {
		return k.op(k.eikonal, mode, nil, k.phi, in, out, k.frozen, k.class)
	}
	ops := []DispatchOp{sweep(0, k.next, k.scratch)}
	for range eikonalRelaxations / 2 {
		ops = append(ops, sweep(1, k.scratch, k.next), sweep(1, k.next, k.scratch))
	}
	return k.runAndRead(append(ops, sweep(2, k.scratch, k.next)))
}

// Advect performs one Hamilton-Jacobi step.
//
//	phi, err := kernel.Advect(phi, speed, opt.AdvectParams{Dt: 0.25, Smoothing: 0.15})
func (k *LevelSetKernel) Advect(phi, speed []float64, p opt.AdvectParams) ([]float64, error) {
	if err := k.dev.uploadFloat32Set([]f32Upload{{k.phi, f64SliceToF32(phi)}, {k.speed, f64SliceToF32(speed)}}); err != nil {
		return nil, err
	}
	in, out := k.momentA, k.momentB
	step := func(mode uint32) DispatchOp {
		op := k.op(k.advect, mode, []float32{float32(p.Dt), float32(p.Smoothing)}, k.phi, k.next, k.speed, k.class, k.scratch, in, out)
		in, out = out, in
		return op
	}
	ops := []DispatchOp{step(0)}
	for range k.passes {
		ops = append(ops, step(1))
	}
	return k.runAndRead(append(ops, step(2)))
}

func (k *LevelSetKernel) runAndRead(ops []DispatchOp) ([]float64, error) {
	if err := k.dev.SubmitBatch(ops, DefaultSliceDispatches); err != nil {
		return nil, err
	}
	if err := k.dev.DownloadFloat32(k.next, k.tmp); err != nil {
		return nil, err
	}
	return f32SliceToF64(k.tmp), nil
}

// Close returns the kernel's device memory to the pool.
//
//	err := kernel.Close()
func (k *LevelSetKernel) Close() error {
	k.dev.freeHandles(k.handles)
	k.handles = nil
	k.dev.TrimIdleBuffers()
	return nil
}
