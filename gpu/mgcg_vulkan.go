// SPDX-License-Identifier: Apache-2.0

package gpu

import (
	"encoding/binary"
	"fmt"
	"math"

	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

// SolveElasticityMGCG solves (P K(E) P + (I - P)) u = P f on the Vulkan 1.3 GPU
// using the 4-level matrix-free H8 geometric multigrid V-cycle preconditioner,
// pure-Go direct Cholesky solve on the 8h coarse grid, and subgroup-reduced
// float64-accumulated CG dot products (#10).
//
//	u, stats, err := dev.SolveElasticityMGCG(grid, k0, moduliMPa, cset, rhs, cfg)
func (d *Device) SolveElasticityMGCG(grid *voxel.BrickGrid, k0 cpu.Stiffness24, elemModuliMPa []float64, cset *bc.ConstraintSet, rhs []float64, cfg cpu.SolveConfig) ([]float64, cpu.SolveStats, error) {
	pipes, err := d.ensureSolverPipelines()
	if err != nil {
		return nil, cpu.SolveStats{}, err
	}
	mgLevels := cfg.MGLevels
	if mgLevels <= 0 {
		mgLevels = 4
	}
	maxE := maxSliceVal(elemModuliMPa, 1.0)
	scaledModuli := make([]float64, len(elemModuliMPa))
	for i, e := range elemModuliMPa {
		scaledModuli[i] = e / maxE
	}
	ops, err := cpu.BuildHierarchyOperators(grid, k0, scaledModuli, cset, mgLevels)
	if err != nil {
		return nil, cpu.SolveStats{}, err
	}
	levels, err := d.uploadHierarchy(ops)
	if err != nil {
		return nil, cpu.SolveStats{}, err
	}
	defer d.freeLevelBuffers(levels)

	return d.runGPUMGCG(pipes, levels, rhs, maxE, cfg)
}

func maxSliceVal(s []float64, fallback float64) float64 {
	m := 0.0
	for _, v := range s {
		if v > m {
			m = v
		}
	}
	if m <= 0 {
		return fallback
	}
	return m
}

func (d *Device) runGPUMGCG(pipes solverPipelines, levels []*gpuLevelBuffers, rhs []float64, eScale float64, cfg cpu.SolveConfig) ([]float64, cpu.SolveStats, error) {
	fine := levels[0]
	nDOF := fine.numNodes * 3
	if len(rhs) != nDOF {
		return nil, cpu.SolveStats{}, fmt.Errorf("gpu: rhs length %d != active DOFs %d", len(rhs), nDOF)
	}
	scaledRhs := make([]float64, nDOF)
	for i, f := range rhs {
		scaledRhs[i] = f / eScale
	}
	fine.cpuOp.ApplyProjections(scaledRhs)
	var bNormSq float64
	for _, v := range scaledRhs {
		bNormSq += v * v
	}
	bNorm := math.Sqrt(bNormSq)
	if bNorm <= 1e-30 {
		return make([]float64, nDOF), cpu.SolveStats{}, nil
	}

	wgDOF := uint32((nDOF + 63) / 64)
	bufU, err := d.AllocBuffer(nDOF * 4)
	if err != nil {
		return nil, cpu.SolveStats{}, err
	}
	defer func() { _ = d.FreeBuffer(bufU) }()
	bufR, err := d.AllocBuffer(nDOF * 4)
	if err != nil {
		return nil, cpu.SolveStats{}, err
	}
	defer func() { _ = d.FreeBuffer(bufR) }()
	bufZ, err := d.AllocBuffer(nDOF * 4)
	if err != nil {
		return nil, cpu.SolveStats{}, err
	}
	defer func() { _ = d.FreeBuffer(bufZ) }()
	bufP, err := d.AllocBuffer(nDOF * 4)
	if err != nil {
		return nil, cpu.SolveStats{}, err
	}
	defer func() { _ = d.FreeBuffer(bufP) }()
	bufAp, err := d.AllocBuffer(nDOF * 4)
	if err != nil {
		return nil, cpu.SolveStats{}, err
	}
	defer func() { _ = d.FreeBuffer(bufAp) }()
	bufPart, err := d.AllocBuffer(int(wgDOF) * 4)
	if err != nil {
		return nil, cpu.SolveStats{}, err
	}
	defer func() { _ = d.FreeBuffer(bufPart) }()

	if err := d.ZeroBuffer(bufU, nDOF*4); err != nil {
		return nil, cpu.SolveStats{}, err
	}
	if err := d.UploadFloat32(bufR, f64SliceToF32(scaledRhs)); err != nil {
		return nil, cpu.SolveStats{}, err
	}
	if err := d.applyGPUPreconditioner(pipes, levels, bufR, bufZ, cfg); err != nil {
		return nil, cpu.SolveStats{}, err
	}
	if err := d.gpuVectorCopy(pipes, bufZ, bufP, bufPart, nDOF); err != nil {
		return nil, cpu.SolveStats{}, err
	}
	rz, err := d.gpuDot64(pipes, bufR, bufZ, bufPart, nDOF)
	if err != nil {
		return nil, cpu.SolveStats{}, err
	}

	tol := max(cfg.Tol, 1e-6)
	maxIt := max(cfg.MaxIters, 1)
	rel := 1.0
	itersDone := maxIt

	for it := 1; it <= maxIt; it++ {
		if err := d.gpuMatVec(pipes, fine, bufP, bufAp); err != nil {
			return nil, cpu.SolveStats{}, err
		}
		pAp, err := d.gpuDot64(pipes, bufP, bufAp, bufPart, nDOF)
		if err != nil {
			return nil, cpu.SolveStats{}, err
		}
		if math.Abs(pAp) <= 1e-35 {
			itersDone = it
			break
		}
		alpha := float32(rz / pAp)
		if _, err := d.gpuAxpyNorm2(pipes, alpha, bufP, bufU, bufPart, nDOF, false); err != nil {
			return nil, cpu.SolveStats{}, err
		}
		rNormSq, err := d.gpuAxpyNorm2(pipes, -alpha, bufAp, bufR, bufPart, nDOF, true)
		if err != nil {
			return nil, cpu.SolveStats{}, err
		}
		rel = math.Sqrt(max(rNormSq, 0)) / bNorm
		if rel <= tol {
			itersDone = it
			break
		}
		if err := d.applyGPUPreconditioner(pipes, levels, bufR, bufZ, cfg); err != nil {
			return nil, cpu.SolveStats{}, err
		}
		rzNew, err := d.gpuDot64(pipes, bufR, bufZ, bufPart, nDOF)
		if err != nil {
			return nil, cpu.SolveStats{}, err
		}
		if rzNew <= 0 || math.IsNaN(rzNew) {
			if err := d.gpuVectorCopy(pipes, bufR, bufP, bufPart, nDOF); err != nil {
				return nil, cpu.SolveStats{}, err
			}
			rz, err = d.gpuDot64(pipes, bufR, bufR, bufPart, nDOF)
			if err != nil {
				return nil, cpu.SolveStats{}, err
			}
			continue
		}
		beta := float32(rzNew / math.Max(rz, 1e-35))
		if err := d.gpuXpay(pipes, bufZ, beta, bufP, bufPart, nDOF); err != nil {
			return nil, cpu.SolveStats{}, err
		}
		rz = rzNew
	}

	u32 := make([]float32, nDOF)
	if err := d.DownloadFloat32(bufU, u32); err != nil {
		return nil, cpu.SolveStats{}, err
	}
	u64 := f32SliceToF64(u32)
	fine.cpuOp.ApplyProjections(u64)
	var comp float64
	for i, f := range rhs {
		comp += f * u64[i]
	}
	return u64, cpu.SolveStats{Iterations: itersDone, RelResidual: rel, Compliance: comp}, nil
}

func (d *Device) applyGPUPreconditioner(pipes solverPipelines, levels []*gpuLevelBuffers, bufR, bufZ BufferHandle, cfg cpu.SolveConfig) error {
	fine := levels[0]
	if len(levels) == 1 {
		ops := []DispatchOp{makeSmoothOp(pipes.smooth, bufR, fine.bufAx, fine.bufInvDiag, fine.bufProj, bufZ, fine.numNodes, 2, 1.0)}
		if fine.numCoupled > 0 {
			ops = append(ops, makeRemoteCoupleOp(pipes.remoteCouple, fine, bufZ, bufZ, 0))
		}
		return d.SubmitBatch(ops, DefaultSliceDispatches)
	}
	if err := d.gpuVectorCopy(pipes, bufR, fine.bufRhs, fine.bufAx, fine.numNodes*3); err != nil {
		return err
	}
	if err := d.ZeroBuffer(fine.bufX, fine.numNodes*3*4); err != nil {
		return err
	}
	if err := d.gpuVCycle(pipes, levels, 0, cfg); err != nil {
		return err
	}
	if fine.numCoupled > 0 {
		if err := d.SubmitBatch([]DispatchOp{makeRemoteCoupleOp(pipes.remoteCouple, fine, fine.bufX, fine.bufX, 0)}, DefaultSliceDispatches); err != nil {
			return err
		}
	}
	return d.gpuVectorCopy(pipes, fine.bufX, bufZ, fine.bufAx, fine.numNodes*3)
}

func appendLevelMatVecOps(ops []DispatchOp, pipes solverPipelines, lvl *gpuLevelBuffers, bufX, bufY BufferHandle) []DispatchOp {
	if lvl.numCoupled == 0 {
		return append(ops, makeMatVecOp(pipes.matvec, lvl, bufX, bufY))
	}
	return append(ops,
		makeCGVecOp(pipes.cgAxpyDot, bufX, lvl.bufCoupledTmpX, bufY, lvl.numNodes*3, 3, 0),
		makeRemoteCoupleOp(pipes.remoteCouple, lvl, lvl.bufCoupledTmpX, lvl.bufCoupledTmpX, 0),
		makeMatVecOp(pipes.matvec, lvl, lvl.bufCoupledTmpX, bufY),
		makeRemoteCoupleOp(pipes.remoteCouple, lvl, bufX, bufY, 1),
	)
}

func appendLevelSmoothStep(ops []DispatchOp, pipes solverPipelines, cur *gpuLevelBuffers, weight float32) []DispatchOp {
	ops = appendLevelMatVecOps(ops, pipes, cur, cur.bufX, cur.bufAx)
	ops = append(ops, makeSmoothOp(pipes.smooth, cur.bufRhs, cur.bufAx, cur.bufInvDiag, cur.bufProj, cur.bufX, cur.numNodes, 0, weight))
	if cur.numCoupled > 0 {
		ops = append(ops, makeRemoteCoupleOp(pipes.remoteCouple, cur, cur.bufX, cur.bufX, 0))
	}
	return ops
}

func (d *Device) gpuVCycle(pipes solverPipelines, levels []*gpuLevelBuffers, lvl int, cfg cpu.SolveConfig) error {
	cur := levels[lvl]
	if lvl == len(levels)-1 {
		return d.solveGPUCoarsest(pipes, cur, cfg)
	}
	omega := cfg.Omega
	if omega <= 0 {
		omega = 0.48
	}
	steps := max(cfg.SmoothIters, 2)
	weights := cpu.ChebyshevOrderWeights(omega, steps)
	var downOps []DispatchOp
	for _, w := range weights {
		downOps = appendLevelSmoothStep(downOps, pipes, cur, float32(w))
	}
	coarse := levels[lvl+1]
	downOps = appendLevelMatVecOps(downOps, pipes, cur, cur.bufX, cur.bufAx)
	downOps = append(downOps,
		makeSmoothOp(pipes.smooth, cur.bufRhs, cur.bufAx, cur.bufInvDiag, cur.bufProj, cur.bufRes, cur.numNodes, 1, 0),
	)
	if cur.numCoupled > 0 {
		downOps = append(downOps, makeRemoteCoupleOp(pipes.remoteCouple, cur, cur.bufRes, cur.bufRes, 0))
	}
	downOps = append(downOps, makeRestrictOp(pipes.restrict, coarse, cur.bufRes, coarse.bufRhs))
	if err := d.SubmitBatch(downOps, DefaultSliceDispatches); err != nil {
		return err
	}
	if err := d.ZeroBuffer(coarse.bufX, coarse.numNodes*3*4); err != nil {
		return err
	}
	if err := d.gpuVCycle(pipes, levels, lvl+1, cfg); err != nil {
		return err
	}
	upOps := []DispatchOp{makeProlongOp(pipes.prolong, coarse, cur, coarse.bufX, cur.bufX)}
	if cur.numCoupled > 0 {
		upOps = append(upOps, makeRemoteCoupleOp(pipes.remoteCouple, cur, cur.bufX, cur.bufX, 0))
	}
	for i := len(weights) - 1; i >= 0; i-- {
		upOps = appendLevelSmoothStep(upOps, pipes, cur, float32(weights[i]))
	}
	return d.SubmitBatch(upOps, DefaultSliceDispatches)
}

func (d *Device) solveGPUCoarsest(pipes solverPipelines, coarse *gpuLevelBuffers, cfg cpu.SolveConfig) error {
	nDOF := coarse.numNodes * 3
	if coarse.cpuOp.HasDirectCoarseSolve() {
		rhs32 := make([]float32, nDOF)
		if err := d.DownloadFloat32(coarse.bufRhs, rhs32); err != nil {
			return err
		}
		x64 := make([]float64, nDOF)
		coarse.cpuOp.SolveDirectCoarse(f32SliceToF64(rhs32), x64)
		return d.UploadFloat32(coarse.bufX, f64SliceToF32(x64))
	}
	steps := max(cfg.SmoothIters*8, 16)
	var ops []DispatchOp
	for range steps {
		ops = appendLevelSmoothStep(ops, pipes, coarse, 0.48)
	}
	return d.SubmitBatch(ops, DefaultSliceDispatches)
}

func (d *Device) gpuMatVec(pipes solverPipelines, lvl *gpuLevelBuffers, bufX, bufY BufferHandle) error {
	ops := appendLevelMatVecOps(nil, pipes, lvl, bufX, bufY)
	return d.SubmitBatch(ops, DefaultSliceDispatches)
}

func makeRemoteCoupleOp(pipe PipelineHandle, lvl *gpuLevelBuffers, bufOrigX, bufTarget BufferHandle, mode uint32) DispatchOp {
	var pc [8]byte
	binary.LittleEndian.PutUint32(pc[0:4], uint32(lvl.numCoupled))
	binary.LittleEndian.PutUint32(pc[4:8], mode)
	return DispatchOp{
		Pipeline:      pipe,
		Buffers:       []BufferHandle{lvl.bufCoupledMeta, lvl.bufCoupledNode, lvl.bufCoupledBase, bufOrigX, bufTarget},
		PushConstants: pc[:],
		GroupX:        uint32(lvl.numCoupled),
		GroupY:        1,
		GroupZ:        1,
	}
}

func makeMatVecOp(pipe PipelineHandle, lvl *gpuLevelBuffers, bufX, bufY BufferHandle) DispatchOp {
	var pc [4]byte
	binary.LittleEndian.PutUint32(pc[:], uint32(lvl.numNodes))
	return DispatchOp{
		Pipeline:      pipe,
		Buffers:       []BufferHandle{lvl.bufK0, lvl.bufElems, lvl.bufModuli, lvl.bufNodeInc, lvl.bufProj, bufX, bufY},
		PushConstants: pc[:],
		GroupX:        uint32((lvl.numNodes + 63) / 64),
		GroupY:        1,
		GroupZ:        1,
	}
}

func makeSmoothOp(pipe PipelineHandle, bufRhs, bufAx, bufInvDiag, bufProj, bufOut BufferHandle, numNodes int, mode uint32, omega float32) DispatchOp {
	var pc [12]byte
	binary.LittleEndian.PutUint32(pc[0:4], uint32(numNodes))
	binary.LittleEndian.PutUint32(pc[4:8], mode)
	binary.LittleEndian.PutUint32(pc[8:12], math.Float32bits(omega))
	return DispatchOp{
		Pipeline:      pipe,
		Buffers:       []BufferHandle{bufRhs, bufAx, bufInvDiag, bufProj, bufOut},
		PushConstants: pc[:],
		GroupX:        uint32((numNodes + 63) / 64),
		GroupY:        1,
		GroupZ:        1,
	}
}

func makeRestrictOp(pipe PipelineHandle, coarse *gpuLevelBuffers, bufResFine, bufResCoarse BufferHandle) DispatchOp {
	var pc [4]byte
	binary.LittleEndian.PutUint32(pc[:], uint32(coarse.numNodes))
	return DispatchOp{
		Pipeline:      pipe,
		Buffers:       []BufferHandle{coarse.bufRestRowPtr, coarse.bufRestIds, coarse.bufRestWts, coarse.bufProj, bufResFine, bufResCoarse},
		PushConstants: pc[:],
		GroupX:        uint32((coarse.numNodes + 63) / 64),
		GroupY:        1,
		GroupZ:        1,
	}
}

func makeProlongOp(pipe PipelineHandle, coarse, fine *gpuLevelBuffers, bufErrCoarse, bufXFine BufferHandle) DispatchOp {
	var pc [4]byte
	binary.LittleEndian.PutUint32(pc[:], uint32(fine.numNodes))
	return DispatchOp{
		Pipeline:      pipe,
		Buffers:       []BufferHandle{coarse.bufProlF2C, coarse.bufProlWts, fine.bufProj, bufErrCoarse, bufXFine},
		PushConstants: pc[:],
		GroupX:        uint32((fine.numNodes + 63) / 64),
		GroupY:        1,
		GroupZ:        1,
	}
}

func makeCGVecOp(pipe PipelineHandle, bufX, bufY, bufPart BufferHandle, count int, mode uint32, scalar float32) DispatchOp {
	var pc [12]byte
	binary.LittleEndian.PutUint32(pc[0:4], uint32(count))
	binary.LittleEndian.PutUint32(pc[4:8], mode)
	binary.LittleEndian.PutUint32(pc[8:12], math.Float32bits(scalar))
	return DispatchOp{
		Pipeline:      pipe,
		Buffers:       []BufferHandle{bufX, bufY, bufPart},
		PushConstants: pc[:],
		GroupX:        uint32((count + 63) / 64),
		GroupY:        1,
		GroupZ:        1,
	}
}

func (d *Device) gpuDot64(pipes solverPipelines, bufX, bufY, bufPart BufferHandle, count int) (float64, error) {
	op := makeCGVecOp(pipes.cgAxpyDot, bufX, bufY, bufPart, count, 0, 0)
	if err := d.SubmitBatch([]DispatchOp{op}, DefaultSliceDispatches); err != nil {
		return 0, err
	}
	return d.readPartials64(bufPart, (count+63)/64)
}

func (d *Device) gpuAxpyNorm2(pipes solverPipelines, alpha float32, bufX, bufY, bufPart BufferHandle, count int, readNorm bool) (float64, error) {
	op := makeCGVecOp(pipes.cgAxpyDot, bufX, bufY, bufPart, count, 1, alpha)
	if err := d.SubmitBatch([]DispatchOp{op}, DefaultSliceDispatches); err != nil {
		return 0, err
	}
	if !readNorm {
		return 0, nil
	}
	return d.readPartials64(bufPart, (count+63)/64)
}

func (d *Device) gpuXpay(pipes solverPipelines, bufX BufferHandle, beta float32, bufY, bufPart BufferHandle, count int) error {
	op := makeCGVecOp(pipes.cgAxpyDot, bufX, bufY, bufPart, count, 2, beta)
	return d.SubmitBatch([]DispatchOp{op}, DefaultSliceDispatches)
}

func (d *Device) gpuVectorCopy(pipes solverPipelines, bufSrc, bufDst, bufPart BufferHandle, count int) error {
	op := makeCGVecOp(pipes.cgAxpyDot, bufSrc, bufDst, bufPart, count, 3, 0)
	return d.SubmitBatch([]DispatchOp{op}, DefaultSliceDispatches)
}

func (d *Device) readPartials64(bufPart BufferHandle, groups int) (float64, error) {
	part := make([]float32, groups)
	if err := d.DownloadFloat32(bufPart, part); err != nil {
		return 0, err
	}
	var sum float64
	for _, p := range part {
		sum += float64(p)
	}
	return sum, nil
}
