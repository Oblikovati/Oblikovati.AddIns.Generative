// SPDX-License-Identifier: Apache-2.0

package gpu

import (
	"encoding/binary"
	"math"

	"oblikovati.org/generative/generative/solver/cpu"
)

func (d *Device) applyGPUPreconditioner(pipes solverPipelines, levels []*gpuLevelBuffers, bufR, bufZ, bufScratchAx BufferHandle, cfg cpu.SolveConfig) error {
	fine := levels[0]
	if len(levels) == 1 {
		ops := []DispatchOp{makeSmoothOp(pipes.smooth, bufR, bufScratchAx, fine.bufInvDiag, fine.bufProj, bufZ, fine.numNodes, 2, 1.0)}
		if fine.numCoupled > 0 {
			ops = append(ops, makeRemoteCoupleOp(pipes.remoteCouple, fine, fine.bufCoupledSave, bufZ, 0))
		}
		return d.SubmitBatch(ops, DefaultSliceDispatches)
	}
	fine.bufRhs, fine.bufX, fine.bufAx = bufR, bufZ, bufScratchAx
	if err := d.ZeroBuffer(fine.bufX, fine.numNodes*3*4); err != nil {
		return err
	}
	if err := d.gpuVCycle(pipes, levels, 0, cfg); err != nil {
		return err
	}
	if fine.numCoupled > 0 {
		return d.SubmitBatch([]DispatchOp{makeRemoteCoupleOp(pipes.remoteCouple, fine, fine.bufCoupledSave, fine.bufX, 0)}, DefaultSliceDispatches)
	}
	return nil
}

func (d *Device) gpuVCycle(pipes solverPipelines, levels []*gpuLevelBuffers, lvl int, cfg cpu.SolveConfig) error {
	cur := levels[lvl]
	if lvl == len(levels)-1 {
		return d.solveGPUCoarsest(cur, cfg)
	}
	weights := vCycleSmoothWeights(cfg)
	coarse := levels[lvl+1]
	downOps := buildVCycleDownOps(pipes, cur, coarse, weights)
	if err := d.SubmitBatch(downOps, DefaultSliceDispatches); err != nil {
		return err
	}
	if err := d.ZeroBuffer(coarse.bufX, coarse.numNodes*3*4); err != nil {
		return err
	}
	if err := d.gpuVCycle(pipes, levels, lvl+1, cfg); err != nil {
		return err
	}
	upOps := buildVCycleUpOps(pipes, cur, coarse, weights)
	return d.SubmitBatch(upOps, DefaultSliceDispatches)
}

func vCycleSmoothWeights(cfg cpu.SolveConfig) []float64 {
	omega := cfg.Omega
	if omega <= 0 {
		omega = 0.48
	}
	return cpu.ChebyshevOrderWeights(omega, max(cfg.SmoothIters, 2))
}

func buildVCycleDownOps(pipes solverPipelines, cur, coarse *gpuLevelBuffers, weights []float64) []DispatchOp {
	var ops []DispatchOp
	for _, w := range weights {
		ops = appendLevelSmoothStep(ops, pipes, cur, float32(w))
	}
	// Compute fine residual in-place inside cur.bufAx (saves 56 MB by eliminating bufRes!).
	ops = appendLevelMatVecOps(ops, pipes, cur, cur.bufX, cur.bufAx)
	ops = append(ops, makeSmoothOp(pipes.smooth, cur.bufRhs, cur.bufAx, cur.bufInvDiag, cur.bufProj, cur.bufAx, cur.numNodes, 1, 0))
	if cur.numCoupled > 0 {
		ops = append(ops, makeRemoteCoupleOp(pipes.remoteCouple, cur, cur.bufCoupledSave, cur.bufAx, 0))
	}
	return append(ops, makeRestrictOp(pipes.restrict, coarse, cur.bufAx, coarse.bufRhs))
}

func buildVCycleUpOps(pipes solverPipelines, cur, coarse *gpuLevelBuffers, weights []float64) []DispatchOp {
	ops := []DispatchOp{makeProlongOp(pipes.prolong, coarse, cur, coarse.bufX, cur.bufX)}
	if cur.numCoupled > 0 {
		ops = append(ops, makeRemoteCoupleOp(pipes.remoteCouple, cur, cur.bufCoupledSave, cur.bufX, 0))
	}
	for i := len(weights) - 1; i >= 0; i-- {
		ops = appendLevelSmoothStep(ops, pipes, cur, float32(weights[i]))
	}
	return ops
}

func (d *Device) solveGPUCoarsest(coarse *gpuLevelBuffers, cfg cpu.SolveConfig) error {
	nDOF := coarse.numNodes * 3
	rhs32 := make([]float32, nDOF)
	if err := d.DownloadFloat32(coarse.bufRhs, rhs32); err != nil {
		return err
	}
	x64 := make([]float64, nDOF)
	coarse.cpuOp.SolveCoarseGrid(f32SliceToF64(rhs32), x64, cfg)
	return d.UploadFloat32(coarse.bufX, f64SliceToF32(x64))
}

func appendLevelMatVecOps(ops []DispatchOp, pipes solverPipelines, lvl *gpuLevelBuffers, bufX, bufY BufferHandle) []DispatchOp {
	if lvl.numCoupled == 0 {
		return append(ops, makeMatVecOp(pipes.matvec, lvl, bufX, bufY))
	}
	return append(ops,
		makeRemoteCoupleOp(pipes.remoteCouple, lvl, lvl.bufCoupledSave, bufX, 2),
		makeMatVecOp(pipes.matvec, lvl, bufX, bufY),
		makeRemoteCoupleOp(pipes.remoteCouple, lvl, lvl.bufCoupledSave, bufY, 1),
		makeRemoteCoupleOp(pipes.remoteCouple, lvl, lvl.bufCoupledSave, bufX, 3),
	)
}

func appendLevelSmoothStep(ops []DispatchOp, pipes solverPipelines, cur *gpuLevelBuffers, weight float32) []DispatchOp {
	ops = appendLevelMatVecOps(ops, pipes, cur, cur.bufX, cur.bufAx)
	ops = append(ops, makeSmoothOp(pipes.smooth, cur.bufRhs, cur.bufAx, cur.bufInvDiag, cur.bufProj, cur.bufX, cur.numNodes, 0, weight))
	if cur.numCoupled > 0 {
		ops = append(ops, makeRemoteCoupleOp(pipes.remoteCouple, cur, cur.bufCoupledSave, cur.bufX, 0))
	}
	return ops
}

func (d *Device) gpuMatVec(pipes solverPipelines, lvl *gpuLevelBuffers, bufX, bufY BufferHandle) error {
	ops := appendLevelMatVecOps(nil, pipes, lvl, bufX, bufY)
	return d.SubmitBatch(ops, DefaultSliceDispatches)
}

func makeRemoteCoupleOp(pipe PipelineHandle, lvl *gpuLevelBuffers, bufSavedX, bufTarget BufferHandle, mode uint32) DispatchOp {
	var pc [8]byte
	binary.LittleEndian.PutUint32(pc[0:4], uint32(lvl.numCoupled))
	binary.LittleEndian.PutUint32(pc[4:8], mode)
	return DispatchOp{
		Pipeline: pipe, Buffers: []BufferHandle{lvl.bufCoupledMeta, lvl.bufCoupledNode, lvl.bufCoupledBase, bufSavedX, bufTarget},
		PushConstants: pc[:], GroupX: uint32(lvl.numCoupled), GroupY: 1, GroupZ: 1,
	}
}

func makeMatVecOp(pipe PipelineHandle, lvl *gpuLevelBuffers, bufX, bufY BufferHandle) DispatchOp {
	var pc [4]byte
	binary.LittleEndian.PutUint32(pc[:], uint32(lvl.numNodes))
	return DispatchOp{
		Pipeline: pipe, Buffers: []BufferHandle{lvl.bufK0, lvl.bufElems, lvl.bufModuli, lvl.bufNodeInc, lvl.bufProj, bufX, bufY},
		PushConstants: pc[:], GroupX: uint32((lvl.numNodes + 63) / 64), GroupY: 1, GroupZ: 1,
	}
}

func makeSmoothOp(pipe PipelineHandle, bufRhs, bufAx, bufInvDiag, bufProj, bufOut BufferHandle, numNodes int, mode uint32, omega float32) DispatchOp {
	var pc [12]byte
	binary.LittleEndian.PutUint32(pc[0:4], uint32(numNodes))
	binary.LittleEndian.PutUint32(pc[4:8], mode)
	binary.LittleEndian.PutUint32(pc[8:12], math.Float32bits(omega))
	return DispatchOp{
		Pipeline: pipe, Buffers: []BufferHandle{bufRhs, bufAx, bufInvDiag, bufProj, bufOut},
		PushConstants: pc[:], GroupX: uint32((numNodes + 63) / 64), GroupY: 1, GroupZ: 1,
	}
}

func makeRestrictOp(pipe PipelineHandle, coarse *gpuLevelBuffers, bufResFine, bufResCoarse BufferHandle) DispatchOp {
	var pc [4]byte
	binary.LittleEndian.PutUint32(pc[:], uint32(coarse.numNodes))
	return DispatchOp{
		Pipeline: pipe, Buffers: []BufferHandle{coarse.bufRestRowPtr, coarse.bufRestIds, coarse.bufRestWts, coarse.bufProj, bufResFine, bufResCoarse},
		PushConstants: pc[:], GroupX: uint32((coarse.numNodes + 63) / 64), GroupY: 1, GroupZ: 1,
	}
}

func makeProlongOp(pipe PipelineHandle, coarse, fine *gpuLevelBuffers, bufErrCoarse, bufXFine BufferHandle) DispatchOp {
	var pc [4]byte
	binary.LittleEndian.PutUint32(pc[:], uint32(fine.numNodes))
	return DispatchOp{
		Pipeline: pipe, Buffers: []BufferHandle{coarse.bufProlRowPtr, coarse.bufProlIds, coarse.bufProlWts, fine.bufProj, bufErrCoarse, bufXFine},
		PushConstants: pc[:], GroupX: uint32((fine.numNodes + 63) / 64), GroupY: 1, GroupZ: 1,
	}
}

func makeCGVecOp(pipe PipelineHandle, bufX, bufY, bufPart BufferHandle, count int, mode uint32, scalar float32) DispatchOp {
	var pc [12]byte
	binary.LittleEndian.PutUint32(pc[0:4], uint32(count))
	binary.LittleEndian.PutUint32(pc[4:8], mode)
	binary.LittleEndian.PutUint32(pc[8:12], math.Float32bits(scalar))
	return DispatchOp{
		Pipeline: pipe, Buffers: []BufferHandle{bufX, bufY, bufPart},
		PushConstants: pc[:], GroupX: uint32((count + 63) / 64), GroupY: 1, GroupZ: 1,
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
