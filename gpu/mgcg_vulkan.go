// SPDX-License-Identifier: Apache-2.0

package gpu

import (
	"fmt"
	"math"

	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

// SolveElasticityMGCG solves (P K(E) P + (I - P)) u = P f on the Vulkan 1.3 GPU
// using the 4-level matrix-free H8 geometric multigrid V-cycle preconditioner,
// float64 8h coarse grid solve, and subgroup-reduced float64 CG dot products (#10).
//
//	u, stats, err := dev.SolveElasticityMGCG(grid, k0, moduliMPa, cset, rhs, cfg)
func (d *Device) SolveElasticityMGCG(grid *voxel.BrickGrid, k0 cpu.Stiffness24, elemModuliMPa []float64, cset *bc.ConstraintSet, rhs []float64, cfg cpu.SolveConfig) ([]float64, cpu.SolveStats, error) {
	u, stats, _, err := d.solveMGCGAndOptionalSens(grid, k0, elemModuliMPa, cset, rhs, cfg, nil)
	return u, stats, err
}

type sensEvalArgs struct {
	dEdPhys32 []float32
	youngsMPa float64
	dfGrav    [3]float64
}

func (d *Device) solveMGCGAndOptionalSens(grid *voxel.BrickGrid, k0 cpu.Stiffness24, elemModuliMPa []float64, cset *bc.ConstraintSet, rhs []float64, cfg cpu.SolveConfig, sens *sensEvalArgs) ([]float64, cpu.SolveStats, []float32, error) {
	pipes, err := d.ensureSolverPipelines()
	if err != nil {
		return nil, cpu.SolveStats{}, nil, err
	}
	ops, maxE, err := buildScaledHierarchy(grid, k0, elemModuliMPa, cset, cfg.MGLevels)
	if err != nil {
		return nil, cpu.SolveStats{}, nil, err
	}
	levels, err := d.uploadHierarchy(ops)
	if err != nil {
		return nil, cpu.SolveStats{}, nil, err
	}
	defer d.freeLevelBuffers(levels)
	return d.runGPUMGCG(pipes, levels, rhs, maxE, cfg, sens)
}

func buildScaledHierarchy(grid *voxel.BrickGrid, k0 cpu.Stiffness24, elemModuliMPa []float64, cset *bc.ConstraintSet, mgLevels int) ([]*cpu.LevelOperator, float64, error) {
	if mgLevels <= 0 {
		mgLevels = 4
	}
	maxE := cpu.MaxPositiveModulus(elemModuliMPa, 1.0)
	scaled := make([]float64, len(elemModuliMPa))
	for i, e := range elemModuliMPa {
		scaled[i] = e / maxE
	}
	ops, err := cpu.BuildHierarchyOperators(grid, k0, scaled, cset, mgLevels)
	return ops, maxE, err
}

type gpuCGVectors struct {
	nDOF    int
	bNorm   float64
	rz      float64
	bufU    BufferHandle
	bufR    BufferHandle
	bufZ    BufferHandle
	bufP    BufferHandle
	bufAp   BufferHandle
	bufPart BufferHandle
	handles []BufferHandle
}

func (d *Device) runGPUMGCG(pipes solverPipelines, levels []*gpuLevelBuffers, rhs []float64, eScale float64, cfg cpu.SolveConfig, sens *sensEvalArgs) ([]float64, cpu.SolveStats, []float32, error) {
	fine := levels[0]
	nDOF := fine.numNodes * 3
	if len(rhs) != nDOF {
		return nil, cpu.SolveStats{}, nil, fmt.Errorf("gpu: rhs length %d != active DOFs %d (expected equal)", len(rhs), nDOF)
	}
	scaledRhs, bNorm := prepareProjectedScaledRhs(fine.cpuOp, rhs, eScale)
	if bNorm <= 1e-30 {
		return make([]float64, nDOF), cpu.SolveStats{}, make([]float32, fine.numElems), nil
	}
	vecs, err := d.initGPUCGVectors(pipes, levels, scaledRhs, bNorm, cfg)
	if err != nil {
		return nil, cpu.SolveStats{}, nil, err
	}
	defer d.freeHandles(vecs.handles)
	iters, rel, err := d.executeGPUCGLoop(pipes, levels, vecs, cfg)
	if err != nil {
		return nil, cpu.SolveStats{}, nil, err
	}
	return d.finalizeMGCGResult(pipes, fine, vecs, rhs, iters, rel, sens)
}

func prepareProjectedScaledRhs(op *cpu.LevelOperator, rhs []float64, eScale float64) ([]float64, float64) {
	scaled := make([]float64, len(rhs))
	for i, f := range rhs {
		scaled[i] = f / eScale
	}
	op.ApplyProjections(scaled)
	var sq float64
	for _, v := range scaled {
		sq += v * v
	}
	return scaled, math.Sqrt(sq)
}

func (d *Device) initGPUCGVectors(pipes solverPipelines, levels []*gpuLevelBuffers, scaledRhs []float64, bNorm float64, cfg cpu.SolveConfig) (*gpuCGVectors, error) {
	nDOF := len(scaledRhs)
	wg := (nDOF + 63) / 64
	hs, err := d.allocBatchSizes([]int{nDOF * 4, nDOF * 4, nDOF * 4, nDOF * 4, nDOF * 4, wg * 4})
	if err != nil {
		return nil, err
	}
	v := &gpuCGVectors{nDOF: nDOF, bNorm: bNorm, bufU: hs[0], bufR: hs[1], bufZ: hs[2], bufP: hs[3], bufAp: hs[4], bufPart: hs[5], handles: hs}
	if err := d.seedGPUCGVectors(pipes, levels, v, scaledRhs, cfg); err != nil {
		d.freeHandles(hs)
		return nil, err
	}
	return v, nil
}

func (d *Device) seedGPUCGVectors(pipes solverPipelines, levels []*gpuLevelBuffers, v *gpuCGVectors, scaledRhs []float64, cfg cpu.SolveConfig) error {
	if err := d.ZeroBuffer(v.bufU, v.nDOF*4); err != nil {
		return err
	}
	if err := d.UploadFloat32(v.bufR, f64SliceToF32(scaledRhs)); err != nil {
		return err
	}
	if err := d.applyGPUPreconditioner(pipes, levels, v.bufR, v.bufZ, v.bufAp, cfg); err != nil {
		return err
	}
	if err := d.gpuVectorCopy(pipes, v.bufZ, v.bufP, v.bufPart, v.nDOF); err != nil {
		return err
	}
	var err error
	v.rz, err = d.gpuDot64(pipes, v.bufR, v.bufZ, v.bufPart, v.nDOF)
	return err
}

func (d *Device) executeGPUCGLoop(pipes solverPipelines, levels []*gpuLevelBuffers, v *gpuCGVectors, cfg cpu.SolveConfig) (int, float64, error) {
	tol, maxIt, rel := max(cfg.Tol, 1e-6), max(cfg.MaxIters, 1), 1.0
	for it := 1; it <= maxIt; it++ {
		done, newRel, err := d.stepGPUCG(pipes, levels, v, tol, cfg)
		if err != nil {
			return it, rel, err
		}
		rel = newRel
		if done {
			return it, rel, nil
		}
	}
	return maxIt, rel, nil
}

func (d *Device) stepGPUCG(pipes solverPipelines, levels []*gpuLevelBuffers, v *gpuCGVectors, tol float64, cfg cpu.SolveConfig) (bool, float64, error) {
	if err := d.gpuMatVec(pipes, levels[0], v.bufP, v.bufAp); err != nil {
		return false, 0, err
	}
	pAp, err := d.gpuDot64(pipes, v.bufP, v.bufAp, v.bufPart, v.nDOF)
	if err != nil || math.Abs(pAp) <= 1e-35 {
		return true, 0, err
	}
	alpha := float32(v.rz / pAp)
	if _, err := d.gpuAxpyNorm2(pipes, alpha, v.bufP, v.bufU, v.bufPart, v.nDOF, false); err != nil {
		return false, 0, err
	}
	rNormSq, err := d.gpuAxpyNorm2(pipes, -alpha, v.bufAp, v.bufR, v.bufPart, v.nDOF, true)
	if err != nil {
		return false, 0, err
	}
	rel := math.Sqrt(max(rNormSq, 0)) / v.bNorm
	if rel <= tol {
		return true, rel, nil
	}
	return false, rel, d.advanceCGDirection(pipes, levels, v, cfg)
}

func (d *Device) advanceCGDirection(pipes solverPipelines, levels []*gpuLevelBuffers, v *gpuCGVectors, cfg cpu.SolveConfig) error {
	if err := d.applyGPUPreconditioner(pipes, levels, v.bufR, v.bufZ, v.bufAp, cfg); err != nil {
		return err
	}
	rzNew, err := d.gpuDot64(pipes, v.bufR, v.bufZ, v.bufPart, v.nDOF)
	if err != nil {
		return err
	}
	if rzNew <= 0 || math.IsNaN(rzNew) {
		if err := d.gpuVectorCopy(pipes, v.bufR, v.bufP, v.bufPart, v.nDOF); err != nil {
			return err
		}
		v.rz, err = d.gpuDot64(pipes, v.bufR, v.bufR, v.bufPart, v.nDOF)
		return err
	}
	beta := float32(rzNew / math.Max(v.rz, 1e-35))
	v.rz = rzNew
	return d.gpuXpay(pipes, v.bufZ, beta, v.bufP, v.bufPart, v.nDOF)
}

func (d *Device) finalizeMGCGResult(pipes solverPipelines, fine *gpuLevelBuffers, v *gpuCGVectors, rhs []float64, iters int, rel float64, sens *sensEvalArgs) ([]float64, cpu.SolveStats, []float32, error) {
	u32 := make([]float32, v.nDOF)
	if err := d.DownloadFloat32(v.bufU, u32); err != nil {
		return nil, cpu.SolveStats{}, nil, err
	}
	u64 := f32SliceToF64(u32)
	fine.cpuOp.ApplyProjections(u64)
	var comp float64
	for i, f := range rhs {
		comp += f * u64[i]
	}
	stats := cpu.SolveStats{Iterations: iters, RelResidual: rel, Compliance: comp}
	if sens == nil {
		return u64, stats, nil, nil
	}
	dc, err := d.evalReusedSensitivity(pipes, fine, v, u64, *sens)
	return u64, stats, dc, err
}

func (d *Device) evalReusedSensitivity(pipes solverPipelines, fine *gpuLevelBuffers, v *gpuCGVectors, u64 []float64, sens sensEvalArgs) ([]float32, error) {
	uPeak := maxAbsSliceVal(u64, 1.0)
	if err := d.uploadSensitivityInputs(v, u64, uPeak, sens.dEdPhys32); err != nil {
		return nil, err
	}
	invScale := 1.0 / (sens.youngsMPa * uPeak)
	dfScaled := [3]float64{sens.dfGrav[0] * invScale, sens.dfGrav[1] * invScale, sens.dfGrav[2] * invScale}
	op := makeSensitivityOp(pipes.sensitivity, fine.bufK0, fine.bufElems, v.bufU, v.bufR, v.bufZ, fine.numElems, dfScaled)
	if err := d.SubmitBatch([]DispatchOp{op}, DefaultSliceDispatches); err != nil {
		return nil, err
	}
	dc := make([]float32, fine.numElems)
	if err := d.DownloadFloat32(v.bufZ, dc); err != nil {
		return nil, err
	}
	scaleSliceInPlaceF32(dc, float32(sens.youngsMPa*uPeak*uPeak))
	return dc, nil
}

func (d *Device) uploadSensitivityInputs(v *gpuCGVectors, u64 []float64, uPeak float64, dEdPhys32 []float32) error {
	uScaled := make([]float32, len(u64))
	for i, val := range u64 {
		uScaled[i] = float32(val / uPeak)
	}
	if err := d.ZeroBuffer(v.bufZ, len(dEdPhys32)*4); err != nil {
		return err
	}
	if err := d.UploadFloat32(v.bufU, uScaled); err != nil {
		return err
	}
	return d.UploadFloat32(v.bufR, dEdPhys32)
}

func scaleSliceInPlaceF32(dst []float32, factor float32) {
	for i := range dst {
		dst[i] *= factor
	}
}
