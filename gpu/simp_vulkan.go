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

// RunSIMPGPU executes the modified-SIMP + matrix-free sparse-brick 3D conic
// density filter (filter_3d.comp) + beta-Heaviside projection (heaviside.comp)
// + GPU compliance/self-weight adjoint sensitivities (sensitivity_simp.comp) +
// 4-level GPU MGCG loop (#10).
//
//	res, err := dev.RunSIMPGPU(grid, loadCases, cfg)
func (d *Device) RunSIMPGPU(grid *voxel.BrickGrid, loadCases []*bc.AssembledLoadCase, cfg cpu.SIMPConfig) (*cpu.SIMPResult, error) {
	if grid == nil || len(loadCases) == 0 {
		return nil, fmt.Errorf("gpu: RunSIMPGPU got grid=%v loadCases=%d (expected non-nil BrickGrid and >= 1 AssembledLoadCase)", grid != nil, len(loadCases))
	}
	if cfg.Orthotropic != nil && cfg.YoungsMPa <= 0 {
		cfg.YoungsMPa = cfg.Orthotropic.ExMPa
	}
	pipes, err := d.ensureSolverPipelines()
	if err != nil {
		return nil, err
	}
	k0, err := cpu.ResolveUnitStiffness(cfg, grid.PitchMM)
	if err != nil {
		return nil, err
	}
	flt := cpu.BuildConicFilter(grid, cfg.FilterRadiusMM)
	return d.executeGPUSIMPLoop(pipes, grid, k0, flt, loadCases, cfg)
}

type gpuFilterBuffers struct {
	bufPageTable  BufferHandle
	bufBrickElems BufferHandle
	bufElemVoxels BufferHandle
	bufRowSums    BufferHandle
	brickDims     [3]int
	radiusVox     int
	rMinRatio     float32
	handles       []BufferHandle
}

func (d *Device) uploadMatrixFreeFilterBuffers(pipes solverPipelines, grid *voxel.BrickGrid, rMinMM float64) (*gpuFilterBuffers, error) {
	rMin := max(rMinMM, grid.PitchMM*1.01)
	ratio := rMin / grid.PitchMM
	radVox := int(math.Ceil(ratio))

	nBricks := len(grid.Bricks)
	brickElems := make([]int32, max(nBricks*voxel.BrickVoxels, 4))
	for i := range brickElems {
		brickElems[i] = -1
	}
	elemVoxels := make([]uint32, 0, grid.ActiveElementCount())
	for bi := range grid.Bricks {
		bcCoord := grid.Bricks[bi].Coord
		for slot, f := range grid.Bricks[bi].Flags {
			if !voxel.IsSolidElement(f) {
				continue
			}
			eIdx := int32(len(elemVoxels))
			brickElems[bi*voxel.BrickVoxels+slot] = eIdx
			vx := uint32(bcCoord.BX*voxel.BrickEdge + slot%voxel.BrickEdge)
			vy := uint32(bcCoord.BY*voxel.BrickEdge + (slot/voxel.BrickEdge)%voxel.BrickEdge)
			vz := uint32(bcCoord.BZ*voxel.BrickEdge + slot/(voxel.BrickEdge*voxel.BrickEdge))
			elemVoxels = append(elemVoxels, vx|(vy<<10)|(vz<<20))
		}
	}

	fb := &gpuFilterBuffers{brickDims: grid.BrickDims, radiusVox: radVox, rMinRatio: float32(ratio)}
	fail := func(err error) (*gpuFilterBuffers, error) {
		d.freeHandles(fb.handles)
		return nil, err
	}
	alloc := func(sz int) (BufferHandle, error) {
		h, err := d.AllocBuffer(max(sz, 16))
		if err == nil {
			fb.handles = append(fb.handles, h)
		}
		return h, err
	}
	var err error
	if fb.bufPageTable, err = alloc(len(grid.PageTable) * 4); err != nil {
		return fail(err)
	}
	if fb.bufBrickElems, err = alloc(len(brickElems) * 4); err != nil {
		return fail(err)
	}
	if fb.bufElemVoxels, err = alloc(len(elemVoxels) * 4); err != nil {
		return fail(err)
	}
	if fb.bufRowSums, err = alloc(len(elemVoxels) * 4); err != nil {
		return fail(err)
	}
	if err := d.UploadInt32(fb.bufPageTable, grid.PageTable); err != nil {
		return fail(err)
	}
	if err := d.UploadInt32(fb.bufBrickElems, brickElems); err != nil {
		return fail(err)
	}
	if err := d.UploadUint32(fb.bufElemVoxels, elemVoxels); err != nil {
		return fail(err)
	}
	initOp := makeFilterOp(pipes.filter3D, fb, fb.bufRowSums, fb.bufRowSums, len(elemVoxels), 2)
	if err := d.SubmitBatch([]DispatchOp{initOp}, DefaultSliceDispatches); err != nil {
		return fail(err)
	}
	return fb, nil
}

func (d *Device) freeHandles(hs []BufferHandle) {
	for _, h := range hs {
		_ = d.FreeBuffer(h)
	}
}

func (d *Device) executeGPUSIMPLoop(pipes solverPipelines, grid *voxel.BrickGrid, k0 cpu.Stiffness24, flt *cpu.ConicFilter, cases []*bc.AssembledLoadCase, cfg cpu.SIMPConfig) (*cpu.SIMPResult, error) {
	fb, err := d.uploadMatrixFreeFilterBuffers(pipes, grid, cfg.FilterRadiusMM)
	if err != nil {
		return nil, err
	}
	defer d.freeHandles(fb.handles)

	frozen := cpu.ActivePreserveFlags(grid)
	nElem := len(frozen)
	nDOF := len(grid.NodeCoords) * 3
	volTarget := min(max(cfg.TargetVolFrac, 0.02), 0.98)

	var allocated []BufferHandle
	alloc := func(sz int) (BufferHandle, error) {
		h, aErr := d.AllocBuffer(max(sz, 16))
		if aErr == nil {
			allocated = append(allocated, h)
		}
		return h, aErr
	}
	defer func() { d.freeHandles(allocated) }()

	bufRho, err := alloc(nElem * 4)
	if err != nil {
		return nil, err
	}
	bufRhoHat, err := alloc(nElem * 4)
	if err != nil {
		return nil, err
	}
	bufFrozen, err := alloc(nElem * 4)
	if err != nil {
		return nil, err
	}
	bufRhoPhys, err := alloc(nElem * 4)
	if err != nil {
		return nil, err
	}
	bufDPhys, err := alloc(nElem * 4)
	if err != nil {
		return nil, err
	}
	bufModuli, err := alloc(nElem * 4)
	if err != nil {
		return nil, err
	}
	bufDEdPhys, err := alloc(nElem * 4)
	if err != nil {
		return nil, err
	}
	bufDC, err := alloc(nElem * 4)
	if err != nil {
		return nil, err
	}
	bufDCChain, err := alloc(nElem * 4)
	if err != nil {
		return nil, err
	}
	bufDV, err := alloc(nElem * 4)
	if err != nil {
		return nil, err
	}
	bufK0, err := alloc(576 * 4)
	if err != nil {
		return nil, err
	}
	bufElems, err := alloc(nElem * 8 * 4)
	if err != nil {
		return nil, err
	}
	bufU, err := alloc(nDOF * 4)
	if err != nil {
		return nil, err
	}

	frozenU32 := make([]uint32, nElem)
	rho := make([]float64, nElem)
	for i, isPres := range frozen {
		if isPres {
			frozenU32[i] = 1
			rho[i] = 1.0
		} else {
			rho[i] = volTarget
		}
	}
	if err := d.UploadUint32(bufFrozen, frozenU32); err != nil {
		return nil, err
	}
	if err := d.UploadFloat32(bufK0, f64SliceToF32(k0[:])); err != nil {
		return nil, err
	}
	if err := d.UploadInt32(bufElems, flattenElemNodes(grid.Levels[0].ElemNodes)); err != nil {
		return nil, err
	}

	beta := max(cfg.BetaStart, 1.0)
	betaMax := max(cfg.BetaMax, beta)
	period := max(cfg.BetaPeriod, 8)
	steps := max(cfg.MaxSteps, 1)
	move := max(cfg.MoveLimit, 0.05)

	solveCfg := cfg.Solve
	if solveCfg.MGLevels <= 0 {
		solveCfg.MGLevels = 4
	}
	if solveCfg.Tol <= 0 {
		solveCfg.Tol = 1e-5
	}

	history := make([]cpu.SIMPStepLog, 0, steps)
	disps := make([][]float64, len(cases))
	rhoPhys32 := make([]float32, nElem)
	dPhys32 := make([]float32, nElem)
	moduli32 := make([]float32, nElem)
	dc32 := make([]float32, nElem)
	dv32 := make([]float32, nElem)

	for step := 1; step <= steps; step++ {
		beta = cpu.NextSIMPBeta(step, period, beta, betaMax)
		if err := d.UploadFloat32(bufRho, f64SliceToF32(rho)); err != nil {
			return nil, err
		}
		fwdOps := []DispatchOp{
			makeFilterOp(pipes.filter3D, fb, bufRho, bufRhoHat, nElem, 0),
			makeHeavisideOp(pipes.heaviside, bufRhoHat, bufFrozen, bufRhoPhys, bufDPhys, bufModuli, bufDEdPhys, nElem, beta, cfg.Eta, 1.0, cfg.EminRatio, cfg.Penalty),
		}
		if err := d.SubmitBatch(fwdOps, DefaultSliceDispatches); err != nil {
			return nil, err
		}
		if err := d.DownloadFloat32(bufRhoPhys, rhoPhys32); err != nil {
			return nil, err
		}
		if err := d.DownloadFloat32(bufDPhys, dPhys32); err != nil {
			return nil, err
		}
		if err := d.DownloadFloat32(bufModuli, moduli32); err != nil {
			return nil, err
		}

		rhoPhys64 := f32SliceToF64(rhoPhys32)
		moduli64 := make([]float64, nElem)
		for i, m := range moduli32 {
			moduli64[i] = float64(m) * cfg.YoungsMPa
		}
		var totalComp float64
		totalIters := 0
		accDC := make([]float32, nElem)

		for lcIdx, alc := range cases {
			rhs := alc.TotalForces(grid, rhoPhys64)
			u, stats, sErr := d.SolveElasticityMGCG(grid, k0, moduli64, alc.Constraints, rhs, solveCfg)
			if sErr != nil {
				return nil, sErr
			}
			disps[lcIdx] = u
			totalComp += stats.Compliance
			totalIters += stats.Iterations

			uPeak := maxAbsSliceVal(u, 1.0)
			uScaled32 := make([]float32, len(u))
			for i, val := range u {
				uScaled32[i] = float32(val / uPeak)
			}
			if err := d.UploadFloat32(bufU, uScaled32); err != nil {
				return nil, err
			}
			dfGrav := alc.ElementGravityDerivative()
			invScale := 1.0 / (cfg.YoungsMPa * uPeak)
			dfScaled := [3]float64{dfGrav[0] * invScale, dfGrav[1] * invScale, dfGrav[2] * invScale}
			if err := d.ZeroBuffer(bufDCChain, nElem*4); err != nil {
				return nil, err
			}
			sensOp := makeSensitivityOp(pipes.sensitivity, bufK0, bufElems, bufU, bufDEdPhys, bufDCChain, nElem, dfScaled)
			if err := d.SubmitBatch([]DispatchOp{sensOp}, DefaultSliceDispatches); err != nil {
				return nil, err
			}
			if err := d.DownloadFloat32(bufDCChain, dc32); err != nil {
				return nil, err
			}
			caseScale := float32(cfg.YoungsMPa * uPeak * uPeak)
			for i := range nElem {
				accDC[i] += dc32[i] * caseScale
			}
		}

		for i := range nElem {
			accDC[i] *= dPhys32[i]
		}
		if err := d.UploadFloat32(bufDCChain, accDC); err != nil {
			return nil, err
		}
		adjOps := []DispatchOp{
			makeFilterOp(pipes.filter3D, fb, bufDCChain, bufDC, nElem, 1),
			makeFilterOp(pipes.filter3D, fb, bufDPhys, bufDV, nElem, 1),
		}
		if err := d.SubmitBatch(adjOps, DefaultSliceDispatches); err != nil {
			return nil, err
		}
		if err := d.DownloadFloat32(bufDC, dc32); err != nil {
			return nil, err
		}
		if err := d.DownloadFloat32(bufDV, dv32); err != nil {
			return nil, err
		}

		maxChg, volFrac := cpu.BisectOCUpdate(rho, frozen, f32SliceToF64(dc32), f32SliceToF64(dv32), flt, beta, cfg.Eta, volTarget, move)
		history = append(history, cpu.SIMPStepLog{
			Step: step, Compliance: totalComp, VolFrac: volFrac, Beta: beta, MaxChange: maxChg, CGIterSum: totalIters,
		})
	}

	if err := d.UploadFloat32(bufRho, f64SliceToF32(rho)); err != nil {
		return nil, err
	}
	finalOps := []DispatchOp{
		makeFilterOp(pipes.filter3D, fb, bufRho, bufRhoHat, nElem, 0),
		makeHeavisideOp(pipes.heaviside, bufRhoHat, bufFrozen, bufRhoPhys, bufDPhys, bufModuli, bufDEdPhys, nElem, beta, cfg.Eta, 1.0, cfg.EminRatio, cfg.Penalty),
	}
	if err := d.SubmitBatch(finalOps, DefaultSliceDispatches); err != nil {
		return nil, err
	}
	rhoHat32 := make([]float32, nElem)
	if err := d.DownloadFloat32(bufRhoHat, rhoHat32); err != nil {
		return nil, err
	}
	if err := d.DownloadFloat32(bufRhoPhys, rhoPhys32); err != nil {
		return nil, err
	}
	return &cpu.SIMPResult{
		DesignRho:      rho,
		FilteredRho:    f32SliceToF64(rhoHat32),
		PhysicalRho:    f32SliceToF64(rhoPhys32),
		Displacements:  disps,
		History:        history,
		FrozenPreserve: frozen,
	}, nil
}

func makeFilterOp(pipe PipelineHandle, fb *gpuFilterBuffers, bufSrc, bufDst BufferHandle, numElems int, mode uint32) DispatchOp {
	var pc [32]byte
	binary.LittleEndian.PutUint32(pc[0:4], uint32(numElems))
	binary.LittleEndian.PutUint32(pc[4:8], mode)
	binary.LittleEndian.PutUint32(pc[8:12], uint32(int32(fb.radiusVox)))
	binary.LittleEndian.PutUint32(pc[12:16], math.Float32bits(fb.rMinRatio))
	binary.LittleEndian.PutUint32(pc[16:20], uint32(int32(fb.brickDims[0])))
	binary.LittleEndian.PutUint32(pc[20:24], uint32(int32(fb.brickDims[1])))
	binary.LittleEndian.PutUint32(pc[24:28], uint32(int32(fb.brickDims[2])))
	return DispatchOp{
		Pipeline:      pipe,
		Buffers:       []BufferHandle{fb.bufPageTable, fb.bufBrickElems, fb.bufElemVoxels, fb.bufRowSums, bufSrc, bufDst},
		PushConstants: pc[:],
		GroupX:        uint32((numElems + 63) / 64),
		GroupY:        1,
		GroupZ:        1,
	}
}

func makeHeavisideOp(pipe PipelineHandle, bufHat, bufFrozen, bufPhys, bufDPhys, bufMod, bufDEdPhys BufferHandle, numElems int, beta, eta, e0, eMin, penalty float64) DispatchOp {
	var pc [24]byte
	binary.LittleEndian.PutUint32(pc[0:4], uint32(numElems))
	binary.LittleEndian.PutUint32(pc[4:8], math.Float32bits(float32(beta)))
	binary.LittleEndian.PutUint32(pc[8:12], math.Float32bits(float32(eta)))
	binary.LittleEndian.PutUint32(pc[12:16], math.Float32bits(float32(e0)))
	binary.LittleEndian.PutUint32(pc[16:20], math.Float32bits(float32(eMin)))
	binary.LittleEndian.PutUint32(pc[20:24], math.Float32bits(float32(penalty)))
	return DispatchOp{
		Pipeline:      pipe,
		Buffers:       []BufferHandle{bufHat, bufFrozen, bufPhys, bufDPhys, bufMod, bufDEdPhys},
		PushConstants: pc[:],
		GroupX:        uint32((numElems + 63) / 64),
		GroupY:        1,
		GroupZ:        1,
	}
}

func makeSensitivityOp(pipe PipelineHandle, bufK0, bufElems, bufU, bufDEdPhys, bufDC BufferHandle, numElems int, dfGrav [3]float64) DispatchOp {
	var pc [16]byte
	binary.LittleEndian.PutUint32(pc[0:4], uint32(numElems))
	binary.LittleEndian.PutUint32(pc[4:8], math.Float32bits(float32(dfGrav[0])))
	binary.LittleEndian.PutUint32(pc[8:12], math.Float32bits(float32(dfGrav[1])))
	binary.LittleEndian.PutUint32(pc[12:16], math.Float32bits(float32(dfGrav[2])))
	return DispatchOp{
		Pipeline:      pipe,
		Buffers:       []BufferHandle{bufK0, bufElems, bufU, bufDEdPhys, bufDC},
		PushConstants: pc[:],
		GroupX:        uint32((numElems + 63) / 64),
		GroupY:        1,
		GroupZ:        1,
	}
}

func maxAbsSliceVal(s []float64, fallback float64) float64 {
	m := 0.0
	for _, v := range s {
		a := math.Abs(v)
		if a > m {
			m = a
		}
	}
	if m <= 1e-30 {
		return fallback
	}
	return m
}
