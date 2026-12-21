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

// RunSIMPGPU executes the modified-SIMP + 3D conic density filter (filter_3d.comp)
// + beta-Heaviside projection (heaviside.comp) + GPU compliance/self-weight
// adjoint sensitivities (sensitivity_simp.comp) + 4-level GPU MGCG loop (#10).
//
//	res, err := dev.RunSIMPGPU(grid, loadCases, cfg)
func (d *Device) RunSIMPGPU(grid *voxel.BrickGrid, loadCases []*bc.AssembledLoadCase, cfg cpu.SIMPConfig) (*cpu.SIMPResult, error) {
	if grid == nil || len(loadCases) == 0 {
		return nil, fmt.Errorf("gpu: RunSIMPGPU requires non-nil BrickGrid and >= 1 AssembledLoadCase")
	}
	pipes, err := d.ensureSolverPipelines()
	if err != nil {
		return nil, err
	}
	k0, err := cpu.UnitHex8Stiffness(cfg.Poisson, grid.PitchMM)
	if err != nil {
		return nil, err
	}
	flt := cpu.BuildConicFilter(grid, cfg.FilterRadiusMM)
	return d.executeGPUSIMPLoop(pipes, grid, k0, flt, loadCases, cfg)
}

type gpuFilterBuffers struct {
	bufRowPtr  BufferHandle
	bufColIdx  BufferHandle
	bufWeights BufferHandle
	bufRowSums BufferHandle
	handles    []BufferHandle
}

func (d *Device) uploadFilterBuffers(flt *cpu.ConicFilter) (*gpuFilterBuffers, error) {
	n := len(flt.Rows)
	rowPtr := make([]int32, n+1)
	var cols []int32
	var wts []float32
	sums := make([]float32, n)
	for i, row := range flt.Rows {
		sums[i] = float32(flt.RowSums[i])
		for _, nb := range row {
			cols = append(cols, nb.Elem)
			wts = append(wts, float32(nb.W))
		}
		rowPtr[i+1] = int32(len(cols))
	}
	fb := &gpuFilterBuffers{}
	alloc := func(sz int) (BufferHandle, error) {
		h, err := d.AllocBuffer(max(sz, 16))
		if err == nil {
			fb.handles = append(fb.handles, h)
		}
		return h, err
	}
	var err error
	if fb.bufRowPtr, err = alloc(len(rowPtr) * 4); err != nil {
		return nil, err
	}
	if fb.bufColIdx, err = alloc(len(cols) * 4); err != nil {
		return nil, err
	}
	if fb.bufWeights, err = alloc(len(wts) * 4); err != nil {
		return nil, err
	}
	if fb.bufRowSums, err = alloc(len(sums) * 4); err != nil {
		return nil, err
	}
	if err := d.UploadInt32(fb.bufRowPtr, rowPtr); err != nil {
		return nil, err
	}
	if err := d.UploadInt32(fb.bufColIdx, cols); err != nil {
		return nil, err
	}
	if err := d.UploadFloat32(fb.bufWeights, wts); err != nil {
		return nil, err
	}
	if err := d.UploadFloat32(fb.bufRowSums, sums); err != nil {
		return nil, err
	}
	return fb, nil
}

func (d *Device) freeHandles(hs []BufferHandle) {
	for _, h := range hs {
		_ = d.FreeBuffer(h)
	}
}

func (d *Device) executeGPUSIMPLoop(pipes solverPipelines, grid *voxel.BrickGrid, k0 cpu.Stiffness24, flt *cpu.ConicFilter, cases []*bc.AssembledLoadCase, cfg cpu.SIMPConfig) (*cpu.SIMPResult, error) {
	fb, err := d.uploadFilterBuffers(flt)
	if err != nil {
		return nil, err
	}
	defer d.freeHandles(fb.handles)

	frozen := collectPreserveMask(grid)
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
		if step > 1 && period > 0 && (step-1)%period == 0 && beta < betaMax {
			beta = min(beta*2.0, betaMax)
		}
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
		// Since dc_e = -(dEdPhys_norm * E0) * u^T K0 u + 2 * u^T dfGrav, Upload normalized
		// dEdPhys_norm (without * E0!) so float32 never overflows, then multiply by E0 * uPeak^2!
		if err := d.ZeroBuffer(bufDC, nElem*4); err != nil {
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
		if err := d.UploadFloat32(bufDC, accDC); err != nil {
			return nil, err
		}

		if err := d.DownloadFloat32(bufDC, dc32); err != nil {
			return nil, err
		}
		for i := range nElem {
			dc32[i] *= dPhys32[i]
		}
		if err := d.UploadFloat32(bufDCChain, dc32); err != nil {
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

		maxChg, volFrac := ocUpdateGPUHost(rho, frozen, f32SliceToF64(dc32), f32SliceToF64(dv32), flt, beta, cfg.Eta, volTarget, move)
		history = append(history, cpu.SIMPStepLog{
			Step: step, Compliance: totalComp, VolFrac: volFrac, Beta: beta, MaxChange: maxChg, CGIterSum: totalIters,
		})
	}

	rhoHat := make([]float64, nElem)
	flt.Forward(rho, rhoHat)
	rhoPhys := make([]float64, nElem)
	for i, h := range rhoHat {
		if frozen[i] {
			rhoPhys[i] = 1.0
		} else {
			rhoPhys[i], _ = cpu.HeavisideProject(h, beta, cfg.Eta)
		}
	}
	return &cpu.SIMPResult{
		DesignRho:      rho,
		FilteredRho:    rhoHat,
		PhysicalRho:    rhoPhys,
		Displacements:  disps,
		History:        history,
		FrozenPreserve: frozen,
	}, nil
}

func makeFilterOp(pipe PipelineHandle, fb *gpuFilterBuffers, bufSrc, bufDst BufferHandle, numElems int, mode uint32) DispatchOp {
	var pc [8]byte
	binary.LittleEndian.PutUint32(pc[0:4], uint32(numElems))
	binary.LittleEndian.PutUint32(pc[4:8], mode)
	return DispatchOp{
		Pipeline: pipe,
		Buffers:  []BufferHandle{fb.bufRowPtr, fb.bufColIdx, fb.bufWeights, fb.bufRowSums, bufSrc, bufDst},
		PushData: pc[:],
		GroupX:   uint32((numElems + 63) / 64),
		GroupY:   1,
		GroupZ:   1,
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
		Pipeline: pipe,
		Buffers:  []BufferHandle{bufHat, bufFrozen, bufPhys, bufDPhys, bufMod, bufDEdPhys},
		PushData: pc[:],
		GroupX:   uint32((numElems + 63) / 64),
		GroupY:   1,
		GroupZ:   1,
	}
}

func makeSensitivityOp(pipe PipelineHandle, bufK0, bufElems, bufU, bufDEdPhys, bufDC BufferHandle, numElems int, dfGrav [3]float64) DispatchOp {
	var pc [16]byte
	binary.LittleEndian.PutUint32(pc[0:4], uint32(numElems))
	binary.LittleEndian.PutUint32(pc[4:8], math.Float32bits(float32(dfGrav[0])))
	binary.LittleEndian.PutUint32(pc[8:12], math.Float32bits(float32(dfGrav[1])))
	binary.LittleEndian.PutUint32(pc[12:16], math.Float32bits(float32(dfGrav[2])))
	return DispatchOp{
		Pipeline: pipe,
		Buffers:  []BufferHandle{bufK0, bufElems, bufU, bufDEdPhys, bufDC},
		PushData: pc[:],
		GroupX:   uint32((numElems + 63) / 64),
		GroupY:   1,
		GroupZ:   1,
	}
}

func ocUpdateGPUHost(rho []float64, frozen []bool, dc, dv []float64, flt *cpu.ConicFilter, beta, eta, targetVol, move float64) (float64, float64) {
	n := len(rho)
	lo, hi := 0.0, 1e9
	cand := make([]float64, n)
	hat := make([]float64, n)
	var volFrac float64
	for range 40 {
		if hi-lo <= 1e-10*(lo+hi+1e-10) {
			break
		}
		lmid := 0.5 * (lo + hi)
		for i, old := range rho {
			if frozen[i] {
				cand[i] = 1.0
				continue
			}
			be := max(-dc[i], 1e-15) / max(lmid*max(dv[i], 1e-12), 1e-30)
			prop := old * math.Sqrt(be)
			cand[i] = min(1.0, min(old+move, max(1e-3, max(old-move, prop))))
		}
		flt.Forward(cand, hat)
		var sum float64
		for i, h := range hat {
			if frozen[i] {
				sum += 1.0
			} else {
				p, _ := cpu.HeavisideProject(h, beta, eta)
				sum += p
			}
		}
		volFrac = sum / float64(max(n, 1))
		if volFrac > targetVol {
			lo = lmid
		} else {
			hi = lmid
		}
	}
	var maxChg float64
	for i, c := range cand {
		maxChg = max(maxChg, math.Abs(c-rho[i]))
		rho[i] = c
	}
	return maxChg, volFrac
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

func collectPreserveMask(grid *voxel.BrickGrid) []bool {
	out := make([]bool, 0, grid.ActiveElementCount())
	for bi := range grid.Bricks {
		for _, f := range grid.Bricks[bi].Flags {
			if voxel.IsSolidElement(f) {
				out = append(out, f == voxel.FlagPreserve)
			}
		}
	}
	return out
}
