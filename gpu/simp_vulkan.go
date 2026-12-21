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
// 4-level GPU MGCG loop with zero host CSR filter allocation (#10).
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
	return d.executeGPUSIMPLoop(pipes, grid, k0, loadCases, cfg)
}

type gpuFilterSession struct {
	pipes         solverPipelines
	bufPageTable  BufferHandle
	bufBrickElems BufferHandle
	bufElemVoxels BufferHandle
	bufRowSums    BufferHandle
	bufFrozen     BufferHandle
	bufVecs       [6]BufferHandle // Src/Rho, Hat, Phys, DPhys, Moduli, DEdPhys
	brickDims     [3]int
	radiusVox     int
	rMinRatio     float32
	nElem         int
	handles       []BufferHandle
}

func (d *Device) openFilterSession(pipes solverPipelines, grid *voxel.BrickGrid, frozenU32 []uint32, rMinMM float64) (*gpuFilterSession, error) {
	ratio := max(rMinMM, grid.PitchMM*1.01) / grid.PitchMM
	brickElems, elemVoxels := packBrickVoxelTables(grid)
	hs, err := d.allocBatchSizes(filterSessionSizes(len(grid.PageTable), len(brickElems), len(elemVoxels), len(frozenU32)))
	if err != nil {
		return nil, err
	}
	fs := newFilterSessionStruct(pipes, grid.BrickDims, ratio, len(frozenU32), hs)
	if err := d.initFilterSessionData(fs, grid.PageTable, brickElems, elemVoxels, frozenU32); err != nil {
		d.freeHandles(hs)
		return nil, err
	}
	return fs, nil
}

func filterSessionSizes(nPages, nBrickElems, nElemVoxWords, nElem int) []int {
	eb := nElem * 4
	return []int{nPages * 4, nBrickElems * 4, nElemVoxWords * 4, eb, eb, eb, eb, eb, eb, eb, eb}
}

func newFilterSessionStruct(pipes solverPipelines, brickDims [3]int, ratio float64, nElem int, hs []BufferHandle) *gpuFilterSession {
	return &gpuFilterSession{
		pipes:         pipes,
		bufPageTable:  hs[0],
		bufBrickElems: hs[1],
		bufElemVoxels: hs[2],
		bufRowSums:    hs[3],
		bufFrozen:     hs[4],
		bufVecs:       [6]BufferHandle{hs[5], hs[6], hs[7], hs[8], hs[9], hs[10]},
		brickDims:     brickDims,
		radiusVox:     int(math.Ceil(ratio)),
		rMinRatio:     float32(ratio),
		nElem:         nElem,
		handles:       hs,
	}
}

func packBrickVoxelTables(grid *voxel.BrickGrid) ([]int32, []int32) {
	brickElems := make([]int32, max(len(grid.Bricks)*voxel.BrickVoxels, 4))
	for i := range brickElems {
		brickElems[i] = -1
	}
	elemVoxels := make([]int32, 0, grid.ActiveElementCount()*4)
	grid.ForEachSolidVoxel(func(elemIdx, vx, vy, vz int, _ voxel.VoxelFlag) {
		b := grid.BrickAt(voxel.BrickCoord{BX: vx / voxel.BrickEdge, BY: vy / voxel.BrickEdge, BZ: vz / voxel.BrickEdge})
		slot := voxel.LocalVoxelOffset(vx%voxel.BrickEdge, vy%voxel.BrickEdge, vz%voxel.BrickEdge)
		brickElems[b.Index*voxel.BrickVoxels+slot] = int32(elemIdx)
		elemVoxels = append(elemVoxels, int32(vx), int32(vy), int32(vz), 0)
	})
	return brickElems, elemVoxels
}

func (d *Device) initFilterSessionData(fs *gpuFilterSession, pageTable, brickElems, elemVoxels []int32, frozenU32 []uint32) error {
	if err := d.UploadInt32(fs.bufPageTable, pageTable); err != nil {
		return err
	}
	if err := d.UploadInt32(fs.bufBrickElems, brickElems); err != nil {
		return err
	}
	if err := d.UploadInt32(fs.bufElemVoxels, elemVoxels); err != nil {
		return err
	}
	if err := d.UploadUint32(fs.bufFrozen, frozenU32); err != nil {
		return err
	}
	initOp := makeFilterOp(fs.pipes.filter3D, fs, fs.bufRowSums, fs.bufRowSums, 2)
	return d.SubmitBatch([]DispatchOp{initOp}, DefaultSliceDispatches)
}

func (d *Device) freeHandles(hs []BufferHandle) {
	for _, h := range hs {
		_ = d.FreeBuffer(h)
	}
}

type gpuStepFields struct {
	rhoHat32  []float32
	rhoPhys32 []float32
	dPhys32   []float32
	moduli32  []float32
	dEdPhys32 []float32
}

func newGPUStepFields(n int) gpuStepFields {
	return gpuStepFields{
		rhoHat32: make([]float32, n), rhoPhys32: make([]float32, n),
		dPhys32: make([]float32, n), moduli32: make([]float32, n), dEdPhys32: make([]float32, n),
	}
}

type gpuSIMPState struct {
	grid      *voxel.BrickGrid
	k0        cpu.Stiffness24
	cases     []*bc.AssembledLoadCase
	cfg       cpu.SIMPConfig
	solveCfg  cpu.SolveConfig
	frozen    []bool
	frozenU32 []uint32
	rho       []float64
	volTarget float64
	move      float64
	fields    gpuStepFields
	disps     [][]float64
}

func newGPUSIMPState(grid *voxel.BrickGrid, k0 cpu.Stiffness24, cases []*bc.AssembledLoadCase, cfg cpu.SIMPConfig) *gpuSIMPState {
	frozen := cpu.ActivePreserveFlags(grid)
	nElem := len(frozen)
	volTarget := min(max(cfg.TargetVolFrac, 0.02), 0.98)
	frozenU32, rho := initFrozenAndDesignRho(frozen, volTarget)
	solveCfg := cfg.Solve
	if solveCfg.MGLevels <= 0 {
		solveCfg.MGLevels = 4
	}
	if solveCfg.Tol <= 0 {
		solveCfg.Tol = 1e-5
	}
	return &gpuSIMPState{
		grid: grid, k0: k0, cases: cases, cfg: cfg, solveCfg: solveCfg,
		frozen: frozen, frozenU32: frozenU32, rho: rho, volTarget: volTarget,
		move: max(cfg.MoveLimit, 0.05), fields: newGPUStepFields(nElem), disps: make([][]float64, len(cases)),
	}
}

func initFrozenAndDesignRho(frozen []bool, volTarget float64) ([]uint32, []float64) {
	u32 := make([]uint32, len(frozen))
	rho := make([]float64, len(frozen))
	for i, isPres := range frozen {
		rho[i] = volTarget
		if isPres {
			u32[i], rho[i] = 1, 1.0
		}
	}
	return u32, rho
}

func (d *Device) executeGPUSIMPLoop(pipes solverPipelines, grid *voxel.BrickGrid, k0 cpu.Stiffness24, cases []*bc.AssembledLoadCase, cfg cpu.SIMPConfig) (*cpu.SIMPResult, error) {
	st := newGPUSIMPState(grid, k0, cases, cfg)
	beta := max(cfg.BetaStart, 1.0)
	betaMax, period, steps := max(cfg.BetaMax, beta), max(cfg.BetaPeriod, 8), max(cfg.MaxSteps, 1)
	history := make([]cpu.SIMPStepLog, 0, steps)
	for step := 1; step <= steps; step++ {
		beta = cpu.NextSIMPBeta(step, period, beta, betaMax)
		entry, err := d.runOneGPUSIMPStep(pipes, st, step, beta)
		if err != nil {
			return nil, err
		}
		history = append(history, entry)
	}
	if err := d.projectFinalGPUDensities(pipes, st, beta); err != nil {
		return nil, err
	}
	return buildGPUSIMPResult(st, history), nil
}

func buildGPUSIMPResult(st *gpuSIMPState, history []cpu.SIMPStepLog) *cpu.SIMPResult {
	return &cpu.SIMPResult{
		DesignRho: st.rho, FilteredRho: f32SliceToF64(st.fields.rhoHat32),
		PhysicalRho: f32SliceToF64(st.fields.rhoPhys32), Displacements: st.disps,
		History: history, FrozenPreserve: st.frozen,
	}
}

func (d *Device) runOneGPUSIMPStep(pipes solverPipelines, st *gpuSIMPState, step int, beta float64) (cpu.SIMPStepLog, error) {
	if err := d.projectStepGPUDensities(pipes, st, beta); err != nil {
		return cpu.SIMPStepLog{}, err
	}
	// Release filter SSBOs before MGCG so combined peak VRAM stays strictly < 900 MB at 12M DOFs!
	d.TrimIdleBuffers()
	comp, iters, accDC, err := d.solveAllLoadCasesGPU(st)
	if err != nil {
		return cpu.SIMPStepLog{}, err
	}
	d.TrimIdleBuffers()
	maxChg, volFrac, err := d.adjointAndOCUpdateGPU(pipes, st, accDC, beta)
	if err != nil {
		return cpu.SIMPStepLog{}, err
	}
	return cpu.SIMPStepLog{Step: step, Compliance: comp, VolFrac: volFrac, Beta: beta, MaxChange: maxChg, CGIterSum: iters}, nil
}

func (d *Device) projectStepGPUDensities(pipes solverPipelines, st *gpuSIMPState, beta float64) error {
	fs, err := d.openFilterSession(pipes, st.grid, st.frozenU32, st.cfg.FilterRadiusMM)
	if err != nil {
		return err
	}
	defer d.freeHandles(fs.handles)
	if err := d.dispatchFilterAndHeaviside(fs, st.rho, beta, st.cfg); err != nil {
		return err
	}
	return d.downloadStepFields(fs, &st.fields, false)
}

func (d *Device) projectFinalGPUDensities(pipes solverPipelines, st *gpuSIMPState, beta float64) error {
	fs, err := d.openFilterSession(pipes, st.grid, st.frozenU32, st.cfg.FilterRadiusMM)
	if err != nil {
		return err
	}
	defer d.freeHandles(fs.handles)
	if err := d.dispatchFilterAndHeaviside(fs, st.rho, beta, st.cfg); err != nil {
		return err
	}
	return d.downloadStepFields(fs, &st.fields, true)
}

func (d *Device) dispatchFilterAndHeaviside(fs *gpuFilterSession, rho []float64, beta float64, cfg cpu.SIMPConfig) error {
	if err := d.UploadFloat32(fs.bufVecs[0], f64SliceToF32(rho)); err != nil {
		return err
	}
	ops := []DispatchOp{
		makeFilterOp(fs.pipes.filter3D, fs, fs.bufVecs[0], fs.bufVecs[1], 0),
		makeHeavisideOp(fs.pipes.heaviside, fs, beta, cfg),
	}
	return d.SubmitBatch(ops, DefaultSliceDispatches)
}

func (d *Device) downloadStepFields(fs *gpuFilterSession, f *gpuStepFields, wantHat bool) error {
	if wantHat {
		if err := d.DownloadFloat32(fs.bufVecs[1], f.rhoHat32); err != nil {
			return err
		}
	}
	if err := d.DownloadFloat32(fs.bufVecs[2], f.rhoPhys32); err != nil {
		return err
	}
	if err := d.DownloadFloat32(fs.bufVecs[3], f.dPhys32); err != nil {
		return err
	}
	if err := d.DownloadFloat32(fs.bufVecs[4], f.moduli32); err != nil {
		return err
	}
	return d.DownloadFloat32(fs.bufVecs[5], f.dEdPhys32)
}

func (d *Device) solveAllLoadCasesGPU(st *gpuSIMPState) (float64, int, []float32, error) {
	rhoPhys64 := f32SliceToF64(st.fields.rhoPhys32)
	moduli64 := scaleModuliToMPa(st.fields.moduli32, st.cfg.YoungsMPa)
	accDC := make([]float32, len(st.rho))
	var totalComp float64
	totalIters := 0
	for lcIdx, alc := range st.cases {
		stats, dc, err := d.solveSingleCaseGPU(st, lcIdx, alc, rhoPhys64, moduli64)
		if err != nil {
			return 0, 0, nil, err
		}
		totalComp += stats.Compliance
		totalIters += stats.Iterations
		addSliceInPlaceF32(accDC, dc)
	}
	return totalComp, totalIters, accDC, nil
}

func scaleModuliToMPa(moduli32 []float32, youngsMPa float64) []float64 {
	out := make([]float64, len(moduli32))
	for i, m := range moduli32 {
		out[i] = float64(m) * youngsMPa
	}
	return out
}

func (d *Device) solveSingleCaseGPU(st *gpuSIMPState, lcIdx int, alc *bc.AssembledLoadCase, rhoPhys64, moduli64 []float64) (cpu.SolveStats, []float32, error) {
	rhs := alc.TotalForces(st.grid, rhoPhys64)
	sensArgs := &sensEvalArgs{dEdPhys32: st.fields.dEdPhys32, youngsMPa: st.cfg.YoungsMPa, dfGrav: alc.ElementGravityDerivative()}
	u, stats, dc, err := d.solveMGCGAndOptionalSens(st.grid, st.k0, moduli64, alc.Constraints, rhs, st.solveCfg, sensArgs)
	st.disps[lcIdx] = u
	return stats, dc, err
}

func addSliceInPlaceF32(dst, src []float32) {
	for i, v := range src {
		dst[i] += v
	}
}

func (d *Device) adjointAndOCUpdateGPU(pipes solverPipelines, st *gpuSIMPState, accDC []float32, beta float64) (float64, float64, error) {
	fs, err := d.openFilterSession(pipes, st.grid, st.frozenU32, st.cfg.FilterRadiusMM)
	if err != nil {
		return 0, 0, err
	}
	defer d.freeHandles(fs.handles)
	dc64, dv64, err := d.computeAdjointSensitivities(fs, accDC, st.fields.dPhys32)
	if err != nil {
		return 0, 0, err
	}
	hat32 := make([]float32, fs.nElem)
	fwdGPU := func(cand, hat []float64) error {
		return d.gpuForwardFilter(fs, cand, hat, hat32)
	}
	return cpu.BisectOCUpdateWithFilter(st.rho, st.frozen, dc64, dv64, fwdGPU, beta, st.cfg.Eta, st.volTarget, st.move)
}

func (d *Device) computeAdjointSensitivities(fs *gpuFilterSession, accDC, dPhys32 []float32) ([]float64, []float64, error) {
	if err := d.uploadAdjointInputs(fs, accDC, dPhys32); err != nil {
		return nil, nil, err
	}
	ops := []DispatchOp{
		makeFilterOp(fs.pipes.filter3D, fs, fs.bufVecs[0], fs.bufVecs[2], 1),
		makeFilterOp(fs.pipes.filter3D, fs, fs.bufVecs[1], fs.bufVecs[3], 1),
	}
	if err := d.SubmitBatch(ops, DefaultSliceDispatches); err != nil {
		return nil, nil, err
	}
	return d.downloadAdjointOutputs(fs)
}

func (d *Device) uploadAdjointInputs(fs *gpuFilterSession, accDC, dPhys32 []float32) error {
	for i := range accDC {
		accDC[i] *= dPhys32[i]
	}
	if err := d.UploadFloat32(fs.bufVecs[0], accDC); err != nil {
		return err
	}
	return d.UploadFloat32(fs.bufVecs[1], dPhys32)
}

func (d *Device) downloadAdjointOutputs(fs *gpuFilterSession) ([]float64, []float64, error) {
	dc32, dv32 := make([]float32, fs.nElem), make([]float32, fs.nElem)
	if err := d.DownloadFloat32(fs.bufVecs[2], dc32); err != nil {
		return nil, nil, err
	}
	if err := d.DownloadFloat32(fs.bufVecs[3], dv32); err != nil {
		return nil, nil, err
	}
	return f32SliceToF64(dc32), f32SliceToF64(dv32), nil
}

func (d *Device) gpuForwardFilter(fs *gpuFilterSession, src, dst []float64, tmp32 []float32) error {
	if err := d.UploadFloat32(fs.bufVecs[0], f64SliceToF32(src)); err != nil {
		return err
	}
	op := makeFilterOp(fs.pipes.filter3D, fs, fs.bufVecs[0], fs.bufVecs[1], 0)
	if err := d.SubmitBatch([]DispatchOp{op}, DefaultSliceDispatches); err != nil {
		return err
	}
	if err := d.DownloadFloat32(fs.bufVecs[1], tmp32); err != nil {
		return err
	}
	for i, v := range tmp32 {
		dst[i] = float64(v)
	}
	return nil
}

func makeFilterOp(pipe PipelineHandle, fs *gpuFilterSession, bufSrc, bufDst BufferHandle, mode uint32) DispatchOp {
	var pc [32]byte
	binary.LittleEndian.PutUint32(pc[0:4], uint32(fs.nElem))
	binary.LittleEndian.PutUint32(pc[4:8], mode)
	binary.LittleEndian.PutUint32(pc[8:12], uint32(int32(fs.radiusVox)))
	binary.LittleEndian.PutUint32(pc[12:16], math.Float32bits(fs.rMinRatio))
	binary.LittleEndian.PutUint32(pc[16:20], uint32(int32(fs.brickDims[0])))
	binary.LittleEndian.PutUint32(pc[20:24], uint32(int32(fs.brickDims[1])))
	binary.LittleEndian.PutUint32(pc[24:28], uint32(int32(fs.brickDims[2])))
	return DispatchOp{
		Pipeline: pipe, Buffers: []BufferHandle{fs.bufPageTable, fs.bufBrickElems, fs.bufElemVoxels, fs.bufRowSums, bufSrc, bufDst},
		PushConstants: pc[:], GroupX: uint32((fs.nElem + 63) / 64), GroupY: 1, GroupZ: 1,
	}
}

func makeHeavisideOp(pipe PipelineHandle, fs *gpuFilterSession, beta float64, cfg cpu.SIMPConfig) DispatchOp {
	var pc [24]byte
	binary.LittleEndian.PutUint32(pc[0:4], uint32(fs.nElem))
	binary.LittleEndian.PutUint32(pc[4:8], math.Float32bits(float32(beta)))
	binary.LittleEndian.PutUint32(pc[8:12], math.Float32bits(float32(cfg.Eta)))
	binary.LittleEndian.PutUint32(pc[12:16], math.Float32bits(1.0))
	binary.LittleEndian.PutUint32(pc[16:20], math.Float32bits(float32(cfg.EminRatio)))
	binary.LittleEndian.PutUint32(pc[20:24], math.Float32bits(float32(cfg.Penalty)))
	return DispatchOp{
		Pipeline: pipe, Buffers: []BufferHandle{fs.bufVecs[1], fs.bufFrozen, fs.bufVecs[2], fs.bufVecs[3], fs.bufVecs[4], fs.bufVecs[5]},
		PushConstants: pc[:], GroupX: uint32((fs.nElem + 63) / 64), GroupY: 1, GroupZ: 1,
	}
}

func makeSensitivityOp(pipe PipelineHandle, bufK0, bufElems, bufU, bufDEdPhys, bufDC BufferHandle, numElems int, dfGrav [3]float64) DispatchOp {
	var pc [16]byte
	binary.LittleEndian.PutUint32(pc[0:4], uint32(numElems))
	binary.LittleEndian.PutUint32(pc[4:8], math.Float32bits(float32(dfGrav[0])))
	binary.LittleEndian.PutUint32(pc[8:12], math.Float32bits(float32(dfGrav[1])))
	binary.LittleEndian.PutUint32(pc[12:16], math.Float32bits(float32(dfGrav[2])))
	return DispatchOp{
		Pipeline: pipe, Buffers: []BufferHandle{bufK0, bufElems, bufU, bufDEdPhys, bufDC},
		PushConstants: pc[:], GroupX: uint32((numElems + 63) / 64), GroupY: 1, GroupZ: 1,
	}
}

func maxAbsSliceVal(s []float64, fallback float64) float64 {
	m := 0.0
	for _, v := range s {
		if a := math.Abs(v); a > m {
			m = a
		}
	}
	if m <= 1e-30 {
		return fallback
	}
	return m
}
