// SPDX-License-Identifier: Apache-2.0

package gpu

import (
	"encoding/binary"
	"math"

	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

func (d *Device) ensureStressPipelines() (PipelineHandle, PipelineHandle, error) {
	pNorm, err := d.cachedPipeline("stress_pnorm", 6, 16, stressPNormSpv)
	if err != nil {
		return -1, -1, err
	}
	adjoint, err := d.cachedPipeline("stress_adjoint", 9, 36, stressAdjointSpv)
	return pNorm, adjoint, err
}

// EvalPNormStressAdjointGPU evaluates relaxed centroid von Mises stresses,
// subgroup-reduced p-norm stress, the race-free nodal adjoint RHS, the 4-level
// GPU MGCG adjoint solve K * lambda = -d(sigma_PN)/du, and total physical-density
// sensitivities d(sigma_PN)/d(rho_tilde_e) on the Vulkan 1.3 GPU (#11).
//
//	maxS, pnS, sens, iters, err := dev.EvalPNormStressAdjointGPU(grid, k0, s0, cset, mod, dE, rho, u, grav, 8.0, cfg)
func (d *Device) EvalPNormStressAdjointGPU(grid *voxel.BrickGrid, k0 cpu.Stiffness24, s0 opt.StressMatrix144, cset *bc.ConstraintSet, moduliMPa, dEdPhys, rhoPhys, u []float64, dfGrav [3]float64, pExp float64, solveCfg cpu.SolveConfig) (float64, float64, []float64, int, error) {
	pNormPipe, adjPipe, err := d.ensureStressPipelines()
	if err != nil {
		return 0, 0, nil, 0, err
	}
	uPeak, s0Peak := maxAbsSliceVal(u), maxAbsSliceVal(s0[:])
	stressScale := uPeak * s0Peak
	maxU, pNormU, elemSig32, adjRhsU, err := d.evalScaledStressAndRHS(pNormPipe, adjPipe, grid, s0, cset, rhoPhys, u, uPeak, s0Peak, pExp)
	if err != nil {
		return 0, 0, nil, 0, err
	}
	d.TrimIdleBuffers()
	lam, stats, err := d.SolveElasticityMGCG(grid, k0, moduliMPa, cset, scaleSliceF64(adjRhsU, s0Peak), solveCfg)
	if err != nil {
		return 0, 0, nil, 0, err
	}
	sens, err := d.evalStressTotalSensGPU(adjPipe, grid, k0, dEdPhys, rhoPhys, u, lam, elemSig32, dfGrav, pNormU, pExp, uPeak, stressScale)
	d.TrimIdleBuffers()
	return maxU * stressScale, pNormU * stressScale, sens, stats.Iterations, err
}

func scaleSliceF64(src []float64, factor float64) []float64 {
	out := make([]float64, len(src))
	for i, v := range src {
		out[i] = v * factor
	}
	return out
}

func scaleSliceToF32(src []float64, invScale float64) []float32 {
	out := make([]float32, len(src))
	for i, v := range src {
		out[i] = float32(v * invScale)
	}
	return out
}

func (d *Device) evalScaledStressAndRHS(pNormPipe, adjPipe PipelineHandle, grid *voxel.BrickGrid, s0 opt.StressMatrix144, cset *bc.ConstraintSet, rhoPhys, u []float64, uPeak, s0Peak, pExp float64) (float64, float64, []float32, []float64, error) {
	elems := grid.Levels[0].ElemNodes
	nElem, nNodes := len(elems), len(grid.NodeCoords)
	wgElem := (nElem + 63) / 64
	projWords := packSparseProjectorTable(cset.Projectors)
	sizes := []int{144 * 4, nElem * 8 * 4, nElem * 4, nNodes * 3 * 4, nElem * 4, wgElem * 4, nNodes * 8 * 4, len(projWords) * 4, nNodes * 3 * 4}
	hs, err := d.allocBatchSizes(sizes)
	if err != nil {
		return 0, 0, nil, nil, err
	}
	defer d.freeHandles(hs)
	if err := d.uploadScaledStressBuffers(hs, s0, elems, nNodes, projWords, rhoPhys, u, uPeak, s0Peak); err != nil {
		return 0, 0, nil, nil, err
	}
	maxUnit, pNormUnit, err := d.dispatchStressPNormPasses(pNormPipe, hs, nElem, wgElem, pExp)
	if err != nil {
		return 0, 0, nil, nil, err
	}
	elemSig32, adjRhs, err := d.dispatchAndReadStressAdjointRHS(adjPipe, hs, cset, nNodes, nElem, pNormUnit, pExp)
	return maxUnit, pNormUnit, elemSig32, adjRhs, err
}

func (d *Device) uploadScaledStressBuffers(hs []BufferHandle, s0 opt.StressMatrix144, elems [][8]int32, nNodes int, projWords []uint32, rhoPhys, u []float64, uPeak, s0Peak float64) error {
	if err := d.UploadFloat32(hs[0], scaleSliceToF32(s0[:], 1.0/s0Peak)); err != nil {
		return err
	}
	if err := d.UploadInt32(hs[1], flattenElemNodes(elems)); err != nil {
		return err
	}
	if err := d.UploadFloat32(hs[2], f64SliceToF32(rhoPhys)); err != nil {
		return err
	}
	if err := d.UploadFloat32(hs[3], scaleSliceToF32(u, 1.0/uPeak)); err != nil {
		return err
	}
	if err := d.UploadInt32(hs[6], buildNodeIncidenceTable(nNodes, elems)); err != nil {
		return err
	}
	return d.UploadUint32(hs[7], projWords)
}

func (d *Device) dispatchStressPNormPasses(pipe PipelineHandle, hs []BufferHandle, nElem, wgElem int, pExp float64) (float64, float64, error) {
	op0 := makeStressPNormOp(pipe, hs[:6], nElem, 0, 1e-9, 0)
	if err := d.SubmitBatch([]DispatchOp{op0}, DefaultSliceDispatches); err != nil {
		return 0, 0, err
	}
	maxUnit, err := d.readPartialsMax64(hs[5], wgElem)
	if err != nil || maxUnit <= 1e-30 {
		return 0, 0, err
	}
	op1 := makeStressPNormOp(pipe, hs[:6], nElem, 1, float32(maxUnit), float32(pExp))
	if err := d.SubmitBatch([]DispatchOp{op1}, DefaultSliceDispatches); err != nil {
		return 0, 0, err
	}
	sumPow, err := d.readPartials64(hs[5], wgElem)
	if err != nil {
		return 0, 0, err
	}
	pNormUnit := maxUnit * math.Pow(sumPow/float64(max(nElem, 1)), 1.0/pExp)
	return maxUnit, pNormUnit, nil
}

func (d *Device) readPartialsMax64(bufPart BufferHandle, groups int) (float64, error) {
	part := make([]float32, groups)
	if err := d.DownloadFloat32(bufPart, part); err != nil {
		return 0, err
	}
	var peak float64
	for _, p := range part {
		peak = max(peak, float64(p))
	}
	return peak, nil
}

func (d *Device) dispatchAndReadStressAdjointRHS(adjPipe PipelineHandle, hs []BufferHandle, cset *bc.ConstraintSet, nNodes, nElem int, pNormUnit, pExp float64) ([]float32, []float64, error) {
	bufs := []BufferHandle{hs[0], hs[1], hs[6], hs[7], hs[2], hs[3], hs[4], hs[3], hs[8]}
	op := makeStressAdjointOp(adjPipe, bufs, nNodes, 0, nElem, float32(pNormUnit), float32(pExp), 1e-9, [3]float64{})
	if err := d.SubmitBatch([]DispatchOp{op}, DefaultSliceDispatches); err != nil {
		return nil, nil, err
	}
	elemSig32 := make([]float32, nElem)
	if err := d.DownloadFloat32(hs[4], elemSig32); err != nil {
		return nil, nil, err
	}
	rhs32 := make([]float32, nNodes*3)
	if err := d.DownloadFloat32(hs[8], rhs32); err != nil {
		return nil, nil, err
	}
	rhs64 := f32SliceToF64(rhs32)
	bc.ApplyCoupledGroupsInPlace(cset.CoupledGroups, rhs64)
	return elemSig32, rhs64, nil
}

func (d *Device) evalStressTotalSensGPU(adjPipe PipelineHandle, grid *voxel.BrickGrid, k0 cpu.Stiffness24, dEdPhys, rhoPhys, u, lam []float64, elemSig32 []float32, dfGrav [3]float64, pNormUnit, pExp, uPeak, stressScale float64) ([]float64, error) {
	elems := grid.Levels[0].ElemNodes
	nElem := len(elems)
	lamPeak, dEPeak := maxAbsSliceVal(lam), maxAbsSliceVal(dEdPhys)
	sizes := []int{576 * 4, nElem * 8 * 4, 16, nElem * 4, nElem * 4, len(u) * 4, nElem * 4, len(u) * 4, nElem * 4}
	hs, err := d.allocBatchSizes(sizes)
	if err != nil {
		return nil, err
	}
	defer d.freeHandles(hs)
	k0Factor := (dEPeak * lamPeak * uPeak) / max(stressScale, 1e-30)
	if err := d.uploadTotalSensBuffers(hs, k0, elems, dEdPhys, rhoPhys, u, lam, elemSig32, dEPeak, uPeak, lamPeak, k0Factor); err != nil {
		return nil, err
	}
	return d.dispatchAndReadTotalSens(adjPipe, hs, nElem, dfGrav, lamPeak, stressScale, pNormUnit, pExp)
}

func (d *Device) dispatchAndReadTotalSens(adjPipe PipelineHandle, hs []BufferHandle, nElem int, dfGrav [3]float64, lamPeak, stressScale, pNormUnit, pExp float64) ([]float64, error) {
	gFactor := lamPeak / max(stressScale, 1e-30)
	dfScaled := [3]float64{dfGrav[0] * gFactor, dfGrav[1] * gFactor, dfGrav[2] * gFactor}
	op := makeStressAdjointOp(adjPipe, hs, nElem, 1, nElem, float32(pNormUnit), float32(pExp), 1e-9, dfScaled)
	if err := d.SubmitBatch([]DispatchOp{op}, DefaultSliceDispatches); err != nil {
		return nil, err
	}
	out32 := make([]float32, nElem)
	if err := d.DownloadFloat32(hs[8], out32); err != nil {
		return nil, err
	}
	return scaleSliceF64(f32SliceToF64(out32), stressScale), nil
}

func (d *Device) uploadTotalSensBuffers(hs []BufferHandle, k0 cpu.Stiffness24, elems [][8]int32, dEdPhys, rhoPhys, u, lam []float64, elemSig32 []float32, dEPeak, uPeak, lamPeak, k0Factor float64) error {
	if err := d.UploadInt32(hs[1], flattenElemNodes(elems)); err != nil {
		return err
	}
	return d.uploadFloat32Set([]f32Upload{
		{hs[0], scaleSliceToF32(k0[:], k0Factor)},
		{hs[3], scaleSliceToF32(dEdPhys, 1.0/dEPeak)},
		{hs[4], f64SliceToF32(rhoPhys)},
		{hs[5], scaleSliceToF32(u, 1.0/uPeak)},
		{hs[6], elemSig32},
		{hs[7], scaleSliceToF32(lam, 1.0/lamPeak)},
	})
}

func makeStressPNormOp(pipe PipelineHandle, bufs []BufferHandle, numElems int, mode uint32, paramA, paramB float32) DispatchOp {
	var pc [16]byte
	binary.LittleEndian.PutUint32(pc[0:4], uint32(numElems))
	binary.LittleEndian.PutUint32(pc[4:8], mode)
	binary.LittleEndian.PutUint32(pc[8:12], math.Float32bits(paramA))
	binary.LittleEndian.PutUint32(pc[12:16], math.Float32bits(paramB))
	return DispatchOp{Pipeline: pipe, Buffers: bufs, PushConstants: pc[:], GroupX: uint32((numElems + 63) / 64), GroupY: 1, GroupZ: 1}
}

func makeStressAdjointOp(pipe PipelineHandle, bufs []BufferHandle, count int, mode uint32, numElems int, pNorm, pExp, eps float32, dfGrav [3]float64) DispatchOp {
	var pc [36]byte
	binary.LittleEndian.PutUint32(pc[0:4], uint32(count))
	binary.LittleEndian.PutUint32(pc[4:8], mode)
	binary.LittleEndian.PutUint32(pc[8:12], uint32(numElems))
	binary.LittleEndian.PutUint32(pc[12:16], math.Float32bits(pNorm))
	binary.LittleEndian.PutUint32(pc[16:20], math.Float32bits(pExp))
	binary.LittleEndian.PutUint32(pc[20:24], math.Float32bits(eps))
	binary.LittleEndian.PutUint32(pc[24:28], math.Float32bits(float32(dfGrav[0])))
	binary.LittleEndian.PutUint32(pc[28:32], math.Float32bits(float32(dfGrav[1])))
	binary.LittleEndian.PutUint32(pc[32:36], math.Float32bits(float32(dfGrav[2])))
	return DispatchOp{Pipeline: pipe, Buffers: bufs, PushConstants: pc[:], GroupX: uint32((count + 63) / 64), GroupY: 1, GroupZ: 1}
}

// RunMMAOptimizeGPU executes Svanberg MMA topology optimization backed by
// Vulkan 1.3 4-level MGCG elasticity solves, GPU p-norm von Mises stress and
// adjoint gradients, and matrix-free 3D conic density filtering (#11).
//
//	res, err := dev.RunMMAOptimizeGPU(grid, loadCases, cfg)
func (d *Device) RunMMAOptimizeGPU(grid *voxel.BrickGrid, cases []*bc.AssembledLoadCase, cfg opt.OptimizeConfig) (*opt.OptimizeResult, error) {
	defer d.TrimIdleBuffers()
	cfg, err := d.ConfigureOptimize(grid, cfg)
	if err != nil {
		return nil, err
	}
	return opt.RunMMAOptimize(grid, cases, cfg)
}

// ConfigureOptimize returns cfg with its elasticity, stress, and filter kernels on the
// device. A projector that cfg already has is kept (#16).
//
//	cfg, err := dev.ConfigureOptimize(grid, cfg)
func (d *Device) ConfigureOptimize(grid *voxel.BrickGrid, cfg opt.OptimizeConfig) (opt.OptimizeConfig, error) {
	cfg.ElasticSolver = d.SolveElasticityMGCG
	cfg.StressEvaluator = d.EvalPNormStressAdjointGPU
	if cfg.Projector != nil {
		return cfg, nil
	}
	var err error
	cfg.Projector, err = d.newGPUConicHeavisideProjector(grid, cfg.FilterRadiusMM)
	return cfg, err
}

type gpuConicProjector struct {
	dev      *Device
	grid     *voxel.BrickGrid
	radiusMM float64
	frozen   []bool
	frozenU  []uint32
	lastDPhy []float32
}

func (d *Device) newGPUConicHeavisideProjector(grid *voxel.BrickGrid, radiusMM float64) (opt.DensityProjector, error) {
	if _, err := d.ensureSolverPipelines(); err != nil {
		return nil, err
	}
	frozen := cpu.ActivePreserveFlags(grid)
	u32, _ := initFrozenAndDesignRho(frozen, 0.5)
	return &gpuConicProjector{dev: d, grid: grid, radiusMM: radiusMM, frozen: frozen, frozenU: u32, lastDPhy: make([]float32, len(frozen))}, nil
}

func (p *gpuConicProjector) Forward(design []float64, beta, eta float64) ([]float64, []float64, error) {
	pipes, err := p.dev.ensureSolverPipelines()
	if err != nil {
		return nil, nil, err
	}
	fs, err := p.dev.openFilterSession(pipes, p.grid, p.frozenU, p.radiusMM)
	if err != nil {
		return nil, nil, err
	}
	defer p.closeSession(fs)
	if err := p.dev.dispatchFilterAndHeaviside(fs, design, beta, cpu.SIMPConfig{Eta: eta, EminRatio: 1e-6, Penalty: 3.0}); err != nil {
		return nil, nil, err
	}
	fields := newGPUStepFields(fs.nElem)
	if err := p.dev.downloadStepFields(fs, &fields, true); err != nil {
		return nil, nil, err
	}
	copy(p.lastDPhy, fields.dPhys32)
	return f32SliceToF64(fields.rhoHat32), f32SliceToF64(fields.rhoPhys32), nil
}

func (p *gpuConicProjector) Backward(dJDRhoPhys []float64, _, _ float64) ([]float64, error) {
	pipes, err := p.dev.ensureSolverPipelines()
	if err != nil {
		return nil, err
	}
	fs, err := p.dev.openFilterSession(pipes, p.grid, p.frozenU, p.radiusMM)
	if err != nil {
		return nil, err
	}
	defer p.closeSession(fs)
	return p.runFilterAdjoint(pipes, fs, dJDRhoPhys)
}

func (p *gpuConicProjector) closeSession(fs *gpuFilterSession) {
	p.dev.freeHandles(fs.handles)
	p.dev.TrimIdleBuffers()
}

func (p *gpuConicProjector) runFilterAdjoint(pipes solverPipelines, fs *gpuFilterSession, dJDRhoPhys []float64) ([]float64, error) {
	peak := maxAbsSliceVal(dJDRhoPhys)
	scaled := make([]float32, fs.nElem)
	for i, g := range dJDRhoPhys {
		scaled[i] = float32(g/peak) * p.lastDPhy[i]
	}
	if err := p.dev.UploadFloat32(fs.bufVecs[0], scaled); err != nil {
		return nil, err
	}
	op := makeFilterOp(pipes.filter3D, fs, fs.bufVecs[0], fs.bufVecs[1], 1)
	if err := p.dev.SubmitBatch([]DispatchOp{op}, DefaultSliceDispatches); err != nil {
		return nil, err
	}
	out32 := make([]float32, fs.nElem)
	if err := p.dev.DownloadFloat32(fs.bufVecs[1], out32); err != nil {
		return nil, err
	}
	return p.unscaleNonFrozen(out32, peak), nil
}

func (p *gpuConicProjector) unscaleNonFrozen(src []float32, peak float64) []float64 {
	out := make([]float64, len(src))
	for i, v := range src {
		if !p.frozen[i] {
			out[i] = float64(v) * peak
		}
	}
	return out
}
