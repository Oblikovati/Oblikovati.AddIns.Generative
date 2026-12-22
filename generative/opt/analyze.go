// SPDX-License-Identifier: Apache-2.0

package opt

import (
	"fmt"

	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/voxel"
)

// DesignAnalysis holds the response of one fixed density field. Log has the same meaning
// as a StepLog of the optimizer, without the convergence values (#16).
type DesignAnalysis struct {
	Log           StepLog
	ElemStressMPa [][]float64
	Displacements [][]float64
	LimitsMet     bool
}

// AnalyzeDesign solves all load cases for a physical density field without changing it.
// The scheduler uses it for checkpoints, whose material can differ from the material of
// the run that produced the design (#16).
//
//	res, err := opt.AnalyzeDesign(grid, loadCases, snapshot.PhysicalRho, cfg)
func AnalyzeDesign(grid *voxel.BrickGrid, cases []*bc.AssembledLoadCase, rhoPhys []float64, cfg OptimizeConfig) (*DesignAnalysis, error) {
	if grid == nil || len(cases) == 0 || len(rhoPhys) != grid.ActiveElementCount() {
		return nil, fmt.Errorf("opt: AnalyzeDesign got grid=%v cases=%d densities=%d (expected one density per element and >= 1 load case)", grid != nil, len(cases), len(rhoPhys))
	}
	cfg = normalizeOptimizeConfig(grid, cfg)
	st, err := newAnalysisState(grid, cases, rhoPhys, cfg)
	if err != nil {
		return nil, err
	}
	comps, iters, err := solveForwardLoadCases(st)
	if err != nil {
		return nil, err
	}
	populateFinalElemStress(st)
	return st.summarize(computePowerSumNorm(comps, cfg.ComplianceQNorm), iters), nil
}

func newAnalysisState(grid *voxel.BrickGrid, cases []*bc.AssembledLoadCase, rhoPhys []float64, cfg OptimizeConfig) (*mmaLoopState, error) {
	k0, s0, err := buildElasticAndStressKernels(cfg, grid.PitchMM)
	if err != nil {
		return nil, err
	}
	n, nCases := len(rhoPhys), len(cases)
	st := &mmaLoopState{
		grid: grid, cases: cases, k0: k0, s0: s0, cfg: cfg, rhoPhys: rhoPhys, nElem: n,
		hasStress: cfg.YieldMPa > 0 && cfg.SafetyFactor > 0, hasDisp: cfg.MaxDisplacementMM > 0,
		moduli: make([]float64, n), dEdPhys: make([]float64, n),
		disps: make([][]float64, nCases), elemStress: make([][]float64, nCases),
	}
	st.updateModuli()
	return st, nil
}

func (st *mmaLoopState) summarize(objective float64, iters int) *DesignAnalysis {
	var met stepConstraintMetrics
	for l, u := range st.disps {
		met.maxDispMM = max(met.maxDispMM, EvalPNormDisplacementCPU(u, st.cfg.DispTargetNodes, st.cfg.DispPNorm, 1e-9).MaxDispMM)
		for _, s := range st.elemStress[l] {
			met.maxStressMPa = max(met.maxStressMPa, s)
		}
	}
	log := buildStepLogEntry(st, 0, objective, iters, met)
	log.Violation = constraintViolation(st, nil, met)
	return &DesignAnalysis{Log: log, ElemStressMPa: st.elemStress, Displacements: st.disps, LimitsMet: log.Violation <= feasibleViolation}
}
