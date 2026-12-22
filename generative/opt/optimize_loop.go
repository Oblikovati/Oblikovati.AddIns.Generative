// SPDX-License-Identifier: Apache-2.0

package opt

import (
	"fmt"
	"math"

	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

type mmaLoopState struct {
	grid        *voxel.BrickGrid
	cases       []*bc.AssembledLoadCase
	k0          cpu.Stiffness24
	s0          StressMatrix144
	cfg         OptimizeConfig
	proj        DensityProjector
	mma         *MMASolver
	frozen      []bool
	nElem       int
	nCon        int
	hasMassCon  bool
	hasStress   bool
	hasDisp     bool
	nExtraCon   int
	rho         []float64
	rhoHat      []float64
	rhoPhys     []float64
	moduli      []float64
	dEdPhys     []float64
	disps       [][]float64
	elemStress  [][]float64
	stressNormC []float64
	dispNormC   []float64
	compRef     float64
}

func initMMALoopState(grid *voxel.BrickGrid, cases []*bc.AssembledLoadCase, k0 cpu.Stiffness24, s0 StressMatrix144, cfg OptimizeConfig) (*mmaLoopState, error) {
	frozen := cpu.ActivePreserveFlags(grid)
	proj := cfg.Projector
	if proj == nil {
		proj = newDefaultProjector(grid, frozen, cfg.FilterRadiusMM)
	}
	hasMass := cfg.Goal == model.GoalMaximizeStiffness && cfg.TargetMassKg > 0
	hasStress := cfg.YieldMPa > 0 && cfg.SafetyFactor > 0
	hasDisp := cfg.MaxDisplacementMM > 0
	nExtra := countExtraConstraints(cfg.ExtraConstraints, len(cases))
	nCon := countActiveConstraints(len(cases), hasMass, hasStress, hasDisp, nExtra)
	xMin, xMax, rho0 := buildDesignBoundsAndInit(frozen, cfg.InitVolFrac)
	if err := applyInitDesign(rho0, xMin, xMax, cfg.InitDesign); err != nil {
		return nil, err
	}
	mma, err := NewMMASolver(xMin, xMax, nCon, cfg.MMA)
	if err != nil {
		return nil, err
	}
	return newMMALoopStateStruct(grid, cases, k0, s0, cfg, proj, mma, frozen, rho0, nCon, hasMass, hasStress, hasDisp, nExtra), nil
}

func countExtraConstraints(sources []ConstraintSource, nCases int) int {
	total := 0
	for _, src := range sources {
		total += src.Count(nCases)
	}
	return total
}

func countActiveConstraints(nCases int, hasMass, hasStress, hasDisp bool, nExtra int) int {
	total := nExtra
	if hasMass {
		total++
	}
	if hasStress {
		total += nCases
	}
	if hasDisp {
		total += nCases
	}
	return total
}

func buildDesignBoundsAndInit(frozen []bool, initVol float64) ([]float64, []float64, []float64) {
	n := len(frozen)
	v0 := min(max(initVol, 0.05), 1.0)
	xMin, xMax, rho := make([]float64, n), make([]float64, n), make([]float64, n)
	for i, isPres := range frozen {
		if isPres {
			xMin[i], xMax[i], rho[i] = 1.0, 1.0, 1.0
		} else {
			xMin[i], xMax[i], rho[i] = 1e-3, 1.0, v0
		}
	}
	return xMin, xMax, rho
}

// applyInitDesign overwrites the uniform start with a design from an earlier run (#16).
func applyInitDesign(rho, xMin, xMax, init []float64) error {
	if init == nil {
		return nil
	}
	if len(init) != len(rho) {
		return fmt.Errorf("opt: InitDesign has %d values (expected %d elements)", len(init), len(rho))
	}
	for i, v := range init {
		rho[i] = min(max(v, xMin[i]), xMax[i])
	}
	return nil
}

func newMMALoopStateStruct(grid *voxel.BrickGrid, cases []*bc.AssembledLoadCase, k0 cpu.Stiffness24, s0 StressMatrix144, cfg OptimizeConfig, proj DensityProjector, mma *MMASolver, frozen []bool, rho0 []float64, nCon int, hasMass, hasStress, hasDisp bool, nExtra int) *mmaLoopState {
	n := len(frozen)
	nCases := len(cases)
	cSig, cDisp := make([]float64, nCases), make([]float64, nCases)
	for l := range nCases {
		cSig[l], cDisp[l] = 1.0, 1.0
	}
	return &mmaLoopState{
		grid: grid, cases: cases, k0: k0, s0: s0, cfg: cfg, proj: proj, mma: mma,
		frozen: frozen, nElem: n, nCon: nCon, hasMassCon: hasMass, hasStress: hasStress,
		hasDisp: hasDisp, nExtraCon: nExtra, rho: rho0,
		moduli: make([]float64, n), dEdPhys: make([]float64, n),
		disps: make([][]float64, nCases), elemStress: make([][]float64, nCases),
		stressNormC: cSig, dispNormC: cDisp,
	}
}

func populateFinalElemStress(st *mmaLoopState) {
	elems := st.grid.Levels[0].ElemNodes
	nDOF := st.grid.ActiveDOFCount()
	eps := max(st.cfg.YoungsMPa*1e-9, 1e-9)
	for l, u := range st.disps {
		ev := EvalPNormStressCPU(elems, nDOF, st.s0, st.rhoPhys, u, st.cfg.StressPNorm, eps)
		st.elemStress[l] = ev.ElemStressMPa
	}
}

func forwardProjectAndModuli(st *mmaLoopState, beta float64) error {
	hat, phys, err := st.proj.Forward(st.rho, beta, st.cfg.Eta)
	if err != nil {
		return err
	}
	st.rhoHat, st.rhoPhys = hat, phys
	st.updateModuli()
	return nil
}

func (st *mmaLoopState) updateModuli() {
	eMin := st.cfg.YoungsMPa * st.cfg.EminRatio
	for i, rp := range st.rhoPhys {
		st.moduli[i], st.dEdPhys[i] = cpu.ModifiedSIMPModulus(rp, st.cfg.YoungsMPa, eMin, st.cfg.Penalty)
	}
}

func solveForwardLoadCases(st *mmaLoopState) ([]float64, int, error) {
	comps := make([]float64, len(st.cases))
	totalCG := 0
	for l, alc := range st.cases {
		rhs := alc.TotalForces(st.grid, st.rhoPhys)
		u, stats, err := st.cfg.ElasticSolver(st.grid, st.k0, st.moduli, alc.Constraints, rhs, st.cfg.Solve)
		if err != nil {
			return nil, 0, err
		}
		st.disps[l] = u
		comps[l] = max(stats.Compliance, 1e-30)
		totalCG += stats.Iterations
	}
	return comps, totalCG, nil
}

func evaluatePrimaryObjective(st *mmaLoopState, comps []float64) (float64, []float64) {
	if st.cfg.Goal == model.GoalMinimizeMass {
		return evalMinimizeMassObjective(st)
	}
	return evalMaximizeStiffnessObjective(st, comps)
}

func evalMinimizeMassObjective(st *mmaLoopState) (float64, []float64) {
	const scale = 10.0
	invN := scale / float64(max(st.nElem, 1))
	var sum float64
	df0 := make([]float64, st.nElem)
	for i, rp := range st.rhoPhys {
		sum += rp
		df0[i] = invN
	}
	return sum * invN, df0
}

func evalMaximizeStiffnessObjective(st *mmaLoopState, comps []float64) (float64, []float64) {
	q := st.cfg.ComplianceQNorm
	qNorm := computePowerSumNorm(comps, q)
	if st.compRef <= 0 {
		st.compRef = max(qNorm, 1e-12)
	}
	elems := st.grid.Levels[0].ElemNodes
	df0 := make([]float64, st.nElem)
	for l, alc := range st.cases {
		weight := math.Pow(comps[l]/max(qNorm, 1e-30), q-1.0) / st.compRef
		addWeightedComplianceGrad(df0, &st.k0, elems, st.disps[l], st.dEdPhys, alc.ElementGravityDerivative(), weight)
	}
	return qNorm / st.compRef, df0
}

func computePowerSumNorm(vals []float64, q float64) float64 {
	var peak float64
	for _, v := range vals {
		peak = max(peak, v)
	}
	if peak <= 1e-30 {
		return 0
	}
	var sum float64
	for _, v := range vals {
		sum += math.Pow(v/peak, q)
	}
	return peak * math.Pow(sum, 1.0/q)
}

func addWeightedComplianceGrad(dst []float64, k0 *cpu.Stiffness24, elems [][8]int32, u, dEdPhys []float64, dfGrav [3]float64, w float64) {
	hasGrav := dfGrav[0] != 0 || dfGrav[1] != 0 || dfGrav[2] != 0
	for eIdx, corners := range elems {
		g := -dEdPhys[eIdx] * cpu.ElementStrainEnergy(k0, corners, u)
		if hasGrav {
			g += 2.0 * elementCornerWork(corners, u, dfGrav)
		}
		dst[eIdx] += w * g
	}
}

func pullBackAllGradients(proj DensityProjector, beta, eta float64, df0Phys []float64, dfPhys [][]float64) ([]float64, [][]float64, error) {
	df0X, err := proj.Backward(df0Phys, beta, eta)
	if err != nil {
		return nil, nil, err
	}
	dfX := make([][]float64, len(dfPhys))
	for i, row := range dfPhys {
		if dfX[i], err = proj.Backward(row, beta, eta); err != nil {
			return nil, nil, err
		}
	}
	return df0X, dfX, nil
}

func buildStepLogEntry(st *mmaLoopState, step int, f0 float64, cgSum int, met stepConstraintMetrics) StepLog {
	var volSum float64
	for _, rp := range st.rhoPhys {
		volSum += rp
	}
	vf := volSum / float64(max(st.nElem, 1))
	massKg := vf * domainSolidMassKg(st.grid, st.cfg.DensityKgM3)
	minSF := 0.0
	if st.cfg.YieldMPa > 0 && met.maxStressMPa > 1e-12 {
		minSF = st.cfg.YieldMPa / met.maxStressMPa
	}
	return StepLog{
		Step: step, Objective: f0, VolFrac: vf, MassKg: massKg,
		MaxStressMPa: met.maxStressMPa, MinSafetyFactor: minSF,
		MaxDisplacementMM: met.maxDispMM, MinModalHz: met.extra.MinModalHz,
		MinBucklingFactor: met.extra.MinBucklingFactor, CGIterSum: cgSum,
	}
}
