// SPDX-License-Identifier: Apache-2.0

package opt

import (
	"fmt"

	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

// LinearElasticSolver abstracts CPU or Vulkan 1.3 GPU matrix-free MGCG solves
// so the MMA optimization loop runs identically across backends (#11, #12).
type LinearElasticSolver func(grid *voxel.BrickGrid, k0 cpu.Stiffness24, elemModuliMPa []float64, cset *bc.ConstraintSet, rhs []float64, cfg cpu.SolveConfig) ([]float64, cpu.SolveStats, error)

// StressAdjointEvaluator abstracts CPU or Vulkan 1.3 GPU p-norm stress + adjoint RHS + sensitivity evaluation (#11).
type StressAdjointEvaluator func(grid *voxel.BrickGrid, k0 cpu.Stiffness24, s0 StressMatrix144, cset *bc.ConstraintSet, moduliMPa, dEdPhys, rhoPhys, u []float64, dfGrav [3]float64, pExp float64, solveCfg cpu.SolveConfig) (maxStressMPa, pNormMPa float64, dSigmaDRhoPhys []float64, cgIters int, err error)

// DensityProjector maps design variables x -> physical densities rho_tilde and
// pulls back dJ/d(rho_tilde) -> dJ/dx (conic+Heaviside by default, or #14/#15 manufacturing filters).
type DensityProjector interface {
	Forward(design []float64, beta, eta float64) (filtered, physical []float64, err error)
	Backward(dJDRhoPhys []float64, beta, eta float64) (dJDX []float64, err error)
}

// ConstraintState is the physical design state handed to every ConstraintSource.
type ConstraintState struct {
	Grid      *voxel.BrickGrid
	K0        cpu.Stiffness24
	S0        StressMatrix144
	RhoPhys   []float64
	ModuliMPa []float64
	DEDPhys   []float64
	Disps     [][]float64
	Cases     []*bc.AssembledLoadCase
}

// ConstraintBatch holds inequality values g(rho_tilde) <= 0 and one physical-density
// gradient row dg/d(rho_tilde) per value.
type ConstraintBatch struct {
	Values    []float64
	Gradients [][]float64
	Metrics   ExtraStepMetrics
}

// ConstraintSource contributes inequality constraints to the MMA loop beyond mass,
// stress, and displacement (#12 modal/buckling, #15 maximum wall thickness). Count
// is declared up front because MMA fixes its number of dual variables at creation.
type ConstraintSource interface {
	Count(nCases int) int
	Evaluate(st ConstraintState) (ConstraintBatch, error)
}

// ExtraStepMetrics records optional modal frequency and buckling load factor diagnostics per step (#12).
type ExtraStepMetrics struct {
	MinModalHz        float64
	MinBucklingFactor float64
}

// merge keeps every metric that a source reported (zero means "not evaluated").
func (m ExtraStepMetrics) merge(other ExtraStepMetrics) ExtraStepMetrics {
	if other.MinModalHz != 0 {
		m.MinModalHz = other.MinModalHz
	}
	if other.MinBucklingFactor != 0 {
		m.MinBucklingFactor = other.MinBucklingFactor
	}
	return m
}

// OptimizeConfig configures Svanberg MMA topology optimization under Minimize Mass
// or Maximize Stiffness with multi-load-case Safety Factor and Displacement limits (#11).
type OptimizeConfig struct {
	Goal              model.ObjectiveGoal
	YoungsMPa         float64
	Poisson           float64
	Orthotropic       *model.OrthotropicProps
	DensityKgM3       float64
	YieldMPa          float64
	SafetyFactor      float64
	TargetMassKg      float64
	TargetVolFrac     float64
	MaxDisplacementMM float64
	DispTargetNodes   []int32
	StressPNorm       float64
	DispPNorm         float64
	ComplianceQNorm   float64
	InitVolFrac       float64
	EminRatio         float64
	Penalty           float64
	FilterRadiusMM    float64
	MaxSteps          int
	BetaStart         float64
	BetaMax           float64
	BetaPeriod        int
	Eta               float64
	MMA               MMAConfig
	Solve             cpu.SolveConfig
	Projector         DensityProjector
	ElasticSolver     LinearElasticSolver
	StressEvaluator   StressAdjointEvaluator
	ExtraConstraints  []ConstraintSource
}

// DefaultOptimizeConfig returns default MMA optimization settings for a material and objective (#11).
//
//	cfg := opt.DefaultOptimizeConfig(mat, study.Objective)
func DefaultOptimizeConfig(mat model.MaterialCandidate, obj model.Objective) OptimizeConfig {
	goal := obj.Goal
	if goal == "" {
		goal = model.GoalMinimizeMass
	}
	sf := obj.SafetyFactor
	if sf <= 0 {
		sf = 2.0
	}
	solve := cpu.DefaultSolveConfig()
	solve.MGLevels = voxel.MultigridLevels // the coarsest grid is then small enough for a direct solve
	return OptimizeConfig{
		Goal: goal, YoungsMPa: mat.YoungsMPa, Poisson: mat.Poisson, Orthotropic: mat.Orthotropic,
		DensityKgM3: mat.DensityKgM3, YieldMPa: mat.YieldMPa, SafetyFactor: sf,
		TargetMassKg: obj.TargetMassKg, TargetVolFrac: 0.38, MaxDisplacementMM: obj.MaxDisplacementMM,
		StressPNorm: 8.0, DispPNorm: 8.0, ComplianceQNorm: 6.0, InitVolFrac: 0.65,
		EminRatio: 1e-6, Penalty: 3.0, FilterRadiusMM: 3.0, MaxSteps: 35,
		BetaStart: 1.0, BetaMax: 8.0, BetaPeriod: 10, Eta: 0.50,
		MMA: DefaultMMAConfig(), Solve: solve,
	}
}

// StepLog records objective, volume/mass, worst-case von Mises stress, safety factor,
// displacement, stability metrics, and CG iteration counts at one MMA step (#11, #12).
type StepLog struct {
	Step              int
	Objective         float64
	VolFrac           float64
	MassKg            float64
	MaxStressMPa      float64
	MinSafetyFactor   float64
	MaxDisplacementMM float64
	MinModalHz        float64
	MinBucklingFactor float64
	MaxChange         float64
	Violation         float64 // largest relative excess over any limit
	Rejected          bool    // the step was undone and repeated with a smaller move limit
	CGIterSum         int
}

// OptimizeResult holds the best design at the final projection sharpness, its fields per
// load case, and the MMA convergence history. Final describes that design; LimitsMet is
// false when no evaluated design satisfied every limit (#11).
type OptimizeResult struct {
	DesignRho      []float64
	FilteredRho    []float64
	PhysicalRho    []float64
	ElemStressMPa  [][]float64
	Displacements  [][]float64
	History        []StepLog
	Final          StepLog
	LimitsMet      bool
	FrozenPreserve []bool
}

type conicHeavisideProjector struct {
	flt      *cpu.ConicFilter
	frozen   []bool
	lastDPhy []float64
}

func newDefaultProjector(grid *voxel.BrickGrid, frozen []bool, radiusMM float64) DensityProjector {
	return &conicHeavisideProjector{flt: cpu.BuildConicFilter(grid, radiusMM), frozen: frozen, lastDPhy: make([]float64, len(frozen))}
}

func (p *conicHeavisideProjector) Forward(design []float64, beta, eta float64) ([]float64, []float64, error) {
	n := len(design)
	hat, phys := make([]float64, n), make([]float64, n)
	p.flt.Forward(design, hat)
	for i, h := range hat {
		if p.frozen[i] {
			phys[i], p.lastDPhy[i] = 1.0, 0.0
		} else {
			phys[i], p.lastDPhy[i] = cpu.HeavisideProject(h, beta, eta)
		}
	}
	return hat, phys, nil
}

func (p *conicHeavisideProjector) Backward(dJDRhoPhys []float64, _, _ float64) ([]float64, error) {
	n := len(dJDRhoPhys)
	chain, out := make([]float64, n), make([]float64, n)
	for i, g := range dJDRhoPhys {
		chain[i] = g * p.lastDPhy[i]
	}
	p.flt.Adjoint(chain, out)
	for i := range out {
		if p.frozen[i] {
			out[i] = 0
		}
	}
	return out, nil
}

// RunMMAOptimize executes Svanberg MMA topology optimization supporting Minimize Mass
// and Maximize Stiffness with multi-load-case p-norm von Mises Safety Factor,
// Displacement Limit, and optional stability/manufacturing hooks (#11).
//
//	res, err := opt.RunMMAOptimize(grid, loadCases, cfg)
func RunMMAOptimize(grid *voxel.BrickGrid, cases []*bc.AssembledLoadCase, cfg OptimizeConfig) (*OptimizeResult, error) {
	if grid == nil || len(cases) == 0 {
		return nil, fmt.Errorf("opt: RunMMAOptimize got grid=%v cases=%d (expected non-nil BrickGrid and >= 1 load case)", grid != nil, len(cases))
	}
	cfg = normalizeOptimizeConfig(grid, cfg)
	k0, s0, err := buildElasticAndStressKernels(cfg, grid.PitchMM)
	if err != nil {
		return nil, err
	}
	st, err := initMMALoopState(grid, cases, k0, s0, cfg)
	if err != nil {
		return nil, err
	}
	return executeMMAOptimizationLoop(st)
}

func normalizeOptimizeConfig(grid *voxel.BrickGrid, cfg OptimizeConfig) OptimizeConfig {
	if cfg.Orthotropic != nil && cfg.YoungsMPa <= 0 {
		cfg.YoungsMPa = cfg.Orthotropic.ExMPa
	}
	if cfg.Goal == "" {
		cfg.Goal = model.GoalMinimizeMass
	}
	if cfg.StressPNorm < 2 {
		cfg.StressPNorm = 8.0
	}
	if cfg.DispPNorm < 2 {
		cfg.DispPNorm = 8.0
	}
	if cfg.ComplianceQNorm < 1 {
		cfg.ComplianceQNorm = 6.0
	}
	return normalizeOptimizeNumerics(grid, cfg)
}

func normalizeOptimizeNumerics(grid *voxel.BrickGrid, cfg OptimizeConfig) OptimizeConfig {
	if cfg.EminRatio <= 0 {
		cfg.EminRatio = 1e-6
	}
	if cfg.Penalty <= 0 {
		cfg.Penalty = 3.0
	}
	if cfg.MaxSteps <= 0 {
		cfg.MaxSteps = 35
	}
	if cfg.InitVolFrac <= 0 {
		cfg.InitVolFrac = max(cfg.TargetVolFrac, 0.5)
	}
	if cfg.ElasticSolver == nil {
		cfg.ElasticSolver = cpu.SolveElasticity
	}
	if cfg.DensityKgM3 <= 0 {
		cfg.DensityKgM3 = 2700.0
	}
	return normalizeTargetMass(grid, cfg)
}

func normalizeTargetMass(grid *voxel.BrickGrid, cfg OptimizeConfig) OptimizeConfig {
	if cfg.Goal == model.GoalMaximizeStiffness && cfg.TargetMassKg <= 0 {
		domMass := domainSolidMassKg(grid, cfg.DensityKgM3)
		cfg.TargetMassKg = domMass * min(max(cfg.TargetVolFrac, 0.05), 0.95)
	}
	return cfg
}

func domainSolidMassKg(grid *voxel.BrickGrid, densityKgM3 float64) float64 {
	pitchM := grid.PitchMM * 1e-3
	elemVolM3 := pitchM * pitchM * pitchM
	return float64(max(grid.ActiveElementCount(), 1)) * elemVolM3 * densityKgM3
}

func buildElasticAndStressKernels(cfg OptimizeConfig, pitchMM float64) (cpu.Stiffness24, StressMatrix144, error) {
	simpCfg := cpu.SIMPConfig{YoungsMPa: cfg.YoungsMPa, Poisson: cfg.Poisson, Orthotropic: cfg.Orthotropic}
	k0, err := cpu.ResolveUnitStiffness(simpCfg, pitchMM)
	if err != nil {
		return cpu.Stiffness24{}, StressMatrix144{}, err
	}
	c0, err := ResolveSolidConstitutiveTensor(simpCfg)
	if err != nil {
		return cpu.Stiffness24{}, StressMatrix144{}, err
	}
	s0, err := BuildCentroidStressMatrix(c0, pitchMM)
	return k0, s0, err
}
