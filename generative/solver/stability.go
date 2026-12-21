// SPDX-License-Identifier: Apache-2.0

package solver

import (
	"fmt"
	"math"

	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

// artificialModeDensity is the relative density below which an element is numerical
// void. Its mass is reduced faster than its SIMP stiffness, so void cannot produce
// localized low-frequency modes (Du & Olhoff 2007; threshold from #12).
const artificialModeDensity = 0.05

// tonnePerMM3 converts kg/m^3 to tonne/mm^3, the mass unit consistent with N, mm, MPa.
const tonnePerMM3 = 1e-12

// KernelFactory opens an EigenKernel for unit-scaled moduli and a nodal operator field.
type KernelFactory func(grid *voxel.BrickGrid, k0 cpu.Stiffness24, unitModuli []float64, cset *bc.ConstraintSet, basis *cpu.NodalBasis, field cpu.NodalField, cfg cpu.SolveConfig) (EigenKernel, error)

// NewCPUEigenKernel is the float64 KernelFactory (#12).
//
//	cfg.Kernel = solver.NewCPUEigenKernel
func NewCPUEigenKernel(grid *voxel.BrickGrid, k0 cpu.Stiffness24, unitModuli []float64, cset *bc.ConstraintSet, basis *cpu.NodalBasis, field cpu.NodalField, cfg cpu.SolveConfig) (EigenKernel, error) {
	ops, err := cpu.BuildHierarchyOperators(grid, k0, unitModuli, cset, cfg.MGLevels)
	if err != nil {
		return nil, err
	}
	return cpu.NewEigenKernel(ops, basis, field, cfg)
}

// StabilityConfig sets the modal and buckling limits (zero disables a limit) and the
// solvers that evaluate them (#12).
type StabilityConfig struct {
	MinModalHz        float64
	MinBucklingFactor float64
	DensityKgM3       float64
	Penalty           float64
	KSExponent        float64
	Eigen             LOBPCGConfig
	Solve             cpu.SolveConfig
	Kernel            KernelFactory
	Elastic           opt.LinearElasticSolver
}

// DefaultStabilityConfig returns CPU float64 settings for one material density (#12).
//
//	cfg := solver.DefaultStabilityConfig(2700, 120, 1.5)
func DefaultStabilityConfig(densityKgM3, minModalHz, minBuckling float64) StabilityConfig {
	return StabilityConfig{
		MinModalHz: minModalHz, MinBucklingFactor: minBuckling, DensityKgM3: densityKgM3,
		Penalty: 3.0, KSExponent: 50, Eigen: DefaultLOBPCGConfig(), Solve: cpu.DefaultSolveConfig(),
		Kernel: NewCPUEigenKernel, Elastic: cpu.SolveElasticity,
	}
}

// StabilityConstraints evaluates modal-frequency and buckling limits as MMA
// constraints. It keeps the eigenvectors of the previous design as starting vectors.
type StabilityConstraints struct {
	cfg   StabilityConfig
	basis *cpu.NodalBasis
	warm  map[string][][]float64
}

var _ opt.ConstraintSource = (*StabilityConstraints)(nil)

// NewStabilityConstraints prepares the limits for elements of edge pitchMM (#12).
//
//	limits, err := solver.NewStabilityConstraints(cfg, grid.PitchMM)
func NewStabilityConstraints(cfg StabilityConfig, pitchMM float64) (*StabilityConstraints, error) {
	if cfg.Kernel == nil || cfg.Elastic == nil || cfg.KSExponent <= 0 {
		return nil, fmt.Errorf("solver: stability kernel=%v elastic=%v KSExponent=%v (expected both solvers and exponent > 0)", cfg.Kernel != nil, cfg.Elastic != nil, cfg.KSExponent)
	}
	basis, err := cpu.BuildNodalBasis(pitchMM)
	if err != nil {
		return nil, err
	}
	return &StabilityConstraints{cfg: cfg, basis: basis, warm: map[string][][]float64{}}, nil
}

// eigenModes stores mu = -theta in physical units (1/omega^2 or 1/lambda), largest
// first, with vectors normalized to x^T (K / eMax) x = 1.
type eigenModes struct {
	mu   []float64
	x    [][]float64
	eMax float64
}

// ModalFrequencies returns the lowest natural frequencies in Hz for load case l,
// whose constraints define the supports (#12).
//
//	hz, err := limits.ModalFrequencies(state, 0)
func (s *StabilityConstraints) ModalFrequencies(st opt.ConstraintState, l int) ([]float64, error) {
	modes, err := s.solveModal(st, l)
	if err != nil {
		return nil, err
	}
	out := make([]float64, len(modes.mu))
	for i, mu := range modes.mu {
		out[i] = frequencyHz(mu)
	}
	return out, nil
}

// BucklingFactors returns the lowest critical load multipliers for load case l. A mode
// that no positive multiple of the load can excite is +Inf (#12).
//
//	factors, err := limits.BucklingFactors(state, 0)
func (s *StabilityConstraints) BucklingFactors(st opt.ConstraintState, l int) ([]float64, error) {
	modes, err := s.solveBuckling(st, l)
	if err != nil {
		return nil, err
	}
	out := make([]float64, len(modes.mu))
	for i, mu := range modes.mu {
		out[i] = inversePositive(mu)
	}
	return out, nil
}

func frequencyHz(mu float64) float64 {
	return math.Sqrt(inversePositive(mu)) / (2 * math.Pi)
}

func inversePositive(mu float64) float64 {
	if mu <= 0 {
		return math.Inf(1)
	}
	return 1 / mu
}

func (s *StabilityConstraints) solveModal(st opt.ConstraintState, l int) (eigenModes, error) {
	coef := make([]float64, len(st.RhoPhys))
	for e, rho := range st.RhoPhys {
		m, _ := massInterpolation(rho)
		coef[e] = -m * s.cfg.DensityKgM3 * tonnePerMM3
	}
	field := cpu.NodalField{First: cpu.BasisMass, Stride: 1, Coef: coef}
	return s.solveModes(fmt.Sprintf("modal%d", l), st, l, field)
}

func (s *StabilityConstraints) solveBuckling(st opt.ConstraintState, l int) (eigenModes, error) {
	elems := st.Grid.Levels[0].ElemNodes
	coef := make([]float64, 6*len(elems))
	for e, corners := range elems {
		sig := opt.ElementVoigtStress(&st.S0, corners, st.Disps[l])
		g, _ := s.stressInterpolation(st.RhoPhys[e])
		for k, v := range sig {
			coef[6*e+k] = g * v
		}
	}
	field := cpu.NodalField{First: cpu.BasisStress, Stride: 6, Coef: coef}
	return s.solveModes(fmt.Sprintf("buckling%d", l), st, l, field)
}

// massInterpolation is linear above the artificial-mode threshold t. Below it, the C1
// polynomial 6 rho^6/t^5 - 5 rho^7/t^6 removes mass faster than rho^3 stiffness.
func massInterpolation(rho float64) (float64, float64) {
	if rho >= artificialModeDensity {
		return rho, 1
	}
	r := max(rho, 0) / artificialModeDensity
	r5 := r * r * r * r * r
	return artificialModeDensity * r5 * r * (6 - 5*r), r5 * (36 - 35*r)
}

// stressInterpolation omits the Emin term that the elastic modulus carries: void then
// has stiffness but no geometric stiffness, so it cannot buckle artificially.
func (s *StabilityConstraints) stressInterpolation(rho float64) (float64, float64) {
	g, dg := cpu.ModifiedSIMPModulus(rho, 1, 0, s.cfg.Penalty)
	return g, dg
}

func (s *StabilityConstraints) solveModes(key string, st opt.ConstraintState, l int, field cpu.NodalField) (eigenModes, error) {
	eMax, cMax := cpu.MaxPositiveModulus(st.ModuliMPa, 1), peakMagnitude(field.Coef)
	if cMax == 0 {
		return eigenModes{mu: make([]float64, s.cfg.Eigen.Modes), eMax: eMax}, nil // unloaded: nothing can buckle
	}
	scaledField := cpu.NodalField{First: field.First, Stride: field.Stride, Coef: scaledCopy(field.Coef, 1/cMax)}
	kernel, err := s.cfg.Kernel(st.Grid, st.K0, scaledCopy(st.ModuliMPa, 1/eMax), st.Cases[l].Constraints, s.basis, scaledField, s.cfg.Solve)
	if err != nil {
		return eigenModes{}, err
	}
	defer func() { _ = kernel.Close() }()
	eig := s.cfg.Eigen
	eig.WarmStart = s.warm[key]
	res, err := SolveLOBPCG(kernel, eig)
	if err != nil {
		return eigenModes{}, fmt.Errorf("solver: %s eigenproblem: %w", key, err)
	}
	s.warm[key] = res.Block
	return eigenModes{mu: scaledCopy(res.Values, -cMax/eMax), x: res.Vectors, eMax: eMax}, nil
}

func peakMagnitude(v []float64) float64 {
	var peak float64
	for _, x := range v {
		peak = max(peak, math.Abs(x))
	}
	return peak
}

func scaledCopy(src []float64, s float64) []float64 {
	out := make([]float64, len(src))
	for i, v := range src {
		out[i] = s * v
	}
	return out
}
