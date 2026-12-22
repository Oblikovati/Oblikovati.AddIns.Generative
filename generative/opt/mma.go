// SPDX-License-Identifier: Apache-2.0

// Package opt implements Krister Svanberg's Method of Moving Asymptotes (MMA),
// multi-load-case relaxed p-norm von Mises stress and displacement adjoints,
// and Stage-B narrow-band Eikonal SDF Level-Set refinement (#11, #13).
package opt

import (
	"fmt"
	"math"
)

// MMAConfig controls moving-asymptote adaptation, box move limits, and elastic
// constraint relaxation penalties for Svanberg's MMA optimizer (#11).
type MMAConfig struct {
	MoveLimit   float64
	AsymInit    float64
	AsymDecr    float64
	AsymIncr    float64
	AsymMinSpan float64
	AsymMaxSpan float64
	PenaltyC    float64
	PenaltyD    float64
	DualTol     float64
	DualMaxIter int
}

// DefaultMMAConfig returns standard Svanberg MMA parameters suitable for 3D
// stress-, displacement-, and stability-constrained topology optimization (#11).
//
//	cfg := opt.DefaultMMAConfig()
func DefaultMMAConfig() MMAConfig {
	return MMAConfig{
		MoveLimit:   0.20,
		AsymInit:    0.50,
		AsymDecr:    0.70,
		AsymIncr:    1.20,
		AsymMinSpan: 0.01,
		AsymMaxSpan: 10.0,
		PenaltyC:    1000.0,
		PenaltyD:    1.0,
		DualTol:     1e-10,
		DualMaxIter: 80,
	}
}

// MMASolver maintains moving asymptotes (low, upp) and the two prior primal
// iterates (xOld1, xOld2) across nonlinear optimization steps (#11).
type MMASolver struct {
	nVar   int
	nCon   int
	iter   int
	cfg    MMAConfig
	xMin   []float64
	xMax   []float64
	xOld1  []float64
	xOld2  []float64
	low    []float64
	upp    []float64
	lastMu []float64

	moveScale float64
	prior     mmaHistory
}

// mmaHistory is the iterate memory that Step overwrites; Retreat restores it.
type mmaHistory struct {
	iter                   int
	xOld1, xOld2, low, upp []float64
}

// NewMMASolver initializes a clean-room Svanberg MMA solver over nVar design
// variables bounded by [xMin, xMax] and nCon inequality constraints f_i(x) <= 0 (#11).
//
//	solver, err := opt.NewMMASolver(xMin, xMax, 2, opt.DefaultMMAConfig())
func NewMMASolver(xMin, xMax []float64, nCon int, cfg MMAConfig) (*MMASolver, error) {
	if len(xMin) == 0 || len(xMin) != len(xMax) || nCon < 0 {
		return nil, fmt.Errorf("opt: NewMMASolver got len(xMin)=%d len(xMax)=%d nCon=%d (expected equal >0 bounds and nCon>=0)", len(xMin), len(xMax), nCon)
	}
	if err := validateVariableBounds(xMin, xMax); err != nil {
		return nil, err
	}
	cfg = sanitizeMMAConfig(cfg)
	n := len(xMin)
	return &MMASolver{
		nVar: n, nCon: nCon, cfg: cfg,
		xMin: append([]float64(nil), xMin...), xMax: append([]float64(nil), xMax...),
		xOld1: make([]float64, n), xOld2: make([]float64, n),
		low: make([]float64, n), upp: make([]float64, n), moveScale: 1,
	}, nil
}

// SetMoveScale multiplies the configured move limit by scale in (0, 1] for later steps (#11).
//
//	solver.SetMoveScale(0.5)
func (s *MMASolver) SetMoveScale(scale float64) { s.moveScale = min(max(scale, 1e-3), 1) }

// Retreat undoes the iterate memory of the latest Step, so the caller can repeat that
// step from the same design with a smaller move limit (#11).
//
//	solver.Retreat()
func (s *MMASolver) Retreat() {
	if s.prior.xOld1 == nil {
		return
	}
	s.iter = s.prior.iter
	copy(s.xOld1, s.prior.xOld1)
	copy(s.xOld2, s.prior.xOld2)
	copy(s.low, s.prior.low)
	copy(s.upp, s.prior.upp)
}

func (s *MMASolver) remember() {
	clone := func(v []float64) []float64 { return append([]float64(nil), v...) }
	s.prior = mmaHistory{iter: s.iter, xOld1: clone(s.xOld1), xOld2: clone(s.xOld2), low: clone(s.low), upp: clone(s.upp)}
}

func validateVariableBounds(xMin, xMax []float64) error {
	for j := range xMin {
		if xMin[j] > xMax[j] || math.IsNaN(xMin[j]) || math.IsNaN(xMax[j]) {
			return fmt.Errorf("opt: invalid bounds at var %d: [%v, %v] (expected finite xMin <= xMax)", j, xMin[j], xMax[j])
		}
	}
	return nil
}

func sanitizeMMAConfig(cfg MMAConfig) MMAConfig {
	if cfg.MoveLimit <= 0 {
		cfg.MoveLimit = 0.20
	}
	if cfg.AsymInit <= 0 {
		cfg.AsymInit = 0.50
	}
	if cfg.AsymDecr <= 0 || cfg.AsymDecr >= 1 {
		cfg.AsymDecr = 0.70
	}
	if cfg.AsymIncr <= 1 {
		cfg.AsymIncr = 1.20
	}
	return sanitizeMMADualConfig(cfg)
}

func sanitizeMMADualConfig(cfg MMAConfig) MMAConfig {
	if cfg.AsymMinSpan <= 0 {
		cfg.AsymMinSpan = 0.01
	}
	if cfg.AsymMaxSpan <= cfg.AsymMinSpan {
		cfg.AsymMaxSpan = 10.0
	}
	if cfg.PenaltyC <= 0 {
		cfg.PenaltyC = 1000.0
	}
	if cfg.PenaltyD <= 0 {
		cfg.PenaltyD = 1.0
	}
	if cfg.DualTol <= 0 {
		cfg.DualTol = 1e-10
	}
	if cfg.DualMaxIter <= 0 {
		cfg.DualMaxIter = 80
	}
	return cfg
}

// LastDualMultipliers returns a copy of the dual Lagrange multipliers mu >= 0 from the latest Step.
//
//	mu := solver.LastDualMultipliers()
func (s *MMASolver) LastDualMultipliers() []float64 {
	return append([]float64(nil), s.lastMu...)
}

type mmaSubproblem struct {
	nVar  int
	nCon  int
	low   []float64
	upp   []float64
	alpha []float64
	beta  []float64
	p0    []float64
	q0    []float64
	pij   []float64 // row-major [nCon * nVar]
	qij   []float64 // row-major [nCon * nVar]
	b     []float64 // [nCon]
}

// Step advances design vector x by solving one separable convex MMA subproblem
// minimizing f0(x) subject to f[i](x) <= 0 (i = 0..nCon-1) with gradients df0
// (len nVar) and df (nCon slices of len nVar), returning the updated xNew (#11).
//
//	xNext, err := solver.Step(x, df0, fVals, dfRows)
func (s *MMASolver) Step(x []float64, df0 []float64, f []float64, df [][]float64) ([]float64, error) {
	if err := s.validateStepInputs(x, df0, f, df); err != nil {
		return nil, err
	}
	s.remember()
	s.iter++
	s.updateAsymptotes(x)
	sub := s.buildSubproblem(x, df0, f, df)
	xNew, mu := solveMMADualSubproblem(sub, s.cfg)
	copy(s.xOld2, s.xOld1)
	copy(s.xOld1, x)
	s.lastMu = mu
	return xNew, nil
}

func (s *MMASolver) validateStepInputs(x, df0, f []float64, df [][]float64) error {
	if len(x) != s.nVar || len(df0) != s.nVar {
		return fmt.Errorf("opt: Step got len(x)=%d len(df0)=%d (expected both %d)", len(x), len(df0), s.nVar)
	}
	if len(f) != s.nCon || len(df) != s.nCon {
		return fmt.Errorf("opt: Step got len(f)=%d len(df)=%d (expected both %d)", len(f), len(df), s.nCon)
	}
	for i, row := range df {
		if len(row) != s.nVar {
			return fmt.Errorf("opt: Step constraint %d gradient len=%d (expected %d)", i, len(row), s.nVar)
		}
	}
	return nil
}

func (s *MMASolver) updateAsymptotes(x []float64) {
	for j := range s.nVar {
		span := max(s.xMax[j]-s.xMin[j], 1e-6)
		if s.iter <= 2 {
			s.low[j] = x[j] - s.cfg.AsymInit*span
			s.upp[j] = x[j] + s.cfg.AsymInit*span
			continue
		}
		factor := s.asymptoteFactor(j, x[j])
		dLow := min(max((x[j]-s.low[j])*factor, s.cfg.AsymMinSpan*span), s.cfg.AsymMaxSpan*span)
		dUpp := min(max((s.upp[j]-x[j])*factor, s.cfg.AsymMinSpan*span), s.cfg.AsymMaxSpan*span)
		s.low[j], s.upp[j] = x[j]-dLow, x[j]+dUpp
	}
}

func (s *MMASolver) asymptoteFactor(j int, xj float64) float64 {
	prod := (xj - s.xOld1[j]) * (s.xOld1[j] - s.xOld2[j])
	if prod < 0 {
		return s.cfg.AsymDecr
	}
	if prod > 0 {
		return s.cfg.AsymIncr
	}
	return 1.0
}

func (s *MMASolver) buildSubproblem(x, df0, f []float64, df [][]float64) mmaSubproblem {
	n, m := s.nVar, s.nCon
	sub := mmaSubproblem{
		nVar: n, nCon: m, low: s.low, upp: s.upp,
		alpha: make([]float64, n), beta: make([]float64, n),
		p0: make([]float64, n), q0: make([]float64, n),
		pij: make([]float64, m*n), qij: make([]float64, m*n), b: make([]float64, m),
	}
	s.populateObjectiveAndBounds(&sub, x, df0)
	s.populateConstraints(&sub, x, f, df)
	return sub
}

func (s *MMASolver) populateObjectiveAndBounds(sub *mmaSubproblem, x, df0 []float64) {
	for j := range s.nVar {
		span := s.xMax[j] - s.xMin[j]
		if span <= 1e-12 {
			sub.alpha[j], sub.beta[j] = s.xMin[j], s.xMax[j]
			sub.p0[j], sub.q0[j] = 1e-6, 1e-6
			continue
		}
		ux, xl := s.upp[j]-x[j], x[j]-s.low[j]
		move := s.cfg.MoveLimit * s.moveScale * span
		sub.alpha[j] = max(s.xMin[j], max(s.low[j]+0.1*xl, x[j]-move))
		sub.beta[j] = min(s.xMax[j], min(s.upp[j]-0.1*ux, x[j]+move))
		pos, neg := max(df0[j], 0), max(-df0[j], 0)
		reg := 1e-5 / span
		sub.p0[j] = ux * ux * (1.001*pos + 0.001*neg + reg)
		sub.q0[j] = xl * xl * (0.001*pos + 1.001*neg + reg)
	}
}

func (s *MMASolver) populateConstraints(sub *mmaSubproblem, x, f []float64, df [][]float64) {
	n := s.nVar
	for i := range s.nCon {
		rSum := -f[i]
		row := df[i]
		for j := range n {
			if s.xMax[j]-s.xMin[j] <= 1e-12 {
				continue
			}
			ux, xl := s.upp[j]-x[j], x[j]-s.low[j]
			pos, neg := max(row[j], 0), max(-row[j], 0)
			p, q := ux*ux*(1.001*pos+0.001*neg), xl*xl*(0.001*pos+1.001*neg)
			sub.pij[i*n+j], sub.qij[i*n+j] = p, q
			rSum += p/ux + q/xl
		}
		sub.b[i] = rSum
	}
}
