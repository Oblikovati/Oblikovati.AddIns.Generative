// SPDX-License-Identifier: Apache-2.0

package solver_test

import (
	"math"
	"testing"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/solver"
)

// lateralTipStiffness returns the smaller transverse stiffness (N/mm) of the strut. It is
// a static measure of bending plus shear connection between members, independent of the
// eigenvalue solver: thicker and cross-braced struts are stiffer, separate rods are not.
func lateralTipStiffness(t *testing.T, rho []float64) float64 {
	t.Helper()
	const force = 100.0
	worst := math.Inf(1)
	for _, dir := range []types.Vector{{Y: 1}, {Z: 1}} {
		side := buildDesignStrut(t, dir, force)
		st := solvedState(t, side.Grid, side.Cases[0], rho)
		var work float64
		for i, f := range st.Cases[0].TotalForces(st.Grid, rho) {
			work += f * st.Disps[0][i]
		}
		worst = min(worst, force*force/work)
	}
	return worst
}

func buildDesignStrut(t *testing.T, dir types.Vector, force float64) opt.ConstraintState {
	t.Helper()
	return centralPadStrutState(t, 72, 12, 4, 2, dir, force, solidDensity)
}

func meanDensity(rho []float64) float64 {
	var sum float64
	for _, r := range rho {
		sum += r
	}
	return sum / float64(len(rho))
}

// TestBucklingLimitStiffensCompressionStrut compares the same minimum-mass strut with
// and without a buckling limit (#12 acceptance criterion).
func TestBucklingLimitStiffensCompressionStrut(t *testing.T) {
	const minFactor = 15.0
	st := buildDesignStrut(t, types.Vector{X: -1}, 1500)
	mat := model.MaterialCandidate{ID: "ST", YoungsMPa: steelMPa, Poisson: steelNu, DensityKgM3: steelDensity, YieldMPa: 200}
	cfg := opt.DefaultOptimizeConfig(mat, model.Objective{Goal: model.GoalMinimizeMass, SafetyFactor: 2})
	cfg.InitVolFrac, cfg.MaxSteps, cfg.BetaMax, cfg.BetaPeriod = 0.4, 45, 4, 15
	cfg.FilterRadiusMM, cfg.MMA.MoveLimit = 2.5, 0.1
	cfg.Solve.Tol = 1e-5

	static, err := opt.RunMMAOptimize(st.Grid, st.Cases, cfg)
	if err != nil {
		t.Fatalf("RunMMAOptimize(static): %v", err)
	}
	limitCfg := solver.DefaultStabilityConfig(steelDensity, 0, minFactor)
	limitCfg.Solve.Tol, limitCfg.Eigen.Tol = 1e-6, 1e-5
	limits, err := solver.NewStabilityConstraints(limitCfg, st.Grid.PitchMM)
	if err != nil {
		t.Fatalf("NewStabilityConstraints: %v", err)
	}
	cfg.ExtraConstraints = []opt.ConstraintSource{limits}
	braced, err := opt.RunMMAOptimize(st.Grid, st.Cases, cfg)
	if err != nil {
		t.Fatalf("RunMMAOptimize(buckling): %v", err)
	}

	if !static.LimitsMet || !braced.LimitsMet {
		t.Fatalf("limits met: static=%v (%+v), buckling=%v (%+v)", static.LimitsMet, static.Final, braced.LimitsMet, braced.Final)
	}
	staticFactor, bracedFactor := criticalFactor(t, st, static), criticalFactor(t, st, braced)
	kStatic, kBraced := lateralTipStiffness(t, static.PhysicalRho), lateralTipStiffness(t, braced.PhysicalRho)
	t.Logf("static: lambda=%.2f k=%.1f N/mm vol=%.3f; braced: lambda=%.2f k=%.1f N/mm vol=%.3f",
		staticFactor, kStatic, meanDensity(static.PhysicalRho), bracedFactor, kBraced, meanDensity(braced.PhysicalRho))
	if staticFactor >= minFactor {
		t.Fatalf("static design has lambda=%.2f >= %.1f; the benchmark must need the buckling limit", staticFactor, minFactor)
	}
	if bracedFactor < 0.97*minFactor {
		t.Fatalf("braced design has lambda=%.2f (expected >= %.1f)", bracedFactor, minFactor)
	}
	if kBraced < 1.5*kStatic {
		t.Fatalf("lateral stiffness went from %.1f to %.1f N/mm (expected >= 1.5x)", kStatic, kBraced)
	}
}

func criticalFactor(t *testing.T, st opt.ConstraintState, res *opt.OptimizeResult) float64 {
	t.Helper()
	final := solvedState(t, st.Grid, st.Cases[0], res.PhysicalRho)
	factors, err := newLimits(t, final, 0, 1).BucklingFactors(final, 0)
	if err != nil {
		t.Fatalf("BucklingFactors(final design): %v", err)
	}
	return factors[0]
}
