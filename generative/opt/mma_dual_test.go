// SPDX-License-Identifier: Apache-2.0

package opt

import (
	"math"
	"testing"
)

// Regression test for #11: with every variable at a move limit the dual Hessian is zero.
// The solver then took steps of about 1e10 and stopped far from the dual maximum.
func TestDualConvergesWhenAllVariablesAreAtMoveLimits(t *testing.T) {
	cfg := sanitizeMMADualConfig(DefaultMMAConfig())
	sub := mmaSubproblem{
		nVar: 1, nCon: 1, low: []float64{0}, upp: []float64{1}, alpha: []float64{0.4}, beta: []float64{0.6},
		p0: []float64{1e-3}, q0: []float64{1e-3}, pij: []float64{0}, qij: []float64{1},
	}
	for k := range 100 { // the old solver failed only for some residuals
		unmet := 0.05 * float64(k+1)
		sub.b = []float64{1/0.6 - unmet} // g(x) = 1/x - b is still unmet at x = beta
		x, mu := solveMMADualSubproblem(sub, cfg)
		if x[0] != 0.6 || math.Abs(mu[0]-cfg.PenaltyC-unmet) > 1e-6 {
			t.Fatalf("unmet %.2f: x=%v mu=%v (expected x=0.6, mu=%.4f)", unmet, x, mu, cfg.PenaltyC+unmet)
		}
	}
}

func TestDualStepImprovesUsesGradientBelowRoundingError(t *testing.T) {
	if !dualStepImproves(1e6, 1e6, 1e-9, 1e-3, 1e-6) {
		t.Fatal("step with unchanged value and smaller gradient rejected (expected acceptance)")
	}
	if dualStepImproves(1e6, 1e6, 1e-9, 1e-3, 2e-3) || dualStepImproves(1, 0.5, 1, 1, 0.1) {
		t.Fatal("step with larger gradient or lower value accepted (expected rejection)")
	}
}

// Rounding can make the reduced Hessian indefinite, and Newton then points downhill.
func TestDualStepFallsBackToGradientWhenNewtonDescends(t *testing.T) {
	dir := computeProjectedNewtonStep([]float64{1, 0}, []float64{2, -3}, []float64{-1, 0, 0, 1})
	if dir[0] != 2 || dir[1] != 0 {
		t.Fatalf("step %v (expected the gradient 2 for the free multiplier and 0 for the locked one)", dir)
	}
}
