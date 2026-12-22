// SPDX-License-Identifier: Apache-2.0

package mfg_test

import (
	"math"
	"testing"

	"oblikovati.org/generative/generative/mfg"
	"oblikovati.org/generative/generative/opt"
)

func thicknessOf(t *testing.T, limit *mfg.MaxThicknessLimit, rho []float64) (float64, []float64) {
	t.Helper()
	batch, err := limit.Evaluate(opt.ConstraintState{RhoPhys: rho})
	if err != nil {
		t.Fatalf("Evaluate: %v", err)
	}
	if n := limit.Count(2); n != len(batch.Values) || n != len(batch.Gradients) {
		t.Fatalf("Count = %d with %d values and %d gradients (expected equal numbers)", n, len(batch.Values), len(batch.Gradients))
	}
	return batch.Values[0], batch.Gradients[0]
}

func TestMaxThicknessAcceptsWallAtTheLimitAndRejectsThickerWall(t *testing.T) {
	grid := blockGrid(t, [3]float64{26, 26, 26})
	limit, err := mfg.NewMaxThicknessLimit(grid, 6)
	if err != nil {
		t.Fatalf("NewMaxThicknessLimit: %v", err)
	}
	wall := func(thick float64) float64 {
		g, _ := thicknessOf(t, limit, densityWhere(grid, func(p [3]float64) bool { return math.Abs(p[0]-13) < thick/2 }))
		return g
	}
	if at, over := wall(6), wall(8); math.Abs(at) > 1e-9 || over < 0.05 {
		t.Fatalf("6 mm wall g=%.4f, 8 mm wall g=%.4f with a 6 mm limit (expected 0 and > 0.05)", at, over)
	}
}

// The gradient holds the scale correction fixed, so it is compared with the p-norm of the
// fractions and not with the corrected value.
func TestMaxThicknessGradientMatchesFiniteDifference(t *testing.T) {
	grid := blockGrid(t, [3]float64{9, 8, 10})
	limit, _ := mfg.NewMaxThicknessLimit(grid, 3)
	rho := randomDensity(grid, 6)
	_, grad := thicknessOf(t, limit, rho)
	fractions := func(rho []float64) []float64 {
		frac, err := limit.Fractions(rho)
		if err != nil {
			t.Fatalf("Fractions: %v", err)
		}
		return frac
	}
	norm := func(rho []float64) float64 {
		var sum float64
		for _, f := range fractions(rho) {
			sum += math.Pow(f, 24)
		}
		return math.Pow(sum, 1.0/24)
	}
	peak := 0.0
	for _, f := range fractions(rho) {
		peak = max(peak, f)
	}
	scale := peak / norm(rho) / limit.Allowed
	const h = 1e-5
	for _, e := range []int{60, 301, 555} {
		up, down := append([]float64(nil), rho...), append([]float64(nil), rho...)
		up[e], down[e] = up[e]+h, down[e]-h
		if fd := scale * (norm(up) - norm(down)) / (2 * h); math.Abs(fd-grad[e]) > 1e-5*math.Max(math.Abs(fd), 1e-4) {
			t.Fatalf("element %d: finite difference %.10f, gradient %.10f (expected agreement to 1e-5)", e, fd, grad[e])
		}
	}
}

func TestSubtractiveConstructorsRejectInvalidInput(t *testing.T) {
	grid := blockGrid(t, [3]float64{8, 8, 8})
	for _, setup := range []mfg.MillingSetup{
		{ToolDiameterMM: 3}, {Directions: [][3]float64{fromTop}}, {Directions: [][3]float64{{0, 0, 2}}, ToolDiameterMM: 3},
		{Directions: [][3]float64{{0.6, 0, 0.8}}, ToolDiameterMM: 3, TerraceMM: 2},
	} {
		if _, err := mfg.NewMillingStage(grid, setup); err == nil {
			t.Fatalf("accepted %+v (expected an error)", setup)
		}
	}
	if _, err := mfg.NewCastingStage(grid, mfg.CastingSetup{Axis: 2, DraftDeg: 0.5}); err == nil {
		t.Fatal("accepted a draft of 0.5 deg (expected an error)")
	}
	if _, err := mfg.NewColumnTieStage(grid, 3); err == nil {
		t.Fatal("accepted axis 3 (expected an error)")
	}
	if _, err := mfg.NewMaxThicknessLimit(grid, 1); err == nil {
		t.Fatal("accepted a 1 voxel wall (expected an error)")
	}
	limit, _ := mfg.NewMaxThicknessLimit(grid, 3)
	if _, err := limit.Evaluate(opt.ConstraintState{RhoPhys: []float64{1}}); err == nil {
		t.Fatal("accepted 1 density (expected an error)")
	}
	if _, err := mfg.UnreachableVoids(grid, nil, nil); err == nil {
		t.Fatal("the ray audit accepted no densities (expected an error)")
	}
}
