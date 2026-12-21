// SPDX-License-Identifier: Apache-2.0

package solver_test

import (
	"math"
	"testing"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/solver"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

const (
	steelMPa     = 210000.0
	steelNu      = 0.3
	steelDensity = 7850.0
)

// strutState builds a solid X-axis strut clamped at x = 0 with a tip force, and the
// static solution that buckling needs.
func strutState(t *testing.T, length, width, pitch float64, force types.Vector, magnitude float64, rho func(i int) float64) opt.ConstraintState {
	t.Helper()
	return centralPadStrutState(t, length, width, width, pitch, force, magnitude, rho)
}

// centralPadStrutState loads and clamps the strut only through centred square pads of
// edge pad.
func centralPadStrutState(t *testing.T, length, width, pad, pitch float64, force types.Vector, magnitude float64, rho func(i int) float64) opt.ConstraintState {
	t.Helper()
	lo, hi := 0.5*(width-pad), 0.5*(width+pad)
	root := voxel.BuildBoxMesh("ROOT", model.RolePreserve, [3]float64{0, lo, lo}, [3]float64{pitch, hi, hi})
	tip := voxel.BuildBoxMesh("TIP", model.RolePreserve, [3]float64{length - pitch, lo, lo}, [3]float64{length, hi, hi})
	seed := voxel.BuildBoxMesh("SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{length, width, width})
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{Meshes: []*voxel.WeldedMesh{root, tip, seed}, PitchMM: pitch, ExactEnvelope: true})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	alc, err := bc.AssembleLoadCase(grid, map[string]*voxel.WeldedMesh{"ROOT": root, "TIP": tip}, model.LoadCase{
		ID:          "STRUT",
		Constraints: []model.StructuralConstraint{{ID: "C", Kind: model.ConstraintFixed, BodyID: "ROOT", FaceKey: "F_XMIN"}},
		Loads:       []model.StructuralLoad{{ID: "F", Kind: model.LoadForce, BodyID: "TIP", FaceKey: "F_XMAX", Magnitude: magnitude, Direction: force}},
	}, steelDensity, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase: %v", err)
	}
	density := make([]float64, grid.ActiveElementCount())
	for i := range density {
		density[i] = rho(i)
	}
	return solvedState(t, grid, alc, density)
}

func solvedState(t *testing.T, grid *voxel.BrickGrid, alc *bc.AssembledLoadCase, rho []float64) opt.ConstraintState {
	t.Helper()
	simp := cpu.SIMPConfig{YoungsMPa: steelMPa, Poisson: steelNu}
	k0, err := cpu.ResolveUnitStiffness(simp, grid.PitchMM)
	if err != nil {
		t.Fatalf("ResolveUnitStiffness: %v", err)
	}
	c0, _ := opt.ResolveSolidConstitutiveTensor(simp)
	s0, _ := opt.BuildCentroidStressMatrix(c0, grid.PitchMM)
	st := opt.ConstraintState{Grid: grid, K0: k0, S0: s0, RhoPhys: rho, Cases: []*bc.AssembledLoadCase{alc}}
	st.ModuliMPa, st.DEDPhys = make([]float64, len(rho)), make([]float64, len(rho))
	for i, r := range rho {
		st.ModuliMPa[i], st.DEDPhys[i] = cpu.ModifiedSIMPModulus(r, steelMPa, steelMPa*1e-6, 3)
	}
	u, _, err := cpu.SolveElasticity(grid, k0, st.ModuliMPa, alc.Constraints, alc.TotalForces(grid, rho), tightSolve())
	if err != nil {
		t.Fatalf("SolveElasticity: %v", err)
	}
	st.Disps = [][]float64{u}
	return st
}

func tightSolve() cpu.SolveConfig {
	cfg := cpu.DefaultSolveConfig()
	cfg.Tol = 1e-11
	return cfg
}

func solidDensity(int) float64 { return 1 }

func newLimits(t *testing.T, st opt.ConstraintState, hz, buckling float64) *solver.StabilityConstraints {
	t.Helper()
	cfg := solver.DefaultStabilityConfig(steelDensity, hz, buckling)
	cfg.Solve = tightSolve()
	cfg.Eigen.Tol, cfg.Eigen.MaxIters = 1e-9, 200
	limits, err := solver.NewStabilityConstraints(cfg, st.Grid.PitchMM)
	if err != nil {
		t.Fatalf("NewStabilityConstraints: %v", err)
	}
	return limits
}

// TestCantileverFrequencyMatchesEulerBernoulli checks f1 = (1.8751^2 / 2 pi L^2) sqrt(EI / rho A).
func TestCantileverFrequencyMatchesEulerBernoulli(t *testing.T) {
	const length, width = 120.0, 6.0
	st := strutState(t, length, width, 1.0, types.Vector{X: -1}, 1000, solidDensity)
	hz, err := newLimits(t, st, 1, 0).ModalFrequencies(st, 0)
	if err != nil {
		t.Fatalf("ModalFrequencies: %v", err)
	}
	inertia, area := width*width*width*width/12, width*width
	want := 1.8751040687 * 1.8751040687 / (2 * math.Pi * length * length) * math.Sqrt(steelMPa*inertia/(steelDensity*1e-12*area))
	t.Logf("f = %.2f Hz, closed form f1 = %.2f Hz", hz, want)
	if rel := math.Abs(hz[0]-want) / want; rel > 0.03 {
		t.Fatalf("f1 = %.3f Hz differs from %.3f Hz by %.2f%% (expected < 3%%)", hz[0], want, 100*rel)
	}
	if split := math.Abs(hz[1]-hz[0]) / hz[0]; split > 1e-6 {
		t.Fatalf("square section must give a repeated first pair, got %.6f and %.6f Hz", hz[0], hz[1])
	}
}

// TestColumnBucklingMatchesEuler checks P_cr = pi^2 E I / (4 L^2) for a clamped-free column.
func TestColumnBucklingMatchesEuler(t *testing.T) {
	const length, width, force = 120.0, 6.0, 1000.0
	st := strutState(t, length, width, 1.0, types.Vector{X: -1}, force, solidDensity)
	factors, err := newLimits(t, st, 0, 1).BucklingFactors(st, 0)
	if err != nil {
		t.Fatalf("BucklingFactors: %v", err)
	}
	want := math.Pi * math.Pi * steelMPa * width * width * width * width / 12 / (4 * length * length) / force
	t.Logf("lambda = %.4f, Euler = %.4f", factors, want)
	if rel := math.Abs(factors[0]-want) / want; rel > 0.03 {
		t.Fatalf("lambda1 = %.4f differs from Euler %.4f by %.2f%% (expected < 3%%)", factors[0], want, 100*rel)
	}
}

func TestStabilityGradientsMatchFiniteDifference(t *testing.T) {
	wave := func(i int) float64 { return 0.45 + 0.5*math.Pow(math.Sin(0.7*float64(i)+0.3), 2) }
	st := strutState(t, 24, 8, 4, types.Vector{X: -1, Y: 0.2}, 4000, wave)
	for _, tc := range []struct {
		name         string
		hz, buckling float64
	}{{"modal", 3000, 0}, {"buckling", 0, 2}} {
		t.Run(tc.name, func(t *testing.T) {
			batch, err := newLimits(t, st, tc.hz, tc.buckling).Evaluate(st)
			if err != nil {
				t.Fatalf("Evaluate: %v", err)
			}
			t.Logf("g = %.6f metrics = %+v", batch.Values[0], batch.Metrics)
			assertGradientMatches(t, batch.Gradients[0], func(e int, step float64) float64 {
				rho := append([]float64(nil), st.RhoPhys...)
				rho[e] += step
				moved := solvedState(t, st.Grid, st.Cases[0], rho)
				b, err := newLimits(t, moved, tc.hz, tc.buckling).Evaluate(moved)
				if err != nil {
					t.Fatalf("Evaluate(rho+%v): %v", step, err)
				}
				return b.Values[0]
			})
		})
	}
}

func assertGradientMatches(t *testing.T, grad []float64, value func(e int, step float64) float64) {
	t.Helper()
	const step = 1e-5
	var errSq, refSq float64
	for e := 0; e < len(grad); e += max(len(grad)/8, 1) {
		fd := (value(e, step) - value(e, -step)) / (2 * step)
		errSq += (fd - grad[e]) * (fd - grad[e])
		refSq += fd * fd
	}
	if rel := math.Sqrt(errSq / refSq); rel > 1e-5 {
		t.Fatalf("analytic gradient differs from finite difference by %.2e (expected < 1e-5)", rel)
	}
}

// TestVoidRegionDoesNotCreateArtificialModes surrounds a solid strut core with
// near-void elements. The first frequency must stay the frequency of the core.
func TestVoidRegionDoesNotCreateArtificialModes(t *testing.T) {
	solid := strutState(t, 48, 4, 2, types.Vector{X: -1}, 100, solidDensity)
	want, err := newLimits(t, solid, 1, 0).ModalFrequencies(solid, 0)
	if err != nil {
		t.Fatalf("ModalFrequencies(core): %v", err)
	}
	st := strutState(t, 48, 12, 2, types.Vector{X: -1}, 100, solidDensity)
	rho := make([]float64, len(st.RhoPhys))
	st.Grid.ForEachSolidVoxel(func(e, vx, vy, vz int, _ voxel.VoxelFlag) {
		p := st.Grid.VoxelCenterMM(vx, vy, vz)
		rho[e] = 0.01
		if math.Abs(p[1]-6) < 2 && math.Abs(p[2]-6) < 2 {
			rho[e] = 1
		}
	})
	padded := solvedState(t, st.Grid, st.Cases[0], rho)
	got, err := newLimits(t, padded, 1, 0).ModalFrequencies(padded, 0)
	if err != nil {
		t.Fatalf("ModalFrequencies(padded): %v", err)
	}
	if rel := math.Abs(got[0]-want[0]) / want[0]; rel > 0.02 {
		t.Fatalf("void padding moved f1 from %.2f to %.2f Hz (expected < 2%%)", want[0], got[0])
	}
}
