// SPDX-License-Identifier: Apache-2.0

package gpu_test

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

var strutSteel = model.MaterialCandidate{ID: "ST", YoungsMPa: 210000, Poisson: 0.3, DensityKgM3: 7850, YieldMPa: 200}

// strutCase is a 72 x 12 x 12 mm strut that is clamped and loaded only through centred
// 4 mm pads, so the static optimum is a slender rod.
func strutCase(t *testing.T, direction types.Vector, force float64) (*voxel.BrickGrid, *bc.AssembledLoadCase) {
	t.Helper()
	root := voxel.BuildBoxMesh("ROOT", model.RolePreserve, [3]float64{0, 4, 4}, [3]float64{2, 8, 8})
	tip := voxel.BuildBoxMesh("TIP", model.RolePreserve, [3]float64{70, 4, 4}, [3]float64{72, 8, 8})
	seed := voxel.BuildBoxMesh("SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{72, 12, 12})
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{Meshes: []*voxel.WeldedMesh{root, tip, seed}, PitchMM: 2, ExactEnvelope: true})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	alc, err := bc.AssembleLoadCase(grid, map[string]*voxel.WeldedMesh{"ROOT": root, "TIP": tip}, model.LoadCase{
		ID:          "STRUT",
		Constraints: []model.StructuralConstraint{{ID: "C", Kind: model.ConstraintFixed, BodyID: "ROOT", FaceKey: "F_XMIN"}},
		Loads:       []model.StructuralLoad{{ID: "F", Kind: model.LoadForce, BodyID: "TIP", FaceKey: "F_XMAX", Magnitude: force, Direction: direction}},
	}, strutSteel.DensityKgM3, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase: %v", err)
	}
	return grid, alc
}

// strutState solves a finished design with the float64 CPU solver, which is independent
// of the device that optimized it.
func strutState(t *testing.T, direction types.Vector, force float64, rho []float64) opt.ConstraintState {
	t.Helper()
	grid, alc := strutCase(t, direction, force)
	simp := cpu.SIMPConfig{YoungsMPa: strutSteel.YoungsMPa, Poisson: strutSteel.Poisson}
	k0, _ := cpu.ResolveUnitStiffness(simp, grid.PitchMM)
	c0, _ := opt.ResolveSolidConstitutiveTensor(simp)
	s0, _ := opt.BuildCentroidStressMatrix(c0, grid.PitchMM)
	st := opt.ConstraintState{Grid: grid, K0: k0, S0: s0, RhoPhys: rho, Cases: []*bc.AssembledLoadCase{alc}, ModuliMPa: make([]float64, len(rho)), DEDPhys: make([]float64, len(rho))}
	for i, r := range rho {
		st.ModuliMPa[i], st.DEDPhys[i] = cpu.ModifiedSIMPModulus(r, strutSteel.YoungsMPa, strutSteel.YoungsMPa*1e-6, 3)
	}
	u, _, err := cpu.SolveElasticity(grid, k0, st.ModuliMPa, alc.Constraints, alc.TotalForces(grid, rho), tightCPUSolve())
	if err != nil {
		t.Fatalf("SolveElasticity: %v", err)
	}
	st.Disps = [][]float64{u}
	return st
}

func tightCPUSolve() cpu.SolveConfig {
	cfg := cpu.DefaultSolveConfig()
	cfg.Tol = 1e-10
	return cfg
}

// strutReport holds the critical load factor, the smaller lateral stiffness (N/mm), and
// the volume fraction. The stiffness is a static check of the bracing that does not use
// the eigenvalue solver.
type strutReport struct{ factor, lateral, volFrac float64 }

func inspectStrut(t *testing.T, rho []float64, force float64) strutReport {
	t.Helper()
	const side = 100.0
	rep := strutReport{lateral: math.Inf(1)}
	for _, dir := range []types.Vector{{Y: 1}, {Z: 1}} {
		st := strutState(t, dir, side, rho)
		var work float64
		for i, f := range st.Cases[0].TotalForces(st.Grid, rho) {
			work += f * st.Disps[0][i]
		}
		rep.lateral = min(rep.lateral, side*side/work)
	}
	for _, r := range rho {
		rep.volFrac += r / float64(len(rho))
	}
	st := strutState(t, types.Vector{X: -1}, force, rho)
	cfg := solver.DefaultStabilityConfig(strutSteel.DensityKgM3, 0, 1)
	cfg.Solve, cfg.Eigen.Tol, cfg.Eigen.MaxIters = tightCPUSolve(), 1e-7, 200
	limits, err := solver.NewStabilityConstraints(cfg, st.Grid.PitchMM)
	if err != nil {
		t.Fatalf("NewStabilityConstraints: %v", err)
	}
	factors, err := limits.BucklingFactors(st, 0)
	if err != nil {
		t.Fatalf("BucklingFactors: %v", err)
	}
	rep.factor = factors[0]
	return rep
}

// TestBucklingLimitStiffensCompressionStrut compares the same minimum-mass strut with
// and without a buckling limit (#12 acceptance criterion).
func TestBucklingLimitStiffensCompressionStrut(t *testing.T) {
	const minFactor, force = 15.0, 1500.0
	dev := openDevice(t, false)
	grid, alc := strutCase(t, types.Vector{X: -1}, force)
	cfg := opt.DefaultOptimizeConfig(strutSteel, model.Objective{Goal: model.GoalMinimizeMass, SafetyFactor: 2})
	cfg.InitVolFrac, cfg.MaxSteps, cfg.BetaMax, cfg.BetaPeriod = 0.4, 45, 4, 15
	cfg.FilterRadiusMM, cfg.MMA.MoveLimit, cfg.Solve.Tol = 2.5, 0.1, 1e-5
	limits, err := solver.NewStabilityConstraints(solver.WithVulkanStability(solver.DefaultStabilityConfig(strutSteel.DensityKgM3, 0, minFactor), dev), grid.PitchMM)
	if err != nil {
		t.Fatalf("NewStabilityConstraints: %v", err)
	}
	var reports []strutReport
	for _, extra := range [][]opt.ConstraintSource{nil, {limits}} {
		cfg.ExtraConstraints = extra
		res, err := dev.RunMMAOptimizeGPU(grid, []*bc.AssembledLoadCase{alc}, cfg)
		if err != nil {
			t.Fatalf("RunMMAOptimizeGPU: %v", err)
		}
		if !res.LimitsMet {
			t.Fatalf("limits not met with %d stability limits: %+v", len(extra), res.Final)
		}
		reports = append(reports, inspectStrut(t, res.PhysicalRho, force))
	}
	static, braced := reports[0], reports[1]
	t.Logf("static %+v, braced %+v", static, braced)
	if static.factor >= minFactor {
		t.Fatalf("static design has lambda=%.2f >= %.1f; the benchmark must need the buckling limit", static.factor, minFactor)
	}
	if braced.factor < 0.97*minFactor {
		t.Fatalf("braced design has lambda=%.2f (expected >= %.1f)", braced.factor, minFactor)
	}
	if braced.lateral < 1.5*static.lateral {
		t.Fatalf("lateral stiffness went from %.1f to %.1f N/mm (expected >= 1.5x)", static.lateral, braced.lateral)
	}
}
