// SPDX-License-Identifier: Apache-2.0

package opt_test

import (
	"errors"
	"math"
	"testing"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

func smallCantilever(t *testing.T) (*voxel.BrickGrid, []*bc.AssembledLoadCase, opt.OptimizeConfig) {
	t.Helper()
	root := voxel.BuildBoxMesh("ROOT", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{2, 8, 16})
	tip := voxel.BuildBoxMesh("TIP", model.RolePreserve, [3]float64{30, 0, 4}, [3]float64{32, 8, 12})
	seed := voxel.BuildBoxMesh("SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{32, 8, 16})
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{Meshes: []*voxel.WeldedMesh{root, tip, seed}, PitchMM: 2, ExactEnvelope: true})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	alc, err := bc.AssembleLoadCase(grid, map[string]*voxel.WeldedMesh{"ROOT": root, "TIP": tip}, model.LoadCase{
		ID:          "LC",
		Constraints: []model.StructuralConstraint{{ID: "C", Kind: model.ConstraintFixed, BodyID: "ROOT", FaceKey: "F_XMIN"}},
		Loads:       []model.StructuralLoad{{ID: "F", Kind: model.LoadForce, BodyID: "TIP", FaceKey: "F_XMAX", Magnitude: 300, Direction: types.Vector{Z: -1}}},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase: %v", err)
	}
	mat := model.MaterialCandidate{ID: "AL", YoungsMPa: 68900, Poisson: 0.33, DensityKgM3: 2700, YieldMPa: 276}
	cfg := opt.DefaultOptimizeConfig(mat, model.Objective{Goal: model.GoalMinimizeMass, SafetyFactor: 2})
	cfg.MaxSteps, cfg.FilterRadiusMM = 12, 4
	return grid, []*bc.AssembledLoadCase{alc}, cfg
}

func TestOptimizerSnapshotsRestartTheRunAtTheSameState(t *testing.T) {
	grid, cases, cfg := smallCantilever(t)
	run, err := opt.NewOptimizer(grid, cases, cfg)
	if err != nil {
		t.Fatalf("NewOptimizer: %v", err)
	}
	if _, err := run.Finish(); err == nil {
		t.Fatal("Finish before the first step succeeded (expected an error)")
	}
	var snaps []opt.DesignSnapshot
	for !run.Done() {
		snap, err := run.Step()
		if err != nil {
			t.Fatalf("Step: %v", err)
		}
		snaps = append(snaps, snap)
	}
	if _, err := run.Step(); err == nil || len(snaps) != cfg.MaxSteps {
		t.Fatalf("%d steps, err=%v after the end (expected %d steps, then an error)", len(snaps), err, cfg.MaxSteps)
	}
	cfg.InitDesign, cfg.FirstStep = snaps[10].DesignRho, 11
	warm, err := opt.NewOptimizer(grid, cases, cfg)
	if err != nil {
		t.Fatalf("NewOptimizer (warm): %v", err)
	}
	first, err := warm.Step()
	if err != nil {
		t.Fatalf("Step (warm): %v", err)
	}
	got, want := first.Log, snaps[10].Log
	if got.Step != 11 || math.Abs(got.VolFrac-want.VolFrac) > 1e-9 || math.Abs(got.MaxStressMPa-want.MaxStressMPa) > 1e-4*want.MaxStressMPa {
		t.Fatalf("warm start evaluates %+v (expected the state of step 11: %+v)", got, want)
	}
}

func TestOptimizerNamesTheCauseOfAFailedAdjoint(t *testing.T) {
	grid, cases, cfg := smallCantilever(t)
	cause := errors.New("no free buffer")
	cfg.StressEvaluator = func(*voxel.BrickGrid, cpu.Stiffness24, opt.StressMatrix144, *bc.ConstraintSet, []float64, []float64, []float64, []float64, [3]float64, float64, cpu.SolveConfig) (float64, float64, []float64, int, error) {
		return 0, 0, nil, 0, cause
	}
	run, err := opt.NewOptimizer(grid, cases, cfg)
	if err != nil {
		t.Fatalf("NewOptimizer: %v", err)
	}
	if _, err := run.Step(); !errors.Is(err, cause) {
		t.Fatalf("err = %v (expected the cause from the device)", err)
	}
}

func TestExtendGivesARunMoreSteps(t *testing.T) {
	grid, cases, cfg := smallCantilever(t)
	cfg.MaxSteps = 2
	run, err := opt.NewOptimizer(grid, cases, cfg)
	if err != nil {
		t.Fatalf("NewOptimizer: %v", err)
	}
	if run.LimitsMet() {
		t.Fatal("limits met before the first step (expected false)")
	}
	run.Extend(1)
	steps := 0
	for ; !run.Done(); steps++ {
		if _, err := run.Step(); err != nil {
			t.Fatalf("Step: %v", err)
		}
	}
	if steps != 3 || !run.LimitsMet() {
		t.Fatalf("%d steps, limits met %v (expected 3 and true for a small load)", steps, run.LimitsMet())
	}
}

func TestOptimizerRejectsInvalidWarmStart(t *testing.T) {
	grid, cases, cfg := smallCantilever(t)
	if _, err := opt.NewOptimizer(nil, cases, cfg); err == nil {
		t.Fatal("accepted a nil grid (expected an error)")
	}
	cfg.InitDesign = []float64{1}
	if _, err := opt.NewOptimizer(grid, cases, cfg); err == nil {
		t.Fatal("accepted 1 design value (expected an error)")
	}
	cfg.InitDesign, cfg.FirstStep = nil, cfg.MaxSteps+1
	if _, err := opt.NewOptimizer(grid, cases, cfg); err == nil {
		t.Fatal("accepted FirstStep after MaxSteps (expected an error)")
	}
}

func TestAnalyzeDesignMatchesTheOptimizerAndScalesWithTheMaterial(t *testing.T) {
	grid, cases, cfg := smallCantilever(t)
	cfg.MaxSteps = 1
	run, _ := opt.NewOptimizer(grid, cases, cfg)
	snap, err := run.Step()
	if err != nil {
		t.Fatalf("Step: %v", err)
	}
	same, err := opt.AnalyzeDesign(grid, cases, snap.PhysicalRho, cfg)
	if err != nil {
		t.Fatalf("AnalyzeDesign: %v", err)
	}
	if a, b := same.Log.MaxStressMPa, snap.Log.MaxStressMPa; math.Abs(a-b) > 1e-6*b {
		t.Fatalf("peak stress %g MPa (expected %g MPa from the optimizer)", a, b)
	}
	cfg.YoungsMPa, cfg.DensityKgM3, cfg.YieldMPa = 3*cfg.YoungsMPa, 2*cfg.DensityKgM3, 100
	stiff, err := opt.AnalyzeDesign(grid, cases, snap.PhysicalRho, cfg)
	if err != nil {
		t.Fatalf("AnalyzeDesign: %v", err)
	}
	if r := same.Log.MaxDisplacementMM / stiff.Log.MaxDisplacementMM; math.Abs(r-3) > 1e-3 {
		t.Fatalf("displacement ratio %g for a modulus ratio of 3 (expected 3)", r)
	}
	if r := stiff.Log.MassKg / same.Log.MassKg; math.Abs(r-2) > 1e-9 {
		t.Fatalf("mass ratio %g for a density ratio of 2 (expected 2)", r)
	}
	if _, err := opt.AnalyzeDesign(grid, cases, []float64{1}, cfg); err == nil {
		t.Fatal("accepted 1 density (expected an error)")
	}
}

func TestLevelSetRefinerStopsAfterItsSteps(t *testing.T) {
	grid, cases, cfg := smallCantilever(t)
	rho := make([]float64, grid.ActiveElementCount())
	for i := range rho {
		rho[i] = 1
	}
	ls := opt.DefaultLevelSetConfig(cfg)
	ls.Steps = 1
	refiner, err := opt.NewLevelSetRefiner(grid, cases, rho, ls)
	if err != nil {
		t.Fatalf("NewLevelSetRefiner: %v", err)
	}
	defer func() { _ = refiner.Close() }()
	for !refiner.Done() {
		if _, err := refiner.Step(); err != nil {
			t.Fatalf("Step: %v", err)
		}
	}
	if _, err := refiner.Step(); err == nil || len(refiner.Result().History) != 2 {
		t.Fatalf("%d entries, err=%v (expected 2 entries, then an error)", len(refiner.Result().History), err)
	}
}
