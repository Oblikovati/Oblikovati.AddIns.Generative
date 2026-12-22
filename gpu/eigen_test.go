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
	"oblikovati.org/generative/gpu"
)

func eigenTestState(t *testing.T) opt.ConstraintState {
	t.Helper()
	root := voxel.BuildBoxMesh("ROOT", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{4, 12, 12})
	tip := voxel.BuildBoxMesh("TIP", model.RolePreserve, [3]float64{44, 0, 0}, [3]float64{48, 12, 12})
	seed := voxel.BuildBoxMesh("SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{48, 12, 12})
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{Meshes: []*voxel.WeldedMesh{root, tip, seed}, PitchMM: 2, ExactEnvelope: true})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	alc, err := bc.AssembleLoadCase(grid, map[string]*voxel.WeldedMesh{"ROOT": root, "TIP": tip}, model.LoadCase{
		ID:          "EIG",
		Constraints: []model.StructuralConstraint{{ID: "C", Kind: model.ConstraintFixed, BodyID: "ROOT", FaceKey: "F_XMIN"}},
		Loads:       []model.StructuralLoad{{ID: "F", Kind: model.LoadForce, BodyID: "TIP", FaceKey: "F_XMAX", Magnitude: 5000, Direction: types.Vector{X: -1, Z: 0.1}}},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase: %v", err)
	}
	return solveEigenState(t, grid, alc)
}

func solveEigenState(t *testing.T, grid *voxel.BrickGrid, alc *bc.AssembledLoadCase) opt.ConstraintState {
	t.Helper()
	const e0 = 68900.0
	simp := cpu.SIMPConfig{YoungsMPa: e0, Poisson: 0.33}
	k0, _ := cpu.ResolveUnitStiffness(simp, grid.PitchMM)
	c0, _ := opt.ResolveSolidConstitutiveTensor(simp)
	s0, _ := opt.BuildCentroidStressMatrix(c0, grid.PitchMM)
	n := grid.ActiveElementCount()
	st := opt.ConstraintState{Grid: grid, K0: k0, S0: s0, Cases: []*bc.AssembledLoadCase{alc}, RhoPhys: make([]float64, n), ModuliMPa: make([]float64, n), DEDPhys: make([]float64, n)}
	for i := range n {
		st.RhoPhys[i] = 0.4 + 0.6*math.Pow(math.Cos(0.37*float64(i)), 2)
		st.ModuliMPa[i], st.DEDPhys[i] = cpu.ModifiedSIMPModulus(st.RhoPhys[i], e0, e0*1e-6, 3)
	}
	u, _, err := cpu.SolveElasticity(grid, k0, st.ModuliMPa, alc.Constraints, alc.TotalForces(grid, st.RhoPhys), cpu.DefaultSolveConfig())
	if err != nil {
		t.Fatalf("SolveElasticity: %v", err)
	}
	st.Disps = [][]float64{u}
	return st
}

func TestGPUStabilityLimitsMatchCPUOracle(t *testing.T) {
	dev, err := gpu.NewDevice(true)
	if err != nil {
		t.Fatalf("NewDevice: %v", err)
	}
	defer func() { _ = dev.Close() }()
	st := eigenTestState(t)
	cfg := solver.DefaultStabilityConfig(2700, 900, 2)
	cfg.Solve.MGLevels = 3
	want := evaluateLimits(t, cfg, st)

	got := evaluateLimits(t, solver.WithVulkanStability(cfg, dev), st)
	for i := range want.Values {
		if diff := math.Abs(got.Values[i] - want.Values[i]); diff > 1e-4 {
			t.Fatalf("constraint %d: GPU %.7f, CPU %.7f (expected difference < 1e-4)", i, got.Values[i], want.Values[i])
		}
		if rel := relL2Error(got.Gradients[i], want.Gradients[i]); rel > 1e-3 {
			t.Fatalf("constraint %d gradient: relative L2 error %.2e (expected < 1e-3)", i, rel)
		}
	}
	if live := dev.LiveVRAMBytes(); live > gpu.MaxStagingRingTotalBytes {
		t.Fatalf("eigen kernel left %d bytes allocated (expected only the staging ring)", live)
	}
	if n := dev.ValidationErrors(); n != 0 {
		t.Fatalf("Khronos validation errors = %d (expected 0)", n)
	}
}

func evaluateLimits(t *testing.T, cfg solver.StabilityConfig, st opt.ConstraintState) opt.ConstraintBatch {
	t.Helper()
	limits, err := solver.NewStabilityConstraints(cfg, st.Grid.PitchMM)
	if err != nil {
		t.Fatalf("NewStabilityConstraints: %v", err)
	}
	batch, err := limits.Evaluate(st)
	if err != nil {
		t.Fatalf("Evaluate: %v", err)
	}
	return batch
}
