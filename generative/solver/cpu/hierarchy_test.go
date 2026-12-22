// SPDX-License-Identifier: Apache-2.0

package cpu_test

import (
	"math"
	"testing"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

// TestHierarchyEndsAtTheFirstDirectSolve covers the depth rule of #16: a small grid keeps
// four levels, and a grid that is too large for a direct solve at 8h gets a fifth level.
func TestHierarchyEndsAtTheFirstDirectSolve(t *testing.T) {
	for _, c := range []struct {
		size   [3]float64
		levels int
	}{{[3]float64{64, 16, 16}, 4}, {[3]float64{144, 144, 144}, 5}} {
		grid, cset, rhs := clampedBlock(t, c.size)
		moduli := make([]float64, grid.ActiveElementCount())
		for i := range moduli {
			moduli[i] = 70000
		}
		k0, err := cpu.UnitHex8Stiffness(0.3, grid.PitchMM)
		if err != nil {
			t.Fatalf("UnitHex8Stiffness: %v", err)
		}
		ops, err := cpu.BuildHierarchyOperators(grid, k0, moduli, cset, voxel.MultigridLevels)
		if err != nil || len(ops) != c.levels || !ops[len(ops)-1].HasDirectCoarseSolve() {
			t.Fatalf("%v: %d levels, err=%v (expected %d levels with a direct solve)", c.size, len(ops), err, c.levels)
		}
		if c.levels > 4 {
			continue // the GPU tests solve grids of this size
		}
		cfg := cpu.DefaultSolveConfig()
		cfg.MGLevels, cfg.Tol = voxel.MultigridLevels, 1e-6
		u, stats, err := cpu.SolveElasticity(grid, k0, moduli, cset, rhs, cfg)
		if err != nil || stats.Iterations > 40 {
			t.Fatalf("%v: %d iterations, err=%v (expected <= 40)", c.size, stats.Iterations, err)
		}
		if work := dot(u, rhs); work <= 0 || math.IsNaN(work) {
			t.Fatalf("%v: external work %g (expected > 0)", c.size, work)
		}
	}
}

func dot(a, b []float64) float64 {
	var sum float64
	for i := range a {
		sum += a[i] * b[i]
	}
	return sum
}

func clampedBlock(t *testing.T, size [3]float64) (*voxel.BrickGrid, *bc.ConstraintSet, []float64) {
	t.Helper()
	block := voxel.BuildBoxMesh("B", model.RolePreserve, [3]float64{}, size)
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{Meshes: []*voxel.WeldedMesh{block}, PitchMM: 2, ExactEnvelope: true})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	alc, err := bc.AssembleLoadCase(grid, map[string]*voxel.WeldedMesh{"B": block}, model.LoadCase{
		ID:          "LC",
		Constraints: []model.StructuralConstraint{{ID: "C", Kind: model.ConstraintFixed, BodyID: "B", FaceKey: "F_XMIN"}},
		Loads:       []model.StructuralLoad{{ID: "F", Kind: model.LoadForce, BodyID: "B", FaceKey: "F_XMAX", Magnitude: 1000, Direction: types.Vector{Z: -1}}},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase: %v", err)
	}
	return grid, alc.Constraints, alc.StaticForcesN
}
