// SPDX-License-Identifier: Apache-2.0

package mfg_test

import (
	"math"
	"math/rand"
	"testing"

	"oblikovati.org/generative/generative/mfg"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

// blockGrid is a solid block with a Preserve pad at the bottom corner and an Obstacle slot.
func blockGrid(t *testing.T, size [3]float64) *voxel.BrickGrid {
	t.Helper()
	pad := voxel.BuildBoxMesh("PAD", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{3, 3, 2})
	slot := voxel.BuildBoxMesh("SLOT", model.RoleObstacle, [3]float64{size[0] - 3, 0, 2}, [3]float64{size[0], 3, 4})
	seed := voxel.BuildBoxMesh("SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, size)
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{Meshes: []*voxel.WeldedMesh{pad, slot, seed}, PitchMM: 1, ExactEnvelope: true})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	return grid
}

func randomDensity(grid *voxel.BrickGrid, seed int64) []float64 {
	rng := rand.New(rand.NewSource(seed))
	rho := make([]float64, grid.ActiveElementCount())
	for i := range rho {
		rho[i] = 0.02 + 0.96*rng.Float64()
	}
	return rho
}

// densityWhere is 1 in the elements whose centre satisfies solid.
func densityWhere(grid *voxel.BrickGrid, solid func(p [3]float64) bool) []float64 {
	rho := make([]float64, grid.ActiveElementCount())
	grid.ForEachSolidVoxel(func(e, x, y, z int, flag voxel.VoxelFlag) {
		if solid(grid.VoxelCenterMM(x, y, z)) || flag == voxel.FlagPreserve {
			rho[e] = 1
		}
	})
	return rho
}

func assertAdjoint(t *testing.T, name string, stage mfg.Stage, rho []float64, beta float64) {
	t.Helper()
	relErr, err := mfg.CheckDerivative(stage, rho, beta, 6, rand.New(rand.NewSource(7)))
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	if relErr > 1e-5 {
		t.Fatalf("%s: finite difference vs adjoint relative error %.2e (expected < 1e-5)", name, relErr)
	}
	t.Logf("%s: relative error %.2e", name, relErr)
}

func TestAdditiveAdjointMatchesFiniteDifferenceInAllDirections(t *testing.T) {
	grid := blockGrid(t, [3]float64{9, 8, 10})
	for axis := range 3 {
		for _, sign := range []int{1, -1} {
			for _, deg := range []float64{25, 45, 75} {
				stage, err := mfg.NewAdditiveStage(grid, mfg.AdditiveSetup{Axis: axis, Sign: sign, OverhangDeg: deg})
				if err != nil {
					t.Fatalf("NewAdditiveStage: %v", err)
				}
				assertAdjoint(t, "additive", stage, randomDensity(grid, int64(axis)), 0)
			}
		}
	}
}

func TestLengthScaleAndChainAdjointMatchFiniteDifference(t *testing.T) {
	grid := blockGrid(t, [3]float64{9, 8, 10})
	scale, err := mfg.NewLengthScaleStage(grid, 2.5, mfg.OpenCloseEtas)
	if err != nil {
		t.Fatalf("NewLengthScaleStage: %v", err)
	}
	assertAdjoint(t, "length scale", scale, randomDensity(grid, 3), 3)
	additive, _ := mfg.NewAdditiveStage(grid, mfg.AdditiveSetup{Axis: 2, Sign: 1, OverhangDeg: 45})
	chain := mfg.NewProjector(cpu.ActivePreserveFlags(grid), scale, additive)
	design, weights := randomDensity(grid, 4), randomDensity(grid, 5)
	if _, _, err := chain.Forward(design, 2, 0.5); err != nil {
		t.Fatalf("Forward: %v", err)
	}
	grad, err := chain.Backward(weights, 2, 0.5)
	if err != nil {
		t.Fatalf("Backward: %v", err)
	}
	const h = 1e-6
	for _, e := range []int{100, 333, 512} {
		value := func(step float64) (sum float64) {
			moved := append([]float64(nil), design...)
			moved[e] += step
			_, rho, _ := chain.Forward(moved, 2, 0.5)
			for i, w := range weights {
				sum += w * rho[i]
			}
			return sum
		}
		if fd := (value(h) - value(-h)) / (2 * h); math.Abs(fd-grad[e]) > 1e-5*math.Max(math.Abs(fd), 1e-2) {
			t.Fatalf("element %d: finite difference %.8f, adjoint %.8f (expected agreement to 1e-5)", e, fd, grad[e])
		}
	}
}

func TestAdditiveRemovesUnsupportedLedgeAndKeepsConeAtTheLimit(t *testing.T) {
	grid := blockGrid(t, [3]float64{20, 9, 14})
	for _, deg := range []float64{30, 45, 60} {
		setup := mfg.AdditiveSetup{Axis: 2, Sign: 1, OverhangDeg: deg}
		stage, _ := mfg.NewAdditiveStage(grid, setup)
		// a T profile: a post at x = 6..8 that carries a flat roof at z >= 10
		tee := densityWhere(grid, func(p [3]float64) bool { return (p[0] > 6 && p[0] < 9) || p[2] > 10 })
		if rep, _ := mfg.AuditOverhang(grid, tee, setup); rep.Design == 0 {
			t.Fatalf("%g deg: the audit finds no unsupported cell in a T profile (expected > 0)", deg)
		}
		printed, err := stage.Forward(tee, 0)
		if err != nil {
			t.Fatalf("Forward: %v", err)
		}
		if rep, _ := mfg.AuditOverhang(grid, printed, setup); rep.Design != 0 {
			t.Fatalf("%g deg: %d unsupported cells after the filter (expected 0)", deg, rep.Design)
		}
		again, _ := stage.Forward(printed, 0)
		var before, change float64
		for i, r := range printed {
			before += r
			change += math.Abs(again[i] - r)
		}
		if change > 0.02*before {
			t.Fatalf("%g deg: a printable part changes by %.2f of %.2f cells (expected < 2%%)", deg, change, before)
		}
	}
}

func TestLengthScaleRemovesThinRibAndKeepsThickRib(t *testing.T) {
	grid := blockGrid(t, [3]float64{24, 12, 12})
	stage, _ := mfg.NewLengthScaleStage(grid, 4, mfg.OpenCloseEtas)
	at := func(rho []float64, x float64) float64 {
		var out float64
		grid.ForEachSolidVoxel(func(e, i, j, k int, _ voxel.VoxelFlag) {
			if p := grid.VoxelCenterMM(i, j, k); p == [3]float64{x, 6.5, 6.5} {
				out = rho[e]
			}
		})
		return out
	}
	ribs := densityWhere(grid, func(p [3]float64) bool { return (p[0] > 5 && p[0] < 7) || (p[0] > 13 && p[0] < 19) })
	out, err := stage.Forward(ribs, 64)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	if thin, thick := at(out, 6.5), at(out, 15.5); thin > 0.05 || thick < 0.95 {
		t.Fatalf("2 mm rib = %.3f, 6 mm rib = %.3f with a 4 mm limit (expected 0 and 1)", thin, thick)
	}
}

func TestConstructorsRejectInvalidInput(t *testing.T) {
	grid := blockGrid(t, [3]float64{8, 8, 8})
	for _, setup := range []mfg.AdditiveSetup{{Axis: 3, Sign: 1, OverhangDeg: 45}, {Axis: 0, Sign: 0, OverhangDeg: 45}, {Axis: 0, Sign: 1, OverhangDeg: 80}} {
		if _, err := mfg.NewAdditiveStage(grid, setup); err == nil {
			t.Fatalf("accepted %+v (expected an error)", setup)
		}
		if _, err := mfg.AuditOverhang(grid, nil, setup); err == nil {
			t.Fatalf("audit accepted %+v (expected an error)", setup)
		}
	}
	if _, err := mfg.NewLengthScaleStage(grid, 0, mfg.OpenCloseEtas); err == nil {
		t.Fatal("accepted thickness 0 (expected an error)")
	}
	stage, _ := mfg.NewAdditiveStage(grid, mfg.AdditiveSetup{Axis: 2, Sign: 1, OverhangDeg: 45})
	if _, err := stage.Backward(randomDensity(grid, 1)); err == nil {
		t.Fatal("Backward before Forward succeeded (expected an error)")
	}
	chain := mfg.NewProjector(cpu.ActivePreserveFlags(grid), stage)
	if _, _, err := chain.Forward([]float64{1}, 1, 0.5); err == nil {
		t.Fatal("accepted 1 design value (expected an error)")
	}
}
