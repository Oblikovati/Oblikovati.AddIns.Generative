// SPDX-License-Identifier: Apache-2.0

package mfg_test

import (
	"math"
	"testing"

	"oblikovati.org/generative/generative/mfg"
	"oblikovati.org/generative/generative/voxel"
)

var (
	fromTop    = [3]float64{0, 0, 1}
	fromBottom = [3]float64{0, 0, -1}
)

func millingStage(t *testing.T, grid *voxel.BrickGrid, setup mfg.MillingSetup) *mfg.MillingStage {
	t.Helper()
	stage, err := mfg.NewMillingStage(grid, setup)
	if err != nil {
		t.Fatalf("NewMillingStage: %v", err)
	}
	return stage
}

func forward(t *testing.T, stage mfg.Stage, rho []float64) []float64 {
	t.Helper()
	out, err := stage.Forward(rho, 1)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	return out
}

// densityAt reads the element at a cell centre.
func densityAt(t *testing.T, grid *voxel.BrickGrid, rho []float64, at [3]float64) float64 {
	t.Helper()
	found := math.NaN()
	grid.ForEachSolidVoxel(func(e, x, y, z int, _ voxel.VoxelFlag) {
		if voxel.Norm3(voxel.Sub3(grid.VoxelCenterMM(x, y, z), at)) < 0.1 {
			found = rho[e]
		}
	})
	if math.IsNaN(found) {
		t.Fatalf("no element at %v", at)
	}
	return found
}

func TestSubtractiveAdjointsMatchFiniteDifference(t *testing.T) {
	grid := blockGrid(t, [3]float64{9, 8, 10})
	head := mfg.MillingSetup{Directions: [][3]float64{fromTop, {-1, 0, 0}}, ToolDiameterMM: 3, ShoulderMM: 4, HeadDiameterMM: 5}
	terraces := mfg.MillingSetup{Directions: [][3]float64{fromTop, fromBottom}, ToolDiameterMM: 3, TerraceMM: 3}
	five := mfg.MillingSetup{Directions: mfg.HemisphereDirections(fromTop, 55, 1), ToolDiameterMM: 3, ShoulderMM: 4, HeadDiameterMM: 5}
	tie, err := mfg.NewColumnTieStage(grid, 2)
	if err != nil {
		t.Fatalf("NewColumnTieStage: %v", err)
	}
	casting, err := mfg.NewCastingStage(grid, mfg.CastingSetup{Axis: 2, DraftDeg: 10})
	if err != nil {
		t.Fatalf("NewCastingStage: %v", err)
	}
	stages := map[string]mfg.Stage{
		"3-axis": millingStage(t, grid, head), "2.5-axis": millingStage(t, grid, terraces), "5-axis": millingStage(t, grid, five),
		"2-axis cutting": tie, "die casting": casting,
	}
	for name, stage := range stages {
		assertAdjoint(t, name, stage, randomDensity(grid, 9), 1)
	}
}

func TestMillingFillsHiddenVoidAndKeepsOpenPocket(t *testing.T) {
	grid := blockGrid(t, [3]float64{24, 11, 14})
	// an open pocket at x = 5..10, a closed cavity at x = 15..20
	rho := densityWhere(grid, func(p [3]float64) bool {
		pocket := p[0] > 5 && p[0] < 10 && p[1] > 3 && p[1] < 8 && p[2] > 5
		cavity := p[0] > 15 && p[0] < 20 && p[1] > 3 && p[1] < 8 && p[2] > 5 && p[2] < 10
		return !pocket && !cavity
	})
	setup := mfg.MillingSetup{Directions: [][3]float64{fromTop}, ToolDiameterMM: 3}
	if n, _ := mfg.UnreachableVoids(grid, rho, setup.Directions); n == 0 {
		t.Fatal("the audit does not see the closed cavity (expected > 0)")
	}
	out := forward(t, millingStage(t, grid, setup), rho)
	if n, _ := mfg.UnreachableVoids(grid, out, setup.Directions); n != 0 {
		t.Fatalf("%d unreachable void cells after the filter (expected 0)", n)
	}
	pocket, cavity := densityAt(t, grid, out, [3]float64{7.5, 5.5, 6.5}), densityAt(t, grid, out, [3]float64{17.5, 5.5, 7.5})
	if pocket > 0.05 || cavity < 0.95 {
		t.Fatalf("pocket = %.3f, cavity = %.3f (expected 0 and 1)", pocket, cavity)
	}
}

func TestMillingClosesPocketNarrowerThanToolOrDeeperThanShoulder(t *testing.T) {
	grid := blockGrid(t, [3]float64{24, 11, 14})
	pocket := densityWhere(grid, func(p [3]float64) bool { return !(p[0] > 8 && p[0] < 13 && p[1] > 3 && p[1] < 8 && p[2] > 2) })
	bottom, upper := [3]float64{10.5, 5.5, 2.5}, [3]float64{10.5, 5.5, 11.5}
	cases := []struct {
		name          string
		setup         mfg.MillingSetup
		bottom, upper float64
	}{
		{"tool fits", mfg.MillingSetup{ToolDiameterMM: 5}, 0, 0},
		{"tool too wide", mfg.MillingSetup{ToolDiameterMM: 7}, 1, 1},
		{"head collides", mfg.MillingSetup{ToolDiameterMM: 5, ShoulderMM: 6, HeadDiameterMM: 9}, 1, 0},
	}
	for _, c := range cases {
		c.setup.Directions = [][3]float64{fromTop}
		out := forward(t, millingStage(t, grid, c.setup), pocket)
		low, high := densityAt(t, grid, out, bottom), densityAt(t, grid, out, upper)
		if math.Abs(low-c.bottom) > 0.05 || math.Abs(high-c.upper) > 0.05 {
			t.Fatalf("%s: floor %.3f, top %.3f (expected %g and %g)", c.name, low, high, c.bottom, c.upper)
		}
	}
}

func TestTwoAndAHalfAxisMillingMakesFlatTerraces(t *testing.T) {
	grid := blockGrid(t, [3]float64{24, 11, 12})
	ramp := densityWhere(grid, func(p [3]float64) bool { return p[2] < 2+0.4*p[0] })
	setup := mfg.MillingSetup{Directions: [][3]float64{fromTop}, ToolDiameterMM: 3, TerraceMM: 4}
	out := forward(t, millingStage(t, grid, setup), ramp)
	heights := map[int]bool{}
	for x := 4.5; x < 20; x++ {
		h := 0
		for z := 0.5; z < 12; z++ {
			if densityAt(t, grid, out, [3]float64{x, 6.5, z}) >= 0.5 {
				h++
			}
		}
		heights[h] = true
		if h%4 != 0 {
			t.Fatalf("floor at x=%.1f is %d mm high (expected a multiple of 4 mm)", x, h)
		}
	}
	if len(heights) < 2 {
		t.Fatalf("terrace heights = %v (expected at least two levels)", heights)
	}
}

func TestFiveAxisReachesUndercutThatThreeAxisFills(t *testing.T) {
	grid := blockGrid(t, [3]float64{28, 11, 14})
	// a roof at z > 10 covers x < 14; the space below is open toward +x
	rho := densityWhere(grid, func(p [3]float64) bool { return p[2] < 3 || (p[2] > 11 && p[0] < 14) || p[0] < 7 })
	below := [3]float64{12.5, 5.5, 5.5}
	three := forward(t, millingStage(t, grid, mfg.MillingSetup{Directions: [][3]float64{fromTop}, ToolDiameterMM: 3}), rho)
	five := forward(t, millingStage(t, grid, mfg.MillingSetup{Directions: mfg.HemisphereDirections(fromTop, 80, 2), ToolDiameterMM: 3}), rho)
	if a, b := densityAt(t, grid, three, below), densityAt(t, grid, five, below); a < 0.95 || b > 0.05 {
		t.Fatalf("undercut: 3-axis %.3f, 5-axis %.3f (expected 1 and 0)", a, b)
	}
}

func TestColumnTieMakesConstantProfile(t *testing.T) {
	grid := blockGrid(t, [3]float64{12, 10, 8})
	columns, err := mfg.NewCutColumns(grid, 2)
	if err != nil {
		t.Fatalf("NewCutColumns: %v", err)
	}
	stage, _ := mfg.NewColumnTieStage(grid, 2)
	out := forward(t, stage, randomDensity(grid, 2))
	first := map[int32]float64{}
	for e, p := range columns.ColumnOf {
		if v, seen := first[p]; seen && v != out[e] {
			t.Fatalf("column %d has densities %g and %g (expected one value)", p, v, out[e])
		}
		first[p] = out[e]
	}
	if pad, slot := densityAt(t, grid, out, [3]float64{1.5, 1.5, 6.5}), densityAt(t, grid, out, [3]float64{10.5, 1.5, 6.5}); pad != 1 || slot != 0 {
		t.Fatalf("above Preserve %g, above Obstacle %g (expected 1 and 0)", pad, slot)
	}
	if columns.Conflicts != 0 {
		t.Fatalf("conflicts = %d (expected 0)", columns.Conflicts)
	}
}

func TestCastingOpensWithoutUndercuts(t *testing.T) {
	grid := blockGrid(t, [3]float64{26, 14, 22})
	// a sphere with an inner cavity and a side hole: both lock the dies
	rho := densityWhere(grid, func(p [3]float64) bool {
		r := voxel.Norm3(voxel.Sub3(p, [3]float64{13, 7, 11}))
		return r < 9 && r > 4 && !(math.Abs(p[2]-11) < 2 && p[0] > 13)
	})
	for _, deg := range []float64{1, 5, 10} {
		setup := mfg.CastingSetup{Axis: 2, DraftDeg: deg}
		stage, err := mfg.NewCastingStage(grid, setup)
		if err != nil {
			t.Fatalf("NewCastingStage: %v", err)
		}
		out := forward(t, stage, rho)
		before, _ := mfg.AuditDieLock(grid, rho, setup, stage.Parting())
		after, err := mfg.AuditDieLock(grid, out, setup, stage.Parting())
		if err != nil {
			t.Fatalf("AuditDieLock: %v", err)
		}
		if before.Trapped == 0 || after != (mfg.DieLockReport{}) {
			t.Fatalf("%g deg: before %+v, after %+v (expected trapped cells before and none after)", deg, before, after)
		}
	}
}
