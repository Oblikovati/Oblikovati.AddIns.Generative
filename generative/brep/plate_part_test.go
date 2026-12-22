// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"math"
	"strings"
	"testing"

	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/voxel"
)

// linkDesign is a cut plate along z, 6 mm thick, between two bushings. The web has the given
// profile, with a round window in it.
func linkDesign(t *testing.T, web func(x, y float64) float64) DesignSolid {
	t.Helper()
	meshes := []*voxel.WeldedMesh{
		voxel.BuildHollowCylinderMesh("LEFT", model.RolePreserve, [3]float64{-20, 0, 1}, 3, 6, 6, 64),
		voxel.BuildHollowCylinderMesh("RIGHT", model.RolePreserve, [3]float64{20, 0, 1}, 3, 6, 6, 64),
		voxel.BuildBoxMesh("SPACE", model.RoleStartingShape, [3]float64{-26, -10, 1}, [3]float64{26, 10, 7}),
	}
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{Meshes: meshes, PitchMM: 1, PaddingMM: 2})
	if err != nil {
		t.Fatal(err)
	}
	rho := make([]float64, grid.ActiveElementCount())
	grid.ForEachSolidVoxel(func(e, x, y, z int, flag voxel.VoxelFlag) {
		p := grid.VoxelCenterMM(x, y, z)
		rho[e] = min(max(0.5-web(p[0], p[1])/grid.PitchMM, 0.02), 1)
		if flag == voxel.FlagPreserve {
			rho[e] = 1
		}
	})
	snap, err := voxel.NewDesignSnapshot(grid, rho)
	if err != nil {
		t.Fatal(err)
	}
	return DesignSolid{Snapshot: snap, Level: 0.45, Meshes: meshes, ClearanceMM: 0.05}
}

func webWithWindow(x, y float64) float64 {
	bar := math.Max(math.Abs(x)-17, math.Abs(y)-7)
	return math.Max(bar, 4-math.Hypot(x, y))
}

func TestExtractPlateFindsTheWebAndTheWindow(t *testing.T) {
	plate, err := linkDesign(t, webWithWindow).ExtractPlate(2)
	if err != nil {
		t.Fatal(err)
	}
	if plate.LoMM != 1 || plate.HiMM != 7 {
		t.Fatalf("faces at %g and %g (expected 1 and 7, the ends of the bushings)", plate.LoMM, plate.HiMM)
	}
	if len(plate.Regions) != 1 || len(plate.Regions[0].Holes) != 1 || plate.DeviationMM > 0.35 {
		t.Fatalf("plate %+v (expected one region with one hole, deviation <= 0.35)", plate)
	}
	if h := plate.Regions[0].Holes[0]; math.Abs(h.RadiusMM-4) > 0.3 || norm2(h.Center) > 0.2 {
		t.Fatalf("hole %+v (expected a circle with radius 4 at the origin)", h)
	}
	checkJoints(t, plate.Regions[0].Outer)
	if a := plate.Regions[0].AreaMM2(); math.Abs(a-(34*14-math.Pi*16)) > 60 {
		t.Fatalf("area %g mm² (expected about %g)", a, 34*14-math.Pi*16)
	}
}

// A spur at one bushing carries no load, but would need its own sketch and body.
func TestDeadEndsAreRemovedAndReported(t *testing.T) {
	spur := func(x, y float64) float64 { return math.Max(math.Abs(x-24.5)-1.5, math.Abs(y)-4) }
	d := linkDesign(t, func(x, y float64) float64 { return math.Min(webWithWindow(x, y), spur(x, y)) })
	_, report, err := d.Extract()
	if err != nil || report.RemovedDeadEnds != 1 {
		t.Fatalf("report %+v, err %v (expected one dead end)", report, err)
	}
	plate, err := d.ExtractPlate(2)
	if err != nil || len(plate.Regions) != 1 {
		t.Fatalf("plate %+v, err %v (expected only the web)", plate, err)
	}
}

func TestExtractPlateRefusesAPartInPieces(t *testing.T) {
	split := func(x, y float64) float64 { return math.Max(webWithWindow(x, y), 3-math.Abs(x)) }
	if _, err := linkDesign(t, split).ExtractPlate(2); err == nil || !strings.Contains(err.Error(), "RIGHT") {
		t.Fatalf("error %v (expected the Preserve without a connection)", err)
	}
	if _, err := linkDesign(t, webWithWindow).ExtractPlate(3); err == nil {
		t.Fatal("accepted axis 3 (expected an error)")
	}
	if _, err := (DesignSolid{}).ExtractPlate(2); err == nil {
		t.Fatal("accepted an empty design (expected an error)")
	}
}
