// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"math"
	"strings"
	"testing"

	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/voxel"
)

// bracketDesign is two pads with bolt holes and a strut between them, as the optimizer
// would leave it: the density is 1 in the strut and 0.02 elsewhere.
func bracketDesign(t *testing.T, strut solidFunc) DesignSolid {
	t.Helper()
	meshes := []*voxel.WeldedMesh{
		voxel.BuildHollowCylinderMesh("LEFT", model.RolePreserve, [3]float64{-14, 0, -4}, 3, 6, 8, 48),
		voxel.BuildBoxMesh("RIGHT", model.RolePreserve, [3]float64{12, -5, -4}, [3]float64{18, 5, 4}),
		voxel.BuildBoxMesh("WALL", model.RoleObstacle, [3]float64{-4, -9, -9}, [3]float64{4, 9, -2.2}),
	}
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{Meshes: meshes, PitchMM: 0.75, PaddingMM: 1.5})
	if err != nil {
		t.Fatal(err)
	}
	rho := make([]float64, grid.ActiveElementCount())
	grid.ForEachSolidVoxel(func(e, x, y, z int, flag voxel.VoxelFlag) {
		p := grid.VoxelCenterMM(x, y, z)
		rho[e] = min(max(0.5-strut(p)/grid.PitchMM, 0.02), 1)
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

func bracketStrut() solidFunc { return rod([3]float64{-7.5, 0, 0}, [3]float64{12.5, 0, 0}, 2.8) }

func TestOrganicSolidOverlapsThePreservesAndClearsTheObstacle(t *testing.T) {
	d := bracketDesign(t, bracketStrut())
	mesh, report, err := d.Extract()
	if err != nil {
		t.Fatal(err)
	}
	if report.RemovedIslands != 0 {
		t.Fatalf("%+v (expected no island)", report)
	}
	pitch, deepest := d.Snapshot.PitchMM, map[string]float64{}
	for _, m := range d.Meshes {
		tree := voxel.BuildBVH(m)
		for _, v := range mesh.Vertices {
			_, phi := tree.ClassifyAndSDF(v, 10)
			deepest[m.BodyKey] = min(deepest[m.BodyKey], phi)
		}
	}
	if deepest["WALL"] < 0 {
		t.Fatalf("the solid is %g mm inside the obstacle (expected 0)", -deepest["WALL"])
	}
	// The tube wall is 3 mm thick, so its deepest point is 1.5 mm from both faces.
	if deepest["LEFT"] > -1.2 || deepest["RIGHT"] > -2*pitch {
		t.Fatalf("overlap %v (expected 2 cells in RIGHT and the middle of the wall in LEFT)", deepest)
	}
}

func TestOrganicSolidStaysBelowTheFreePreserveFaces(t *testing.T) {
	d := bracketDesign(t, union(bracketStrut(), rod([3]float64{12, 0, 3.5}, [3]float64{12, 0, 9}, 4)))
	mesh, _, err := d.Extract()
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range mesh.Vertices {
		if v[0] > 17.9 {
			t.Fatalf("vertex %v reaches the free end face x = 18 (expected an inset)", v)
		}
		if r := math.Hypot(v[0]+14, v[1]); r < 3 && math.Abs(v[2]) < 4 {
			t.Fatalf("vertex %v is in the bolt hole (expected radius >= 3)", v)
		}
	}
}

func TestExtractRemovesIslandsAndRefusesABrokenLoadPath(t *testing.T) {
	d := bracketDesign(t, union(bracketStrut(), ball([3]float64{0, 5.5, 1.5}, 1.6)))
	if _, report, err := d.Extract(); err != nil || report.RemovedIslands != 1 {
		t.Fatalf("%+v, %v (expected 1 island removed)", report, err)
	}
	d = bracketDesign(t, rod([3]float64{-7.5, 0, 0}, [3]float64{2, 0, 0}, 2.8))
	if _, _, err := d.Extract(); err == nil || !strings.Contains(err.Error(), "RIGHT") {
		t.Fatalf("error %v (expected one that names RIGHT)", err)
	}
	if _, _, err := (DesignSolid{Level: 0.4}).Extract(); err == nil {
		t.Fatal("expected an error without a snapshot")
	}
}
