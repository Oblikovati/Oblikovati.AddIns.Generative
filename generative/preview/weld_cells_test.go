// SPDX-License-Identifier: Apache-2.0

package preview_test

import (
	"math"
	"testing"

	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/preview"
	"oblikovati.org/generative/generative/voxel"
)

func enclosedCM3(mesh preview.Mesh) float64 {
	at := func(i int) [3]float64 {
		v := 3 * mesh.Indices[i]
		return [3]float64{mesh.CoordsCM[v], mesh.CoordsCM[v+1], mesh.CoordsCM[v+2]}
	}
	sum := 0.0
	for i := 0; i+2 < len(mesh.Indices); i += 3 {
		sum += voxel.Dot3(at(i), voxel.Cross3Vec(at(i+1), at(i+2))) / 6
	}
	return sum
}

func TestWeldCellsKeepsTheShapeWithFewerTriangles(t *testing.T) {
	box := voxel.BuildBoxMesh("B", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{40, 40, 40})
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{Meshes: []*voxel.WeldedMesh{box}, PitchMM: 1})
	if err != nil {
		t.Fatal(err)
	}
	rho := make([]float64, grid.ActiveElementCount())
	grid.ForEachSolidVoxel(func(e, x, y, z int, _ voxel.VoxelFlag) {
		p := grid.VoxelCenterMM(x, y, z)
		r := math.Hypot(math.Hypot(p[0]-20, p[1]-20), p[2]-20)
		rho[e] = min(max(15.5-r, 0), 1) // a sphere with a radius of 15 mm
	})
	full := preview.SurfaceOfDensity(grid, rho, 0.5)
	welded := preview.WeldCells(full, grid.OriginMM, grid.PitchMM)
	if 3*len(welded.Indices) > len(full.Indices) {
		t.Errorf("%d of %d triangles remain (expected less than a third)", len(welded.Indices)/3, len(full.Indices)/3)
	}
	if want := enclosedCM3(full); math.Abs(enclosedCM3(welded)-want) > 0.02*want {
		t.Errorf("volume %.3f cm³ (expected %.3f)", enclosedCM3(welded), want)
	}
	edges := map[[2]int]int{}
	for i := 0; i+2 < len(welded.Indices); i += 3 {
		tri := welded.Indices[i : i+3]
		for k := range 3 {
			edges[[2]int{tri[k], tri[(k+1)%3]}]++
		}
	}
	for e, n := range edges {
		if edges[[2]int{e[1], e[0]}] != n {
			t.Fatalf("edge %v is open", e)
		}
	}
}
