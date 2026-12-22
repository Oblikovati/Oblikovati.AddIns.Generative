// SPDX-License-Identifier: Apache-2.0

package voxel

import (
	"testing"

	"oblikovati.org/generative/generative/model"
)

func TestDenseLatticeRoundTripsElementValues(t *testing.T) {
	root := BuildBoxMesh("ROOT", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{4, 8, 8})
	seed := BuildBoxMesh("SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{20, 8, 8})
	grid, err := BuildBrickGridCPU(DomainInput{Meshes: []*WeldedMesh{root, seed}, PitchMM: 2, ExactEnvelope: true})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	lat, err := BuildDenseLattice(grid, 2)
	if err != nil {
		t.Fatalf("BuildDenseLattice: %v", err)
	}
	if lat.Dims != [3]int{14, 8, 8} {
		t.Fatalf("dims = %v (expected 10x4x4 elements plus 2 cells on each side)", lat.Dims)
	}
	vals := make([]float64, grid.ActiveElementCount())
	for i := range vals {
		vals[i] = float64(i + 1)
	}
	for i, v := range lat.Gather(lat.Scatter(vals, -7)) {
		if v != vals[i] {
			t.Fatalf("element %d: %v (expected %v)", i, v, vals[i])
		}
	}
	if got := lat.Scatter(vals, -7)[0]; got != -7 {
		t.Fatalf("padding cell = %v (expected -7)", got)
	}
	if lat.Neighbor(0, 0, -1) != 0 || lat.Neighbor(0, 2, 1) != lat.Index(0, 0, 1) || lat.Coord(lat.Index(3, 4, 5)) != [3]int{3, 4, 5} {
		t.Fatal("neighbor or coordinate mapping is not consistent")
	}
	if _, err := BuildDenseLattice(grid, -1); err == nil {
		t.Fatal("negative padding must be refused")
	}
}
