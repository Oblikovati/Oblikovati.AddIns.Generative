// SPDX-License-Identifier: Apache-2.0

package voxel

import (
	"testing"

	"oblikovati.org/generative/generative/model"
)

func snapshotGrid(t *testing.T) *BrickGrid {
	t.Helper()
	grid, err := BuildBrickGridCPU(DomainInput{
		Meshes: []*WeldedMesh{BuildBoxMesh("P", model.RolePreserve, [3]float64{}, [3]float64{4, 4, 4})}, PitchMM: 1, PaddingMM: 2,
	})
	if err != nil {
		t.Fatal(err)
	}
	return grid
}

func TestDesignSnapshotKeepsDensitiesAndFlagsPerCell(t *testing.T) {
	grid := snapshotGrid(t)
	rho := make([]float64, grid.ActiveElementCount())
	for i := range rho {
		rho[i] = float64(i%7) / 7
	}
	snap, err := NewDesignSnapshot(grid, rho)
	if err != nil {
		t.Fatal(err)
	}
	lat, err := BuildDenseLattice(grid, 0)
	if err != nil {
		t.Fatal(err)
	}
	for e, cell := range lat.CellOf {
		if snap.Rho[cell] != float32(rho[e]) || snap.Flags[cell] != lat.Flags[cell] {
			t.Fatalf("cell %d: rho %g flag %d (expected %g, %d)", cell, snap.Rho[cell], snap.Flags[cell], rho[e], lat.Flags[cell])
		}
	}
}

func TestDesignSnapshotRejectsAWrongDensityCount(t *testing.T) {
	if _, err := NewDesignSnapshot(snapshotGrid(t), []float64{1}); err == nil {
		t.Fatal("expected an error for 1 density")
	}
}
