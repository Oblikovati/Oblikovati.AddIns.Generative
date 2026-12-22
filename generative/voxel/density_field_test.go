// SPDX-License-Identifier: Apache-2.0

package voxel_test

import (
	"math"
	"testing"

	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/voxel"
)

func bandDomain(pitch float64) voxel.DomainInput {
	pad := voxel.BuildBoxMesh("PAD", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{4, 16, 16})
	seed := voxel.BuildBoxMesh("SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{32, 16, 16})
	return voxel.DomainInput{Meshes: []*voxel.WeldedMesh{pad, seed}, PitchMM: pitch, ExactEnvelope: true}
}

func mustGrid(t *testing.T, in voxel.DomainInput) *voxel.BrickGrid {
	t.Helper()
	grid, err := voxel.BuildBrickGridCPU(in)
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	return grid
}

func elementValues(grid *voxel.BrickGrid, f func(p [3]float64) float64) []float64 {
	out := make([]float64, grid.ActiveElementCount())
	grid.ForEachSolidVoxel(func(e, x, y, z int, _ voxel.VoxelFlag) { out[e] = f(grid.VoxelCenterMM(x, y, z)) })
	return out
}

func TestDensityFieldProlongsLinearFieldsExactly(t *testing.T) {
	coarse, fine := mustGrid(t, bandDomain(2)), mustGrid(t, bandDomain(1))
	linear := func(p [3]float64) float64 { return 0.1 + 0.01*p[0] + 0.02*p[1] + 0.005*p[2] }
	field, err := voxel.NewDensityField(coarse, elementValues(coarse, linear))
	if err != nil {
		t.Fatalf("NewDensityField: %v", err)
	}
	for e, got := range field.Prolong(fine) {
		p := [3]float64{}
		fine.ForEachSolidVoxel(func(i, x, y, z int, _ voxel.VoxelFlag) {
			if i == e {
				p = fine.VoxelCenterMM(x, y, z)
			}
		})
		if p[0] < 1 || p[0] > 31 || p[1] < 1 || p[1] > 15 || p[2] < 1 || p[2] > 15 {
			continue // the outer half cell is extrapolated as a constant
		}
		if math.Abs(got-linear(p)) > 1e-12 {
			t.Fatalf("density at %v = %g (expected %g)", p, got, linear(p))
		}
		if e > 400 {
			break
		}
	}
}

func TestDensityFieldKeepsWallsSolidAndSpaceEmpty(t *testing.T) {
	grid := mustGrid(t, bandDomain(2))
	field, _ := voxel.NewDensityField(grid, elementValues(grid, func([3]float64) float64 { return 1 }))
	if got := field.At([3]float64{31.9, 15.9, 0.1}); math.Abs(got-1) > 1e-12 {
		t.Fatalf("density at the wall = %g (expected 1)", got)
	}
	if got := field.At([3]float64{90, 8, 8}); got != 0 {
		t.Fatalf("density outside the design space = %g (expected 0)", got)
	}
	if _, err := voxel.NewDensityField(grid, []float64{1}); err == nil {
		t.Fatal("accepted 1 density (expected an error)")
	}
}

func TestBandRemovesDistantDesignVoxelsAndKeepsPreserve(t *testing.T) {
	coarse := mustGrid(t, bandDomain(2))
	field, _ := voxel.NewDensityField(coarse, elementValues(coarse, func(p [3]float64) float64 {
		if p[0] > 24 && p[2] < 2 {
			return 1
		}
		return 0
	}))
	in := bandDomain(1)
	in.Keep = field.Band(0.1, 2)
	full, banded := mustGrid(t, bandDomain(1)), mustGrid(t, in)
	if n := banded.ActiveElementCount(); n == 0 || n > full.ActiveElementCount()/2 {
		t.Fatalf("band has %d of %d elements (expected less than half)", n, full.ActiveElementCount())
	}
	for _, c := range []struct {
		x, z int
		want voxel.VoxelFlag
	}{{1, 15, voxel.FlagPreserve}, {30, 1, voxel.FlagStartingShape}, {20, 1, voxel.FlagStartingShape}, {30, 5, voxel.FlagStartingShape}, {30, 7, voxel.FlagVoid}, {12, 1, voxel.FlagVoid}} {
		if got := banded.VoxelFlagAt(c.x, 8, c.z); got != c.want {
			t.Fatalf("voxel (%d, 8, %d) = %d (expected %d)", c.x, c.z, got, c.want)
		}
	}
}

func TestTrilinearCornerReproducesThePoint(t *testing.T) {
	base, frac := [3]int{2, -1, 5}, [3]float64{0.5, 0, 0.25}
	var sum float64
	var mean [3]float64
	for c := range 8 {
		at, w := voxel.TrilinearCorner(c, base, frac)
		sum += w
		for d := range 3 {
			mean[d] += w * float64(at[d])
		}
	}
	if want := [3]float64{2.5, -1, 5.25}; sum != 1 || mean != want {
		t.Fatalf("weights %g, mean corner %v (expected 1 and %v)", sum, mean, want)
	}
}
