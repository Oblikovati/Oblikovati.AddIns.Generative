// SPDX-License-Identifier: Apache-2.0

package outcome_test

import (
	"math"
	"testing"

	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/outcome"
	"oblikovati.org/generative/generative/preview"
	"oblikovati.org/generative/generative/voxel"
)

func blockGrid(t *testing.T) *voxel.BrickGrid {
	t.Helper()
	seed := voxel.BuildBoxMesh("SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{16, 8, 8})
	keep := voxel.BuildBoxMesh("KEEP", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{4, 8, 8})
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{Meshes: []*voxel.WeldedMesh{seed, keep}, PitchMM: 1})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	return grid
}

// linearAnalysis has a stress of 10 x and a displacement of 0.1 x at every point.
func linearAnalysis(grid *voxel.BrickGrid) *opt.DesignAnalysis {
	stress, u := make([]float64, grid.ActiveElementCount()), make([]float64, 3*len(grid.NodeCoords))
	grid.ForEachSolidVoxel(func(e, x, y, z int, _ voxel.VoxelFlag) { stress[e] = 10 * grid.VoxelCenterMM(x, y, z)[0] })
	for n, p := range grid.NodeCoords {
		u[3*n+1] = -0.1 * p[0]
	}
	return &opt.DesignAnalysis{ElemStressMPa: [][]float64{stress}, Displacements: [][]float64{u}}
}

func TestProjectFieldsReproducesLinearFieldsAndRoles(t *testing.T) {
	grid := blockGrid(t)
	rho := make([]float64, grid.ActiveElementCount())
	for i := range rho {
		rho[i] = 1
	}
	surface := preview.SurfaceOfDensity(grid, rho, 0.45)
	f, err := outcome.ProjectFields(grid, rho, linearAnalysis(grid), surface)
	if err != nil {
		t.Fatalf("ProjectFields: %v", err)
	}
	for v := range f.Role {
		x := surface.CoordsCM[3*v] * voxel.CMToMM
		if got := float64(f.DisplacementMM[0][v]); math.Abs(got-0.1*math.Min(math.Max(x, 0), 16)) > 1e-3 {
			t.Fatalf("displacement %g at x=%g (expected 0.1 x)", got, x)
		}
		if got := float64(f.StressMPa[0][v]); x > 1 && x < 15 && math.Abs(got-10*x) > 1e-2 {
			t.Fatalf("stress %g at x=%g (expected 10 x)", got, x)
		}
		if want := float32(1); x < 3 && f.Role[v] != want || x > 5 && f.Role[v] != 0 {
			t.Fatalf("role %g at x=%g (expected Preserve below 4 mm)", f.Role[v], x)
		}
	}
	if _, err := outcome.ProjectFields(grid, rho[1:], linearAnalysis(grid), surface); err == nil {
		t.Fatal("accepted a wrong density count (expected an error)")
	}
}

func TestEnvelopeTakesTheWorstLoadCaseOrOneCase(t *testing.T) {
	rows := [][]float32{{1, 5}, {3, 2}}
	if e := outcome.Envelope(rows, -1); e[0] != 3 || e[1] != 5 {
		t.Fatalf("envelope %v (expected [3 5])", e)
	}
	if e := outcome.Envelope(rows, 1); e[0] != 3 || e[1] != 2 {
		t.Fatalf("load case 1 %v (expected [3 2])", e)
	}
	if rows[0][0] != 1 || outcome.Envelope(nil, -1) != nil {
		t.Fatal("Envelope must not change its input and must accept no load cases")
	}
}

func TestThumbnailShowsThePartInTheMiddle(t *testing.T) {
	grid := blockGrid(t)
	rho := make([]float64, grid.ActiveElementCount())
	for i := range rho {
		rho[i] = 1
	}
	thumb := outcome.RenderThumbnail(preview.SurfaceOfDensity(grid, rho, 0.45), 64, 48)
	covered := 0
	for _, s := range thumb.Shade {
		if s > 0 {
			covered++
		}
	}
	if center := thumb.Shade[24*64+32]; center <= 0.25 || thumb.Shade[0] != 0 || covered < 64*48/4 {
		t.Fatalf("center %g, corner %g, %d pixels (expected a lit part on an empty background)", center, thumb.Shade[0], covered)
	}
	img := thumb.Image()
	if _, _, _, a := img.At(0, 0).RGBA(); a != 0 || img.Bounds().Dx() != 64 {
		t.Fatalf("background alpha %d, width %d (expected 0 and 64)", a, img.Bounds().Dx())
	}
	if empty := outcome.RenderThumbnail(preview.Mesh{}, 4, 4); len(empty.Shade) != 16 {
		t.Fatalf("%d pixels for an empty mesh (expected 16)", len(empty.Shade))
	}
}
