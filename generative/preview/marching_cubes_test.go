// SPDX-License-Identifier: Apache-2.0

package preview_test

import (
	"math"
	"testing"

	"oblikovati.org/generative/generative/preview"
	"oblikovati.org/generative/generative/voxel"
)

// TestIsoSurfaceIsClosedAndFacesOutward uses a block that fills the complete lattice. This
// is the usual case for a design space, and the surface had holes there before #16.
func TestIsoSurfaceIsClosedAndFacesOutward(t *testing.T) {
	dims, pitch := [3]int{12, 8, 6}, 2.0
	cells := make([]float64, dims[0]*dims[1]*dims[2])
	for i := range cells {
		cells[i] = 1
	}
	m := preview.ExtractIsoSurface([3]float64{5, -3, 1}, pitch, dims, cells, 0.45)
	edges := map[[2]int]int{}
	volume := 0.0
	for i := 0; i < len(m.Indices); i += 3 {
		var p [3][3]float64
		for k := range 3 {
			a, b := m.Indices[i+k], m.Indices[i+(k+1)%3]
			edges[[2]int{a, b}]++
			edges[[2]int{b, a}]--
			p[k] = [3]float64{m.CoordsCM[3*a], m.CoordsCM[3*a+1], m.CoordsCM[3*a+2]}
		}
		volume += voxel.Dot3(p[0], voxel.Cross3Vec(p[1], p[2])) / 6 * 1000
	}
	for e, n := range edges {
		if n != 0 {
			t.Fatalf("edge %v is not shared by two opposite triangles (expected a closed surface)", e)
		}
	}
	if want := 24.0 * 16 * 12; math.Abs(volume/want-1) > 0.05 {
		t.Fatalf("signed volume %.0f mm3 (expected %.0f within 5%%: positive means outward)", volume, want)
	}
}
