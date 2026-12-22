// SPDX-License-Identifier: Apache-2.0

// Package cost estimates a relative manufacturing cost from the shape of an outcome and a
// set of open rates (#18). It ranks outcomes; it does not replace a quotation.
package cost

import (
	"math"

	"oblikovati.org/generative/generative/preview"
	"oblikovati.org/generative/generative/voxel"
)

// Shape holds the geometric cost drivers of a closed surface, in millimeters.
type Shape struct {
	VolumeMM3  float64
	SurfaceMM2 float64
	SizeMM     [3]float64
	// SupportMM3 bounds the support volume: the column between each overhanging facet and
	// the build plate, without credit for part material inside the column.
	SupportMM3 float64
	// WallMM2 is the area of the facets parallel to the working axis.
	WallMM2 float64
}

// StockMM3 returns the volume of the bounding block.
//
//	v := shape.StockMM3()
func (s Shape) StockMM3() float64 { return s.SizeMM[0] * s.SizeMM[1] * s.SizeMM[2] }

// Measure integrates the cost drivers over an outward-oriented mesh. axis and sign give the
// build or working direction; facets flatter than overhangDeg from the plate need support.
//
//	shape := cost.Measure(checkpoint.Surface, 2, 1, 45)
func Measure(mesh preview.Mesh, axis, sign int, overhangDeg float64) Shape {
	lo, hi := bounds(mesh)
	var s Shape
	for d := range 3 {
		s.SizeMM[d] = max(hi[d]-lo[d], 0)
	}
	plate := lo[axis]
	if sign < 0 {
		plate = hi[axis]
	}
	limit := math.Cos(overhangDeg * math.Pi / 180)
	for i := 0; i+2 < len(mesh.Indices); i += 3 {
		s.addFacet(corner(mesh, i), corner(mesh, i+1), corner(mesh, i+2), axis, float64(sign), plate, limit)
	}
	return s
}

func (s *Shape) addFacet(a, b, c [3]float64, axis int, sign, plate, limit float64) {
	n := voxel.Cross3Vec(voxel.Sub3(b, a), voxel.Sub3(c, a)) // length = twice the area
	s.VolumeMM3 += (a[0]*n[0] + a[1]*n[1] + a[2]*n[2]) / 6
	twice := voxel.Norm3(n)
	if twice == 0 {
		return
	}
	s.SurfaceMM2 += twice / 2
	up := sign * n[axis] / twice
	s.WallMM2 += twice / 2 * math.Sqrt(max(1-up*up, 0))
	height := math.Abs((a[axis]+b[axis]+c[axis])/3 - plate)
	if up < -limit {
		s.SupportMM3 += -up * twice / 2 * height
	}
}

func corner(mesh preview.Mesh, i int) [3]float64 {
	v := 3 * mesh.Indices[i]
	return [3]float64{mesh.CoordsCM[v] * voxel.CMToMM, mesh.CoordsCM[v+1] * voxel.CMToMM, mesh.CoordsCM[v+2] * voxel.CMToMM}
}

func bounds(mesh preview.Mesh) (lo, hi [3]float64) {
	for i, v := range mesh.CoordsCM {
		d, mm := i%3, v*voxel.CMToMM
		if i < 3 {
			lo[d], hi[d] = mm, mm
		}
		lo[d], hi[d] = min(lo[d], mm), max(hi[d], mm)
	}
	return lo, hi
}
