// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"math"

	"oblikovati.org/generative/generative/voxel"
)

// solidFunc is a signed distance, negative inside.
type solidFunc func(p [3]float64) float64

func ball(center [3]float64, r float64) solidFunc {
	return func(p [3]float64) float64 { return voxel.Norm3(voxel.Sub3(p, center)) - r }
}

func rod(a, b [3]float64, r float64) solidFunc {
	ab := voxel.Sub3(b, a)
	return func(p [3]float64) float64 {
		t := min(max(voxel.Dot3(voxel.Sub3(p, a), ab)/voxel.Dot3(ab, ab), 0), 1)
		return voxel.Norm3(voxel.Sub3(p, voxel.Add3(a, voxel.Scale3(ab, t)))) - r
	}
}

func union(parts ...solidFunc) solidFunc {
	return func(p [3]float64) float64 {
		d := math.Inf(1)
		for _, f := range parts {
			d = min(d, f(p))
		}
		return d
	}
}

func torus(big, small float64) solidFunc {
	return func(p [3]float64) float64 { return math.Hypot(math.Hypot(p[0], p[1])-big, p[2]) - small }
}

func box(half [3]float64) solidFunc {
	return func(p [3]float64) float64 {
		var out [3]float64
		inner := math.Inf(-1)
		for d := range 3 {
			q := math.Abs(p[d]) - half[d]
			out[d], inner = max(q, 0), max(inner, q)
		}
		return voxel.Norm3(out) + min(inner, 0)
	}
}

// ladderTruss has two rails and genus = rungs - 1.
func ladderTruss(rungs int, r float64) solidFunc {
	const step, width = 8.0, 9.0
	half := step * float64(rungs-1) / 2
	parts := []solidFunc{rod([3]float64{-half, -width / 2, 0}, [3]float64{half, -width / 2, 0}, r), rod([3]float64{-half, width / 2, 0}, [3]float64{half, width / 2, 0}, r)}
	for i := range rungs {
		x := -half + step*float64(i)
		parts = append(parts, rod([3]float64{x, -width / 2, 0}, [3]float64{x, width / 2, 0}, r))
	}
	return union(parts...)
}

type namedShape struct {
	name  string
	solid solidFunc
	reach [3]float64 // half size of the lattice
	genus int
}

// testShapes covers genus 0 to 12 and the junctions that trusses have.
func testShapes() []namedShape {
	return []namedShape{
		{"ball", ball([3]float64{0.3, 0.1, -0.2}, 5), [3]float64{7, 7, 7}, 0},
		{"box", box([3]float64{4.4, 5.3, 3.45}), [3]float64{7, 7, 7}, 0},
		{"torus", torus(6, 2), [3]float64{10, 10, 4}, 1},
		{"y-branch", union(rod([3]float64{}, [3]float64{0, 9, 1}, 2), rod([3]float64{}, [3]float64{8, -5, 0}, 2), rod([3]float64{}, [3]float64{-8, -5, 2}, 2)), [3]float64{12, 13, 6}, 0},
		{"six-strut node", union(rod([3]float64{-9, 0, 0}, [3]float64{9, 0, 0}, 1.8), rod([3]float64{0, -9, 0}, [3]float64{0, 9, 0}, 1.8), rod([3]float64{0, 0, -9}, [3]float64{0, 0, 9}, 1.8)), [3]float64{12, 12, 12}, 0},
		{"ladder", ladderTruss(13, 1.6), [3]float64{54, 9, 4}, 12},
	}
}

func (s namedShape) lattice(pitch float64) *ScalarLattice {
	var dims [3]int
	var origin [3]float64
	for d := range 3 {
		dims[d] = int(2*s.reach[d]/pitch) + 1
		origin[d] = -s.reach[d]
	}
	return NewScalarLattice(origin, pitch, dims, s.solid)
}
