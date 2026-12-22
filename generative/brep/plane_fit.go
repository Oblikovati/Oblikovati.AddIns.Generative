// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"math"

	"oblikovati.org/generative/generative/voxel"
)

// planeFit accumulates tangent planes and finds the point that is closest to all of them
// (quadratic error function, Ju et al. 2002).
type planeFit struct {
	a     [6]float64 // xx, xy, xz, yy, yz, zz of the sum of n nT
	b     [3]float64 // sum of n (n . p)
	mass  [3]float64
	count float64
}

func (q *planeFit) add(p, n [3]float64) {
	d := voxel.Dot3(n, p)
	q.a[0] += n[0] * n[0]
	q.a[1] += n[0] * n[1]
	q.a[2] += n[0] * n[2]
	q.a[3] += n[1] * n[1]
	q.a[4] += n[1] * n[2]
	q.a[5] += n[2] * n[2]
	q.b = voxel.Add3(q.b, voxel.Scale3(n, d))
	q.mass = voxel.Add3(q.mass, p)
	q.count++
}

// solve returns the best point in the box. The pull to the mass point is weak: it decides
// only the directions that the planes leave open, along an edge or in a flat region.
func (q *planeFit) solve(lo, hi [3]float64) [3]float64 {
	center := voxel.Scale3(q.mass, 1/q.count)
	pull := 0.05 * q.count
	a := q.a
	rhs := voxel.Sub3(q.b, symMul(q.a, center))
	a[0], a[3], a[5] = a[0]+pull, a[3]+pull, a[5]+pull
	p := voxel.Add3(center, solveSym3(a, rhs))
	for d := range 3 {
		p[d] = min(max(p[d], lo[d]), hi[d])
	}
	return p
}

func symMul(a [6]float64, v [3]float64) [3]float64 {
	return [3]float64{
		a[0]*v[0] + a[1]*v[1] + a[2]*v[2],
		a[1]*v[0] + a[3]*v[1] + a[4]*v[2],
		a[2]*v[0] + a[4]*v[1] + a[5]*v[2],
	}
}

// solveSym3 solves a positive definite system by Cholesky factorization.
func solveSym3(a [6]float64, b [3]float64) [3]float64 {
	l00 := math.Sqrt(a[0])
	l10, l20 := a[1]/l00, a[2]/l00
	l11 := math.Sqrt(a[3] - l10*l10)
	l21 := (a[4] - l20*l10) / l11
	l22 := math.Sqrt(a[5] - l20*l20 - l21*l21)
	y0 := b[0] / l00
	y1 := (b[1] - l10*y0) / l11
	y2 := (b[2] - l20*y0 - l21*y1) / l22
	z := y2 / l22
	y := (y1 - l21*z) / l11
	return [3]float64{(y0 - l10*y - l20*z) / l00, y, z}
}
