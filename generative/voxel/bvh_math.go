// SPDX-License-Identifier: Apache-2.0

package voxel

import "math"

func triAABB(a, b, c [3]float64) ([3]float64, [3]float64) {
	var lo, hi [3]float64
	for axis := range 3 {
		lo[axis] = min(a[axis], min(b[axis], c[axis]))
		hi[axis] = max(a[axis], max(b[axis], c[axis]))
	}
	return lo, hi
}

func rangeAABB(items []triBound) ([3]float64, [3]float64) {
	lo, hi := items[0].lo, items[0].hi
	for _, it := range items[1:] {
		lo, hi = unionBox(lo, hi, it.lo, it.hi)
	}
	return lo, hi
}

func unionBox(alo, ahi, blo, bhi [3]float64) ([3]float64, [3]float64) {
	return [3]float64{min(alo[0], blo[0]), min(alo[1], blo[1]), min(alo[2], blo[2])},
		[3]float64{max(ahi[0], bhi[0]), max(ahi[1], bhi[1]), max(ahi[2], bhi[2])}
}

func boxHalfArea(lo, hi [3]float64) float64 {
	dx, dy, dz := max(hi[0]-lo[0], 0), max(hi[1]-lo[1], 0), max(hi[2]-lo[2], 0)
	return dx*dy + dy*dz + dz*dx
}

func rayHitsAABB(orig, invDir, lo, hi [3]float64) bool {
	tmin := 0.0
	tmax := math.Inf(1)
	for axis := range 3 {
		t1 := (lo[axis] - orig[axis]) * invDir[axis]
		t2 := (hi[axis] - orig[axis]) * invDir[axis]
		tmin = max(tmin, min(t1, t2))
		tmax = min(tmax, max(t1, t2))
	}
	return tmax >= tmin
}

func rayHitsTri(orig, dir [3]float64, tri BVHTri) bool {
	e1, e2 := Sub3(tri.B, tri.A), Sub3(tri.C, tri.A)
	hx, hy, hz := cross3(dir, e2)
	det := e1[0]*hx + e1[1]*hy + e1[2]*hz
	if math.Abs(det) < 1e-12 {
		return false
	}
	s := Sub3(orig, tri.A)
	u := (s[0]*hx + s[1]*hy + s[2]*hz) / det
	if u < 0.0 || u > 1.0 {
		return false
	}
	qx, qy, qz := cross3(s, e1)
	v := (dir[0]*qx + dir[1]*qy + dir[2]*qz) / det
	return v >= 0.0 && u+v <= 1.0 && (e2[0]*qx+e2[1]*qy+e2[2]*qz)/det > 1e-9
}

func pointAABBDistSq(p, lo, hi [3]float64) float64 {
	var d2 float64
	for axis := range 3 {
		if p[axis] < lo[axis] {
			d := lo[axis] - p[axis]
			d2 += d * d
		} else if p[axis] > hi[axis] {
			d := p[axis] - hi[axis]
			d2 += d * d
		}
	}
	return d2
}

// pointTriDistSq computes the exact squared Euclidean distance between point p
// and triangle tri.
func pointTriDistSq(p [3]float64, tri BVHTri) float64 { return distSqTo(p, closestOnTri(p, tri)) }

// closestOnTri returns the point of tri nearest to p (Ericson, Real-Time Collision
// Detection §5.1.5).
func closestOnTri(p [3]float64, tri BVHTri) [3]float64 {
	ab, ac, ap := Sub3(tri.B, tri.A), Sub3(tri.C, tri.A), Sub3(p, tri.A)
	d1, d2 := Dot3(ab, ap), Dot3(ac, ap)
	if d1 <= 0 && d2 <= 0 {
		return tri.A
	}
	bp := Sub3(p, tri.B)
	d3, d4 := Dot3(ab, bp), Dot3(ac, bp)
	if d3 >= 0 && d4 <= d3 {
		return tri.B
	}
	vc := d1*d4 - d3*d2
	if vc <= 0 && d1 >= 0 && d3 <= 0 {
		return madd3(tri.A, ab, d1/(d1-d3))
	}
	return closestOnTriTail(p, tri, ab, ac, [4]float64{d1, d2, d3, d4}, vc)
}

func closestOnTriTail(p [3]float64, tri BVHTri, ab, ac [3]float64, d [4]float64, vc float64) [3]float64 {
	cp := Sub3(p, tri.C)
	d5, d6 := Dot3(ab, cp), Dot3(ac, cp)
	if d6 >= 0 && d5 <= d6 {
		return tri.C
	}
	vb := d5*d[1] - d[0]*d6
	if vb <= 0 && d[1] >= 0 && d6 <= 0 {
		return madd3(tri.A, ac, d[1]/(d[1]-d6))
	}
	va := d[2]*d6 - d5*d[3]
	if va <= 0 && (d[3]-d[2]) >= 0 && (d5-d6) >= 0 {
		w := (d[3] - d[2]) / ((d[3] - d[2]) + (d5 - d6))
		return madd3(tri.B, Sub3(tri.C, tri.B), w)
	}
	denom := 1.0 / (va + vb + vc)
	return madd3(madd3(tri.A, ab, vb*denom), ac, vc*denom)
}

func madd3(a, dir [3]float64, s float64) [3]float64 {
	return [3]float64{a[0] + dir[0]*s, a[1] + dir[1]*s, a[2] + dir[2]*s}
}

func distSqTo(a, b [3]float64) float64 {
	d := Sub3(a, b)
	return Dot3(d, d)
}
