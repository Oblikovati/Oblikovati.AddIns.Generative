// SPDX-License-Identifier: Apache-2.0

package brep

import "math"

// cubicBasis returns the four basis functions that are not zero at t in [0, 1] for a clamped
// cubic B-spline with n poles and uniform knots, and the index of the first one.
func cubicBasis(n int, t float64) (first int, b [4]float64) {
	spans := n - 3
	first = min(int(t*float64(spans)), spans-1)
	knot := func(i int) float64 { return min(max(float64(i-3)/float64(spans), 0), 1) }
	k := first + 3
	b[0] = 1
	for d := 1; d <= 3; d++ { // de Boor recurrence
		saved := 0.0
		for r := range d {
			right, left := knot(k+r+1), knot(k+1-d+r)
			w := b[r] / (right - left)
			b[r], saved = saved+(right-t)*w, (t-left)*w
		}
		b[d] = saved
	}
	return first, b
}

func splineAt(poles [][2]float64, t float64) (p point2) {
	first, b := cubicBasis(len(poles), t)
	for k, w := range b {
		p = add2(p, scale2(poles[first+k], w))
	}
	return p
}

// clampedSpline is a fit with fixed end points and end tangents. The unknowns are the two
// tangent lengths and the inner poles, so the G1 joint with the next curve is exact.
type clampedSpline struct {
	poles           int
	from, to        point2
	fromDir, toDir  point2
	shortestTangent float64
}

// fitClampedSpline finds n >= 5 poles with the smallest squared distance to the points. It
// also returns the largest distance and its point.
func fitClampedSpline(pts []point2, fromDir, toDir point2, n int) (poles [][2]float64, worst float64, worstAt int) {
	at, length := chordParameters(pts)
	s := clampedSpline{poles: n, from: pts[0], to: pts[len(pts)-1], fromDir: fromDir, toDir: toDir, shortestTangent: 0.1 * length / float64(n-1)}
	system := newNormalEquations(2 + 2*(n-4))
	for i, p := range pts {
		first, b := cubicBasis(n, at[i])
		for axis := range 2 {
			row, rest := make([]float64, system.n), p[axis]
			for k, w := range b {
				rest -= s.addPole(row, first+k, axis, w)
			}
			system.add(row, rest)
		}
	}
	poles = s.assemble(system.solve())
	for i, p := range pts {
		if d := norm2(sub2(splineAt(poles, at[i]), p)); d > worst {
			worst, worstAt = d, i
		}
	}
	return poles, worst, worstAt
}

// addPole adds the share of a pole in the unknowns to the row and returns its known part.
func (s clampedSpline) addPole(row []float64, pole, axis int, w float64) float64 {
	switch pole {
	case 0:
		return w * s.from[axis]
	case 1:
		row[0] += w * s.fromDir[axis]
		return w * s.from[axis]
	case s.poles - 2:
		row[1] -= w * s.toDir[axis]
		return w * s.to[axis]
	case s.poles - 1:
		return w * s.to[axis]
	}
	row[2+2*(pole-2)+axis] += w
	return 0
}

// assemble keeps the tangent lengths positive: a negative one turns the curve back.
func (s clampedSpline) assemble(x []float64) [][2]float64 {
	out := make([][2]float64, s.poles)
	out[0], out[s.poles-1] = s.from, s.to
	out[1] = add2(s.from, scale2(s.fromDir, max(x[0], s.shortestTangent)))
	out[s.poles-2] = sub2(s.to, scale2(s.toDir, max(x[1], s.shortestTangent)))
	for i := 2; i < s.poles-2; i++ {
		out[i] = point2{x[2*i-2], x[2*i-1]}
	}
	return out
}

func chordParameters(pts []point2) (at []float64, length float64) {
	at = make([]float64, len(pts))
	for i := 1; i < len(pts); i++ {
		length += norm2(sub2(pts[i], pts[i-1]))
		at[i] = length
	}
	for i := range at {
		at[i] /= length
	}
	return at, length
}

// normalEquations is a small dense least-squares problem.
type normalEquations struct {
	n   int
	m   []float64 // n x n
	rhs []float64
}

func newNormalEquations(n int) *normalEquations {
	return &normalEquations{n: n, m: make([]float64, n*n), rhs: make([]float64, n)}
}

func (e *normalEquations) add(row []float64, value float64) {
	for i, a := range row {
		if a == 0 {
			continue
		}
		e.rhs[i] += a * value
		for j, b := range row {
			e.m[i*e.n+j] += a * b
		}
	}
}

// solve uses the Cholesky factor. A small ridge keeps a pole without points finite.
func (e *normalEquations) solve() []float64 {
	n, l, x := e.n, e.factor(), make([]float64, e.n)
	for i := range n {
		x[i] = substitute(l[i*n:], x, e.rhs[i], 0, i, 1) / l[i*n+i]
	}
	for i := n - 1; i >= 0; i-- {
		x[i] = substitute(l[i:], x, x[i], i+1, n, n) / l[i*n+i]
	}
	return x
}

func (e *normalEquations) factor() []float64 {
	n, l, trace := e.n, make([]float64, len(e.m)), 0.0
	for i := range n {
		trace += e.m[i*n+i]
	}
	for i := range n {
		for j := range i {
			l[i*n+j] = substitute(l[i*n:], l[j*n:], e.m[i*n+j], 0, j, 1) / l[j*n+j]
		}
		rest := substitute(l[i*n:], l[i*n:], e.m[i*n+i], 0, i, 1)
		l[i*n+i] = math.Sqrt(max(rest, 0) + 1e-12*trace)
	}
	return l
}

// substitute returns the value without the known part of the unknowns in [from, to).
func substitute(l, x []float64, value float64, from, to, stride int) float64 {
	for k := from; k < to; k++ {
		value -= l[k*stride] * x[k]
	}
	return value
}
