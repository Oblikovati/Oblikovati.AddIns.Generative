// SPDX-License-Identifier: Apache-2.0

package brep

import "oblikovati.org/generative/generative/voxel"

// bezierCurve holds the control points of a polynomial curve on [0, 1].
type bezierCurve [][3]float64

func (c bezierCurve) at(u float64) [3]float64 {
	pts := append(bezierCurve(nil), c...)
	for n := len(pts) - 1; n > 0; n-- {
		for i := range n {
			pts[i] = voxel.Add3(voxel.Scale3(pts[i], 1-u), voxel.Scale3(pts[i+1], u))
		}
	}
	return pts[0]
}

func (c bezierCurve) derivative() bezierCurve {
	n := len(c) - 1
	out := make(bezierCurve, n)
	for i := range out {
		out[i] = voxel.Scale3(voxel.Sub3(c[i+1], c[i]), float64(n))
	}
	return out
}

// raised returns the same curve with the degree of the irregular patches.
func (c bezierCurve) raised() bezierCurve {
	for len(c)-1 < irregularDegree {
		n := len(c)
		next := make(bezierCurve, n+1)
		next[0], next[n] = c[0], c[n-1]
		for i := 1; i < n; i++ {
			w := float64(i) / float64(n)
			next[i] = voxel.Add3(voxel.Scale3(c[i-1], w), voxel.Scale3(c[i], 1-w))
		}
		c = next
	}
	return c
}

func (c bezierCurve) reversed() bezierCurve {
	out := make(bezierCurve, len(c))
	for i := range c {
		out[i] = c[len(c)-1-i]
	}
	return out
}

func (c bezierCurve) negated() bezierCurve {
	out := make(bezierCurve, len(c))
	for i := range c {
		out[i] = voxel.Scale3(c[i], -1)
	}
	return out
}

// timesPolynomial multiplies the curve by a scalar polynomial in Bernstein form.
func (c bezierCurve) timesPolynomial(p []float64) bezierCurve {
	n, m := len(c)-1, len(p)-1
	out := make(bezierCurve, n+m+1)
	for i := range c {
		for j := range p {
			w := p[j] * binomial(n, i) * binomial(m, j) / binomial(n+m, i+j)
			out[i+j] = voxel.Add3(out[i+j], voxel.Scale3(c[i], w))
		}
	}
	return out
}

func binomial(n, k int) float64 {
	out := 1.0
	for i := range k {
		out = out * float64(n-i) / float64(i+1)
	}
	return out
}

// hermiteCubic takes the value and the derivative at both ends.
func hermiteCubic(p0, d0, p1, d1 [3]float64) bezierCurve {
	return bezierCurve{p0, voxel.Add3(p0, voxel.Scale3(d0, 1.0/3)), voxel.Sub3(p1, voxel.Scale3(d1, 1.0/3)), p1}
}

// hermiteQuintic also takes the second derivative at both ends.
func hermiteQuintic(p0, d0, s0, p1, d1, s1 [3]float64) bezierCurve {
	a, b := voxel.Add3(p0, voxel.Scale3(d0, 0.2)), voxel.Sub3(p1, voxel.Scale3(d1, 0.2))
	return bezierCurve{
		p0, a, voxel.Add3(voxel.Add3(a, voxel.Scale3(d0, 0.2)), voxel.Scale3(s0, 0.05)),
		voxel.Add3(voxel.Sub3(b, voxel.Scale3(d1, 0.2)), voxel.Scale3(s1, 0.05)), b, p1,
	}
}

// BezierPatch is one face of the solid. Poles[i][j] is the control point i along u and j
// along v; the normal of (u, v) points to the outside.
type BezierPatch struct {
	Quad    int32    // quad of the control mesh
	Corners [4]int32 // vertices of that quad: (0,0), (1,0), (1,1), (0,1)
	Poles   [][][3]float64
}

// Degree returns the polynomial degree in both directions: 3 at regular quads, else 6.
//
//	n := patch.Degree()
func (p *BezierPatch) Degree() int { return len(p.Poles) - 1 }

// Eval returns the point and both first derivatives.
//
//	s, du, dv := patch.Eval(0.5, 0.5)
func (p *BezierPatch) Eval(u, v float64) (s, du, dv [3]float64) {
	n := len(p.Poles)
	alongU, slopes := make(bezierCurve, n), make(bezierCurve, n)
	for i, row := range p.Poles {
		c := bezierCurve(row)
		alongU[i], slopes[i] = c.at(v), c.derivative().at(v)
	}
	return alongU.at(u), alongU.derivative().at(u), slopes.at(u)
}

func (p *BezierPatch) normal(u, v float64) [3]float64 {
	_, du, dv := p.Eval(u, v)
	return voxel.Normalize3(voxel.Cross3Vec(du, dv))
}
