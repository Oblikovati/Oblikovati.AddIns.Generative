// SPDX-License-Identifier: Apache-2.0

package brep

import "oblikovati.org/generative/generative/voxel"

const irregularDegree = 6

// edgeStrip is what one patch needs along one of its edges: the shared curve c, and the
// derivative of the surface across it, toward the patch.
//
// Tangent plane continuity needs a scalar function a(u) with
//
//	across(left) + across(right) = a(u) c'(u).
//
// The strip uses a(u) = 2 cos(A) (1-u)^2 - 2 cos(B) u^2, with the angles A and B between the
// spokes at the ends, and
//
//	across(left) = a c'/2 + T,  across(right) = a c'/2 - T,
//
// with one cubic T for both sides. The condition then holds for every u, not only at sample
// points. a and T are chosen so that all patches agree at the vertices. When both ends are
// regular, a = 0 and the strip is that of the bicubic B-spline.
type edgeStrip struct {
	curve  bezierCurve
	across bezierCurve
}

// newEdgeStrip builds the strip from corner a to the next corner b of the same patch.
func newEdgeStrip(a, b cornerJet) edgeStrip {
	if a.cosine == 0 && b.cosine == 0 {
		return edgeStrip{
			curve:  hermiteCubic(a.at, a.out, b.at, voxel.Scale3(b.in, -1)),
			across: hermiteCubic(a.in, a.twist, b.out, voxel.Scale3(b.twist, -1)),
		}
	}
	curve := hermiteQuintic(a.at, a.out, a.bendOut, b.at, voxel.Scale3(b.in, -1), b.bendIn)
	half := []float64{a.cosine, 0, -b.cosine} // a(u)/2 in Bernstein form
	sideA := voxel.Sub3(a.in, voxel.Scale3(a.out, a.cosine))
	sideB := voxel.Sub3(b.out, voxel.Scale3(b.in, b.cosine))
	slopeA := voxel.Sub3(a.twist, voxel.Scale3(voxel.Sub3(a.bendOut, voxel.Scale3(a.out, 2)), a.cosine))
	slopeB := voxel.Sub3(voxel.Scale3(voxel.Sub3(b.bendIn, voxel.Scale3(b.in, 2)), b.cosine), b.twist)
	across := curve.derivative().timesPolynomial(half)
	for i, t := range hermiteCubic(sideA, slopeA, sideB, slopeB).raised() {
		across[i] = voxel.Add3(across[i], t)
	}
	return edgeStrip{curve: curve, across: across}
}

// facing returns the strip in the direction of a patch parameter: reversed for the edges that
// run against it, and with the derivative along the positive cross direction.
func (s edgeStrip) facing(reverse, inward bool) edgeStrip {
	out := edgeStrip{s.curve.raised(), s.across.raised()}
	if reverse {
		out.curve, out.across = out.curve.reversed(), out.across.reversed()
	}
	if !inward {
		out.across = out.across.negated()
	}
	return out
}

// hermiteWeights are the four cubic Hermite functions in Bernstein form of degree 6: value at
// 0, value at 1, derivative at 0, derivative at 1.
var hermiteWeights = func() (w [4][irregularDegree + 1]float64) {
	unit := [3]float64{1}
	var zero [3]float64
	curves := [4]bezierCurve{
		hermiteCubic(unit, zero, zero, zero), hermiteCubic(zero, zero, unit, zero),
		hermiteCubic(zero, unit, zero, zero), hermiteCubic(zero, zero, zero, unit),
	}
	for k, c := range curves {
		for i, p := range c.raised() {
			w[k][i] = p[0]
		}
	}
	return w
}()

// coonsPatch blends the four strips with cubic Hermite functions (Coons 1967). The result
// takes the curve and the cross derivative of every strip exactly, because the strips agree
// at the corners.
func coonsPatch(j [4]cornerJet) [][][3]float64 {
	bottom, right := newEdgeStrip(j[0], j[1]).facing(false, true), newEdgeStrip(j[1], j[2]).facing(false, false)
	top, left := newEdgeStrip(j[2], j[3]).facing(true, false), newEdgeStrip(j[3], j[0]).facing(true, true)
	alongU := [4]bezierCurve{bottom.curve, top.curve, bottom.across, top.across}
	alongV := [4]bezierCurve{left.curve, right.curve, left.across, right.across}
	mixed := cornerMatrix(j)
	poles := make([][][3]float64, irregularDegree+1)
	for a := range poles {
		poles[a] = make([][3]float64, irregularDegree+1)
		for b := range poles[a] {
			poles[a][b] = blendPole(alongU, alongV, &mixed, a, b)
		}
	}
	pinBoundary(poles, [4]edgeStrip{bottom, right, top, left})
	return poles
}

func blendPole(alongU, alongV [4]bezierCurve, mixed *[4][4][3]float64, a, b int) (p [3]float64) {
	for k := range 4 {
		p = voxel.Add3(p, voxel.Scale3(alongU[k][a], hermiteWeights[k][b]))
		p = voxel.Add3(p, voxel.Scale3(alongV[k][b], hermiteWeights[k][a]))
		for m := range 4 {
			p = voxel.Sub3(p, voxel.Scale3(mixed[k][m], hermiteWeights[k][a]*hermiteWeights[m][b]))
		}
	}
	return p
}

// cornerMatrix holds the corner data for the Hermite function of u (first index) and v. The
// derivatives of a corner run along its edges, so they change sign at the far corners.
func cornerMatrix(j [4]cornerJet) (m [4][4][3]float64) {
	minus := func(v [3]float64) [3]float64 { return voxel.Scale3(v, -1) }
	m[0][0], m[1][0], m[1][1], m[0][1] = j[0].at, j[1].at, j[2].at, j[3].at
	m[2][0], m[3][0], m[3][1], m[2][1] = j[0].out, minus(j[1].in), minus(j[2].out), j[3].in
	m[0][2], m[1][2], m[1][3], m[0][3] = j[0].in, j[1].out, minus(j[2].in), minus(j[3].out)
	m[2][2], m[3][2], m[3][3], m[2][3] = j[0].twist, minus(j[1].twist), j[2].twist, minus(j[3].twist)
	return m
}

// pinBoundary writes the control points of the shared curves again. The sums above change
// their last bits, but both patches of an edge must have the same boundary polygon.
func pinBoundary(poles [][][3]float64, s [4]edgeStrip) {
	for i := range poles {
		poles[i][0], poles[i][irregularDegree] = s[0].curve[i], s[2].curve[i]
	}
	copy(poles[irregularDegree], s[1].curve)
	copy(poles[0], s[3].curve)
}

// splinePatch is the bicubic Bezier form of the B-spline at a regular quad.
func splinePatch(j [4]cornerJet) [][][3]float64 {
	bottom, top := newEdgeStrip(j[0], j[1]), newEdgeStrip(j[2], j[3])
	poles := make([][][3]float64, 4)
	for i := range poles {
		lo, hi := bottom.curve[i], top.curve[3-i]
		poles[i] = [][3]float64{lo, voxel.Add3(lo, voxel.Scale3(bottom.across[i], 1.0/3)), voxel.Add3(hi, voxel.Scale3(top.across[3-i], 1.0/3)), hi}
	}
	copy(poles[3], newEdgeStrip(j[1], j[2]).curve)
	copy(poles[0], newEdgeStrip(j[3], j[0]).curve.reversed())
	return poles
}
