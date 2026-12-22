// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"math"

	"oblikovati.org/generative/generative/voxel"
)

// cornerJet is the surface data at one corner of one patch. The patch runs along the out edge
// to the next corner, and along the in edge to the previous corner.
type cornerJet struct {
	at      [3]float64
	out, in [3]float64 // first derivatives
	bendOut [3]float64 // second derivatives
	bendIn  [3]float64
	twist   [3]float64 // mixed derivative
	cosine  float64    // cos(2 pi/n) for valence n; 0 at a regular vertex
}

// vertexFan is the data at one vertex for all patches around it.
type vertexFan struct {
	ring    []corner
	at      [3]float64
	tangent [][3]float64
	bend    [][3]float64
	twist   [][3]float64
	cosine  float64
}

func (f *vertexFan) regular() bool { return len(f.ring) == 4 }

// buildFans derives the data at every vertex. At a regular vertex the data are those of the
// bicubic B-spline.
func buildFans(t *quadTopology) []vertexFan {
	fans := make([]vertexFan, len(t.mesh.Vertices))
	voxel.ForEachChunk(len(fans), func(lo, hi int) {
		for v := lo; v < hi; v++ {
			f := vertexFan{ring: t.ring(int32(v))}
			f.at, f.tangent = t.limitPosition(int32(v), f.ring), t.limitTangents(f.ring)
			if !f.regular() {
				f.cosine = math.Cos(2 * math.Pi / float64(len(f.ring)))
			}
			fans[v] = f
		}
	})
	voxel.ForEachChunk(len(fans), func(lo, hi int) {
		for v := lo; v < hi; v++ {
			fans[v].setBends(t, int32(v), fans)
			fans[v].setTwists(t, int32(v))
		}
	})
	return fans
}

func (f *vertexFan) setBends(t *quadTopology, v int32, fans []vertexFan) {
	f.bend = make([][3]float64, len(f.ring))
	for k, c := range f.ring {
		if f.regular() {
			f.bend[k] = t.splineBend(v, f.ring, k)
			continue
		}
		far := &fans[t.at(c, 1)]
		f.bend[k] = cubicBend(f.at, f.tangent[k], far.at, far.tangentTo(t, v))
	}
	if len(f.ring)%2 == 0 && !f.regular() {
		// The twists around a vertex with even valence exist only when the alternating sum of
		// the second derivatives is zero.
		removeAlternating(f.bend)
	}
}

func (f *vertexFan) tangentTo(t *quadTopology, v int32) [3]float64 {
	for k, c := range f.ring {
		if t.at(c, 1) == v {
			return f.tangent[k]
		}
	}
	return [3]float64{}
}

// splineBend is the second derivative of the bicubic B-spline along spoke k.
func (t *quadTopology) splineBend(v int32, ring []corner, k int) [3]float64 {
	second := func(ahead, here, behind [3]float64) [3]float64 {
		return voxel.Add3(voxel.Sub3(ahead, voxel.Scale3(here, 2)), behind)
	}
	r := func(j int) corner { return ring[(k+j)%4] }
	middle := second(t.point(r(0), 1), t.mesh.Vertices[v], t.point(r(2), 1))
	left := second(t.point(r(0), 2), t.point(r(1), 1), t.point(r(1), 2))
	right := second(t.point(r(3), 2), t.point(r(3), 1), t.point(r(2), 2))
	return voxel.Scale3(voxel.Add3(voxel.Scale3(middle, 4), voxel.Add3(left, right)), 1.0/6)
}

// cubicBend is the second derivative at the start of the cubic through two points with the
// given tangents. Both tangents point along the edge, away from their point.
func cubicBend(p, tangent, q, back [3]float64) [3]float64 {
	bend := voxel.Scale3(voxel.Sub3(q, p), 6)
	bend = voxel.Sub3(bend, voxel.Scale3(tangent, 4))
	return voxel.Add3(bend, voxel.Scale3(back, 2))
}

func alternating(v [][3]float64) [3]float64 {
	var sum [3]float64
	for k, x := range v {
		sum = voxel.Add3(sum, voxel.Scale3(x, float64(1-2*(k%2))/float64(len(v))))
	}
	return sum
}

func removeAlternating(v [][3]float64) { shiftAlternating(v, voxel.Scale3(alternating(v), -1)) }

func shiftAlternating(v [][3]float64, by [3]float64) {
	for k := range v {
		v[k] = voxel.Add3(v[k], voxel.Scale3(by, float64(1-2*(k%2))))
	}
}

// halfTwist is half of the sum of the two twists at spoke k that tangent plane continuity
// requires (see edgeStrip).
func (f *vertexFan) halfTwist(k int) [3]float64 {
	return voxel.Scale3(voxel.Sub3(f.bend[k], voxel.Scale3(f.tangent[k], 2)), f.cosine)
}

// setTwists solves w[k] + w[k-1] = 2 halfTwist(k) around the vertex. For odd valence the
// solution is unique. For even valence the alternating part is free; it comes from the
// control mesh, which reproduces the B-spline at a regular vertex.
func (f *vertexFan) setTwists(t *quadTopology, v int32) {
	n := len(f.ring)
	f.twist = make([][3]float64, n)
	if n%2 == 0 {
		for k := 1; k < n; k++ {
			f.twist[k] = voxel.Sub3(voxel.Scale3(f.halfTwist(k), 2), f.twist[k-1])
		}
		removeAlternating(f.twist)
		shiftAlternating(f.twist, alternating(t.meshTwists(v, f.ring)))
		return
	}
	for k := range n {
		for j := range n {
			f.twist[k] = voxel.Add3(f.twist[k], voxel.Scale3(f.halfTwist((k-j+n)%n), float64(1-2*(j%2))))
		}
	}
}

func (t *quadTopology) meshTwists(v int32, ring []corner) [][3]float64 {
	out := make([][3]float64, len(ring))
	for k, c := range ring {
		out[k] = voxel.Sub3(voxel.Add3(t.mesh.Vertices[v], t.point(c, 2)), voxel.Add3(t.point(c, 1), t.point(c, 3)))
	}
	return out
}

// jet returns the data of the quad at ring position k.
func (f *vertexFan) jet(k int) cornerJet {
	next := (k + 1) % len(f.ring)
	return cornerJet{at: f.at, out: f.tangent[k], in: f.tangent[next], bendOut: f.bend[k], bendIn: f.bend[next], twist: f.twist[k], cosine: f.cosine}
}
