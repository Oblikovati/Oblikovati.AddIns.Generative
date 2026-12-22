// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"math"

	"oblikovati.org/generative/generative/voxel"
)

// CatmullClark returns the next control mesh of the same Catmull-Clark surface. The vertices
// are in the order: moved old vertices, edges, quads.
//
//	finer := brep.CatmullClark(cage)
func CatmullClark(m *QuadMesh) *QuadMesh {
	out := subdivideTopology(m)
	faces := out.Vertices[len(out.Vertices)-len(m.Quads):] // subdivideTopology places the quad centers last
	edges := out.Vertices[len(m.Vertices) : len(out.Vertices)-len(m.Quads)]
	sum := make([][3]float64, len(edges)) // centers of the two quads at each edge
	for i := range m.Quads {
		for k := range 4 {
			e := out.Quads[4*i+k][1] - int32(len(m.Vertices))
			sum[e] = voxel.Add3(sum[e], faces[i])
		}
	}
	m.moveOldVertices(out, faces, edges)
	for e := range edges {
		edges[e] = voxel.Scale3(voxel.Add3(voxel.Scale3(edges[e], 2), sum[e]), 0.25)
	}
	return out
}

// moveOldVertices applies (F + 2R + (n-3)V)/n, with the mean F of the quad centers and the
// mean R of the edge midpoints.
func (m *QuadMesh) moveOldVertices(out *QuadMesh, faces, middles [][3]float64) {
	n := make([]float64, len(m.Vertices))
	sum := make([][3]float64, len(m.Vertices))
	for i, q := range m.Quads {
		for k, v := range q {
			middle := middles[out.Quads[4*i+k][1]-int32(len(m.Vertices))]
			sum[v] = voxel.Add3(sum[v], voxel.Add3(faces[i], voxel.Scale3(middle, 2)))
			n[v]++
		}
	}
	for v := range m.Vertices {
		out.Vertices[v] = voxel.Scale3(voxel.Add3(voxel.Scale3(sum[v], 1/n[v]), voxel.Scale3(m.Vertices[v], n[v]-3)), 1/n[v])
	}
}

// limitPosition returns the point of the surface at a control vertex.
func (t *quadTopology) limitPosition(v int32, ring []corner) [3]float64 {
	n := float64(len(ring))
	sum := voxel.Scale3(t.mesh.Vertices[v], n*n)
	for _, c := range ring {
		sum = voxel.Add3(sum, voxel.Add3(voxel.Scale3(t.point(c, 1), 4), t.point(c, 2)))
	}
	return voxel.Scale3(sum, 1/(n*(n+5)))
}

func (t *quadTopology) point(c corner, step int32) [3]float64 {
	return t.mesh.Vertices[t.at(c, step)]
}

// limitTangents returns the tangent along each spoke. They have the form a cos + b sin, so
// t[k-1] + t[k+1] = 2 cos(2 pi/n) t[k]. For n = 4 they are the derivatives of the B-spline
// (Loop and Schaefer, Approximating Catmull-Clark surfaces with bicubic patches, 2008).
func (t *quadTopology) limitTangents(ring []corner) [][3]float64 {
	n := len(ring)
	step := 2 * math.Pi / float64(n)
	edgeWeight := 1 + math.Cos(step) + math.Cos(step/2)*math.Sqrt(2*(9+math.Cos(step)))
	var a, b [3]float64
	for k, c := range ring {
		here, next := step*float64(k), step*float64(k+1)
		e, f := t.point(c, 1), t.point(c, 2)
		a = voxel.Add3(a, voxel.Add3(voxel.Scale3(e, edgeWeight*math.Cos(here)), voxel.Scale3(f, math.Cos(here)+math.Cos(next))))
		b = voxel.Add3(b, voxel.Add3(voxel.Scale3(e, edgeWeight*math.Sin(here)), voxel.Scale3(f, math.Sin(here)+math.Sin(next))))
	}
	// The first division makes the tangents of a regular star as long as its spokes.
	unit := tangentLength(n) / (float64(n) * (edgeWeight/2 + 1 + math.Cos(step)))
	out := make([][3]float64, n)
	for k := range out {
		out[k] = voxel.Scale3(voxel.Add3(voxel.Scale3(a, math.Cos(step*float64(k))), voxel.Scale3(b, math.Sin(step*float64(k)))), unit)
	}
	return out
}

// tangentLength is the length of the tangents for a regular star with spokes of length 1. It
// depends on the subdominant eigenvalue of the subdivision (Loop, Schaefer, Ni, and Castano,
// Approximating subdivision surfaces with Gregory patches, 2009). It is 1 for n = 4.
func tangentLength(n int) float64 {
	c := math.Cos(math.Pi / float64(n))
	c2 := math.Cos(2 * math.Pi / float64(n))
	eigenvalue := (5 + c2 + c*math.Sqrt(18+2*c2)) / 16
	return eigenvalue * (1 + 3*c/math.Sqrt(4+c*c))
}

const fitRounds = 10

// FitLimitSurface moves the control vertices until the surface passes through the vertices of
// the cage. A Catmull-Clark surface shrinks away from its control mesh, so a thin member
// would lose section without this step.
//
//	control, err := brep.FitLimitSurface(cage)
func FitLimitSurface(cage *QuadMesh) (*QuadMesh, error) {
	control := cage.Clone()
	t, err := newQuadTopology(control)
	if err != nil {
		return nil, err
	}
	rings := t.allRings()
	for range fitRounds {
		next := make([][3]float64, len(rings))
		voxel.ForEachChunk(len(rings), func(lo, hi int) {
			for v := lo; v < hi; v++ {
				gap := voxel.Sub3(cage.Vertices[v], t.limitPosition(int32(v), rings[v]))
				next[v] = voxel.Add3(control.Vertices[v], gap)
			}
		})
		control.Vertices = next
	}
	return control, nil
}
