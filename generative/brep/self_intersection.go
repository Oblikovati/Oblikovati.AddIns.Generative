// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"math"
	"slices"

	"oblikovati.org/generative/generative/voxel"
)

// quadPair names two quads that intersect.
type quadPair [2]int32

// SelfIntersections returns the pairs of quads whose triangles cross. Quads that share an
// edge intersect when one is folded back onto the other.
//
//	hits := brep.SelfIntersections(mesh)
func SelfIntersections(m *QuadMesh) []quadPair {
	grid := newQuadGrid(m)
	found := make([][]quadPair, len(m.Quads))
	voxel.ForEachChunk(len(m.Quads), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			grid.visitNear(int32(i), func(j int32) {
				if m.quadsCross(int32(i), j) {
					found[i] = append(found[i], quadPair{int32(i), j})
				}
			})
		}
	})
	return slices.Concat(found...)
}

// quadGrid finds the quads with overlapping bounding boxes.
type quadGrid struct {
	mesh   *QuadMesh
	lo, hi [][3]float64
	size   float64
	cells  map[[3]int32][]int32
}

func newQuadGrid(m *QuadMesh) *quadGrid {
	g := &quadGrid{mesh: m, lo: make([][3]float64, len(m.Quads)), hi: make([][3]float64, len(m.Quads)), cells: map[[3]int32][]int32{}}
	for i, q := range m.Quads {
		g.lo[i], g.hi[i] = m.Vertices[q[0]], m.Vertices[q[0]]
		for _, v := range q[1:] {
			for d := range 3 {
				g.lo[i][d], g.hi[i][d] = min(g.lo[i][d], m.Vertices[v][d]), max(g.hi[i][d], m.Vertices[v][d])
			}
		}
		g.size += voxel.Norm3(voxel.Sub3(g.hi[i], g.lo[i])) / float64(len(m.Quads))
	}
	for i := range m.Quads {
		g.visitCells(int32(i), func(c [3]int32) { g.cells[c] = append(g.cells[c], int32(i)) })
	}
	return g
}

func (g *quadGrid) cellOf(p [3]float64) (c [3]int32) {
	for d := range 3 {
		c[d] = int32(math.Floor(p[d] / g.size))
	}
	return c
}

func (g *quadGrid) visitCells(i int32, visit func(c [3]int32)) {
	a, b := g.cellOf(g.lo[i]), g.cellOf(g.hi[i])
	for z := a[2]; z <= b[2]; z++ {
		for y := a[1]; y <= b[1]; y++ {
			for x := a[0]; x <= b[0]; x++ {
				visit([3]int32{x, y, z})
			}
		}
	}
}

// visitNear calls visit once for each quad j > i whose box overlaps the box of i.
func (g *quadGrid) visitNear(i int32, visit func(j int32)) {
	var near []int32
	g.visitCells(i, func(c [3]int32) {
		for _, j := range g.cells[c] {
			if j > i && g.boxesOverlap(i, j) {
				near = append(near, j)
			}
		}
	})
	slices.Sort(near)
	for _, j := range slices.Compact(near) {
		visit(j)
	}
}

func (g *quadGrid) boxesOverlap(i, j int32) bool {
	for d := range 3 {
		if g.lo[i][d] > g.hi[j][d] || g.lo[j][d] > g.hi[i][d] {
			return false
		}
	}
	return true
}

func (m *QuadMesh) quadsCross(i, j int32) bool {
	a0, a1 := m.splitQuad(m.Quads[i])
	b0, b1 := m.splitQuad(m.Quads[j])
	for _, a := range [2][3]int32{a0, a1} {
		for _, b := range [2][3]int32{b0, b1} {
			if m.trianglesCross(a, b) {
				return true
			}
		}
	}
	return false
}

// trianglesCross tests every edge that does not touch the other triangle. Two triangles with
// a common edge can only fold onto each other.
func (m *QuadMesh) trianglesCross(a, b [3]int32) bool {
	switch shared := sharedCount(a, b); shared {
	case 3:
		return true
	case 2:
		return m.foldedBack(a, b)
	default:
		return m.anyEdgePierces(a, b) || m.anyEdgePierces(b, a)
	}
}

func sharedCount(a, b [3]int32) int {
	n := 0
	for _, v := range a {
		if slices.Contains(b[:], v) {
			n++
		}
	}
	return n
}

func (m *QuadMesh) foldedBack(a, b [3]int32) bool {
	na, nb := voxel.Normalize3(m.triangleNormal(a)), voxel.Normalize3(m.triangleNormal(b))
	return voxel.Dot3(na, nb) < -1+1e-9 // tol: angular, exactly folded to rounding
}

func (m *QuadMesh) anyEdgePierces(a, b [3]int32) bool {
	for k := range 3 {
		p, q := a[k], a[(k+1)%3]
		if slices.Contains(b[:], p) || slices.Contains(b[:], q) {
			continue
		}
		if m.segmentPierces(p, q, b) {
			return true
		}
	}
	return false
}

// segmentPierces compares signs of tetrahedron volumes. A touch without a crossing has a
// zero volume, and does not count.
func (m *QuadMesh) segmentPierces(p, q int32, t [3]int32) bool {
	a, b, c := m.Vertices[t[0]], m.Vertices[t[1]], m.Vertices[t[2]]
	s, e := m.Vertices[p], m.Vertices[q]
	if tetVolume(a, b, c, s)*tetVolume(a, b, c, e) >= 0 {
		return false
	}
	u, v, w := tetVolume(s, e, a, b), tetVolume(s, e, b, c), tetVolume(s, e, c, a)
	return (u > 0 && v > 0 && w > 0) || (u < 0 && v < 0 && w < 0)
}

func tetVolume(a, b, c, d [3]float64) float64 {
	return voxel.Dot3(voxel.Cross3Vec(voxel.Sub3(b, a), voxel.Sub3(c, a)), voxel.Sub3(d, a))
}
