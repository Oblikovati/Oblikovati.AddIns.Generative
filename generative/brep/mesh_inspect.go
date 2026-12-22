// SPDX-License-Identifier: Apache-2.0

package brep

import "fmt"

// TopologyReport counts the defects of a quad mesh.
type TopologyReport struct {
	Vertices, Edges, Quads int
	BoundaryEdges          int // used by one quad
	NonManifoldEdges       int // used by three or more quads, or twice in one direction
	NonManifoldVertices    int // the quads around the vertex are more than one fan
	DegenerateQuads        int // a vertex occurs twice
	Components             int
}

// ClosedManifold reports whether the mesh is a closed, oriented 2-manifold.
//
//	ok := brep.Inspect(mesh).ClosedManifold()
func (r TopologyReport) ClosedManifold() bool {
	return r.Quads > 0 && r.BoundaryEdges+r.NonManifoldEdges+r.NonManifoldVertices+r.DegenerateQuads == 0
}

// Euler returns V - E + F. It is 2 - 2g for one closed component of genus g.
//
//	chi := report.Euler()
func (r TopologyReport) Euler() int { return r.Vertices - r.Edges + r.Quads }

// Genus returns the total number of handles of all components.
//
//	g := report.Genus()
func (r TopologyReport) Genus() int { return r.Components - r.Euler()/2 }

// Inspect counts the vertices, edges, and defects of m. Vertices without a quad count as
// non-manifold.
//
//	report := brep.Inspect(mesh)
func Inspect(m *QuadMesh) TopologyReport {
	r := TopologyReport{Vertices: len(m.Vertices), Quads: len(m.Quads)}
	uses := make(map[edgeKey]int, 4*len(m.Quads))
	parts := newDisjointSet(len(m.Vertices))
	for _, q := range m.Quads {
		if repeatsVertex(q) {
			r.DegenerateQuads++
		}
		for k := range 4 {
			uses[edgeKey{q[k], q[(k+1)%4]}]++
			parts.join(q[k], q[(k+1)%4])
		}
	}
	r.countEdges(uses)
	r.NonManifoldVertices = countSplitFans(m)
	for i := range parts {
		if parts.find(int32(i)) == int32(i) {
			r.Components++
		}
	}
	return r
}

func repeatsVertex(q [4]int32) bool {
	return q[0] == q[1] || q[0] == q[2] || q[0] == q[3] || q[1] == q[2] || q[1] == q[3] || q[2] == q[3]
}

func (r *TopologyReport) countEdges(uses map[edgeKey]int) {
	for e, n := range uses {
		back := uses[edgeKey{e.to, e.from}]
		if e.from < e.to || back == 0 {
			r.Edges++
		}
		switch {
		case n > 1:
			r.NonManifoldEdges++
		case back == 0:
			r.BoundaryEdges++
		}
	}
}

// countSplitFans counts the vertices whose quads do not form one connected fan.
func countSplitFans(m *QuadMesh) int {
	// Inside one quad fan, the corner at v links the edges to its two neighbors.
	links := make([][][2]int32, len(m.Vertices))
	for _, q := range m.Quads {
		for k, v := range q {
			links[v] = append(links[v], [2]int32{q[(k+1)%4], q[(k+3)%4]})
		}
	}
	bad := 0
	for _, l := range links {
		if !isOneFan(l) {
			bad++
		}
	}
	return bad
}

func isOneFan(links [][2]int32) bool {
	if len(links) == 0 {
		return false
	}
	reached, at := 0, links[0][0]
	for range links {
		for _, l := range links {
			if l[0] == at {
				at = l[1]
				reached++
				break
			}
		}
		if at == links[0][0] {
			break
		}
	}
	return reached == len(links)
}

// Valences returns the number of quads at each vertex.
//
//	n := mesh.Valences()[v]
func (m *QuadMesh) Valences() []int {
	out := make([]int, len(m.Vertices))
	for _, q := range m.Quads {
		for _, v := range q {
			out[v]++
		}
	}
	return out
}

// RegularRatio returns the share of vertices with valence 4.
//
//	ratio := mesh.RegularRatio()
func (m *QuadMesh) RegularRatio() float64 {
	regular := 0
	for _, n := range m.Valences() {
		if n == 4 {
			regular++
		}
	}
	return float64(regular) / float64(max(len(m.Vertices), 1))
}

// ValidateSurface is the post-condition of the surface operations: a closed, oriented
// 2-manifold with positive volume and no self-intersection.
//
//	err := brep.ValidateSurface(mesh)
func ValidateSurface(m *QuadMesh) error {
	report := Inspect(m)
	if !report.ClosedManifold() {
		return fmt.Errorf("brep: surface is %+v (expected a closed oriented 2-manifold)", report)
	}
	for i, part := range m.Components() {
		if v := part.VolumeMM3(); v <= 0 {
			return fmt.Errorf("brep: component %d has volume %g mm3 (expected > 0)", i, v)
		}
	}
	if hits := SelfIntersections(m); len(hits) > 0 {
		return fmt.Errorf("brep: %d pairs of quads intersect, first %v (expected 0)", len(hits), hits[0])
	}
	return nil
}
