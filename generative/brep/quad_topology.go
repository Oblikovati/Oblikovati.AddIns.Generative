// SPDX-License-Identifier: Apache-2.0

package brep

import "fmt"

// corner is one corner of one quad.
type corner struct{ quad, slot int32 }

// quadTopology is the read-only connectivity of a closed 2-manifold.
type quadTopology struct {
	mesh  *QuadMesh
	start []corner           // one corner per vertex
	next  map[edgeKey]corner // directed edge -> the corner at its start
}

// newQuadTopology fails when the mesh is not a closed, oriented 2-manifold.
func newQuadTopology(m *QuadMesh) (*quadTopology, error) {
	if report := Inspect(m); !report.ClosedManifold() {
		return nil, fmt.Errorf("brep: quad mesh is %+v (expected a closed oriented 2-manifold)", report)
	}
	t := &quadTopology{mesh: m, start: make([]corner, len(m.Vertices)), next: make(map[edgeKey]corner, 4*len(m.Quads))}
	for i := len(m.Quads) - 1; i >= 0; i-- {
		for k, v := range m.Quads[i] {
			c := corner{int32(i), int32(k)}
			t.start[v] = c
			t.next[edgeKey{v, m.Quads[i][(k+1)%4]}] = c
		}
	}
	return t, nil
}

func (t *quadTopology) at(c corner, step int32) int32 { return t.mesh.Quads[c.quad][(c.slot+step)%4] }

// ring returns the corners around a vertex, counter-clockwise from the outside. The edge
// neighbor of a corner is at step 1, its face neighbor at step 2.
func (t *quadTopology) ring(v int32) []corner {
	first := t.start[v]
	out := []corner{first}
	for {
		last := out[len(out)-1]
		next := t.next[edgeKey{v, t.at(last, 3)}]
		if next == first {
			return out
		}
		out = append(out, next)
	}
}

func (t *quadTopology) allRings() [][]corner {
	out := make([][]corner, len(t.mesh.Vertices))
	for v := range out {
		out[v] = t.ring(int32(v))
	}
	return out
}
