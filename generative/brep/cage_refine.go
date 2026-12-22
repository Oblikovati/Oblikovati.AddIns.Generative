// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"slices"

	"oblikovati.org/generative/generative/voxel"
)

// weakSpot is a place where the cage is not good enough.
type weakSpot struct {
	at      [3]float64
	reachMM float64
	quad    int32 // of the cage, or none when the isosurface sticks out of the cage
	vertex  int32 // of the isosurface at the largest distance
	crossed bool  // the quad crosses another one
}

const none = int32(-1)

// inspect measures the cage and lists the places that need shorter edges.
func (g *surfaceGuide) inspect(cage *QuadMesh) (CageReport, []weakSpot) {
	report := CageReport{Topology: Inspect(cage), RegularRatio: cage.RegularRatio()}
	tree := voxel.BuildBVH(cage.TriangleMesh())
	there, back := cage.distances(g.tree), g.mesh.distances(tree)
	report.HausdorffMM = max(slices.Max(there), slices.Max(back))
	weak := cage.crossedSpots()
	for _, q := range above(there, maxCageError*g.cellMM) {
		weak = append(weak, cage.spotAt(q))
	}
	for _, q := range above(back, maxCageError*g.cellMM) {
		weak = append(weak, g.exposedSpot(q, tree))
	}
	if len(weak) == 0 && report.RegularRatio < minRegular {
		weak = cage.irregularSpots()
	}
	return report, weak
}

// above returns the positions of the values over the limit.
func above(values []float64, limit float64) []int32 {
	var out []int32
	for i, v := range values {
		if v > limit {
			out = append(out, int32(i))
		}
	}
	return out
}

func (m *QuadMesh) crossedSpots() []weakSpot {
	var out []weakSpot
	for _, pair := range SelfIntersections(m) {
		for _, q := range pair {
			spot := m.spotAt(q)
			spot.crossed = true
			out = append(out, spot)
		}
	}
	return out
}

func (m *QuadMesh) spotAt(q int32) weakSpot {
	center := meanOf(m.Vertices, m.Quads[q][:])
	return weakSpot{at: center, reachMM: voxel.Norm3(voxel.Sub3(m.Vertices[m.Quads[q][0]], center)), quad: q, vertex: none}
}

// exposedSpot describes a quad of the isosurface that is too far from the cage.
func (g *surfaceGuide) exposedSpot(quad int32, cage *voxel.BVH) weakSpot {
	out := weakSpot{quad: none}
	for _, v := range g.mesh.Quads[quad] {
		if d := distanceTo(cage, g.mesh.Vertices[v]); d >= out.reachMM {
			out.at, out.reachMM, out.vertex = g.mesh.Vertices[v], d, v
		}
	}
	return out
}

// irregularSpots returns the quads with a corner of another valence than 4. Smaller quads
// around them make their share smaller.
func (m *QuadMesh) irregularSpots() []weakSpot {
	var out []weakSpot
	valence := m.Valences()
	for i, q := range m.Quads {
		for _, v := range q {
			if valence[v] != 4 {
				out = append(out, m.spotAt(int32(i)))
				break
			}
		}
	}
	return out
}

// refineAt makes the edges shorter around the weak places, and lets no operation there use
// the reserve of the last split. It also lowers this reserve for the whole cage, because a
// new cage has its weak places somewhere else. The growth limit spreads the change over the neighborhood.
func (g *surfaceGuide) refineAt(weak []weakSpot) {
	const factor = 0.7
	g.chordMM = max(factor*g.chordMM, min(g.chordMM, relaxedChord*g.cellMM))
	hit := make([]bool, len(g.size))
	voxel.ForEachChunk(len(hit), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			for _, spot := range weak {
				if voxel.Norm3(voxel.Sub3(g.mesh.Vertices[i], spot.at)) <= spot.reachMM+g.size[i]/2 {
					hit[i] = true
					break
				}
			}
		}
	})
	for i, h := range hit {
		if h {
			g.size[i] *= factor
			g.strict[i] = true
		}
	}
	g.smoothSize()
}
