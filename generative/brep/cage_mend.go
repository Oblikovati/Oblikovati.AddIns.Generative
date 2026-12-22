// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"slices"

	"oblikovati.org/generative/generative/voxel"
)

// mendRounds limits the direct repair. A place that stays weak needs shorter edges.
const mendRounds = 15

// mend repairs the few weak places of a complete cage by vertex moves. The connectivity
// stays the same.
func (e *quadEditor) mend() (*QuadMesh, CageReport, []weakSpot) {
	for round := 0; ; round++ {
		cage, _ := e.compact()
		report, weak := e.guide.inspect(cage)
		if len(weak) == 0 || round == mendRounds {
			return cage, report, weak
		}
		for _, spot := range weak {
			switch {
			case spot.crossed:
				e.uncross(spot.quad)
			case spot.quad == none:
				e.cover(e.guide.vertexPoint(int(spot.vertex)))
			case e.reseat(spot.quad): // the edge position does not matter before that
			default:
				e.cover(e.guide.projectAlong(spot.at, cage.quadNormal(cage.Quads[spot.quad])))
			}
		}
	}
}

// cover moves the nearest cage vertex to a point of the isosurface that is too far away. The
// point is on a sharp edge in most cases, and the vertex is next to it.
func (e *quadEditor) cover(to guidePoint) {
	const candidates = 3
	for _, v := range e.nearestVertices(to.at, candidates) {
		if e.fitsAround(v, to, none, facesOutward) {
			e.at[v] = to
			return
		}
	}
}

func (e *quadEditor) nearestVertices(p [3]float64, count int) []int32 {
	var out []int32
	distance := func(v int32) float64 { return voxel.Norm3(voxel.Sub3(e.at[v].at, p)) }
	for v := range int32(len(e.at)) {
		at, _ := slices.BinarySearchFunc(out, distance(v), func(w int32, d float64) int {
			if distance(w) < d {
				return -1
			}
			return 1
		})
		if at < count {
			out = slices.Insert(out, at, v)
			out = out[:min(len(out), count)]
		}
	}
	return out
}

// reseat puts the corners of a quad back on the isosurface, for example after uncross. It
// reports whether a corner moved.
func (e *quadEditor) reseat(q int32) (moved bool) {
	const onSurface = 0.05 // cells
	for _, v := range e.quads[q] {
		if e.guide.tree.Within(e.at[v].at, onSurface*e.guide.cellMM) {
			continue
		}
		if to := e.guide.project(e.at[v].at); e.fitsAround(v, to, none, facesOutward) {
			e.at[v], moved = to, true
		}
	}
	return moved
}

// uncross moves the corners of a crossing quad halfway to the center of their neighbors. The
// new position is not on the isosurface: in a narrow fold, the closest point can be on the
// other side of the fold.
func (e *quadEditor) uncross(q int32) {
	for _, v := range e.quads[q] {
		edges, _ := e.surroundings(v)
		var sum [3]float64
		for _, w := range edges {
			sum = voxel.Add3(sum, e.at[w].at)
		}
		middle := voxel.Scale3(sum, 1/float64(len(edges)))
		e.at[v].at = voxel.Scale3(voxel.Add3(e.at[v].at, middle), 0.5)
	}
}
