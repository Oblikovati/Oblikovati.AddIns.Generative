// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"container/heap"
	"fmt"

	"oblikovati.org/generative/generative/voxel"
)

// RemeshOptions controls the all-quad cage (#20).
type RemeshOptions struct {
	CellMM  float64 // pitch of the design lattice; the accuracy limits are relative to it
	Density PatchDensity
}

// CageReport holds the measured quality of a cage.
type CageReport struct {
	Topology     TopologyReport
	RegularRatio float64 // share of vertices with valence 4
	HausdorffMM  float64 // largest distance between the cage and the isosurface
	UnfoldMM     float64 // largest shift that the repair of folded patches needed
}

const (
	// maxCageError is the largest allowed Hausdorff distance, in cells.
	maxCageError = 0.35
	// minRegular is the smallest allowed share of vertices with valence 4.
	minRegular = 0.85
	// cageAttempts limits the refinement. Each attempt makes the edges shorter.
	cageAttempts  = 4
	attemptFactor = 0.8
)

// RemeshQuads replaces the isosurface with an all-quad cage of the same topology. The edges
// follow the curvature, and their length follows the radius of the members.
//
// The method simplifies the quads of the isosurface with local operations (Tarini et al.,
// Practical quad mesh simplification, 2010), so the genus cannot change. A last split of
// every quad leaves the few irregular vertices far apart.
//
//	cage, report, err := brep.RemeshQuads(iso, brep.RemeshOptions{CellMM: 0.5})
func RemeshQuads(iso *QuadMesh, opts RemeshOptions) (*QuadMesh, CageReport, error) {
	if opts.CellMM <= 0 {
		return nil, CageReport{}, fmt.Errorf("brep: remesh with cell %g mm (expected > 0)", opts.CellMM)
	}
	if topology := Inspect(iso); !topology.ClosedManifold() {
		return nil, CageReport{}, fmt.Errorf("brep: isosurface is %+v (expected a closed oriented 2-manifold)", topology)
	}
	guide := newSurfaceGuide(iso)
	guide.measureSize(opts.Density.rule(), opts.CellMM)
	var report CageReport
	for scale, try := 1.0, 0; try < cageAttempts; scale, try = scale*attemptFactor, try+1 {
		cage, err := guide.cage(scale)
		if err != nil {
			continue
		}
		if report = measureCage(cage, iso, guide.tree); report.acceptable(iso, opts.CellMM) {
			return cage, report, nil
		}
	}
	return nil, report, fmt.Errorf("brep: best cage is %+v (expected the genus of the isosurface, regular ratio >= %g, distance <= %g mm)", report, minRegular, maxCageError*opts.CellMM)
}

func (r CageReport) acceptable(iso *QuadMesh, cellMM float64) bool {
	return r.Topology.ClosedManifold() && r.Topology.Euler() == Inspect(iso).Euler() && r.RegularRatio >= minRegular && r.HausdorffMM <= maxCageError*cellMM
}

func measureCage(cage, iso *QuadMesh, isoTree *voxel.BVH) CageReport {
	return CageReport{Topology: Inspect(cage), RegularRatio: cage.RegularRatio(), HausdorffMM: max(cage.farthestFrom(isoTree), iso.farthestFrom(voxel.BuildBVH(cage.TriangleMesh())))}
}

// farthestFrom samples the vertices, the edge centers, and the quad centers.
func (m *QuadMesh) farthestFrom(tree *voxel.BVH) float64 {
	worst := make([]float64, len(m.Quads))
	voxel.ForEachChunk(len(m.Quads), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			q := m.Quads[i]
			for k := range 4 {
				a, b := m.Vertices[q[k]], m.Vertices[q[(k+1)%4]]
				worst[i] = max(worst[i], distanceTo(tree, a), distanceTo(tree, voxel.Scale3(voxel.Add3(a, b), 0.5)))
			}
			worst[i] = max(worst[i], distanceTo(tree, meanOf(m.Vertices, q[:])))
		}
	})
	out := 0.0
	for _, d := range worst {
		out = max(out, d)
	}
	return out
}

func distanceTo(tree *voxel.BVH, p [3]float64) float64 {
	q, _ := tree.Closest(p)
	return voxel.Norm3(voxel.Sub3(p, q))
}

const (
	coarsenRounds = 5
	relaxRounds   = 12
	// relaxedChord keeps a reserve to maxCageError.
	relaxedChord = 0.7 * maxCageError
)

// cage simplifies to double the wanted edge length, splits every quad, and relaxes.
func (g *surfaceGuide) cage(scale float64) (*QuadMesh, error) {
	e := newQuadEditor(g, 2*scale)
	for range coarsenRounds {
		e.coarsen()
		e.regularize()
		e.relax(relaxRounds)
	}
	base, at := e.compact()
	fine := g.split(base, at)
	fine.relax(2 * relaxRounds)
	cage, _ := fine.compact()
	return cage, ValidateSurface(cage)
}

// diagonalQueue orders the diagonals by length, with a bonus for a better valence.
type diagonalQueue struct {
	items []queuedDiagonal
}

type queuedDiagonal struct {
	diagonal
	cost float64
}

func (h *diagonalQueue) Len() int { return len(h.items) }
func (h *diagonalQueue) Less(i, j int) bool {
	a, b := h.items[i], h.items[j]
	if a.cost != b.cost {
		return a.cost < b.cost
	}
	return a.quad < b.quad || (a.quad == b.quad && a.slot < b.slot)
}
func (h *diagonalQueue) Swap(i, j int) { h.items[i], h.items[j] = h.items[j], h.items[i] }
func (h *diagonalQueue) Push(x any)    { h.items = append(h.items, x.(queuedDiagonal)) }
func (h *diagonalQueue) Pop() any {
	last := h.items[len(h.items)-1]
	h.items = h.items[:len(h.items)-1]
	return last
}

// valenceBonus trades one unit of valence error against the length of a diagonal.
const valenceBonus = 0.05

func (e *quadEditor) cost(d diagonal) float64 { return e.length(d) - valenceBonus*float64(e.gain(d)) }

// coarsen collapses the shortest diagonals until the quads have the wanted size.
func (e *quadEditor) coarsen() {
	h := &diagonalQueue{}
	for q := range e.quads {
		e.enqueue(h, int32(q))
	}
	for h.Len() > 0 {
		d := heap.Pop(h).(queuedDiagonal)
		if e.removed(d.quad) || e.cost(d.diagonal) != d.cost {
			continue // a newer entry exists
		}
		a, _, _, _ := e.ends(d.diagonal)
		if e.collapse(d.diagonal) {
			e.enqueueAround(h, a)
		}
	}
}

// longestCollapse is the largest cost that still collapses. The mean edge length is then
// close to the wanted length.
const longestCollapse = 0.8

func (e *quadEditor) enqueue(h *diagonalQueue, q int32) {
	if e.removed(q) {
		return
	}
	for slot := range 2 {
		d := diagonal{q, slot}
		if c := e.cost(d); c < longestCollapse {
			heap.Push(h, queuedDiagonal{d, c})
		}
	}
}

// enqueueAround also covers the second ring, because its valence bonus can change.
func (e *quadEditor) enqueueAround(h *diagonalQueue, v int32) {
	seen := map[int32]bool{}
	edges, faces := e.surroundings(v)
	for _, w := range append(edges, faces...) {
		for _, q := range e.fans[w] {
			if !seen[q] {
				seen[q] = true
				e.enqueue(h, q)
			}
		}
	}
}

// longestRepair is the largest diagonal, relative to the wanted one, that collapses only to
// remove irregular vertices.
const longestRepair = 1.5

// regularize lowers the valence error until no operation helps: edges turn, and pairs of
// irregular vertices merge. Each accepted operation lowers the error, so the loop ends.
func (e *quadEditor) regularize() {
	for changed := true; changed; {
		changed = false
		for q := range int32(len(e.quads)) {
			for k := 0; k < 4 && !e.removed(q); k++ {
				changed = e.improve(q, k) || (!e.removed(q) && e.lookAhead(q, k)) || changed
			}
		}
	}
}

// improve applies one operation at corner k of q that lowers the valence error.
func (e *quadEditor) improve(q int32, k int) bool {
	if e.rotate(q, k, 1) {
		return true
	}
	d := diagonal{q, k % 2}
	return e.gain(d) > 0 && e.length(d) < longestRepair && e.collapse(d)
}

// lookAhead turns an edge without a gain when a gain follows next to it. Two irregular
// vertices that are one quad apart can then cancel. Otherwise the edge turns back.
func (e *quadEditor) lookAhead(q int32, k int) bool {
	ring, other := e.hexagon(q, k)
	before := [2][4]int32{e.quads[q], e.quads[other]}
	if !e.rotate(q, k, 0) {
		return false
	}
	for _, v := range ring {
		for _, near := range append([]int32(nil), e.fans[v]...) {
			for j := 0; j < 4 && !e.removed(near); j++ {
				if e.improve(near, j) {
					return true
				}
			}
		}
	}
	e.replacePair(q, other, before)
	return false
}

// split divides every quad into four. New vertices go to the isosurface.
func (g *surfaceGuide) split(m *QuadMesh, at []guidePoint) *quadEditor {
	fine := subdivideTopology(m)
	points := append([]guidePoint(nil), at...)
	for _, p := range fine.Vertices[len(at):] {
		points = append(points, g.project(p))
	}
	e := &quadEditor{guide: g, scale: 1, chordMM: relaxedChord * g.cellMM, at: points, quads: fine.Quads, fans: make([][]int32, len(points)), live: len(fine.Quads)}
	for i, q := range e.quads {
		for _, v := range q {
			e.fans[v] = append(e.fans[v], int32(i))
		}
	}
	return e
}

// subdivideTopology adds a vertex at the center of each edge and each quad. The vertices are
// in the order: old vertices, edges, quads.
func subdivideTopology(m *QuadMesh) *QuadMesh {
	out := &QuadMesh{Vertices: append([][3]float64(nil), m.Vertices...), Quads: make([][4]int32, 0, 4*len(m.Quads))}
	middle := map[edgeKey]int32{}
	for _, q := range m.Quads {
		for k := range 4 {
			key := undirected(q[k], q[(k+1)%4])
			if _, ok := middle[key]; !ok {
				middle[key] = int32(len(out.Vertices))
				out.Vertices = append(out.Vertices, voxel.Scale3(voxel.Add3(m.Vertices[key.from], m.Vertices[key.to]), 0.5))
			}
		}
	}
	for _, q := range m.Quads {
		center := int32(len(out.Vertices))
		out.Vertices = append(out.Vertices, meanOf(m.Vertices, q[:]))
		for k := range 4 {
			out.Quads = append(out.Quads, [4]int32{q[k], middle[undirected(q[k], q[(k+1)%4])], center, middle[undirected(q[(k+3)%4], q[k])]})
		}
	}
	return out
}

func undirected(a, b int32) edgeKey { return edgeKey{min(a, b), max(a, b)} }
