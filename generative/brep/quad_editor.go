// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"math"
	"slices"

	"oblikovati.org/generative/generative/voxel"
)

// quadEditor changes the connectivity of a closed quad mesh with local operations. Every
// operation keeps an all-quad, closed, oriented 2-manifold of the same genus.
type quadEditor struct {
	guide *surfaceGuide
	at    []guidePoint
	scale float64 // edge length of the mesh relative to the guide
	// chordMM is the largest distance of a changed quad from the isosurface.
	chordMM float64
	quads   [][4]int32 // a removed quad has the corners -1
	fans    [][]int32  // quads per vertex
	live    int
}

const (
	minValence = 3
	maxValence = 6
)

// baseScale is the edge length before the last split, which halves it.
const baseScale = 2

func newQuadEditor(g *surfaceGuide) *quadEditor {
	e := &quadEditor{guide: g, scale: baseScale, chordMM: g.chordMM, quads: slices.Clone(g.mesh.Quads), live: len(g.mesh.Quads)}
	e.at, e.fans = make([]guidePoint, len(g.mesh.Vertices)), make([][]int32, len(g.mesh.Vertices))
	voxel.ForEachChunk(len(e.at), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			e.at[i] = g.vertexPoint(i)
		}
	})
	for i, q := range e.quads {
		for _, v := range q {
			e.fans[v] = append(e.fans[v], int32(i))
		}
	}
	return e
}

func (e *quadEditor) valence(v int32) int { return len(e.fans[v]) }

func (e *quadEditor) removed(q int32) bool { return e.quads[q][0] < 0 }

// surroundings returns the edge neighbors of v, and the opposite corners of its quads.
func (e *quadEditor) surroundings(v int32) (edges, faces []int32) {
	for _, q := range e.fans[v] {
		k := slices.Index(e.quads[q][:], v)
		edges = append(edges, e.quads[q][(k+1)%4])
		faces = append(faces, e.quads[q][(k+2)%4])
	}
	return edges, faces
}

// energy is the total valence error of the given valences.
func energy(valences ...int) int {
	sum := 0
	for _, n := range valences {
		sum += (n - 4) * (n - 4)
	}
	return sum
}

// diagonal is a quad with the corner pair slot and slot+2.
type diagonal struct {
	quad int32
	slot int
}

func (e *quadEditor) ends(d diagonal) (a, b, c, o int32) {
	q := e.quads[d.quad]
	return q[d.slot], q[(d.slot+1)%4], q[(d.slot+2)%4], q[(d.slot+3)%4]
}

// length returns the length of a diagonal relative to the diagonal of a quad with the wanted
// edge length.
func (e *quadEditor) length(d diagonal) float64 {
	const root2 = 1.4142135623730951
	a, _, c, _ := e.ends(d)
	want := e.scale * (e.at[a].size + e.at[c].size) / 2
	return voxel.Norm3(voxel.Sub3(e.at[a].at, e.at[c].at)) / (root2 * want)
}

// gain is the reduction of the valence error when the diagonal collapses.
func (e *quadEditor) gain(d diagonal) int {
	a, b, c, o := e.ends(d)
	va, vb, vc, vo := e.valence(a), e.valence(b), e.valence(c), e.valence(o)
	return energy(va, vb, vc, vo) - energy(va+vc-2, vb-1, vo-1)
}

// collapsible checks that a and c have no neighbor in common outside the quad. The merged
// vertex then has one fan, and no handle closes.
func (e *quadEditor) collapsible(d diagonal) bool {
	a, b, c, o := e.ends(d)
	if e.valence(a)+e.valence(c)-2 > maxValence || min(e.valence(b), e.valence(o)) <= minValence {
		return false
	}
	edgesA, facesA := e.surroundings(a)
	edgesC, facesC := e.surroundings(c)
	aroundC := slices.Concat(edgesC, facesC)
	for _, v := range slices.Concat(edgesA, facesA) {
		if v != b && v != o && v != c && slices.Contains(aroundC, v) {
			return false
		}
	}
	return true
}

// collapse merges the ends of a diagonal, if the quads around them stay valid.
func (e *quadEditor) collapse(d diagonal) bool {
	if !e.collapsible(d) {
		return false
	}
	a, b, c, o := e.ends(d)
	merged := e.guide.project(e.mergePoint(a, c))
	if !e.fitsAround(a, merged, d.quad, e.validQuad) || !e.fitsAround(c, merged, d.quad, e.validQuad) {
		return false
	}
	e.quads[d.quad] = [4]int32{-1, -1, -1, -1}
	e.live--
	for _, v := range [4]int32{a, b, c, o} {
		e.leaveFan(v, d.quad)
	}
	for _, q := range e.fans[c] {
		e.quads[q][slices.Index(e.quads[q][:], c)] = a
	}
	e.fans[a], e.fans[c], e.at[a] = append(e.fans[a], e.fans[c]...), nil, merged
	return true
}

// mergePoint keeps the end with the clearly larger curvature in place, so that vertices stay
// on the sharp edges of a plate.
func (e *quadEditor) mergePoint(a, c int32) [3]float64 {
	const clearly = 1.5
	switch p, q := e.at[a], e.at[c]; {
	case p.bend > clearly*q.bend:
		return p.at
	case q.bend > clearly*p.bend:
		return q.at
	default:
		return voxel.Scale3(voxel.Add3(p.at, q.at), 0.5)
	}
}

func (e *quadEditor) leaveFan(v, q int32) {
	k := slices.Index(e.fans[v], q)
	e.fans[v] = slices.Delete(e.fans[v], k, k+1)
}

// validQuad also limits the distance of a quad from the isosurface. Without this limit, a
// quad can cut through a thin member.
func (e *quadEditor) validQuad(p [4]guidePoint) bool {
	if !facesOutward(p) {
		return false
	}
	return e.cutsNoCorner(p) && e.staysNear(p, e.chordLimit(p))
}

// staysNear compares the values of chord with a limit.
func (e *quadEditor) staysNear(p [4]guidePoint, limit float64) bool {
	var center [3]float64
	for k := range 4 {
		center = voxel.Add3(center, voxel.Scale3(p[k].at, 0.25))
		if !e.guide.tree.Within(voxel.Scale3(voxel.Add3(p[k].at, p[(k+1)%4].at), 0.5), limit) {
			return false
		}
	}
	return e.guide.tree.Within(center, limit)
}

// cutsNoCorner limits the height of the corner that an edge or a diagonal cuts off. The
// split does not repair this error, and the samples of chord do not see it, because they
// measure only from the quad to the isosurface.
func (e *quadEditor) cutsNoCorner(p [4]guidePoint) bool {
	strict := isStrict(p)
	for _, k := range [6][2]int{{0, 1}, {1, 2}, {2, 3}, {3, 0}, {0, 2}, {1, 3}} {
		a, b := &p[k[0]], &p[k[1]]
		if cornerHeight(a, b) > maxCageError*e.guide.cellMM && (strict || e.isSharp(a, b)) {
			return false
		}
	}
	return true
}

func isStrict(p [4]guidePoint) bool { return p[0].strict || p[1].strict || p[2].strict || p[3].strict }

// isSharp reports whether the surface between two points has an edge: the normal turns more
// than the curvature at the points explains, or the radius is below two cells.
func (e *quadEditor) isSharp(a, b *guidePoint) bool {
	const excess = 1.5
	bend := max(a.bend, b.bend)
	turn := math.Acos(min(max(voxel.Dot3(a.normal, b.normal), -1), 1))
	return bend*2*e.guide.cellMM > 1 || turn > excess*bend*voxel.Norm3(voxel.Sub3(a.at, b.at))
}

// cornerHeight is the height of the triangle between two points and the line where their
// tangent planes meet. It is zero when the planes meet on the other side.
func cornerHeight(a, b *guidePoint) float64 {
	along := voxel.Sub3(b.at, a.at)
	length := voxel.Norm3(along)
	if length == 0 {
		return 0
	}
	sinA, sinB := voxel.Dot3(along, a.normal)/length, -voxel.Dot3(along, b.normal)/length
	if sinA*sinB <= 0 {
		return 0
	}
	sinA, sinB = min(math.Abs(sinA), 1), min(math.Abs(sinB), 1)
	return length * sinA * sinB / (sinA*math.Sqrt(1-sinB*sinB) + sinB*math.Sqrt(1-sinA*sinA) + 1e-12)
}

// chord returns the largest distance of the edge centers and the quad center from the
// isosurface.
func (e *quadEditor) chord(p [4]guidePoint) float64 {
	var center [3]float64
	far := 0.0
	for k := range 4 {
		center = voxel.Add3(center, voxel.Scale3(p[k].at, 0.25))
		far = max(far, distanceTo(e.guide.tree, voxel.Scale3(voxel.Add3(p[k].at, p[(k+1)%4].at), 0.5)))
	}
	return max(far, distanceTo(e.guide.tree, center))
}

// chordPerEdge limits the distance also by the wanted edge length, which is small at a thin
// member: the accuracy of a coarse cage can be larger than the member.
const chordPerEdge = 0.275

func (e *quadEditor) chordLimit(p [4]guidePoint) float64 {
	limit := e.chordMM
	if isStrict(p) {
		limit = min(limit, relaxedChord*e.guide.cellMM)
	}
	return min(limit, chordPerEdge*e.scale*min(p[0].size, p[1].size, p[2].size, p[3].size))
}

// fitsAround reports whether the quads of v, without skip, stay valid when v moves.
func (e *quadEditor) fitsAround(v int32, to guidePoint, skip int32, valid func([4]guidePoint) bool) bool {
	for _, q := range e.fans[v] {
		if q == skip {
			continue
		}
		var p [4]guidePoint
		for k, w := range e.quads[q] {
			if p[k] = e.at[w]; w == v {
				p[k] = to
			}
		}
		if !valid(p) {
			return false
		}
	}
	return true
}

// facesOutward compares the normal at each corner of a quad with the surface.
func facesOutward(p [4]guidePoint) bool {
	const flattest = 0.15 // tol: angular, cosine to the surface normal
	for k := range 4 {
		n := voxel.Cross3Vec(voxel.Sub3(p[(k+1)%4].at, p[k].at), voxel.Sub3(p[(k+3)%4].at, p[k].at))
		if voxel.Dot3(voxel.Normalize3(n), p[k].normal) < flattest {
			return false
		}
	}
	return true
}

// hexagon returns the ring around the quads at both sides of the edge from corner k of q.
// ring[0] and ring[3] are the ends of the edge.
func (e *quadEditor) hexagon(q int32, k int) (ring [6]int32, other int32) {
	u, v := e.quads[q][k], e.quads[q][(k+1)%4]
	for _, other = range e.fans[u] {
		if other != q && slices.Contains(e.quads[other][:], v) {
			break
		}
	}
	j := slices.Index(e.quads[other][:], u)
	return [6]int32{v, e.quads[q][(k+2)%4], e.quads[q][(k+3)%4], u, e.quads[other][(j+1)%4], e.quads[other][(j+2)%4]}, other
}

// rotate turns the edge at corner k of q inside its hexagon when that lowers the valence
// error by at least the given number.
func (e *quadEditor) rotate(q int32, k, least int) bool {
	ring, other := e.hexagon(q, k)
	if repeats(ring) || e.valence(ring[0]) <= minValence || e.valence(ring[3]) <= minValence {
		return false
	}
	first, second := 1, 2
	if e.rotationGain(ring, 2) > e.rotationGain(ring, 1) {
		first, second = 2, 1
	}
	for _, turn := range [2]int{first, second} {
		if e.rotationGain(ring, turn) >= least && e.turnFits(ring, turn) {
			e.applyTurn(ring, turn, q, other)
			return true
		}
	}
	return false
}

func repeats(ring [6]int32) bool {
	for i := range ring {
		if slices.Contains(ring[i+1:], ring[i]) {
			return true
		}
	}
	return false
}

func (e *quadEditor) rotationGain(ring [6]int32, turn int) int {
	u, v, va, vc := e.valence(ring[3]), e.valence(ring[0]), e.valence(ring[turn]), e.valence(ring[turn+3])
	if va >= maxValence || vc >= maxValence {
		return -1
	}
	return energy(u, v, va, vc) - energy(u-1, v-1, va+1, vc+1)
}

func (e *quadEditor) adjacent(a, c int32) bool {
	edges, faces := e.surroundings(a)
	return slices.Contains(edges, c) || slices.Contains(faces, c)
}

func turned(ring [6]int32, turn int) (first, second [4]int32) {
	r := func(k int) int32 { return ring[(turn+k)%6] }
	return [4]int32{r(0), r(1), r(2), r(3)}, [4]int32{r(3), r(4), r(5), r(0)}
}

func (e *quadEditor) turnFits(ring [6]int32, turn int) bool {
	if e.adjacent(ring[turn], ring[turn+3]) {
		return false
	}
	first, second := turned(ring, turn)
	for _, q := range [2][4]int32{first, second} {
		if !e.validQuad([4]guidePoint{e.at[q[0]], e.at[q[1]], e.at[q[2]], e.at[q[3]]}) {
			return false
		}
	}
	return true
}

func (e *quadEditor) applyTurn(ring [6]int32, turn int, q, other int32) {
	first, second := turned(ring, turn)
	e.replacePair(q, other, [2][4]int32{first, second})
}

// replacePair gives two adjacent quads new corners.
func (e *quadEditor) replacePair(q, other int32, corners [2][4]int32) {
	for _, old := range [2]int32{q, other} {
		for _, v := range e.quads[old] {
			e.leaveFan(v, old)
		}
	}
	e.quads[q], e.quads[other] = corners[0], corners[1]
	for _, fresh := range [2]int32{q, other} {
		for _, v := range e.quads[fresh] {
			e.fans[v] = append(e.fans[v], fresh)
		}
	}
}

// compact returns the mesh without the removed vertices and quads.
func (e *quadEditor) compact() (*QuadMesh, []guidePoint) {
	out, index := &QuadMesh{Quads: make([][4]int32, 0, e.live)}, make([]int32, len(e.at))
	var at []guidePoint
	for v := range e.at {
		if len(e.fans[v]) > 0 {
			index[v] = int32(len(at))
			at = append(at, e.at[v])
			out.Vertices = append(out.Vertices, e.at[v].at)
		}
	}
	for i, q := range e.quads {
		if !e.removed(int32(i)) {
			out.Quads = append(out.Quads, [4]int32{index[q[0]], index[q[1]], index[q[2]], index[q[3]]})
		}
	}
	return out, at
}
