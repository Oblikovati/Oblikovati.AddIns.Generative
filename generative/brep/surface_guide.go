// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"fmt"
	"math"

	"oblikovati.org/generative/generative/voxel"
)

// surfaceGuide tells the remesher, at every point of the isosurface, the direction and the
// length of the quad edges.
type surfaceGuide struct {
	mesh    *QuadMesh
	tree    *voxel.BVH
	tris    [][3]int32
	near    [][]int32
	normals [][3]float64
	bend    []symTensor
	across  [][3]float64 // direction of the largest curvature
	most    []float64    // absolute value of the largest curvature
	dir     [][3]float64 // one arm of the 4-fold cross
	trust   []float64    // 0 where the curvature gives no direction, 1 on a cylinder
	radius  []float64    // of the member at the vertex
	size    []float64    // edge length
	strict  []bool       // places where an earlier cage was too far away
	cellMM  float64      // accuracy of the cage
	chordMM float64      // largest distance of a base quad from the isosurface
}

// guidePoint is a projected point with its guide values.
type guidePoint struct {
	at, normal, dir [3]float64
	trust, size     float64
	strict          bool
	// across is the direction of the largest curvature, and bend is that curvature.
	across [3]float64
	bend   float64
}

func newSurfaceGuide(m *QuadMesh) *surfaceGuide {
	g := &surfaceGuide{mesh: m, tris: m.Triangles(), near: m.edgeNeighbors(), normals: m.VertexNormals()}
	welded := m.TriangleMesh()
	for i := range welded.Tris {
		welded.Tris[i].FaceTag = i // the tree reorders the triangles
	}
	g.tree = voxel.BuildBVH(welded)
	g.bend = blurTensors(curvatureTensors(m.Vertices, g.normals, g.near), g.near, 4)
	g.orient()
	return g
}

const crossRounds = 40

// orient starts from the principal directions and smooths the 4-RoSy field. Neighbors compare
// the closest arms of their crosses (Jakob et al., Instant Field-Aligned Meshes, 2015).
func (g *surfaceGuide) orient() {
	n := len(g.mesh.Vertices)
	g.dir, g.trust = make([][3]float64, n), make([]float64, n)
	g.most = make([]float64, n)
	for i := range n {
		dir, k1, k2 := g.bend[i].principal(g.normals[i])
		g.dir[i], g.trust[i] = dir, (math.Abs(k1)-math.Abs(k2))/(math.Abs(k1)+math.Abs(k2)+1e-12)
		g.most[i] = math.Abs(k1)
	}
	g.across = append([][3]float64(nil), g.dir...)
	for range crossRounds {
		for i := range n {
			g.dir[i] = g.relaxCross(i, g.across[i])
		}
	}
}

func (g *surfaceGuide) relaxCross(i int, start [3]float64) [3]float64 {
	n := g.normals[i]
	sum := voxel.Scale3(closestArm(g.dir[i], start, n), 4*g.trust[i])
	for _, j := range g.near[i] {
		sum = voxel.Add3(sum, closestArm(g.dir[i], g.dir[j], g.normals[j]))
	}
	flat := voxel.Normalize3(voxel.Sub3(sum, voxel.Scale3(n, voxel.Dot3(sum, n))))
	if voxel.Norm3(flat) == 0 {
		return g.dir[i]
	}
	return flat
}

// closestArm returns the arm of the cross (dir, normal) that is closest to want.
func closestArm(want, dir, normal [3]float64) [3]float64 {
	side := voxel.Cross3Vec(normal, dir)
	a, b := voxel.Dot3(want, dir), voxel.Dot3(want, side)
	if math.Abs(b) > math.Abs(a) {
		dir, a = side, b
	}
	if a < 0 {
		return voxel.Scale3(dir, -1)
	}
	return dir
}

// project moves p to the isosurface.
func (g *surfaceGuide) project(p [3]float64) guidePoint {
	q, hit := g.tree.Closest(p)
	t := g.tris[g.tree.Tris[hit].FaceTag]
	w := g.barycentric(q, t)
	out := guidePoint{at: q}
	best := 0
	for k, v := range t {
		out.normal = voxel.Add3(out.normal, voxel.Scale3(g.normals[v], w[k]))
		out.trust += w[k] * g.trust[v]
		out.size += w[k] * g.size[v]
		out.strict = out.strict || g.strict[v]
		if w[k] > w[best] {
			best = k
		}
	}
	v := t[best]
	out.normal, out.dir, out.across, out.bend = voxel.Normalize3(out.normal), g.dir[v], g.across[v], g.most[v]
	return out
}

// projectAlong moves p along the normal of the coarse mesh to the isosurface. The closest
// point of a quad that cuts across a sharp edge is on one of the two faces, but the normal
// leads to the edge.
func (g *surfaceGuide) projectAlong(p, normal [3]float64) guidePoint {
	at, unit := p, voxel.Normalize3(normal)
	for range 20 {
		q, hit := g.tree.Closest(at)
		gap := voxel.Sub3(q, at)
		step := voxel.Norm3(gap)
		if step < 0.01*g.cellMM {
			break
		}
		if voxel.Dot3(gap, g.mesh.triangleNormal(g.tris[g.tree.Tris[hit].FaceTag])) < 0 {
			step = -step // outside
		}
		at = voxel.Add3(at, voxel.Scale3(unit, step))
	}
	if voxel.Norm3(voxel.Sub3(at, p)) > 3*distanceTo(g.tree, p) {
		return g.project(p) // the normal does not meet the surface near p
	}
	return g.project(at)
}

// vertexPoint returns the guide values at vertex i.
func (g *surfaceGuide) vertexPoint(i int) guidePoint {
	return guidePoint{at: g.mesh.Vertices[i], normal: g.normals[i], dir: g.dir[i], trust: g.trust[i], size: g.size[i], strict: g.strict[i], across: g.across[i], bend: g.most[i]}
}

func (g *surfaceGuide) barycentric(q [3]float64, t [3]int32) (w [3]float64) {
	n := g.mesh.triangleNormal(t)
	total := voxel.Dot3(n, n)
	if total == 0 {
		return [3]float64{1, 0, 0}
	}
	for k := range 3 {
		a, b := g.mesh.Vertices[t[(k+1)%3]], g.mesh.Vertices[t[(k+2)%3]]
		w[k] = min(max(voxel.Dot3(voxel.Cross3Vec(voxel.Sub3(a, q), voxel.Sub3(b, q)), n)/total, 0), 1)
	}
	return w
}

// PatchDensity selects the number of patches of the solid.
type PatchDensity int

const (
	// PatchStandard follows the shape with about eight patches around a member.
	PatchStandard PatchDensity = iota
	// PatchCoarse gives the smallest file and the fastest host operations, with a tolerance of
	// about one cell.
	PatchCoarse
	// PatchFine gives the best accuracy.
	PatchFine
)

// PatchDensities returns the choices for the user interface.
//
//	for _, d := range brep.PatchDensities() { options = append(options, d.Label()) }
func PatchDensities() []PatchDensity { return []PatchDensity{PatchCoarse, PatchStandard, PatchFine} }

// Label returns the display name.
//
//	name := brep.PatchFine.Label() // "Fine"
func (d PatchDensity) Label() string {
	switch d {
	case PatchCoarse:
		return "Coarse"
	case PatchFine:
		return "Fine"
	default:
		return "Standard"
	}
}

// PatchDensityByLabel finds a density by its display name.
//
//	d, err := brep.PatchDensityByLabel("Coarse")
func PatchDensityByLabel(label string) (PatchDensity, error) {
	for _, d := range PatchDensities() {
		if d.Label() == label {
			return d, nil
		}
	}
	return PatchStandard, fmt.Errorf("brep: patch density %q (expected Coarse, Standard, or Fine)", label)
}

// edgeRule limits the edge length by the member radius and by the chord error.
type edgeRule struct {
	perRadius  float64
	chordCells float64 // chord error in cells
}

func (d PatchDensity) rule() edgeRule {
	switch d {
	case PatchCoarse:
		return edgeRule{1.3, 0.2}
	case PatchFine:
		return edgeRule{0.6, 0.07}
	default:
		return edgeRule{0.9, 0.13}
	}
}

// accuracyCells is the cell size of the accuracy limits, in lattice cells. Coarse gives up
// accuracy for a small body. The other densities keep the detail of the lattice.
func (d PatchDensity) accuracyCells() float64 {
	if d == PatchCoarse {
		return 3
	}
	return 1
}

const (
	longestEdge = 12.0 // cells, for flat regions
	sizeGrowth  = 0.25 // change of the edge length per length on the surface
	// baseChord: the split halves the edges of the base mesh, which divides the chord error of
	// a round surface by about four, except where the quads are unequal.
	baseChord = 3.5
)

// measureRadius finds the member radius at each vertex. The lattice cannot show a member
// that is thinner than two of its cells.
func (g *surfaceGuide) measureRadius(latticeMM float64) {
	g.radius = make([]float64, len(g.mesh.Vertices))
	voxel.ForEachChunk(len(g.radius), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			g.radius[i] = max(g.memberRadius(i, latticeMM), latticeMM)
		}
	})
}

// measureSize sets the edge length from the member radius and the curvature.
func (g *surfaceGuide) measureSize(rule edgeRule, cellMM float64) {
	g.size, g.strict = make([]float64, len(g.mesh.Vertices)), make([]bool, len(g.mesh.Vertices))
	g.cellMM, g.chordMM = cellMM, baseChord*rule.chordCells*cellMM
	for i, radius := range g.radius {
		chord := math.Sqrt(8 * rule.chordCells * cellMM / (g.most[i] + 1e-12))
		// A member thinner than the accuracy gets shorter edges only if its cage fails.
		g.size[i] = min(rule.perRadius*max(radius, cellMM), chord, longestEdge*cellMM)
	}
	g.smoothSize()
}

func (g *surfaceGuide) smoothSize() {
	for g.limitGrowth() {
	}
}

// oppositeWall is the cosine between the normals of two walls of one member. tol: angular
const oppositeWall = -0.5

// memberRadius shrinks a ball that touches the surface at vertex i until it fits inside
// (Ma et al., 3D medial axis point approximation, 2012). A contact closer than one cell is
// the start point again, or roughness of the lattice.
//
// The ball also shrinks to nothing at a sharp edge, where nothing is thin. So a contact
// counts only on a wall that looks to the other side.
func (g *surfaceGuide) memberRadius(i int, cellMM float64) float64 {
	p, n := g.mesh.Vertices[i], g.normals[i]
	r := voxel.Norm3(voxel.Sub3(g.tree.Nodes[0].Max, g.tree.Nodes[0].Min))
	member := r
	for range 30 {
		center := voxel.Sub3(p, voxel.Scale3(n, r))
		q, tri := g.tree.Closest(center)
		chord := voxel.Sub3(p, q)
		depth := voxel.Dot3(n, chord)
		next := voxel.Dot3(chord, chord) / (2 * depth)
		if voxel.Norm3(chord) < cellMM || depth <= 0 || next > 0.98*r {
			break
		}
		r = next
		if wall := voxel.Normalize3(g.mesh.triangleNormal(g.tris[g.tree.Tris[tri].FaceTag])); voxel.Dot3(n, wall) < oppositeWall {
			member = r
		}
	}
	return member
}

func (g *surfaceGuide) limitGrowth() bool {
	changed := false
	for i, near := range g.near {
		for _, j := range near {
			most := g.size[j] + sizeGrowth*voxel.Norm3(voxel.Sub3(g.mesh.Vertices[i], g.mesh.Vertices[j]))
			if g.size[i] > most*(1+1e-9) {
				g.size[i], changed = most, true
			}
		}
	}
	return changed
}
