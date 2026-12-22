// SPDX-License-Identifier: Apache-2.0

// Package brep converts an optimized design into CAD geometry: a closed isosurface (#19), an
// all-quad cage (#20), NURBS patches in a B-rep definition (#21), and host features or mesh
// files (#22). Lengths are in mm until the B-rep definition, which uses the cm of the host.
package brep

import (
	"fmt"

	"oblikovati.org/generative/generative/voxel"
)

// cubeEdges lists the 12 edges of a lattice cell as corner pairs. Bit d of a corner number
// is its offset along axis d. Edges 0-3 run along X, 4-7 along Y, and 8-11 along Z.
var cubeEdges = [12][2]int{
	{0, 1}, {2, 3}, {4, 5}, {6, 7},
	{0, 2}, {1, 3}, {4, 6}, {5, 7},
	{0, 4}, {1, 5}, {2, 6}, {3, 7},
}

// cubeFaces lists the edges of the six faces of a cell.
var cubeFaces = [6][4]int{
	{4, 6, 8, 10}, {5, 7, 9, 11},
	{0, 2, 8, 9}, {1, 3, 10, 11},
	{0, 1, 4, 5}, {2, 3, 6, 7},
}

// dualExtractor makes one vertex per surface patch of a cell, and one quad per lattice edge
// that crosses the surface (dual marching cubes, Nielson 2004). On a well-composed lattice
// each cell face holds at most one contour segment, so the result is a closed 2-manifold.
type dualExtractor struct {
	lat     *ScalarLattice
	mesh    *QuadMesh
	patches map[int][12]int32 // cell -> vertex per cut edge, or -1
}

// ExtractDualSurface returns the closed quad surface at the zero level. The lattice must be
// well-composed (see WellCompose).
//
//	mesh, err := brep.ExtractDualSurface(lattice)
func ExtractDualSurface(l *ScalarLattice) (*QuadMesh, error) {
	if err := l.Validate(); err != nil {
		return nil, err
	}
	x := &dualExtractor{lat: l, mesh: &QuadMesh{}, patches: map[int][12]int32{}}
	for i := range l.Phi {
		if err := x.placeCell(i); err != nil {
			return nil, err
		}
	}
	for i := range l.Phi {
		for axis := range 3 {
			x.emitQuad(i, axis)
		}
	}
	return x.mesh, nil
}

func (x *dualExtractor) placeCell(i int) error {
	c := x.lat.coord(i)
	if !x.lat.contains(cornerNode(c, 7)) {
		return nil
	}
	phi := x.cornerValues(c)
	patchOf, count := cellPatches(phi)
	if count < 0 {
		return fmt.Errorf("brep: cell %v has a diagonal contact (expected a well-composed lattice)", c)
	}
	if count == 0 {
		return nil
	}
	x.patches[i] = shiftLabels(patchOf, int32(len(x.mesh.Vertices)))
	for p := range count {
		x.mesh.Vertices = append(x.mesh.Vertices, x.placeVertex(c, phi, patchOf, int32(p)))
	}
	return nil
}

func shiftLabels(labels [12]int32, first int32) [12]int32 {
	for e := range labels {
		if labels[e] >= 0 {
			labels[e] += first
		}
	}
	return labels
}

func (x *dualExtractor) cornerValues(c [3]int) (phi [8]float64) {
	for k := range 8 {
		phi[k] = x.lat.Phi[x.lat.index(cornerNode(c, k))]
	}
	return phi
}

func cornerNode(c [3]int, k int) [3]int { return [3]int{c[0] + k&1, c[1] + k>>1&1, c[2] + k>>2&1} }

// cellPatches groups the cut edges of a cell into surface patches. Two cut edges of one face
// belong together. The count is -1 when a face has four cut edges.
func cellPatches(phi [8]float64) (patchOf [12]int32, count int) {
	for e, k := range cubeEdges {
		patchOf[e] = -1
		if (phi[k[0]] < 0) != (phi[k[1]] < 0) {
			patchOf[e] = int32(e)
		}
	}
	for _, face := range cubeFaces {
		if !joinCutEdges(&patchOf, face) {
			return patchOf, -1
		}
	}
	return patchOf, compactLabels(&patchOf)
}

// joinCutEdges gives both cut edges of a face the same label.
func joinCutEdges(patchOf *[12]int32, face [4]int) bool {
	var cut []int
	for _, e := range face {
		if patchOf[e] >= 0 {
			cut = append(cut, e)
		}
	}
	if len(cut) != 2 {
		return len(cut) == 0
	}
	from, to := patchOf[cut[0]], patchOf[cut[1]]
	for e := range patchOf {
		if patchOf[e] == from {
			patchOf[e] = to
		}
	}
	return true
}

// compactLabels renumbers the labels to 0..count-1 in edge order.
func compactLabels(patchOf *[12]int32) int {
	rank, count := map[int32]int32{}, int32(0)
	for e, label := range patchOf {
		if label < 0 {
			continue
		}
		if _, ok := rank[label]; !ok {
			rank[label] = count
			count++
		}
		patchOf[e] = rank[label]
	}
	return int(count)
}

// placeVertex minimizes the distance to the tangent planes at the cut edges, so a sharp trim
// collar keeps its edge.
func (x *dualExtractor) placeVertex(c [3]int, phi [8]float64, patchOf [12]int32, patch int32) [3]float64 {
	var q planeFit
	for e, k := range cubeEdges {
		if patchOf[e] != patch {
			continue
		}
		t := phi[k[0]] / (phi[k[0]] - phi[k[1]])
		a, b := x.lat.PointMM(cornerNode(c, k[0])), x.lat.PointMM(cornerNode(c, k[1]))
		p := voxel.Add3(a, voxel.Scale3(voxel.Sub3(b, a), t))
		q.add(p, voxel.Normalize3(x.lat.Gradient(p)))
	}
	lo := x.lat.PointMM(c)
	const margin = 0.05 // keeps the vertices of adjacent cells apart
	return q.solve(voxel.Add3(lo, splat(margin*x.lat.PitchMM)), voxel.Add3(lo, splat((1-margin)*x.lat.PitchMM)))
}

func splat(v float64) [3]float64 { return [3]float64{v, v, v} }

// emitQuad joins the four cells around a cut lattice edge. The normal points to the outside.
func (x *dualExtractor) emitQuad(i, axis int) {
	c, s := x.lat.coord(i), x.lat.strides()
	u, v := facePairs[axis][0], facePairs[axis][1]
	if c[axis]+1 >= x.lat.Dims[axis] || c[u] == 0 || c[v] == 0 {
		return
	}
	inside := x.lat.Phi[i] < 0
	if inside == (x.lat.Phi[i+s[axis]] < 0) {
		return
	}
	cells := [4]int{i - s[u] - s[v], i - s[v], i, i - s[u]} // counter-clockwise around +axis
	var quad [4]int32
	for k, cell := range cells {
		quad[k] = x.patches[cell][cutEdgeSlot(axis, k)]
	}
	if !inside {
		quad[1], quad[3] = quad[3], quad[1]
	}
	x.mesh.Quads = append(x.mesh.Quads, quad)
}

// cutEdgeSlot returns the edge number, in the k-th cell around a lattice edge, of that edge.
func cutEdgeSlot(axis, k int) int {
	atU, atV := k == 0 || k == 3, k == 0 || k == 1 // the edge is on the far side of the cell
	corner := 0
	if atU {
		corner |= 1 << facePairs[axis][0]
	}
	if atV {
		corner |= 1 << facePairs[axis][1]
	}
	for e := 4 * axis; e < 4*axis+4; e++ {
		if cubeEdges[e][0] == corner {
			return e
		}
	}
	return -1
}
