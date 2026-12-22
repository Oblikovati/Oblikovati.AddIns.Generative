// SPDX-License-Identifier: Apache-2.0

// Package preview implements the one-click Fusion-style Live 3D Previewer
// running 15 coarse (<= 64^3) MGCG-SIMP steps in <1.5 s and streaming a fast
// Marching-Cubes iso-surface preview mesh to ClientGraphics.AddMesh as the user
// adjusts loads and obstacles (M2-F10 #10).
package preview

import (
	"math"

	"oblikovati.org/generative/generative/voxel"
)

const cmToMM = voxel.CMToMM

// Mesh holds an extracted Marching-Cubes triangle surface in host database units (cm).
type Mesh struct {
	CoordsCM []float64
	Indices  []int
}

// ExtractIsoSurface runs regular-grid Marching Cubes (via 6-tetrahedra Kuhn
// decomposition of each dual density cell, guaranteeing a 100% manifold,
// crack-free triangulation without ambiguous face saddle cases) over the
// nodal density field at isoLevel (typically 0.45) and outputs coordinates in
// host centimeters (#10).
//
//	mesh := preview.ExtractIsoSurface(originMM, pitchMM, dims, cellRho, 0.45)
func ExtractIsoSurface(originMM [3]float64, pitchMM float64, dims [3]int, cellRho []float64, isoLevel float64) Mesh {
	nx, ny, nz := dims[0], dims[1], dims[2]
	if nx <= 0 || ny <= 0 || nz <= 0 || len(cellRho) < nx*ny*nz {
		return Mesh{}
	}
	for d := range originMM {
		originMM[d] -= pitchMM
	}
	nodal := averageCellToNodalField(nx+2, ny+2, nz+2, padWithVoid(nx, ny, nz, cellRho))
	return marchKuhnCubes(originMM, pitchMM, nx+2, ny+2, nz+2, nodal, isoLevel)
}

// padWithVoid adds one empty layer on all sides. Without it, a solid cell on the border of
// the lattice has no outer neighbour, and the surface stays open there (#16).
func padWithVoid(nx, ny, nz int, cellRho []float64) []float64 {
	out := make([]float64, (nx+2)*(ny+2)*(nz+2))
	for z := range nz {
		for y := range ny {
			row := (z*ny + y) * nx
			copy(out[((z+1)*(ny+2)+y+1)*(nx+2)+1:], cellRho[row:row+nx])
		}
	}
	return out
}

func averageCellToNodalField(nx, ny, nz int, cellRho []float64) []float64 {
	nnx, nny, nnz := nx+1, ny+1, nz+1
	sum := make([]float64, nnx*nny*nnz)
	for idx := range nx * ny * nz {
		if val := cellRho[idx]; val > 0 {
			cx, cy, cz := idx%nx, (idx/nx)%ny, idx/(nx*ny)
			scatterCellToCorners(sum, nnx, nny, cx, cy, cz, val)
		}
	}
	// Divide interior nodes by 8 so exterior boundary drops smoothly to 0 across the skin!
	for i := range sum {
		sum[i] *= 0.125
	}
	return sum
}

func scatterCellToCorners(sum []float64, nnx, nny, cx, cy, cz int, val float64) {
	for c := range 8 {
		dx, dy, dz := c&1, (c>>1)&1, (c>>2)&1
		sum[((cz+dz)*nny+(cy+dy))*nnx+(cx+dx)] += val
	}
}

// kuhnTets partitions a unit cube [0..7] into 6 consistently oriented tetrahedra sharing
// the main body diagonal (0 -> 6).
var kuhnTets = [6][4]int{
	{0, 5, 1, 6},
	{0, 1, 2, 6},
	{0, 2, 3, 6},
	{0, 3, 7, 6},
	{0, 7, 4, 6},
	{0, 4, 5, 6},
}

var cubeCornerOff = [8][3]float64{
	{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
	{0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
}

type edgeKey struct {
	a, b int
}

type meshBuilder struct {
	coordsCM []float64
	indices  []int
	edgeMap  map[edgeKey]int
}

func marchKuhnCubes(originMM [3]float64, pitchMM float64, nx, ny, nz int, nodal []float64, iso float64) Mesh {
	nnx, nny := nx+1, ny+1
	mb := &meshBuilder{edgeMap: make(map[edgeKey]int, nx*ny*4)}
	for idx := range nx * ny * nz {
		cx, cy, cz := idx%nx, (idx/nx)%ny, idx/(nx*ny)
		mb.processCell(originMM, pitchMM, nnx, nny, cx, cy, cz, nodal, iso)
	}
	return Mesh{CoordsCM: mb.coordsCM, Indices: mb.indices}
}

func (mb *meshBuilder) processCell(originMM [3]float64, pitch float64, nnx, nny, cx, cy, cz int, nodal []float64, iso float64) {
	nids, vals, ptsCM, crosses := sampleCubeCorners(originMM, pitch, nnx, nny, cx, cy, cz, nodal, iso)
	if !crosses {
		return
	}
	for _, tet := range kuhnTets {
		mb.marchTet(nids, vals, ptsCM, tet, iso)
	}
}

func sampleCubeCorners(originMM [3]float64, pitch float64, nnx, nny, cx, cy, cz int, nodal []float64, iso float64) ([8]int, [8]float64, [8][3]float64, bool) {
	var nids [8]int
	var vals [8]float64
	var ptsCM [8][3]float64
	anyAbove, anyBelow := false, false
	for c, off := range cubeCornerOff {
		ix, iy, iz := cx+int(off[0]), cy+int(off[1]), cz+int(off[2])
		nid := (iz*nny+iy)*nnx + ix
		nids[c], vals[c] = nid, nodal[nid]
		anyAbove, anyBelow = anyAbove || nodal[nid] >= iso, anyBelow || nodal[nid] < iso
		ptsCM[c] = [3]float64{(originMM[0] + float64(ix)*pitch) / cmToMM, (originMM[1] + float64(iy)*pitch) / cmToMM, (originMM[2] + float64(iz)*pitch) / cmToMM}
	}
	return nids, vals, ptsCM, anyAbove && anyBelow
}

// tetTriTable maps the 16 4-bit inside masks (bit k = 1 when v_k >= iso) to 1 or 2
// triangles that face from low density toward high density, across
// local tet edges: e0=(0,1), e1=(1,2), e2=(2,0), e3=(0,3), e4=(1,3), e5=(2,3).
var tetEdges = [6][2]int{{0, 1}, {1, 2}, {2, 0}, {0, 3}, {1, 3}, {2, 3}}

var tetTriTable = [16][]int{
	nil,
	{0, 3, 2},
	{0, 1, 4},
	{1, 4, 2, 2, 4, 3},
	{1, 2, 5},
	{0, 3, 5, 0, 5, 1},
	{0, 2, 5, 0, 5, 4},
	{3, 5, 4},
	{3, 4, 5},
	{0, 4, 5, 0, 5, 2},
	{0, 1, 5, 0, 5, 3},
	{1, 5, 2},
	{2, 3, 4, 2, 4, 1},
	{0, 4, 1},
	{0, 2, 3},
	nil,
}

func (mb *meshBuilder) marchTet(nids [8]int, vals [8]float64, pts [8][3]float64, tet [4]int, iso float64) {
	mask := 0
	for k, c := range tet {
		if vals[c] >= iso {
			mask |= 1 << k
		}
	}
	triEdges := tetTriTable[mask]
	if len(triEdges) == 0 {
		return
	}
	for i := 0; i < len(triEdges); i += 3 {
		v0 := mb.interpEdge(nids, vals, pts, tet[tetEdges[triEdges[i]][0]], tet[tetEdges[triEdges[i]][1]], iso)
		v1 := mb.interpEdge(nids, vals, pts, tet[tetEdges[triEdges[i+1]][0]], tet[tetEdges[triEdges[i+1]][1]], iso)
		v2 := mb.interpEdge(nids, vals, pts, tet[tetEdges[triEdges[i+2]][0]], tet[tetEdges[triEdges[i+2]][1]], iso)
		if v0 != v1 && v1 != v2 && v0 != v2 {
			mb.indices = append(mb.indices, v0, v2, v1) // the table winds inward for kuhnTets
		}
	}
}

func (mb *meshBuilder) interpEdge(nids [8]int, vals [8]float64, pts [8][3]float64, ca, cb int, iso float64) int {
	na, nb := nids[ca], nids[cb]
	if na > nb {
		na, nb, ca, cb = nb, na, cb, ca
	}
	key := edgeKey{na, nb}
	if idx, ok := mb.edgeMap[key]; ok {
		return idx
	}
	t := lerpParam(vals[ca], vals[cb], iso)
	pa, pb := pts[ca], pts[cb]
	idx := len(mb.coordsCM) / 3
	mb.coordsCM = append(mb.coordsCM, pa[0]+t*(pb[0]-pa[0]), pa[1]+t*(pb[1]-pa[1]), pa[2]+t*(pb[2]-pa[2]))
	mb.edgeMap[key] = idx
	return idx
}

func lerpParam(va, vb, iso float64) float64 {
	if denom := vb - va; math.Abs(denom) > 1e-12 {
		return min(max((iso-va)/denom, 0.0), 1.0)
	}
	return 0.5
}
