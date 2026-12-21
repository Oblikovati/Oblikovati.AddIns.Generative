// SPDX-License-Identifier: Apache-2.0

package voxel

import (
	"math"

	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
)

var boxIndices = []int{
	0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5,
	0, 1, 5, 0, 5, 4, 3, 7, 6, 3, 6, 2,
	0, 3, 2, 0, 2, 1, 4, 5, 6, 4, 6, 7,
}

var boxFaceKeys = []string{"F_XMIN", "F_XMAX", "F_YMIN", "F_YMAX", "F_ZMIN", "F_ZMAX"}

// BuildBoxMesh constructs an exact watertight 12-triangle axis-aligned box
// WeldedMesh in millimeters with 6 CAD FaceKeys (-X, +X, -Y, +Y, -Z, +Z).
//
//	box := voxel.BuildBoxMesh("B1", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{20, 10, 10})
func BuildBoxMesh(bodyKey string, role model.BodyRole, loMM, hiMM [3]float64) *WeldedMesh {
	x0, y0, z0 := loMM[0]/cmToMM, loMM[1]/cmToMM, loMM[2]/cmToMM
	x1, y1, z1 := hiMM[0]/cmToMM, hiMM[1]/cmToMM, hiMM[2]/cmToMM
	coords := []float64{x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0, x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1}
	facets := wire.FacetSetResult{
		VertexCount:       8,
		FacetCount:        12,
		VertexCoordinates: coords,
		VertexIndices:     boxIndices,
		IndexCountPerFace: []int{6, 6, 6, 6, 6, 6},
	}
	mesh, _ := WeldFacetSoup(bodyKey, role, facets, boxFaceKeys)
	return mesh
}

// BuildSphereMesh constructs a watertight UV-sphere WeldedMesh in millimeters
// for analytic sphere voxelization parity tests (#7).
//
//	sphere := voxel.BuildSphereMesh("SPH", model.RolePreserve, [3]float64{16, 16, 16}, 10.0, 24, 48)
func BuildSphereMesh(bodyKey string, role model.BodyRole, centerMM [3]float64, radiusMM float64, stacks, slices int) *WeldedMesh {
	stacks, slices = max(stacks, 6), max(slices, 12)
	coords, top, bot, rings := buildSphereVertices(centerMM, radiusMM, stacks, slices)
	indices := buildSphereIndices(top, bot, slices, rings)
	facets := wire.FacetSetResult{
		VertexCount:       len(coords) / 3,
		FacetCount:        len(indices) / 3,
		VertexCoordinates: coords,
		VertexIndices:     indices,
		IndexCountPerFace: []int{len(indices)},
	}
	mesh, _ := WeldFacetSoup(bodyKey, role, facets, []string{"F_SPHERE"})
	return mesh
}

func buildSphereVertices(c [3]float64, r float64, stacks, slices int) ([]float64, int, int, [][]int) {
	coords := []float64{c[0] / cmToMM, c[1] / cmToMM, (c[2] + r) / cmToMM}
	rings := make([][]int, stacks-1)
	for i := 1; i < stacks; i++ {
		phi := math.Pi * float64(i) / float64(stacks)
		sp, cp := math.Sin(phi), math.Cos(phi)
		rings[i-1] = make([]int, slices)
		for j := range slices {
			th := 2.0 * math.Pi * float64(j) / float64(slices)
			rings[i-1][j] = len(coords) / 3
			coords = append(coords, (c[0]+r*sp*math.Cos(th))/cmToMM, (c[1]+r*sp*math.Sin(th))/cmToMM, (c[2]+r*cp)/cmToMM)
		}
	}
	bot := len(coords) / 3
	coords = append(coords, c[0]/cmToMM, c[1]/cmToMM, (c[2]-r)/cmToMM)
	return coords, 0, bot, rings
}

func buildSphereIndices(top, bot, slices int, rings [][]int) []int {
	var indices []int
	last := rings[len(rings)-1]
	for j := range slices {
		jn := (j + 1) % slices
		indices = append(indices, top, rings[0][j], rings[0][jn], bot, last[jn], last[j])
	}
	for i := range len(rings) - 1 {
		for j := range slices {
			jn := (j + 1) % slices
			indices = append(indices, rings[i][j], rings[i+1][j], rings[i+1][jn], rings[i][j], rings[i+1][jn], rings[i][jn])
		}
	}
	return indices
}

// BuildHollowCylinderMesh constructs a watertight Z-aligned cylinder-with-bore
// WeldedMesh with tagged bore, outer, top, and bottom CAD FaceKeys (#7, #8).
//
//	cyl := voxel.BuildHollowCylinderMesh("CYL", model.RolePreserve, [3]float64{0, 0, 0}, 6.0, 12.0, 10.0, 48)
func BuildHollowCylinderMesh(bodyKey string, role model.BodyRole, baseCenterMM [3]float64, rInnerMM, rOuterMM, heightMM float64, segs int) *WeldedMesh {
	segs = max(segs, 16)
	coords, rings := buildAnnulusVertices(baseCenterMM, rInnerMM, rOuterMM, heightMM, segs)
	indices, counts := buildAnnulusFaces(segs, rings[0], rings[1], rings[2], rings[3])
	facets := wire.FacetSetResult{
		VertexCount:       len(coords) / 3,
		FacetCount:        len(indices) / 3,
		VertexCoordinates: coords,
		VertexIndices:     indices,
		IndexCountPerFace: counts,
	}
	mesh, _ := WeldFacetSoup(bodyKey, role, facets, []string{"F_BORE", "F_OUTER", "F_TOP", "F_BOT"})
	return mesh
}

func buildAnnulusVertices(c [3]float64, rIn, rOut, h float64, segs int) ([]float64, [4][]int) {
	var coords []float64
	var rings [4][]int
	for k := range 4 {
		rings[k] = make([]int, segs)
	}
	radii := [4]float64{rIn, rIn, rOut, rOut}
	zs := [4]float64{c[2], c[2] + h, c[2], c[2] + h}
	for s := range segs {
		th := 2.0 * math.Pi * float64(s) / float64(segs)
		ct, st := math.Cos(th), math.Sin(th)
		for k := range 4 {
			rings[k][s] = len(coords) / 3
			coords = append(coords, (c[0]+radii[k]*ct)/cmToMM, (c[1]+radii[k]*st)/cmToMM, zs[k]/cmToMM)
		}
	}
	return coords, rings
}

func buildAnnulusFaces(segs int, inBot, inTop, outBot, outTop []int) ([]int, []int) {
	var bore, outer, top, bot []int
	for s := range segs {
		sn := (s + 1) % segs
		bore = append(bore, inBot[s], inTop[s], inTop[sn], inBot[s], inTop[sn], inBot[sn])
		outer = append(outer, outBot[s], outBot[sn], outTop[sn], outBot[s], outTop[sn], outTop[s])
		top = append(top, inTop[s], outTop[s], outTop[sn], inTop[s], outTop[sn], inTop[sn])
		bot = append(bot, inBot[s], outBot[sn], outBot[s], inBot[s], inBot[sn], outBot[sn])
	}
	var all []int
	all = append(append(append(append(all, bore...), outer...), top...), bot...)
	return all, []int{len(bore), len(outer), len(top), len(bot)}
}
