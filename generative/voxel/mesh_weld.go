// SPDX-License-Identifier: Apache-2.0

// Package voxel discretizes multi-body CAD design spaces onto an 8x8x8
// narrow-band sparse brick grid with watertight welded surface meshes, FaceKey
// area tagging, 4-level geometric multigrid restriction hierarchies, and LBVH
// acceleration structures (M2-F07 #7).
package voxel

import (
	"fmt"
	"math"
	"sort"

	"oblikovati.org/api/client"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
)

const weldSnapMM = 1e-4

// Triangle stores three vertex indices and the owning CAD FaceKey index.
type Triangle struct {
	V       [3]int
	FaceTag int
}

// WeldedMesh is a watertight indexed triangle mesh in millimeters with per-face
// CAD FaceKey tags and triangle area weights (#7).
type WeldedMesh struct {
	BodyKey  string
	Role     model.BodyRole
	Vertices [][3]float64
	Tris     []Triangle
	FaceKeys []string
	MinMM    [3]float64
	MaxMM    [3]float64
}

// FaceSample describes one surface triangle belonging to a tagged CAD face.
type FaceSample struct {
	CentroidMM [3]float64
	Normal     [3]float64
	AreaMM2    float64
	VertsMM    [3][3]float64
}

type quantKey struct {
	qx, qy, qz int64
}

type rawVert struct {
	key quantKey
	idx int
	pt  [3]float64
}

// WeldFacetSoup converts a host FacetSetResult (coordinates in cm) into an
// indexed WeldedMesh in millimeters, binding FaceKeys via IndexCountPerFace (#7).
//
//	mesh, err := voxel.WeldFacetSoup("B1", model.RolePreserve, facets, []string{"F1"})
func WeldFacetSoup(bodyKey string, role model.BodyRole, facets wire.FacetSetResult, faceKeys []string) (*WeldedMesh, error) {
	if err := validateFacetArrays(bodyKey, facets.VertexCoordinates, facets.VertexIndices); err != nil {
		return nil, err
	}
	verts, remap := weldVerticesMM(facets.VertexCoordinates)
	tags := expandFaceTags(len(facets.VertexIndices)/3, facets.IndexCountPerFace)
	tris := buildWeldedTriangles(facets.VertexIndices, remap, tags)
	if len(tris) == 0 {
		return nil, fmt.Errorf("voxel: 0/%d triangles non-degenerate after welding body %q (expected >= 1 non-degenerate triangle)", len(facets.VertexIndices)/3, bodyKey)
	}
	lo, hi := computeBounds(verts)
	return &WeldedMesh{BodyKey: bodyKey, Role: role, Vertices: verts, Tris: tris, FaceKeys: append([]string(nil), faceKeys...), MinMM: lo, MaxMM: hi}, nil
}

func validateFacetArrays(bodyKey string, coords []float64, indices []int) error {
	if len(coords)%3 != 0 || len(indices)%3 != 0 {
		return fmt.Errorf("voxel: malformed facet arrays (coords=%d indices=%d; expected multiples of 3)", len(coords), len(indices))
	}
	if len(coords) == 0 || len(indices) == 0 {
		return fmt.Errorf("voxel: empty facet set for body %q (expected >= 1 triangle)", bodyKey)
	}
	nVerts := len(coords) / 3
	for pos, idx := range indices {
		if idx < 0 || idx >= nVerts {
			return fmt.Errorf("voxel: facet vertex index %d at pos %d out of range for body %q (expected 0..%d)", idx, pos, bodyKey, nVerts-1)
		}
	}
	return nil
}

// ExtractBodyMesh fetches body facets from the host at chordTolMM and welds
// them with FaceKey tags from BodyInfo.FaceKeys (#7).
//
//	mesh, err := voxel.ExtractBodyMesh(cli, bodyInfo, 0, model.RolePreserve, 0.25)
func ExtractBodyMesh(c *client.Client, info wire.BodyInfo, bodyIndex int, role model.BodyRole, chordTolMM float64) (*WeldedMesh, error) {
	if c == nil {
		return nil, fmt.Errorf("voxel: ExtractBodyMesh got nil client (expected non-nil *client.Client)")
	}
	tolCM := max(chordTolMM, 0.05) / cmToMM
	facets, err := c.Body().CalculateFacets(wire.CalculateFacetsArgs{BodyIndex: bodyIndex, Tolerance: tolCM})
	if err != nil {
		return nil, fmt.Errorf("voxel: calculate facets for body %q: %w", info.Key, err)
	}
	if len(facets.IndexCountPerFace) == len(info.FaceKeys) && len(info.FaceKeys) > 0 {
		return WeldFacetSoup(info.Key, role, facets, info.FaceKeys)
	}
	return extractPerFaceMesh(c, info, bodyIndex, role, tolCM, facets)
}

func extractPerFaceMesh(c *client.Client, info wire.BodyInfo, idx int, role model.BodyRole, tolCM float64, fallback wire.FacetSetResult) (*WeldedMesh, error) {
	if len(info.FaceKeys) == 0 {
		return WeldFacetSoup(info.Key, role, fallback, nil)
	}
	var merged wire.FacetSetResult
	var validKeys []string
	for _, fk := range info.FaceKeys {
		ff, err := c.Body().FaceCalculateFacets(wire.FaceFacetsArgs{BodyIndex: idx, FaceKey: fk, Tolerance: tolCM})
		if err != nil || len(ff.VertexIndices) == 0 {
			continue
		}
		appendFaceFacets(&merged, ff)
		validKeys = append(validKeys, fk)
	}
	if len(merged.VertexIndices) == 0 {
		return WeldFacetSoup(info.Key, role, fallback, info.FaceKeys)
	}
	return WeldFacetSoup(info.Key, role, merged, validKeys)
}

func appendFaceFacets(dst *wire.FacetSetResult, src wire.FacetSetResult) {
	base := len(dst.VertexCoordinates) / 3
	dst.VertexCoordinates = append(dst.VertexCoordinates, src.VertexCoordinates...)
	for _, vi := range src.VertexIndices {
		dst.VertexIndices = append(dst.VertexIndices, base+vi)
	}
	dst.IndexCountPerFace = append(dst.IndexCountPerFace, len(src.VertexIndices))
}

// SamplesForFace returns all non-degenerate surface triangles tagged with faceKey.
//
//	samples := mesh.SamplesForFace("F_BORE_1")
func (m *WeldedMesh) SamplesForFace(faceKey string) []FaceSample {
	tag := m.findFaceTag(faceKey)
	if tag < 0 {
		return nil
	}
	var out []FaceSample
	for _, t := range m.Tris {
		if t.FaceTag != tag {
			continue
		}
		if s, ok := m.triangleSample(t); ok {
			out = append(out, s)
		}
	}
	return out
}

func (m *WeldedMesh) findFaceTag(faceKey string) int {
	if m == nil || faceKey == "" {
		return -1
	}
	for i, fk := range m.FaceKeys {
		if fk == faceKey {
			return i
		}
	}
	return -1
}

func (m *WeldedMesh) triangleSample(t Triangle) (FaceSample, bool) {
	a, b, c := m.Vertices[t.V[0]], m.Vertices[t.V[1]], m.Vertices[t.V[2]]
	nx, ny, nz := cross3(Sub3(b, a), Sub3(c, a))
	dblArea := math.Sqrt(nx*nx + ny*ny + nz*nz)
	if dblArea <= 1e-12 {
		return FaceSample{}, false
	}
	inv := 1.0 / dblArea
	return FaceSample{
		CentroidMM: [3]float64{(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0},
		Normal:     [3]float64{nx * inv, ny * inv, nz * inv},
		AreaMM2:    0.5 * dblArea,
		VertsMM:    [3][3]float64{a, b, c},
	}, true
}

func weldVerticesMM(coordsCM []float64) ([][3]float64, []int) {
	items := quantizeVerticesMM(coordsCM)
	sort.Slice(items, func(i, j int) bool {
		return compareQuant(items[i].key, items[j].key, items[i].idx, items[j].idx)
	})
	remap := make([]int, len(items))
	var unique [][3]float64
	for i, it := range items {
		if i == 0 || it.key != items[i-1].key {
			unique = append(unique, it.pt)
		}
		remap[it.idx] = len(unique) - 1
	}
	return unique, remap
}

func quantizeVerticesMM(coordsCM []float64) []rawVert {
	items := make([]rawVert, len(coordsCM)/3)
	invSnap := 1.0 / weldSnapMM
	for i := range items {
		pt := [3]float64{coordsCM[3*i] * cmToMM, coordsCM[3*i+1] * cmToMM, coordsCM[3*i+2] * cmToMM}
		items[i] = rawVert{
			key: quantKey{int64(math.Round(pt[0] * invSnap)), int64(math.Round(pt[1] * invSnap)), int64(math.Round(pt[2] * invSnap))},
			idx: i,
			pt:  pt,
		}
	}
	return items
}

func compareQuant(a, b quantKey, ia, ib int) bool {
	if a.qx != b.qx {
		return a.qx < b.qx
	}
	if a.qy != b.qy {
		return a.qy < b.qy
	}
	if a.qz != b.qz {
		return a.qz < b.qz
	}
	return ia < ib
}

func expandFaceTags(triCount int, counts []int) []int {
	tags := make([]int, triCount)
	cursor := 0
	for faceIdx, idxCount := range counts {
		tris := idxCount / 3
		for k := 0; k < tris && cursor < triCount; k++ {
			tags[cursor] = faceIdx
			cursor++
		}
	}
	return tags
}

func buildWeldedTriangles(indices, remap, tags []int) []Triangle {
	n := len(indices) / 3
	out := make([]Triangle, 0, n)
	for i := range n {
		i0, i1, i2 := remap[indices[3*i]], remap[indices[3*i+1]], remap[indices[3*i+2]]
		if i0 == i1 || i1 == i2 || i0 == i2 {
			continue
		}
		out = append(out, Triangle{V: [3]int{i0, i1, i2}, FaceTag: tags[i]})
	}
	return out
}

func computeBounds(verts [][3]float64) ([3]float64, [3]float64) {
	lo, hi := verts[0], verts[0]
	for _, v := range verts[1:] {
		for axis := range 3 {
			lo[axis] = min(lo[axis], v[axis])
			hi[axis] = max(hi[axis], v[axis])
		}
	}
	return lo, hi
}

func cross3(a, b [3]float64) (float64, float64, float64) {
	c := Cross3Vec(a, b)
	return c[0], c[1], c[2]
}
