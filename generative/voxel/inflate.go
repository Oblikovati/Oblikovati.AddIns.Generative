// SPDX-License-Identifier: Apache-2.0

package voxel

import "math"

// InflateMeshOutward returns a watertight copy of m displaced outward by
// offsetMM along mitered area-weighted vertex normals (used to expand Obstacle
// keep-out clearances during voxelization and live preview; #5, #7, #10).
//
//	inflated := voxel.InflateMeshOutward(obstacleMesh, 2.5)
func InflateMeshOutward(m *WeldedMesh, offsetMM float64) *WeldedMesh {
	if m == nil || offsetMM <= 0 || len(m.Vertices) == 0 || len(m.Tris) == 0 {
		return m
	}
	vNormals, triNormals := accumulateVertexNormals(m.Vertices, m.Tris)
	miters := computeVertexMiters(len(m.Vertices), m.Tris, vNormals, triNormals)
	verts := displaceVertices(m.Vertices, vNormals, miters, offsetMM)
	lo, hi := computeBounds(verts)
	return &WeldedMesh{
		BodyKey:  m.BodyKey,
		Role:     m.Role,
		Vertices: verts,
		Tris:     append([]Triangle(nil), m.Tris...),
		FaceKeys: append([]string(nil), m.FaceKeys...),
		MinMM:    lo,
		MaxMM:    hi,
	}
}

func accumulateVertexNormals(verts [][3]float64, tris []Triangle) ([][3]float64, [][3]float64) {
	vn := make([][3]float64, len(verts))
	tn := make([][3]float64, len(tris))
	for ti, t := range tris {
		e1 := sub3(verts[t.V[1]], verts[t.V[0]])
		e2 := sub3(verts[t.V[2]], verts[t.V[0]])
		cx, cy, cz := cross3(e1, e2)
		n := [3]float64{cx, cy, cz}
		tn[ti] = normalizeVec3(n)
		for _, vid := range t.V {
			vn[vid] = [3]float64{vn[vid][0] + n[0], vn[vid][1] + n[1], vn[vid][2] + n[2]}
		}
	}
	for i := range vn {
		vn[i] = normalizeVec3(vn[i])
	}
	return vn, tn
}

func computeVertexMiters(nVerts int, tris []Triangle, vn, tn [][3]float64) []float64 {
	sumCos, counts := make([]float64, nVerts), make([]int, nVerts)
	for ti, t := range tris {
		accumulateTriMiter(t.V, vn, tn[ti], sumCos, counts)
	}
	miters := make([]float64, nVerts)
	for i := range miters {
		miters[i] = 1.0
		if counts[i] > 0 {
			miters[i] = min(float64(counts[i])/max(sumCos[i], 0.55*float64(counts[i])), 1.80)
		}
	}
	return miters
}

func accumulateTriMiter(verts [3]int, vn [][3]float64, fn [3]float64, sumCos []float64, counts []int) {
	for _, vid := range verts {
		if d := vn[vid][0]*fn[0] + vn[vid][1]*fn[1] + vn[vid][2]*fn[2]; d > 0.1 {
			sumCos[vid] += d
			counts[vid]++
		}
	}
}

func displaceVertices(verts, normals [][3]float64, miters []float64, offsetMM float64) [][3]float64 {
	out := make([][3]float64, len(verts))
	for i, v := range verts {
		d := offsetMM * miters[i]
		out[i] = [3]float64{v[0] + normals[i][0]*d, v[1] + normals[i][1]*d, v[2] + normals[i][2]*d}
	}
	return out
}

func normalizeVec3(v [3]float64) [3]float64 {
	n := math.Sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2])
	if n <= 1e-15 {
		return [3]float64{}
	}
	return [3]float64{v[0] / n, v[1] / n, v[2] / n}
}
