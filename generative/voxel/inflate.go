// SPDX-License-Identifier: Apache-2.0

package voxel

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
		n := Cross3Vec(Sub3(verts[t.V[1]], verts[t.V[0]]), Sub3(verts[t.V[2]], verts[t.V[0]]))
		tn[ti] = Normalize3(n)
		for _, vid := range t.V {
			vn[vid] = Add3(vn[vid], n)
		}
	}
	for i := range vn {
		vn[i] = Normalize3(vn[i])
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
		out[i] = Add3(v, Scale3(normals[i], offsetMM*miters[i]))
	}
	return out
}
