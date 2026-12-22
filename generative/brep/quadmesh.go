// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"oblikovati.org/generative/generative/preview"
	"oblikovati.org/generative/generative/voxel"
)

// QuadMesh is an indexed all-quad surface in mm. The corners of a quad run
// counter-clockwise when seen from the outside. A closed QuadMesh is the control cage of a
// Catmull-Clark surface.
type QuadMesh struct {
	Vertices [][3]float64
	Quads    [][4]int32
}

// Clone returns an independent copy.
//
//	smoothed := mesh.Clone()
func (m *QuadMesh) Clone() *QuadMesh {
	return &QuadMesh{Vertices: append([][3]float64(nil), m.Vertices...), Quads: append([][4]int32(nil), m.Quads...)}
}

// Triangles splits each quad along its shorter diagonal.
//
//	tris := mesh.Triangles()
func (m *QuadMesh) Triangles() [][3]int32 {
	out := make([][3]int32, 0, 2*len(m.Quads))
	for _, q := range m.Quads {
		a, b := m.splitQuad(q)
		out = append(out, a, b)
	}
	return out
}

func (m *QuadMesh) splitQuad(q [4]int32) (a, b [3]int32) {
	d02 := voxel.Norm3(voxel.Sub3(m.Vertices[q[0]], m.Vertices[q[2]]))
	d13 := voxel.Norm3(voxel.Sub3(m.Vertices[q[1]], m.Vertices[q[3]]))
	if d02 <= d13 {
		return [3]int32{q[0], q[1], q[2]}, [3]int32{q[0], q[2], q[3]}
	}
	return [3]int32{q[0], q[1], q[3]}, [3]int32{q[1], q[2], q[3]}
}

// TriangleMesh converts the surface to the welded mesh type of the voxel package, which has
// distance queries.
//
//	bvh := voxel.BuildBVH(mesh.TriangleMesh())
func (m *QuadMesh) TriangleMesh() *voxel.WeldedMesh {
	out := &voxel.WeldedMesh{Vertices: m.Vertices, FaceKeys: []string{"organic"}}
	for _, t := range m.Triangles() {
		out.Tris = append(out.Tris, voxel.Triangle{V: [3]int{int(t[0]), int(t[1]), int(t[2])}})
	}
	return out
}

// DisplayMesh converts the surface to the viewport mesh type, in cm.
//
//	surface := mesh.DisplayMesh()
func (m *QuadMesh) DisplayMesh() preview.Mesh {
	var out preview.Mesh
	for _, v := range m.Vertices {
		out.CoordsCM = append(out.CoordsCM, v[0]/voxel.CMToMM, v[1]/voxel.CMToMM, v[2]/voxel.CMToMM)
	}
	for _, t := range m.Triangles() {
		out.Indices = append(out.Indices, int(t[0]), int(t[1]), int(t[2]))
	}
	return out
}

// VolumeMM3 returns the enclosed volume. It is positive when the normals point outward.
//
//	v := mesh.VolumeMM3()
func (m *QuadMesh) VolumeMM3() float64 {
	sum := 0.0
	for _, t := range m.Triangles() {
		sum += voxel.Dot3(m.Vertices[t[0]], voxel.Cross3Vec(m.Vertices[t[1]], m.Vertices[t[2]]))
	}
	return sum / 6
}

// AreaMM2 returns the surface area.
//
//	a := mesh.AreaMM2()
func (m *QuadMesh) AreaMM2() float64 {
	sum := 0.0
	for _, t := range m.Triangles() {
		sum += voxel.Norm3(m.triangleNormal(t)) / 2
	}
	return sum
}

func (m *QuadMesh) triangleNormal(t [3]int32) [3]float64 {
	a := m.Vertices[t[0]]
	return voxel.Cross3Vec(voxel.Sub3(m.Vertices[t[1]], a), voxel.Sub3(m.Vertices[t[2]], a))
}

// quadNormal is the cross product of the diagonals: twice the area vector of the quad.
func (m *QuadMesh) quadNormal(q [4]int32) [3]float64 {
	return voxel.Cross3Vec(voxel.Sub3(m.Vertices[q[2]], m.Vertices[q[0]]), voxel.Sub3(m.Vertices[q[3]], m.Vertices[q[1]]))
}

// VertexNormals returns area-weighted unit normals.
//
//	normals := mesh.VertexNormals()
func (m *QuadMesh) VertexNormals() [][3]float64 {
	out := make([][3]float64, len(m.Vertices))
	for _, q := range m.Quads {
		n := m.quadNormal(q)
		for _, v := range q {
			out[v] = voxel.Add3(out[v], n)
		}
	}
	for i := range out {
		out[i] = voxel.Normalize3(out[i])
	}
	return out
}

// Components returns one mesh per connected part, in the order of the first quad.
//
//	parts := mesh.Components()
func (m *QuadMesh) Components() []*QuadMesh {
	root := newDisjointSet(len(m.Vertices))
	for _, q := range m.Quads {
		for k := 1; k < 4; k++ {
			root.join(q[0], q[k])
		}
	}
	index, parts, local := map[int32]int{}, []*QuadMesh{}, make([]int32, len(m.Vertices))
	for i := range local {
		local[i] = -1
	}
	for _, q := range m.Quads {
		id := root.find(q[0])
		if _, ok := index[id]; !ok {
			index[id] = len(parts)
			parts = append(parts, &QuadMesh{})
		}
		parts[index[id]].adopt(m, q, local)
	}
	return parts
}

func (m *QuadMesh) adopt(from *QuadMesh, q [4]int32, local []int32) {
	for k, v := range q {
		if local[v] < 0 {
			local[v] = int32(len(m.Vertices))
			m.Vertices = append(m.Vertices, from.Vertices[v])
		}
		q[k] = local[v]
	}
	m.Quads = append(m.Quads, q)
}

type disjointSet []int32

func newDisjointSet(n int) disjointSet {
	s := make(disjointSet, n)
	for i := range s {
		s[i] = int32(i)
	}
	return s
}

func (s disjointSet) find(i int32) int32 {
	for s[i] != i {
		s[i] = s[s[i]]
		i = s[i]
	}
	return i
}

func (s disjointSet) join(a, b int32) {
	if a, b = s.find(a), s.find(b); a != b {
		s[max(a, b)] = min(a, b)
	}
}

// edgeKey identifies a directed edge.
type edgeKey struct{ from, to int32 }
