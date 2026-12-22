// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"math"
	"testing"

	"oblikovati.org/generative/generative/voxel"
)

func cubeCage() *QuadMesh {
	m := &QuadMesh{}
	for k := range 8 {
		m.Vertices = append(m.Vertices, [3]float64{float64(k&1)*4 - 2, float64(k>>1&1)*4 - 2, float64(k>>2&1)*4 - 2})
	}
	m.Quads = [][4]int32{{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}}
	return m
}

// tetrahedronCage splits each triangle into three quads. It has vertices of valence 3 and 4.
func tetrahedronCage() *QuadMesh {
	m := &QuadMesh{Vertices: [][3]float64{{3, 3, 3}, {3, -3, -3}, {-3, 3, -3}, {-3, -3, 3}}}
	middle := map[edgeKey]int32{}
	mid := func(a, b int32) int32 {
		key := undirected(a, b)
		if _, ok := middle[key]; !ok {
			middle[key] = int32(len(m.Vertices))
			m.Vertices = append(m.Vertices, voxel.Scale3(voxel.Add3(m.Vertices[a], m.Vertices[b]), 0.55))
		}
		return middle[key]
	}
	for _, f := range [][3]int32{{0, 1, 2}, {0, 2, 3}, {0, 3, 1}, {1, 3, 2}} {
		sum := voxel.Add3(m.Vertices[f[0]], voxel.Add3(m.Vertices[f[1]], m.Vertices[f[2]]))
		e := [3]int32{mid(f[0], f[1]), mid(f[1], f[2]), mid(f[2], f[0])}
		c := int32(len(m.Vertices))
		m.Vertices = append(m.Vertices, voxel.Scale3(sum, 0.45))
		m.Quads = append(m.Quads, [4]int32{f[0], e[0], c, e[2]}, [4]int32{f[1], e[1], c, e[0]}, [4]int32{f[2], e[2], c, e[1]})
	}
	return m
}

// controls keeps the control meshes, because several tests need the same ones.
var controls = map[string]*QuadMesh{}

func controlOf(t *testing.T, s namedShape) *QuadMesh {
	t.Helper()
	if m, ok := controls[s.name]; ok {
		return m
	}
	iso := isoOf(t, s)
	cage, _, err := RemeshQuads(iso, RemeshOptions{CellMM: 1})
	if err != nil {
		t.Fatal(err)
	}
	solid, _, err := FitPatches(cage, iso, 1)
	if err != nil {
		t.Fatal(err)
	}
	controls[s.name] = solid.Control
	return solid.Control
}

// checkContinuity compares both patches along every edge. It returns the largest angle
// between the tangent planes.
func checkContinuity(t *testing.T, s *PatchSolid) float64 {
	t.Helper()
	type side struct{ patch, slot int32 }
	sides, worst := map[edgeKey]side{}, 0.0
	for i, p := range s.Patches {
		for k := range 4 {
			sides[edgeKey{p.Corners[k], p.Corners[(k+1)%4]}] = side{int32(i), int32(k)}
		}
	}
	for e, a := range sides {
		b, ok := sides[edgeKey{e.to, e.from}]
		if !ok {
			t.Fatalf("edge %v has one patch (expected 2)", e)
		}
		for step := range 5 {
			x := float64(step) / 4
			pa, na := s.Patches[a.patch].onEdge(int(a.slot), x)
			pb, nb := s.Patches[b.patch].onEdge(int(b.slot), 1-x)
			if gap := voxel.Norm3(voxel.Sub3(pa, pb)); gap > 1e-12 {
				t.Fatalf("gap %g mm at edge %v (expected 0)", gap, e)
			}
			worst = max(worst, voxel.Norm3(voxel.Cross3Vec(na, nb)))
		}
	}
	return worst
}

func (p *BezierPatch) onEdge(slot int, x float64) (at, normal [3]float64) {
	uv := [4][2]float64{{x, 0}, {1, x}, {1 - x, 1}, {0, 1 - x}}[slot]
	at, _, _ = p.Eval(uv[0], uv[1])
	return at, p.normal(uv[0], uv[1])
}

func TestPatchesJoinWithContinuousTangentPlanes(t *testing.T) {
	cages := map[string]*QuadMesh{"cube": cubeCage(), "tetrahedron": tetrahedronCage()}
	for _, s := range testShapes()[1:] {
		cages[s.name] = controlOf(t, s)
	}
	for name, cage := range cages {
		for levels := range 3 {
			if levels > 0 && len(cage.Quads) > 20 {
				continue
			}
			s, err := ConvertToPatches(cage, levels)
			if err != nil {
				t.Fatalf("%s level %d: %v", name, levels, err)
			}
			if s.SkippedIrregularFaces != 0 || len(s.Patches) != len(s.Control.Quads) {
				t.Fatalf("%s: %d patches, %d skipped (expected %d, 0)", name, len(s.Patches), s.SkippedIrregularFaces, len(s.Control.Quads))
			}
			if angle := checkContinuity(t, s); angle > 1e-9 {
				t.Errorf("%s level %d: tangent planes differ by %g rad (expected < 1e-9)", name, levels, angle)
			}
		}
	}
}

func TestRegularPatchesAreTheExactBSpline(t *testing.T) {
	// A torus grid is regular everywhere, so the patches must be those of the uniform B-spline.
	const n = 8
	m := &QuadMesh{}
	for i := range n {
		for j := range n {
			a, b := 2*math.Pi*float64(i)/n, 2*math.Pi*float64(j)/n
			m.Vertices = append(m.Vertices, [3]float64{(6 + 2*math.Cos(b)) * math.Cos(a), (6 + 2*math.Cos(b)) * math.Sin(a), 2 * math.Sin(b)})
			id := func(i, j int) int32 { return int32((i%n)*n + j%n) }
			m.Quads = append(m.Quads, [4]int32{id(i, j), id(i+1, j), id(i+1, j+1), id(i, j+1)})
		}
	}
	s, err := ConvertToPatches(m, 0)
	if err != nil {
		t.Fatal(err)
	}
	if s.Irregular != 0 {
		t.Fatalf("%d irregular patches (expected 0)", s.Irregular)
	}
	basis := func(x float64) [4]float64 {
		y := 1 - x
		return [4]float64{y * y * y / 6, (3*x*x*x - 6*x*x + 4) / 6, (-3*x*x*x + 3*x*x + 3*x + 1) / 6, x * x * x / 6}
	}
	for _, uv := range [][2]float64{{0, 0}, {0.3, 0.8}, {1, 0.5}} {
		bu, bv := basis(uv[0]), basis(uv[1])
		var want [3]float64
		for i := range 4 {
			for j := range 4 {
				want = voxel.Add3(want, voxel.Scale3(m.Vertices[((i+n-1)%n)*n+(j+n-1)%n], bu[i]*bv[j]))
			}
		}
		if got, _, _ := s.Patches[0].Eval(uv[0], uv[1]); voxel.Norm3(voxel.Sub3(got, want)) > 1e-12 {
			t.Fatalf("patch at %v is %v (expected %v)", uv, got, want)
		}
	}
}

func TestCatmullClarkKeepsTheLimitSurface(t *testing.T) {
	coarse := tetrahedronCage()
	fine := CatmullClark(coarse)
	ct, err := newQuadTopology(coarse)
	if err != nil {
		t.Fatal(err)
	}
	ft, err := newQuadTopology(fine)
	if err != nil {
		t.Fatal(err)
	}
	for v := range int32(len(coarse.Vertices)) {
		a, b := ct.limitPosition(v, ct.ring(v)), ft.limitPosition(v, ft.ring(v))
		if d := voxel.Norm3(voxel.Sub3(a, b)); d > 1e-12 {
			t.Fatalf("limit of vertex %d moves by %g after a subdivision (expected 0)", v, d)
		}
	}
}

// The irregular patches approximate the subdivision surface. The reference is the control
// mesh after more exact subdivisions.
func TestPatchesStayCloseToTheSubdivisionSurface(t *testing.T) {
	for _, c := range []struct {
		name  string
		cage  *QuadMesh
		level int
		limit float64 // mm
		share float64 // of the volume
	}{
		// All corners of the cube are irregular, and one patch covers a sixth of the surface.
		{"cube", cubeCage(), 0, 0.15, 0.1}, {"cube", cubeCage(), 2, 0.02, 0.005}, {"y-branch", controlOf(t, testShapes()[3]), 0, 0.05, 0.005},
	} {
		dense := c.cage
		for range 4 {
			dense = CatmullClark(dense)
		}
		s, err := ConvertToPatches(c.cage, c.level)
		if err != nil {
			t.Fatal(err)
		}
		worst, tree := 0.0, voxel.BuildBVH(dense.TriangleMesh())
		for i := range s.Patches {
			for _, uv := range [][2]float64{{0.25, 0.25}, {0.5, 0.5}, {0.75, 0.25}, {0.5, 0}} {
				p, _, _ := s.Patches[i].Eval(uv[0], uv[1])
				worst = max(worst, distanceTo(tree, p))
			}
		}
		t.Logf("%s level %d: largest distance %.4f mm", c.name, c.level, worst)
		if v, want := s.VolumeMM3(), dense.VolumeMM3(); worst > c.limit || math.Abs(v-want) > c.share*want {
			t.Fatalf("%s level %d: distance %g mm, volume %g (expected < %g, %g)", c.name, c.level, worst, v, c.limit, want)
		}
	}
}

func TestFitLimitSurfacePassesThroughTheCage(t *testing.T) {
	cage, _, err := RemeshQuads(isoOf(t, testShapes()[2]), RemeshOptions{CellMM: 1})
	if err != nil {
		t.Fatal(err)
	}
	control, err := FitLimitSurface(cage)
	if err != nil {
		t.Fatal(err)
	}
	topo, err := newQuadTopology(control)
	if err != nil {
		t.Fatal(err)
	}
	worst := 0.0
	for v := range int32(len(cage.Vertices)) {
		worst = max(worst, voxel.Norm3(voxel.Sub3(topo.limitPosition(v, topo.ring(v)), cage.Vertices[v])))
	}
	if worst > 0.03 {
		t.Fatalf("the surface misses a cage vertex by %g mm (expected < 0.03)", worst)
	}
}

func TestConvertRefusesBadInput(t *testing.T) {
	if _, err := ConvertToPatches(cubeCage(), 3); err == nil {
		t.Fatal("expected an error for level 3")
	}
	open := cubeCage()
	open.Quads = open.Quads[1:]
	if _, err := ConvertToPatches(open, 0); err == nil {
		t.Fatal("expected an error for an open cage")
	}
	if _, err := FitLimitSurface(open); err == nil {
		t.Fatal("expected an error for an open cage")
	}
}
