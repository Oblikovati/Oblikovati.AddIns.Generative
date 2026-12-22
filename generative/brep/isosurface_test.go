// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"math"
	"math/rand"
	"testing"

	"oblikovati.org/generative/generative/voxel"
)

func mustExtract(t *testing.T, l *ScalarLattice) *QuadMesh {
	t.Helper()
	WellCompose(l, nil)
	m, err := ExtractDualSurface(l)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func TestDualSurfaceIsAClosedManifoldWithTheRightGenus(t *testing.T) {
	for _, s := range testShapes() {
		t.Run(s.name, func(t *testing.T) {
			m := mustExtract(t, s.lattice(1))
			smooth, err := Smooth(m, DefaultSmoothOptions(1))
			if err != nil {
				t.Fatal(err)
			}
			for _, mesh := range []*QuadMesh{m, smooth} {
				if err := ValidateSurface(mesh); err != nil {
					t.Fatal(err)
				}
				if r := Inspect(mesh); r.Components != 1 || r.Genus() != s.genus {
					t.Fatalf("components %d genus %d (expected 1, %d)", r.Components, r.Genus(), s.genus)
				}
			}
			if a, b := m.VolumeMM3(), smooth.VolumeMM3(); math.Abs(a-b) > 0.01*a {
				t.Fatalf("smoothing changed the volume from %g to %g (expected < 1 %%)", a, b)
			}
		})
	}
}

func TestDualSurfaceKeepsSharpEdges(t *testing.T) {
	s := testShapes()[1]
	m := mustExtract(t, s.lattice(1))
	if v, want := m.VolumeMM3(), 8*4.4*5.3*3.45; math.Abs(v-want) > 0.02*want {
		t.Fatalf("box volume %g (expected %g +- 2 %%)", v, want)
	}
	worst := 0.0
	for _, v := range m.Vertices {
		worst = max(worst, math.Abs(s.solid(v)))
	}
	if worst > 0.2 {
		t.Fatalf("a vertex is %g mm from the box (expected < a fifth of the pitch)", worst)
	}
}

func TestRandomLatticesGiveManifolds(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	for trial := range 60 {
		l := NewScalarLattice([3]float64{}, 1, [3]int{8, 8, 8}, func([3]float64) float64 { return 1 })
		for i := range l.Phi {
			if !l.onBoundary(l.coord(i)) && rng.Float64() < 0.45 {
				l.Phi[i] = -rng.Float64() - 0.01
			}
		}
		if report := Inspect(mustExtract(t, l)); !report.ClosedManifold() {
			t.Fatalf("trial %d: %+v (expected a closed manifold)", trial, report)
		}
	}
}

func TestExtractionRefusesDiagonalContactsAndOpenLattices(t *testing.T) {
	l := NewScalarLattice([3]float64{}, 1, [3]int{4, 4, 4}, func([3]float64) float64 { return 1 })
	if _, err := ExtractDualSurface(l); err == nil {
		t.Fatal("expected an error for an empty lattice")
	}
	l.Phi[l.index([3]int{1, 1, 1})], l.Phi[l.index([3]int{2, 2, 1})] = -1, -1
	if _, err := ExtractDualSurface(l); err == nil {
		t.Fatal("expected an error for a diagonal contact")
	}
	l.Phi[0] = -1
	if _, err := ExtractDualSurface(l); err == nil {
		t.Fatal("expected an error for a solid at the boundary")
	}
	if _, err := ExtractDualSurface(nil); err == nil {
		t.Fatal("expected an error for a nil lattice")
	}
	l.Phi[0] = math.NaN()
	if err := l.Validate(); err == nil {
		t.Fatal("expected an error for NaN")
	}
}

func TestWellComposeClearsWhenFillingIsLocked(t *testing.T) {
	l := NewScalarLattice([3]float64{}, 1, [3]int{4, 4, 4}, func([3]float64) float64 { return 1 })
	a, b := l.index([3]int{1, 1, 1}), l.index([3]int{2, 2, 1})
	l.Phi[a], l.Phi[b] = -1, -0.4
	locked := make([]bool, len(l.Phi))
	for i := range locked {
		locked[i] = true
	}
	if n := WellCompose(l, locked); n != 1 || l.Phi[a] >= 0 || l.Phi[b] < 0 {
		t.Fatalf("repaired %d, values %g and %g (expected the weaker node cleared)", n, l.Phi[a], l.Phi[b])
	}
}

func TestIslandsAndCavitiesAreRemoved(t *testing.T) {
	solid := func(p [3]float64) float64 {
		return min(max(ball([3]float64{}, 5)(p), -ball([3]float64{}, 2)(p)), ball([3]float64{9, 0, 0}, 1.5)(p))
	}
	l := NewScalarLattice([3]float64{-7, -7, -7}, 1, [3]int{20, 15, 15}, solid)
	anchor := make([]int32, len(l.Phi))
	for i := range anchor {
		anchor[i] = -1
	}
	anchor[l.index([3]int{4, 7, 7})] = 0
	if n := FillCavities(l); n != 1 {
		t.Fatalf("filled %d cavities (expected 1)", n)
	}
	if n := DropIslands(l, anchor); n != 1 {
		t.Fatalf("removed %d islands (expected 1)", n)
	}
	if r := Inspect(mustExtract(t, l)); r.Components != 1 || r.Genus() != 0 {
		t.Fatalf("%+v (expected one sphere)", r)
	}
	l = NewScalarLattice([3]float64{-7, -7, -7}, 1, [3]int{20, 15, 15}, solid)
	if n := DropIslands(l, nil); n != 1 || l.At([3]float64{9, 0, 0}) < 0 {
		t.Fatalf("removed %d islands (expected the small ball)", n)
	}
}

func TestSmoothKeepsTheKeepOutDistanceAndChecksOptions(t *testing.T) {
	m := mustExtract(t, testShapes()[0].lattice(1))
	opts := DefaultSmoothOptions(1)
	opts.KeepOut = func(p [3]float64) (float64, [3]float64) { return p[2] - 4, [3]float64{0, 0, -1} }
	out, err := Smooth(m, opts)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range out.Vertices {
		if v[2] > 4+1e-9 {
			t.Fatalf("vertex %v is inside the keep-out (expected z <= 4)", v)
		}
	}
	opts.Mu = 0.1
	if _, err := Smooth(m, opts); err == nil {
		t.Fatal("expected an error for a positive mu")
	}
}

func TestSelfIntersectionsFindsACrossingAndUntangleRepairsIt(t *testing.T) {
	m := mustExtract(t, testShapes()[0].lattice(1))
	v := m.Quads[0][0]
	n := m.VertexNormals()[v]
	m.Vertices[v] = voxel.Add3(m.Vertices[v], voxel.Scale3(n, -13))
	if len(SelfIntersections(m)) == 0 {
		t.Fatal("expected a crossing after a vertex moved through the ball")
	}
	if err := ValidateSurface(m); err == nil {
		t.Fatal("expected a validation error")
	}
	if err := m.untangle(m.edgeNeighbors()); err != nil {
		t.Fatal(err)
	}
}

func TestInspectCountsDefects(t *testing.T) {
	open := &QuadMesh{Vertices: make([][3]float64, 6), Quads: [][4]int32{{0, 1, 2, 3}, {0, 1, 4, 5}}}
	r := Inspect(open)
	if r.ClosedManifold() || r.NonManifoldEdges != 1 || r.BoundaryEdges == 0 {
		t.Fatalf("%+v (expected 1 doubled edge and open edges)", r)
	}
	if r := Inspect(&QuadMesh{Vertices: make([][3]float64, 4), Quads: [][4]int32{{0, 1, 0, 2}}}); r.DegenerateQuads != 1 || r.NonManifoldVertices == 0 {
		t.Fatalf("%+v (expected 1 degenerate quad and an unused vertex)", r)
	}
}

func TestDisplayMeshIsInCentimeters(t *testing.T) {
	m := mustExtract(t, testShapes()[0].lattice(1))
	d := m.DisplayMesh()
	if len(d.Indices) != 6*len(m.Quads) || math.Abs(d.CoordsCM[0]*10-m.Vertices[0][0]) > 1e-12 {
		t.Fatalf("%d indices, x %g cm (expected %d, %g mm)", len(d.Indices), d.CoordsCM[0], 6*len(m.Quads), m.Vertices[0][0])
	}
}
