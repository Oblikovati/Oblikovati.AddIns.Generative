// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"math"
	"testing"

	"oblikovati.org/generative/generative/voxel"
)

func isoOf(t *testing.T, s namedShape) *QuadMesh {
	t.Helper()
	m, err := Smooth(mustExtract(t, s.lattice(1)), DefaultSmoothOptions(1))
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func checkCage(t *testing.T, s namedShape, density PatchDensity) *QuadMesh {
	t.Helper()
	iso := isoOf(t, s)
	cage, report, err := RemeshQuads(iso, RemeshOptions{CellMM: 1, Density: density})
	if err != nil {
		t.Fatal(err)
	}
	if err := ValidateSurface(cage); err != nil {
		t.Fatal(err)
	}
	if report.Topology.Genus() != s.genus || report.RegularRatio < 0.85 || report.HausdorffMM > 0.35*density.accuracyCells() {
		t.Fatalf("%+v (expected genus %d, ratio >= 0.85, distance <= 0.35 cells)", report, s.genus)
	}
	for v, n := range cage.Valences() {
		if n < 3 || n > 8 {
			t.Fatalf("vertex %d has valence %d (expected 3..8)", v, n)
		}
	}
	t.Logf("isosurface %d quads, cage %d, regular %.3f, distance %.3f", len(iso.Quads), len(cage.Quads), report.RegularRatio, report.HausdorffMM)
	return cage
}

func TestCageMeetsTheAcceptanceLimits(t *testing.T) {
	for _, s := range testShapes() {
		t.Run(s.name, func(t *testing.T) { checkCage(t, s, PatchStandard) })
	}
}

func TestPatchDensityChangesTheNumberOfQuads(t *testing.T) {
	big := namedShape{"big ball", ball([3]float64{0.3, 0.1, -0.2}, 9), [3]float64{11, 11, 11}, 0}
	coarse, fine := checkCage(t, big, PatchCoarse), checkCage(t, big, PatchFine)
	if 3*len(coarse.Quads) > 2*len(fine.Quads) {
		t.Fatalf("coarse %d, fine %d quads (expected at least a factor of 1.5)", len(coarse.Quads), len(fine.Quads))
	}
	for _, d := range PatchDensities() {
		if back, err := PatchDensityByLabel(d.Label()); err != nil || back != d {
			t.Fatalf("label %q gives %v, %v", d.Label(), back, err)
		}
	}
	if _, err := PatchDensityByLabel("Huge"); err == nil {
		t.Fatal("expected an error for an unknown density")
	}
}

func TestRemeshIsDeterministic(t *testing.T) {
	iso := isoOf(t, testShapes()[3])
	first, _, err := RemeshQuads(iso, RemeshOptions{CellMM: 1})
	if err != nil {
		t.Fatal(err)
	}
	second, _, err := RemeshQuads(iso, RemeshOptions{CellMM: 1})
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range first.Vertices {
		if second.Vertices[i] != v {
			t.Fatalf("vertex %d is %v and %v (expected equal results)", i, v, second.Vertices[i])
		}
	}
}

func TestRemeshRefusesAnOpenSurfaceAndABadCell(t *testing.T) {
	iso := isoOf(t, testShapes()[0])
	if _, _, err := RemeshQuads(iso, RemeshOptions{}); err == nil {
		t.Fatal("expected an error for cell 0")
	}
	iso.Quads = iso.Quads[1:]
	if _, _, err := RemeshQuads(iso, RemeshOptions{CellMM: 1}); err == nil {
		t.Fatal("expected an error for an open surface")
	}
}

// The principal curvatures of a cylinder of radius r are 1/r around it and 0 along it.
func TestGuideOnACylinder(t *testing.T) {
	const r = 5.0
	iso := isoOf(t, namedShape{"rod", rod([3]float64{-14, 0, 0}, [3]float64{14, 0, 0}, r), [3]float64{21, 7, 7}, 0})
	g := newSurfaceGuide(iso)
	checked := 0
	for i, p := range iso.Vertices {
		if math.Abs(p[0]) > 9 {
			continue
		}
		checked++
		if k := g.most[i]; math.Abs(k-1/r) > 0.35/r {
			t.Fatalf("curvature %g at %v (expected %g)", k, p, 1/r)
		}
		if along := math.Max(math.Abs(g.dir[i][0]), math.Abs(voxel.Cross3Vec(g.normals[i], g.dir[i])[0])); along < 0.95 {
			t.Fatalf("no arm of the cross runs along the axis at %v (best cosine %g)", p, along)
		}
		if m := g.memberRadius(i, 1); m < 0.7*r || m > 1.3*r {
			t.Fatalf("member radius %g at %v (expected %g)", m, p, r)
		}
	}
	if checked < 100 {
		t.Fatalf("checked %d vertices (expected >= 100)", checked)
	}
}

func TestEditorOperationsKeepAClosedManifold(t *testing.T) {
	g := newSurfaceGuide(isoOf(t, testShapes()[4]))
	g.measureRadius(1)
	g.measureSize(PatchStandard.rule(), 1)
	e := newQuadEditor(g)
	e.coarsen()
	simplified, _ := e.compact()
	e.regularize()
	regular, _ := e.compact()
	for _, m := range []*QuadMesh{simplified, regular} {
		if r := Inspect(m); !r.ClosedManifold() || r.Genus() != 0 {
			t.Fatalf("%+v (expected a closed surface of genus 0)", r)
		}
	}
	if len(regular.Quads) != e.live || e.live > len(g.mesh.Quads) {
		t.Fatalf("%d quads, counter %d, from %d (expected fewer)", len(regular.Quads), e.live, len(g.mesh.Quads))
	}
	if before, after := energy(simplified.Valences()...), energy(regular.Valences()...); after > before {
		t.Fatalf("valence error %d -> %d (expected no increase)", before, after)
	}
}

// The hexagon once had an end of the edge twice, so no edge ever turned.
func TestAnEdgeTurnsAndTurnsBack(t *testing.T) {
	g := newSurfaceGuide(isoOf(t, testShapes()[0]))
	g.measureRadius(1)
	g.measureSize(PatchStandard.rule(), 1)
	e := newQuadEditor(g)
	turned := 0
	for q := range int32(len(e.quads)) {
		ring, other := e.hexagon(q, 0)
		if repeats(ring) {
			t.Fatalf("hexagon %v of quads %v and %v (expected six different vertices)", ring, e.quads[q], e.quads[other])
		}
		before := [2][4]int32{e.quads[q], e.quads[other]}
		if e.rotate(q, 0, -20) {
			turned++
			if m, _ := e.compact(); !Inspect(m).ClosedManifold() {
				t.Fatalf("turn of quad %d opened the surface", q)
			}
			e.replacePair(q, other, before)
		}
	}
	if turned == 0 {
		t.Fatal("no edge turned (expected some)")
	}
}

func TestRegularizeLowersTheValenceError(t *testing.T) {
	before, after := 0, 0
	for _, s := range testShapes() {
		g := newSurfaceGuide(isoOf(t, s))
		g.measureRadius(1)
		g.measureSize(PatchStandard.rule(), 1)
		e := newQuadEditor(g)
		e.coarsen()
		coarse, _ := e.compact()
		e.regularize()
		regular, _ := e.compact()
		before, after = before+energy(coarse.Valences()...), after+energy(regular.Valences()...)
	}
	if after >= before {
		t.Fatalf("valence error of all shapes %d -> %d (expected a reduction)", before, after)
	}
}
