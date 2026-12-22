// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"math"
	"testing"

	"oblikovati.org/generative/generative/voxel"
)

// roughLattice is a plate with sharp edges, eight openings, thin webs, and the roughness of
// an optimized design.
func roughLattice(x, y float64) float64 {
	bar := math.Max(math.Abs(x)-19, math.Abs(y)-9)
	for i := range 8 {
		bar = math.Max(bar, 1.9-math.Hypot(x-(float64(i%4)*6-9), y-(float64(i/4)*8-4)))
	}
	return bar + 0.25*math.Sin(2.9*x+1.3*y)*math.Sin(2.3*y-0.7*x)
}

func TestBuildSolidOfARoughDesignWithManyOpenings(t *testing.T) {
	checkBuiltSolid(t, linkDesign(t, roughLattice))
}

func TestCornerHeight(t *testing.T) {
	at := func(p, n [3]float64) *guidePoint { return &guidePoint{at: p, normal: voxel.Normalize3(n)} }
	// a cut across a square corner, one unit from the corner on both sides
	cut := cornerHeight(at([3]float64{-1, 0, 0}, [3]float64{0, 1, 0}), at([3]float64{0, -1, 0}, [3]float64{1, 0, 0}))
	if math.Abs(cut-math.Sqrt2/2) > 1e-9 {
		t.Fatalf("height %g (expected %g)", cut, math.Sqrt2/2)
	}
	if flat := cornerHeight(at([3]float64{}, [3]float64{0, 1, 0}), at([3]float64{1, 0, 0}, [3]float64{0, 1, 0})); flat != 0 {
		t.Fatalf("height %g on a plane (expected 0)", flat)
	}
}

func TestProjectAlongFindsTheSharpEdge(t *testing.T) {
	box := isoOf(t, testShapes()[1])
	g := newSurfaceGuide(box)
	g.measureRadius(1)
	g.measureSize(PatchStandard.rule(), 1)
	corner := 0
	for i := range box.Vertices { // the vertex with the largest curvature
		if g.most[i] > g.most[corner] {
			corner = i
		}
	}
	inside := voxel.Sub3(box.Vertices[corner], voxel.Scale3(g.normals[corner], 0.8))
	along, closest := g.projectAlong(inside, g.normals[corner]), g.project(inside)
	toEdge := func(p guidePoint) float64 { return voxel.Norm3(voxel.Sub3(p.at, box.Vertices[corner])) }
	if toEdge(along) > 0.1 || toEdge(along) >= toEdge(closest) {
		t.Fatalf("%g mm from the edge, closest point %g mm (expected on the edge)", toEdge(along), toEdge(closest))
	}
}

func TestMendPutsAVertexOnAnExposedCorner(t *testing.T) {
	iso := isoOf(t, testShapes()[1])
	g := newSurfaceGuide(iso)
	g.measureRadius(1)
	g.measureSize(PatchStandard.rule(), 1)
	e := g.cage()
	before, _, _ := e.mend()
	v := 0
	e.at[v].at = voxel.Sub3(e.at[v].at, voxel.Scale3(e.at[v].normal, 0.8))
	broken, _ := e.compact()
	if _, weak := g.inspect(broken); len(weak) == 0 {
		t.Fatal("the moved vertex is no weak place (the test needs one)")
	}
	after, report, weak := e.mend()
	if len(weak) != 0 || report.HausdorffMM > maxCageError || len(after.Quads) != len(before.Quads) {
		t.Fatalf("%d weak places, %+v (expected a repair without new quads)", len(weak), report)
	}
}

func TestFitPatchesRepairsAnOvershoot(t *testing.T) {
	cage := CatmullClark(CatmullClark(cubeCage()))
	pinched := cage.Clone()
	q := cage.Quads[0]
	pinched.Vertices[q[0]] = voxel.Add3(cage.Vertices[q[0]], voxel.Scale3(voxel.Sub3(cage.Vertices[q[2]], cage.Vertices[q[0]]), 0.9))
	exact, err := FitLimitSurface(pinched)
	if err != nil {
		t.Fatal(err)
	}
	if raw, err := convert(exact); err != nil || len(raw.foldedPatches()) == 0 {
		t.Fatalf("no fold in the exact fit, err %v (the test needs one)", err)
	}
	size := voxel.Norm3(voxel.Sub3(cage.Vertices[q[2]], cage.Vertices[q[0]]))
	solid, distance, err := FitPatches(pinched, cage, size)
	if err != nil || len(solid.foldedPatches()) != 0 || distance > maxPatchError*size {
		t.Fatalf("distance %g, err %v (expected patches without folds within %g)", distance, err, maxPatchError*size)
	}
	if _, _, err := FitPatches(pinched, cage, 1e-6*size); err == nil {
		t.Fatal("accepted patches outside the tolerance (expected an error)")
	}
}
