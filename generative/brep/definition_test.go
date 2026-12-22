// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"math"
	"testing"
)

func TestDefinitionDescribesOneClosedShellInCentimeters(t *testing.T) {
	s, err := ConvertToPatches(cubeCage(), 1)
	if err != nil {
		t.Fatal(err)
	}
	def := s.Definition("OUT_1")
	if !def.Solid || len(def.Faces) != 24 || len(def.Lumps) != 1 || len(def.Lumps[0].Shells) != 1 || len(def.Lumps[0].Shells[0].Faces) != 24 {
		t.Fatalf("solid %v, %d faces, %d lumps (expected one shell of 24 faces)", def.Solid, len(def.Faces), len(def.Lumps))
	}
	seen := map[int]bool{}
	for i, f := range def.Faces {
		b := f.Surface.BSpline
		if len(b.Poles) != b.PolesU*b.PolesV || len(b.KnotsU) != b.PolesU+b.DegreeU+1 || f.AssociativeID <= 0 || f.AssociativeID > math.MaxInt32 || seen[f.AssociativeID] {
			t.Fatalf("face %d: %d poles, %d knots, ID %d (expected a full recipe with a unique 32-bit ID)", i, len(b.Poles), len(b.KnotsU), f.AssociativeID)
		}
		seen[f.AssociativeID] = true
		if x := s.Patches[i].Poles[0][1][0]; math.Abs(b.Poles[1].X*10-x) > 1e-12 {
			t.Fatalf("face %d: pole x %g cm (expected %g mm)", i, b.Poles[1].X, x)
		}
	}
}

func TestDefinitionIDsRepeatAndDependOnTheOutcome(t *testing.T) {
	s, err := ConvertToPatches(cubeCage(), 0)
	if err != nil {
		t.Fatal(err)
	}
	a, b, c := s.Definition("OUT_1"), s.Definition("OUT_1"), s.Definition("OUT_2")
	if a.Faces[3].AssociativeID != b.Faces[3].AssociativeID || a.Faces[3].AssociativeID == c.Faces[3].AssociativeID {
		t.Fatalf("IDs %d, %d, %d (expected equal, equal, different)", a.Faces[3].AssociativeID, b.Faces[3].AssociativeID, c.Faces[3].AssociativeID)
	}
	if nextID(idMask) != 1 {
		t.Fatalf("next ID %d after the largest (expected 1)", nextID(idMask))
	}
}

func TestDefinitionHasOneLumpPerPart(t *testing.T) {
	two := cubeCage()
	for _, v := range cubeCage().Vertices {
		two.Vertices = append(two.Vertices, [3]float64{v[0] + 9, v[1], v[2]})
	}
	for _, q := range cubeCage().Quads {
		two.Quads = append(two.Quads, [4]int32{q[0] + 8, q[1] + 8, q[2] + 8, q[3] + 8})
	}
	s, err := ConvertToPatches(two, 0)
	if err != nil {
		t.Fatal(err)
	}
	if def := s.Definition("X"); len(def.Lumps) != 2 || def.Lumps[1].Shells[0].Faces[0] != 6 {
		t.Fatalf("%d lumps (expected 2)", len(def.Lumps))
	}
}
