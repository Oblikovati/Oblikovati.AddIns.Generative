// SPDX-License-Identifier: Apache-2.0

package brep

import "testing"

func checkBuiltSolid(t *testing.T, d DesignSolid) {
	t.Helper()
	solid, report, err := BuildSolid(d, PatchStandard)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%d patches, deviation %.3f mm, %+v", len(solid.Patches), report.DeviationMM, report.Cage)
	if solid.VolumeMM3() <= 0 || len(solid.Patches) != report.Cage.Topology.Quads || len(solid.foldedPatches()) != 0 {
		t.Fatalf("%d patches, %g mm³ (expected one patch without folds for each quad)", len(solid.Patches), solid.VolumeMM3())
	}
	if cell := d.Snapshot.PitchMM; report.Cage.HausdorffMM > maxCageError*cell || report.DeviationMM > maxPatchError*cell {
		t.Fatalf("cage %g mm, patches %g mm from the design (expected <= %g and %g)", report.Cage.HausdorffMM, report.DeviationMM, maxCageError*cell, maxPatchError*cell)
	}
}

func TestBuildSolidOfABracket(t *testing.T) { checkBuiltSolid(t, bracketDesign(t, bracketStrut())) }

// The link is a plate with sharp edges and a window. Its cage once had 4700 quads, and a
// limit refused it. A complex design needs many patches, so no limit exists.
func TestBuildSolidKeepsTheDetailOfASharpPlate(t *testing.T) {
	checkBuiltSolid(t, linkDesign(t, webWithWindow))
}

func TestBuildSolidRefusesAnEmptyDesign(t *testing.T) {
	if _, _, err := BuildSolid(DesignSolid{}, PatchStandard); err == nil {
		t.Fatal("accepted an empty design (expected an error)")
	}
}
