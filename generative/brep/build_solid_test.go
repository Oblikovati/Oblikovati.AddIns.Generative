// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"strings"
	"testing"
)

func TestBuildSolidGivesAClosedBodyWithinTheBudget(t *testing.T) {
	solid, report, err := BuildSolid(bracketDesign(t, bracketStrut()), PatchStandard)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%d patches, unfold %g mm", len(solid.Patches), report.UnfoldMM)
	if solid.VolumeMM3() <= 0 || len(solid.Patches) != report.Topology.Quads || report.RegularRatio < minRegular {
		t.Fatalf("%d patches, %g mm³, %+v (expected one patch for each quad)", len(solid.Patches), solid.VolumeMM3(), report)
	}
}

func TestBuildSolidRefusesTooManyPatches(t *testing.T) {
	_, _, err := BuildSolid(linkDesign(t, webWithWindow), PatchStandard)
	if err == nil || !strings.Contains(err.Error(), "patches (expected <= 4000") {
		t.Fatalf("error %v (expected the patch limit)", err)
	}
	if _, _, err := BuildSolid(DesignSolid{}, PatchStandard); err == nil {
		t.Fatal("accepted an empty design (expected an error)")
	}
}
