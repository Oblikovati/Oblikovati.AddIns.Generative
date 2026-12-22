// SPDX-License-Identifier: Apache-2.0

package engine

import (
	"strings"
	"testing"

	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/brep"
)

func TestSolidStatusWarnsOfManyFacesAndRemovedParts(t *testing.T) {
	report := brep.SolidReport{DeviationMM: 0.16, Cleanup: brep.CleanupReport{RemovedIslands: 1, RemovedDeadEnds: 2}}
	many := brep.SolidResult{Feature: "Outcome 1", Stats: wire.BrepBodyStats{Faces: manyFaces + 1}, Reason: "no handle"}
	text := solidStatus("Aluminum", many, report)
	for _, want := range []string{"10001 faces", "0.16 mm", "display slow", "3 small parts", "separate body", "no handle"} {
		if !strings.Contains(text, want) {
			t.Errorf("status %q (expected %q)", text, want)
		}
	}
	few := brep.SolidResult{Feature: "Outcome 1", Stats: wire.BrepBodyStats{Faces: manyFaces}, Fused: true}
	if text := solidStatus("Aluminum", few, brep.SolidReport{}); strings.Contains(text, "slow") || strings.Contains(text, "small parts") || strings.Contains(text, "separate") {
		t.Errorf("status %q (expected no warning)", text)
	}
}
