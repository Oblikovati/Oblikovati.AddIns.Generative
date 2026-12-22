// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"testing"

	"oblikovati.org/generative/generative/voxel"
)

func TestUnfoldRepairsAPushedCorner(t *testing.T) {
	control := CatmullClark(CatmullClark(cubeCage()))
	if solid, shift, err := UnfoldPatches(control, 1); err != nil || shift != 0 || len(solid.Patches) != len(control.Quads) {
		t.Fatalf("shift %g, err %v (expected no change without a fold)", shift, err)
	}
	q := control.Quads[0]
	pushed := control.Clone()
	across := voxel.Sub3(control.Vertices[q[2]], control.Vertices[q[0]])
	pushed.Vertices[q[0]] = voxel.Add3(control.Vertices[q[0]], voxel.Scale3(across, 3))
	if _, err := ConvertToPatches(pushed, 0); err == nil {
		t.Fatal("the pushed corner has no fold (the test needs one)")
	}
	cell := 4 * voxel.Norm3(across)
	solid, shift, err := UnfoldPatches(pushed, cell)
	if err != nil || shift <= 0 || len(solid.foldedPatches()) != 0 {
		t.Fatalf("shift %g, err %v (expected a repair)", shift, err)
	}
	if _, _, err := UnfoldPatches(pushed, 1e-3*cell); err == nil {
		t.Fatal("accepted a large shift (expected an error)")
	}
	moved := 0
	for v, p := range solid.Control.Vertices {
		if p != pushed.Vertices[v] {
			moved++
		}
	}
	if moved == 0 || moved > len(control.Vertices)/4 {
		t.Fatalf("%d of %d vertices moved (expected only the corner)", moved, len(control.Vertices))
	}
}
