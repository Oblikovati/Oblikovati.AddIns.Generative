// SPDX-License-Identifier: Apache-2.0

package brep

import "fmt"

// MaxPatches is the largest number of faces that a CAD host can show and edit. The Rust host
// lost its graphics device at 9400 faces, and one operation on 4700 faces took up to 15 s.
const MaxPatches = 4000

// BuildSolid converts a design to a closed B-rep: the organic surface, the all-quad cage,
// and one patch for each quad. It runs for seconds, so call it from a background goroutine.
//
//	solid, report, err := brep.BuildSolid(design, brep.PatchStandard)
func BuildSolid(d DesignSolid, density PatchDensity) (*PatchSolid, CageReport, error) {
	iso, _, err := d.Extract()
	if err != nil {
		return nil, CageReport{}, err
	}
	cage, report, err := RemeshQuads(iso, RemeshOptions{CellMM: d.Snapshot.PitchMM, Density: density})
	if err != nil {
		return nil, report, err
	}
	if len(cage.Quads) > MaxPatches {
		return nil, report, fmt.Errorf("brep: the design needs %d patches (expected <= %d; select a coarser patch density or the coarse result, or export a mesh)", len(cage.Quads), MaxPatches)
	}
	control, err := FitLimitSurface(cage)
	if err != nil {
		return nil, report, err
	}
	solid, shift, err := UnfoldPatches(control, d.Snapshot.PitchMM)
	report.UnfoldMM = shift
	return solid, report, err
}
