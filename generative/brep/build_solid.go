// SPDX-License-Identifier: Apache-2.0

package brep

// SolidReport holds the measured quality of a solid.
type SolidReport struct {
	Cleanup     CleanupReport
	Cage        CageReport
	DeviationMM float64 // largest distance of the patches from the surface of the design
}

// BuildSolid converts a design to a closed B-rep: the organic surface, the all-quad cage,
// and one patch for each quad. The number of patches follows the detail of the design and
// has no limit. It runs for seconds to minutes, so call it from a background goroutine.
//
//	solid, report, err := brep.BuildSolid(design, brep.PatchStandard)
func BuildSolid(d DesignSolid, density PatchDensity) (solid *PatchSolid, report SolidReport, err error) {
	iso, cleanup, err := d.Extract()
	if report.Cleanup = cleanup; err != nil {
		return nil, report, err
	}
	opts := RemeshOptions{CellMM: d.Snapshot.PitchMM, Density: density}
	var cage *QuadMesh
	if cage, report.Cage, err = RemeshQuads(iso, opts); err != nil {
		return nil, report, err
	}
	solid, report.DeviationMM, err = FitPatches(cage, iso, opts.AccuracyMM())
	return solid, report, err
}
