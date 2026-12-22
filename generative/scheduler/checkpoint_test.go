// SPDX-License-Identifier: Apache-2.0

package scheduler

import (
	"strings"
	"testing"

	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/outcome"
	"oblikovati.org/generative/generative/voxel"
)

func TestVolumeMatchingIsoKeepsTheMassOfGrayDesigns(t *testing.T) {
	gray := make([]float64, 100) // 0.00 .. 0.99 has a volume of 49.5 cells
	crisp := make([]float64, 100)
	for i := range gray {
		gray[i] = float64(i) / 100 * 0.6 // volume 29.7: cells 70..99 are solid
		if i >= 60 {
			crisp[i] = 1
		}
	}
	if iso := volumeMatchingIso(gray); iso < 0.41 || iso > 0.43 {
		t.Fatalf("iso %.3f for a gray design (expected 0.42)", iso)
	}
	if iso := volumeMatchingIso(crisp); iso != solidIso {
		t.Fatalf("iso %.3f for a clear design (expected %.2f)", iso, solidIso)
	}
	if iso := volumeMatchingIso(make([]float64, 10)); iso != thinnestIso {
		t.Fatalf("iso %.3f for an empty design (expected %.2f)", iso, thinnestIso)
	}
}

func TestLimitRemarkNamesAnUnacceptableDesign(t *testing.T) {
	if limitRemark(outcome.Checkpoint{LimitsMet: true}) != "" || !strings.Contains(limitRemark(outcome.Checkpoint{}), "misses a limit") {
		t.Fatal("expected a remark only for a design that misses a limit")
	}
}

func TestStabilityLimitsDecideLimitsMetAndReachTheMetrics(t *testing.T) {
	log := opt.StepLog{MassKg: 2, MinModalHz: 120, MinBucklingFactor: 3}
	if m := metricsOf(opt.StepLog{MassKg: 2.7}, log, aluminum); m.ModalHz != 120 || m.BucklingFactor != 3 || m.VolumeCM3 < 999.9 || m.VolumeCM3 > 1000.1 {
		t.Fatalf("metrics %+v (expected 120 Hz, factor 3, 1000 cm3)", m)
	}
	if !meetsLimit(99.5, 100) || meetsLimit(98, 100) || !meetsLimit(0, 0) {
		t.Fatal("meetsLimit must allow 1 percent and ignore an absent limit")
	}
}

func TestCountViolationsFindsWhatEachMethodCannotMake(t *testing.T) {
	seed := voxel.BuildBoxMesh("SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{12, 12, 12})
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{Meshes: []*voxel.WeldedMesh{seed}, PitchMM: 1})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	solid, hollow := make([]float64, grid.ActiveElementCount()), make([]float64, grid.ActiveElementCount())
	grid.ForEachSolidVoxel(func(e, x, y, z int, _ voxel.VoxelFlag) {
		solid[e], hollow[e] = 1, 1
		if x > 2 && x < 9 && y > 2 && y < 9 && z > 2 && z < 9 {
			hollow[e] = 0 // a closed cavity
		}
	})
	for _, m := range model.AllMethods() {
		spec := model.ManufacturingSpec{Method: m}.WithDefaults()
		full, err := countViolations(grid, solid, spec)
		if err != nil || full != 0 {
			t.Fatalf("%s: %d violations in a solid block, err=%v (expected 0)", m, full, err)
		}
		cavity, err := countViolations(grid, hollow, spec)
		if want := m != model.MethodUnrestricted; err != nil || (cavity > 0) != want {
			t.Fatalf("%s: %d violations with a closed cavity, err=%v (expected some: %v)", m, cavity, err, want)
		}
	}
}

func TestFinePitchRespectsTheElementLimit(t *testing.T) {
	if p := finePitch(1, 0.4, 1000, 1_000_000); p != 0.4 {
		t.Fatalf("pitch %g (expected the wanted 0.4)", p)
	}
	if p := finePitch(1, 0.4, 1000, 8000); p != 0.5 {
		t.Fatalf("pitch %g (expected 0.5: 1000 cells x 8 = 8000 elements)", p)
	}
	if p := finePitch(1, 0.4, 1000, 10); p != 1 {
		t.Fatalf("pitch %g (expected the coarse pitch as the largest value)", p)
	}
}

func TestMinimumThicknessAndFiveAxisMillingBuildTheirStages(t *testing.T) {
	q := openQueue(t, smallConfig())
	p := cantileverProblem(model.MethodUnrestricted, model.MethodMilling)
	p.Study.Manufacturing[0].MinThicknessMM = 5
	p.Study.Manufacturing[1].MillingAxes = 5
	p.Study.Objective.MinModalHz = 10
	if err := q.Start(p); err != nil {
		t.Fatalf("Start: %v", err)
	}
	for _, o := range waitFor(t, q, "sweep", allIdle) {
		if o.Status != outcome.StatusDone || o.Final().Metrics.ModalHz <= 0 {
			t.Fatalf("%s: %s %q (expected done with a frequency)", o.Name(), o.Status, o.Message)
		}
	}
}
