// SPDX-License-Identifier: Apache-2.0

package gpu_test

import (
	"errors"
	"testing"
	"time"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
	"oblikovati.org/generative/generative/scheduler"
	"oblikovati.org/generative/generative/solver"
	"oblikovati.org/generative/generative/ui"
	"oblikovati.org/generative/generative/voxel"
)

// sweepProblem is the 3 materials x 3 methods study of the acceptance criteria of #16.
func sweepProblem() scheduler.Problem {
	wall := voxel.BuildBoxMesh("WALL", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{6, 40, 60})
	lug := voxel.BuildBoxMesh("LUG", model.RolePreserve, [3]float64{112, 12, 20}, [3]float64{120, 28, 36})
	seed := voxel.BuildBoxMesh("SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{120, 40, 60})
	st := model.NewStudy("STUDY_1", "Bracket")
	st.Materials = []model.MaterialCandidate{
		{ID: "AL", Name: "Aluminum 6061-T6", YoungsMPa: 68900, Poisson: 0.33, DensityKgM3: 2700, YieldMPa: 276, CostPerKgUSD: 6.5},
		{ID: "TI", Name: "Titanium Ti-6Al-4V", YoungsMPa: 113800, Poisson: 0.342, DensityKgM3: 4430, YieldMPa: 880, CostPerKgUSD: 45},
		{ID: "ST", Name: "Steel S355", YoungsMPa: 205000, Poisson: 0.29, DensityKgM3: 7850, YieldMPa: 355, CostPerKgUSD: 2},
	}
	st.Manufacturing = []model.ManufacturingSpec{{Method: model.MethodUnrestricted, Enabled: true}, {Method: model.MethodAdditive, Enabled: true}, {Method: model.MethodMilling, Enabled: true}}
	st.LoadCases = []model.LoadCase{{
		ID: "LC_1", Name: "Tip load",
		Constraints: []model.StructuralConstraint{{ID: "C", Kind: model.ConstraintFixed, BodyID: "WALL", FaceKey: "F_XMIN"}},
		Loads:       []model.StructuralLoad{{ID: "F", Kind: model.LoadForce, BodyID: "LUG", FaceKey: "F_XMAX", Magnitude: 6000, Direction: types.Vector{Z: -1}}},
	}}
	return scheduler.Problem{Study: st, Meshes: []*voxel.WeldedMesh{wall, lug, seed}}
}

func waitForSweep(t *testing.T, q *scheduler.Cascade, limit time.Duration, accept func([]outcome.Outcome) bool) []outcome.Outcome {
	t.Helper()
	for start := time.Now(); time.Since(start) < limit; time.Sleep(20 * time.Millisecond) {
		if all := q.Outcomes(); accept(all) {
			return all
		}
	}
	for _, o := range q.Outcomes() {
		t.Logf("%s %s %s %.2f %s", o.Name(), o.Status, o.Phase, o.Progress, o.Message)
	}
	t.Fatalf("the sweep needs more than %v", limit)
	return nil
}

// TestCascadeFillsTheMatrixAndPromotesTheBest is the acceptance study of #16.
func TestCascadeFillsTheMatrixAndPromotesTheBest(t *testing.T) {
	backend := solver.SelectBackend(nil)
	defer func() { _ = backend.Close() }()
	if backend.Info().Kind != solver.KindVulkan13 {
		t.Skipf("no Vulkan 1.3 device: %s", backend.Info().FallbackReason)
	}
	cfg := scheduler.DefaultConfig()
	if !backend.IsHardwareGPU() {
		cfg.CoarseAxisCells, cfg.FineAxisCells, cfg.CoarseSteps, cfg.FineSteps, cfg.PolishSteps = 24, 40, 8, 1, 1
	}
	cfg.AutoPromote = 1 // one fine result is sufficient for the test and halves its time
	q := scheduler.New(cfg, scheduler.Deps{Backend: backend})
	defer q.Close()
	start := time.Now()
	if err := q.Start(sweepProblem()); err != nil {
		t.Fatalf("Start: %v", err)
	}
	swept := func(all []outcome.Outcome) bool {
		for _, o := range all {
			if o.Status.Active() && len(o.Checkpoints) == 0 {
				return false
			}
		}
		return true
	}
	coarse := waitForSweep(t, q, 90*time.Second, swept)
	t.Logf("%s: Tier 1 in %v", backend.Info().DeviceName, time.Since(start))
	for _, o := range coarse {
		if len(o.Checkpoints) != outcome.CheckpointCount {
			t.Fatalf("%s: %s %q (expected 4 checkpoints)", o.Name(), o.Status, o.Message)
		}
		logOutcome(t, o)
	}
	fine := waitForSweep(t, q, 10*time.Minute, func(all []outcome.Outcome) bool {
		for _, o := range all {
			if o.Status.Active() {
				return false
			}
		}
		return true
	})
	t.Logf("both tiers in %v", time.Since(start))
	promoted := 0
	for _, o := range fine {
		if o.Tier == outcome.TierFine {
			promoted++
			logOutcome(t, o)
		}
	}
	if promoted != cfg.AutoPromote {
		t.Fatalf("%d fine outcomes (expected %d)", promoted, cfg.AutoPromote)
	}
	checkClickTime(t, fine)
}

// silentHost accepts every call, so that the test measures only the work of the add-in.
type silentHost struct{}

func (silentHost) Call(string, []byte) ([]byte, error) { return []byte(`{"ok":true}`), nil }

// checkClickTime selects every outcome with real meshes. The metrics and the surface must
// follow a click in less than 50 ms (#17).
func checkClickTime(t *testing.T, all []outcome.Outcome) {
	t.Helper()
	cli, view, st := client.New(silentHost{}), ui.NewExploreView(), sweepProblem().Study
	for _, o := range all {
		start := time.Now()
		view.Select(o.ID, all)
		if err := errors.Join(ui.PatchOutcomeDock(cli, view, all, st), ui.PatchExploreDock(cli, view, all)); err != nil {
			t.Fatal(err)
		}
		panels := time.Since(start)
		if err := ui.ShowSurfaces(cli, view.Scene(all, st)); err != nil {
			t.Fatal(err)
		}
		total := time.Since(start)
		t.Logf("%s, tier %d, %d triangles: panels %v, with surface %v", o.Name(), o.Tier, len(o.Final().Surface.Indices)/3, panels, total)
		if total > 50*time.Millisecond {
			t.Errorf("%s: a click takes %v (expected < 50 ms)", o.Name(), total)
		}
	}
}

func logOutcome(t *testing.T, o outcome.Outcome) {
	t.Helper()
	for _, cp := range o.Checkpoints {
		m := cp.Metrics
		t.Logf("%-45s tier %d step %2d vol %.3f mass %.4f kg SF %.2f disp %.3f mm cost %.0f tris %d ok=%v %s", o.Name(), cp.Tier, cp.Step, cp.VolFrac, m.MassKg, m.MinSafetyFactor, m.MaxDisplacementMM, m.CostIndex, len(cp.Surface.Indices)/3, cp.LimitsMet, o.Message)
	}
}
