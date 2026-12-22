// SPDX-License-Identifier: Apache-2.0

package scheduler

import (
	"math"
	"strings"
	"testing"

	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
	"oblikovati.org/generative/generative/solver"
	"oblikovati.org/generative/generative/voxel"
)

func coarseCantilever(t *testing.T) *domain {
	t.Helper()
	ws := &workspace{problem: cantileverProblem(model.MethodUnrestricted), cfg: smallConfig(), backend: solver.NewCPUBackend("test")}
	d, err := ws.coarseDomain()
	if err != nil {
		t.Fatal(err)
	}
	return d
}

// slab returns a solid design with an empty slab where keep(x) is false.
func slab(d *domain, keep func(x, y int) bool) []float64 {
	rho := make([]float64, d.grid.ActiveElementCount())
	d.grid.ForEachSolidVoxel(func(e, x, y, _ int, _ voxel.VoxelFlag) {
		if keep(x, y) {
			rho[e] = 1
		}
	})
	return rho
}

func TestLoadPathHoldsOnlyWithAFaceConnection(t *testing.T) {
	d := coarseCantilever(t)
	cases, err := d.casesFor(aluminum)
	if err != nil {
		t.Fatal(err)
	}
	mid := d.grid.VoxelDims[0] / 2
	for _, c := range []struct {
		name string
		keep func(x, y int) bool
		want bool
	}{
		{"solid block", func(int, int) bool { return true }, true},
		{"empty slab", func(x, _ int) bool { return x != mid }, false},
		{"thin bridge", func(x, y int) bool { return x != mid || y == 3 }, true},
		{"common edge only", func(x, y int) bool { return (x < mid && y < 4) || (x >= mid && y >= 4) || x > d.grid.VoxelDims[0]-4 }, false},
	} {
		got, err := loadPathHolds(d.grid, cases, slab(d, c.keep), solidIso)
		if err != nil || got != c.want {
			t.Errorf("%s: load path %v, err=%v (expected %v)", c.name, got, err, c.want)
		}
	}
}

// The bodies of a real part do not end on grid lines, so some loaded nodes touch only void.
func TestLoadPathAcceptsLoadedNodesNextToTheBody(t *testing.T) {
	p := cantileverProblem(model.MethodUnrestricted)
	p.Meshes[1] = voxel.BuildBoxMesh("TIP", model.RolePreserve, [3]float64{44, 2.7, 2.7}, [3]float64{48, 11.3, 9.1})
	ws := &workspace{problem: p, cfg: smallConfig(), backend: solver.NewCPUBackend("test")}
	d, err := ws.coarseDomain()
	if err != nil {
		t.Fatal(err)
	}
	cases, err := d.casesFor(aluminum)
	if err != nil {
		t.Fatal(err)
	}
	rho := make([]float64, d.grid.ActiveElementCount())
	d.grid.ForEachSolidVoxel(func(e, _, y, z int, flag voxel.VoxelFlag) {
		if flag == voxel.FlagPreserve || y == 3 && z == 2 {
			rho[e] = 1 // the two bodies and one bar between them
		}
	})
	if ok, err := loadPathHolds(d.grid, cases, rho, solidIso); err != nil || !ok {
		t.Fatalf("load path %v, err=%v (expected true)", ok, err)
	}
}

// In a live test, a broken member gave 34 mm displacement and "limits met".
func TestSurfaceLevelShowsGrayMembersAndFindsBrokenDesigns(t *testing.T) {
	d := coarseCantilever(t)
	mid := d.grid.VoxelDims[0] / 2
	for _, c := range []struct {
		gap       float64 // density of the slab in the middle
		holds     bool
		low, high float64
	}{{1, true, solidIso, solidIso}, {0.3, true, 0.27, 0.3}, {0, false, solidIso, solidIso}} {
		rho := slab(d, func(int, int) bool { return true })
		d.grid.ForEachSolidVoxel(func(e, x, _, _ int, _ voxel.VoxelFlag) {
			if x == mid {
				rho[e] = c.gap
			}
		})
		level, holds, err := surfaceLevel(d, aluminum, rho)
		if err != nil || holds != c.holds || level < c.low || level > c.high {
			t.Errorf("gap density %g: level %g, connected %v, err=%v (expected %g..%g, %v)", c.gap, level, holds, err, c.low, c.high, c.holds)
		}
	}
	if text := limitRemark(outcome.Checkpoint{Broken: true}); !strings.Contains(text, "connect") {
		t.Errorf("remark %q does not name the cause", text)
	}
}

func TestCenterOnThresholdKeepsTheShape(t *testing.T) {
	got := centerOnThreshold([]float64{0, 0.2, 0.4, 0.7, 1}, 0.4, 0.5)
	for i, want := range []float64{0, 0.25, 0.5, 0.75, 1} {
		if math.Abs(got[i]-want) > 1e-12 {
			t.Fatalf("densities %v (expected 0, 0.25, 0.5, 0.75, 1)", got)
		}
	}
}

func TestFineTierNeverReplacesABetterDesign(t *testing.T) {
	good := outcome.Checkpoint{LimitsMet: true, Tier: outcome.TierCoarse, Metrics: outcome.Metrics{MaxDisplacementMM: 2}}
	weak := outcome.Checkpoint{Tier: outcome.TierFine}
	for _, c := range []struct {
		coarse, fine outcome.Checkpoint
		want         outcome.Tier
	}{
		{good, weak, outcome.TierCoarse},
		{good, outcome.Checkpoint{LimitsMet: true, Tier: outcome.TierFine}, outcome.TierFine},
		{outcome.Checkpoint{Tier: outcome.TierCoarse}, weak, outcome.TierFine},
		{outcome.Checkpoint{Tier: outcome.TierCoarse}, outcome.Checkpoint{Broken: true, Tier: outcome.TierFine}, outcome.TierCoarse},
	} {
		r := &fineRun{job: &job{out: outcome.Outcome{Checkpoints: []outcome.Checkpoint{{}, c.coarse}}}}
		r.publish(c.fine, "")
		if got := r.job.result[1].Tier; got != c.want || len(r.job.result) != 2 {
			t.Errorf("coarse %+v, fine %+v: tier %d is shown (expected %d)", c.coarse, c.fine, got, c.want)
		}
		if kept := c.want == outcome.TierCoarse; kept != (r.job.message != "") {
			t.Errorf("message %q (expected an explanation only when the coarse result stays)", r.job.message)
		}
	}
}

func TestGuardLimitsTheDisplacementOfTheFineRun(t *testing.T) {
	r := &fineRun{job: &job{out: outcome.Outcome{Checkpoints: []outcome.Checkpoint{{Metrics: outcome.Metrics{MaxDisplacementMM: 2}}}}}}
	for _, c := range []struct{ study, want float64 }{{0, 3}, {10, 3}, {1, 1}} {
		r.cfg.MaxDisplacementMM = c.study
		if got := r.guarded().MaxDisplacementMM; got != c.want || r.cfg.MaxDisplacementMM != c.study {
			t.Errorf("study limit %g: guard %g (expected %g, and an unchanged study limit)", c.study, got, c.want)
		}
	}
}

func TestFineProgressCountsTheSecondChance(t *testing.T) {
	r := &fineRun{ws: &workspace{cfg: Config{CoarseSteps: 30, FineSteps: 8}}, limit: 38}
	if got := r.optimized(34); got != 0.5 {
		t.Errorf("progress %g after 4 of 8 fine steps (expected 0.5)", got)
	}
	r.limit = 46
	if got := r.optimized(38); got != 0.5 {
		t.Errorf("progress %g after 8 of 16 fine steps (expected 0.5)", got)
	}
}
