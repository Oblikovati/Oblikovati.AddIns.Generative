// SPDX-License-Identifier: Apache-2.0

package scheduler

import (
	"math"
	"strings"
	"testing"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
)

func TestSweepGivesFourCheckpointsForEveryOutcome(t *testing.T) {
	q := openQueue(t, smallConfig())
	p := cantileverProblem(model.AllMethods()...)
	p.Study.Materials = append(p.Study.Materials, steel)
	if err := q.Start(p); err != nil {
		t.Fatalf("Start: %v", err)
	}
	all := waitFor(t, q, "sweep", allIdle)
	if len(all) != 10 {
		t.Fatalf("%d outcomes (expected 5 methods x 2 materials)", len(all))
	}
	for _, o := range all {
		if o.Status != outcome.StatusDone || len(o.Checkpoints) != outcome.CheckpointCount || o.Tier != outcome.TierCoarse {
			t.Fatalf("%s: %s, %d checkpoints, %q (expected done with 4)", o.Name(), o.Status, len(o.Checkpoints), o.Message)
		}
		for k, cp := range o.Checkpoints {
			m := cp.Metrics
			if len(cp.Surface.Indices) == 0 || m.MassKg <= 0 || m.MaxStressMPa <= 0 || m.MaxDisplacementMM <= 0 || m.CostIndex < 100-1e-9 && k == 3 {
				t.Fatalf("%s checkpoint %d: %d indices, %+v (expected a surface and positive metrics)", o.Name(), k+1, len(cp.Surface.Indices), m)
			}
			if cp.Design == nil || cp.Level <= 0 || cp.Level >= 1 {
				t.Fatalf("%s checkpoint %d: design %v, level %g (expected a snapshot and a level in 0..1)", o.Name(), k+1, cp.Design != nil, cp.Level)
			}
			if n := len(cp.Surface.CoordsCM) / 3; len(cp.Fields.StressMPa[0]) != n || len(cp.Fields.Role) != n {
				t.Fatalf("%s checkpoint %d: field sizes differ from %d vertices", o.Name(), k+1, n)
			}
			if k > 0 && cp.Step < o.Checkpoints[k-1].Step && k < 3 {
				t.Fatalf("%s: checkpoint steps are not in order", o.Name())
			}
		}
	}
}

func TestFineTierReplacesTheFinalCheckpoint(t *testing.T) {
	cfg := smallConfig()
	cfg.AutoPromote = 1
	q := openQueue(t, cfg)
	p := cantileverProblem(model.MethodUnrestricted, model.MethodAdditive)
	if err := q.Start(p); err != nil {
		t.Fatalf("Start: %v", err)
	}
	all := waitFor(t, q, "automatic promotion", allIdle)
	fine := 0
	for _, o := range all {
		if o.Tier == outcome.TierFine {
			fine++
			if last := o.Final(); last.Tier != outcome.TierFine || o.Checkpoints[0].Tier != outcome.TierCoarse || len(o.Checkpoints) != 4 || last.Metrics.MassKg <= 0 {
				t.Fatalf("%s: tiers %d..%d (expected 3 coarse checkpoints and 1 fine)", o.ID, o.Checkpoints[0].Tier, last.Tier)
			}
		}
	}
	if fine != 1 {
		t.Fatalf("%d fine outcomes (expected 1 from AutoPromote; states %v)", fine, all[0].Message+all[1].Message)
	}
	for _, o := range all {
		if err := q.Promote(o.ID); err != nil {
			t.Fatalf("Promote(%s): %v", o.ID, err)
		}
	}
	for _, o := range waitFor(t, q, "manual promotion", allIdle) {
		if o.Tier != outcome.TierFine || o.Status != outcome.StatusDone {
			t.Fatalf("%s: tier %d, %s %s (expected a fine result)", o.ID, o.Tier, o.Status, o.Message)
		}
	}
}

func TestPauseKeepsTheResultIdentical(t *testing.T) {
	run := func(interrupt bool) outcome.Metrics {
		cfg := smallConfig()
		cfg.Workers = 1
		q := openQueue(t, cfg)
		if err := q.Start(cantileverProblem(model.MethodUnrestricted)); err != nil {
			t.Fatalf("Start: %v", err)
		}
		if interrupt {
			waitFor(t, q, "progress", func(all []outcome.Outcome) bool { return all[0].Progress > 0.2 })
			if err := q.Pause("OUT_1"); err != nil {
				t.Fatalf("Pause: %v", err)
			}
			waitFor(t, q, "pause", func(all []outcome.Outcome) bool { return all[0].Status == outcome.StatusPaused })
			if err := q.Resume("OUT_1"); err != nil {
				t.Fatalf("Resume: %v", err)
			}
		}
		return waitFor(t, q, "end", allIdle)[0].Final().Metrics
	}
	if a, b := run(false), run(true); a.MassKg != b.MassKg || a.MaxStressMPa != b.MaxStressMPa {
		t.Fatalf("paused run %+v differs from the direct run %+v (expected the same result)", b, a)
	}
}

func TestCancelStopsWorkAndRejectsInvalidRequests(t *testing.T) {
	cfg := smallConfig()
	cfg.Workers, cfg.CoarseSteps = 1, 500
	q := openQueue(t, cfg)
	if err := q.Start(cantileverProblem(model.MethodUnrestricted, model.MethodTwoAxisCut)); err != nil {
		t.Fatalf("Start: %v", err)
	}
	waitFor(t, q, "progress", func(all []outcome.Outcome) bool { return all[0].Progress > 0 })
	for _, err := range []error{q.Cancel("OUT_9"), q.Resume("OUT_1"), q.Promote("OUT_1")} {
		if err == nil {
			t.Fatal("accepted an invalid request (expected an error)")
		}
	}
	if err := q.Cancel("OUT_2"); err != nil {
		t.Fatalf("Cancel: %v", err)
	}
	q.CancelAll()
	for _, o := range waitFor(t, q, "cancel", allIdle) {
		if o.Status != outcome.StatusCancelled {
			t.Fatalf("%s: %s (expected cancelled)", o.ID, o.Status)
		}
	}
	if err := q.Pause("OUT_1"); err == nil {
		t.Fatal("paused a cancelled outcome (expected an error)")
	}
	q.Clear()
	if n := len(q.Outcomes()); n != 0 {
		t.Fatalf("%d outcomes after Clear (expected 0)", n)
	}
}

func TestInvalidDirectionFailsOneOutcomeOnly(t *testing.T) {
	q := openQueue(t, smallConfig())
	p := cantileverProblem(model.MethodUnrestricted, model.MethodAdditive)
	p.Study.Manufacturing[1].SetupDirections = []types.UnitVector{{X: math.Sqrt2 / 2, Z: math.Sqrt2 / 2}}
	if err := q.Start(p); err != nil {
		t.Fatalf("Start: %v", err)
	}
	all := waitFor(t, q, "sweep", allIdle)
	if all[0].Status != outcome.StatusDone || all[1].Status != outcome.StatusFailed || !strings.Contains(all[1].Message, "principal axis") {
		t.Fatalf("states %s and %s (%q) (expected done, and failed with the direction)", all[0].Status, all[1].Status, all[1].Message)
	}
}

func TestStartValidatesTheProblemAndTheQueue(t *testing.T) {
	q := New(smallConfig(), Deps{})
	if err := q.Start(Problem{}); err == nil {
		t.Fatal("accepted an empty problem (expected an error)")
	}
	q.Close()
	if err := q.Start(cantileverProblem()); err == nil {
		t.Fatal("started after Close (expected an error)")
	}
}
