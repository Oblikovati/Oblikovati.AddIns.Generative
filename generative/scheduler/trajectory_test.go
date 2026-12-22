// SPDX-License-Identifier: Apache-2.0

package scheduler

import (
	"math"
	"testing"

	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/outcome"
)

func TestShareableComparesPoissonRatioAndSelfWeight(t *testing.T) {
	composite := aluminum
	composite.Orthotropic = &model.OrthotropicProps{ExMPa: 1}
	for _, c := range []struct {
		name    string
		b       model.MaterialCandidate
		gravity bool
		want    bool
	}{{"titanium", titanium, false, true}, {"steel", steel, false, false}, {"self-weight", titanium, true, false}, {"composite", composite, false, false}} {
		if got := shareable(aluminum, c.b, c.gravity); got != c.want {
			t.Errorf("%s: shareable = %v (expected %v)", c.name, got, c.want)
		}
	}
}

func syntheticPath(stresses ...float64) *trajectory {
	path := &trajectory{material: aluminum}
	for i, s := range stresses {
		path.steps = append(path.steps, trajectoryStep{log: opt.StepLog{Step: i + 1, MaxStressMPa: s, VolFrac: 0.6 - 0.05*float64(i), MassKg: 1, MaxDisplacementMM: 1}})
	}
	path.finalLog = path.steps[len(path.steps)-1].log
	path.final = []float64{1}
	return path
}

func TestBranchPointIsTheFirstDifferentActiveLimit(t *testing.T) {
	path := syntheticPath(50, 80, 110, 130, 138) // limit 138 MPa for aluminum at SF 2
	obj := model.Objective{Goal: model.GoalMinimizeMass, SafetyFactor: 2}
	if n := path.branchPoint(titanium, obj); n != 3 {
		t.Fatalf("branch after %d steps (expected 3: 130 MPa uses 94%% of the aluminum limit and 30%% of the titanium limit)", n)
	}
	twin := aluminum
	twin.YoungsMPa *= 1.5
	if n := path.branchPoint(twin, obj); n != 5 {
		t.Fatalf("branch after %d steps for the same strength (expected all 5)", n)
	}
	obj.MaxDisplacementMM = 1
	if n := path.branchPoint(twin, obj); n != 0 {
		t.Fatalf("branch after %d steps with an active displacement limit (expected 0)", n)
	}
	full := path.prefix(5, twin)
	if full.final == nil || math.Abs(full.finalLog.MaxDisplacementMM-1/1.5) > 1e-12 || path.prefix(3, twin).final != nil {
		t.Fatal("prefix must take over the final design only for the complete path, with scaled results")
	}
}

func TestCheckpointStepsSpanTheVolumeRangeWithoutRejectedSteps(t *testing.T) {
	path := syntheticPath(1, 1, 1, 1, 1, 1, 1, 1, 1) // the first of 9 steps is the uniform start
	path.steps[3].log.Rejected = true
	picks := path.checkpointSteps(outcome.CheckpointCount - 1)
	if len(picks) != 3 || picks[0] != 1 || picks[1] == 3 || picks[2] == 3 || picks[2] <= picks[1] {
		t.Fatalf("checkpoint steps %v (expected 3 increasing steps from 1 without step 3)", picks)
	}
}

func TestFollowerTakesOverThePathOfASimilarMaterial(t *testing.T) {
	cfg := smallConfig()
	cfg.Workers = 1
	q := openQueue(t, cfg)
	p := cantileverProblem(model.MethodUnrestricted)
	twin := aluminum
	twin.ID, twin.YoungsMPa, twin.DensityKgM3 = "TWIN", 2*aluminum.YoungsMPa, 2*aluminum.DensityKgM3
	p.Study.Materials = append(p.Study.Materials, twin, steel)
	if err := q.Start(p); err != nil {
		t.Fatalf("Start: %v", err)
	}
	all := waitFor(t, q, "sweep", allIdle)
	if got := []int{q.jobs[0].sharedSteps, q.jobs[1].sharedSteps, q.jobs[2].sharedSteps}; got[0] != 0 || got[1] != cfg.CoarseSteps || got[2] != 0 {
		t.Fatalf("shared steps %v (expected 0, all %d, and 0 for another Poisson's ratio)", got, cfg.CoarseSteps)
	}
	a, b := all[0].Final().Metrics, all[1].Final().Metrics
	if math.Abs(b.MassKg/a.MassKg-2) > 1e-9 || math.Abs(a.MaxDisplacementMM/b.MaxDisplacementMM-2) > 1e-3 || math.Abs(b.MaxStressMPa/a.MaxStressMPa-1) > 1e-3 {
		t.Fatalf("twin %+v, original %+v (expected twice the mass, half the displacement, the same stress)", b, a)
	}
}
