// SPDX-License-Identifier: Apache-2.0

package opt

import "testing"

func TestStepControllerRejectsLimitJumpAndRetriesWithSmallerMove(t *testing.T) {
	ctl := &stepController{scale: 1}
	good := &designEval{f0: 3, violation: 0}
	if !ctl.admit(good) {
		t.Fatal("the first design must be admitted")
	}
	if ctl.admit(&designEval{f0: 1, violation: 4}) || ctl.scale != 0.5 || ctl.accepted != good {
		t.Fatalf("a violation of 4.0 must be rejected and halve the move scale, got scale=%v", ctl.scale)
	}
	if !ctl.admit(&designEval{f0: 2, violation: 0.1}) || ctl.scale != 0.625 {
		t.Fatalf("a violation of 0.1 must be admitted and let the move scale recover, got scale=%v", ctl.scale)
	}
	if ctl.best != good {
		t.Fatal("a lighter design that breaks a limit must not replace the feasible best design")
	}
}

func TestStepControllerAcceptsAtMinimumMoveScale(t *testing.T) {
	ctl := &stepController{scale: minMoveScale, accepted: &designEval{}}
	if !ctl.admit(&designEval{violation: 9}) {
		t.Fatal("the smallest move scale must end the retries (expected admission)")
	}
}

func TestStepControllerPrefersSmallerViolationUntilFeasible(t *testing.T) {
	ctl := &stepController{scale: 1}
	ctl.admit(&designEval{f0: 1, violation: 3})
	ctl.admit(&designEval{f0: 5, violation: 0.5})
	if ctl.best.violation != 0.5 {
		t.Fatalf("best violation = %v (expected 0.5)", ctl.best.violation)
	}
	ctl.rebase()
	if ctl.best != nil || ctl.accepted != nil {
		t.Fatal("rebase must forget designs of the previous sharpness")
	}
}

func TestMMARetreatRepeatsTheSameStep(t *testing.T) {
	mma, err := NewMMASolver([]float64{0, 0}, []float64{1, 1}, 1, DefaultMMAConfig())
	if err != nil {
		t.Fatalf("NewMMASolver: %v", err)
	}
	x, df0, f, df := []float64{0.5, 0.5}, []float64{1, 2}, []float64{-0.4}, [][]float64{{-1, -1}}
	x, _ = mma.Step(x, df0, f, df)
	x, _ = mma.Step(x, df0, f, df)
	first, _ := mma.Step(x, df0, f, df)
	mma.Retreat()
	again, _ := mma.Step(x, df0, f, df)
	mma.Retreat()
	mma.SetMoveScale(0.1)
	small, _ := mma.Step(x, df0, f, df)
	if first[0] != again[0] || first[1] != again[1] {
		t.Fatalf("repeated step gave %v (expected %v)", again, first)
	}
	if largestChange(x, small) > 0.1*DefaultMMAConfig().MoveLimit+1e-12 {
		t.Fatalf("scaled step moved %v -> %v (expected change <= %v)", x, small, 0.1*DefaultMMAConfig().MoveLimit)
	}
}
