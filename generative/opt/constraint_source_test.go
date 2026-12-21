// SPDX-License-Identifier: Apache-2.0

package opt

import (
	"errors"
	"testing"
)

// fakeConstraintSource returns a fixed batch or error.
type fakeConstraintSource struct {
	batch ConstraintBatch
	err   error
}

func (f fakeConstraintSource) Count(int) int { return len(f.batch.Values) }
func (f fakeConstraintSource) Evaluate(ConstraintState) (ConstraintBatch, error) {
	return f.batch, f.err
}

func TestExtraConstraintsAreAppendedWithMergedMetrics(t *testing.T) {
	modal := fakeConstraintSource{batch: ConstraintBatch{Values: []float64{0.1}, Gradients: [][]float64{{1}}, Metrics: ExtraStepMetrics{MinModalHz: 50}}}
	buckling := fakeConstraintSource{batch: ConstraintBatch{Values: []float64{-0.2}, Gradients: [][]float64{{2}}, Metrics: ExtraStepMetrics{MinBucklingFactor: 3}}}
	st := &mmaLoopState{cfg: OptimizeConfig{ExtraConstraints: []ConstraintSource{modal, buckling}}}
	if n := countExtraConstraints(st.cfg.ExtraConstraints, 1); n != 2 {
		t.Fatalf("count = %d (expected 2)", n)
	}
	vals, grads, met, _, err := appendExtraConstraints(st, []float64{9}, [][]float64{{0}}, stepConstraintMetrics{}, 0)
	if err != nil || len(vals) != 3 || len(grads) != 3 || vals[2] != -0.2 {
		t.Fatalf("vals=%v grads=%v err=%v (expected three rows)", vals, grads, err)
	}
	if met.extra != (ExtraStepMetrics{MinModalHz: 50, MinBucklingFactor: 3}) {
		t.Fatalf("metrics = %+v (expected both sources)", met.extra)
	}
}

func TestExtraConstraintErrorStopsTheStep(t *testing.T) {
	want := errors.New("fake eigen failure")
	st := &mmaLoopState{cfg: OptimizeConfig{ExtraConstraints: []ConstraintSource{fakeConstraintSource{err: want}}}}
	if _, _, _, _, err := appendExtraConstraints(st, nil, nil, stepConstraintMetrics{}, 0); !errors.Is(err, want) {
		t.Fatalf("err = %v (expected %v)", err, want)
	}
}
