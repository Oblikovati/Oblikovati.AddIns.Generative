// SPDX-License-Identifier: Apache-2.0

package model_test

import (
	"testing"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/model"
)

func TestWithDefaultsCompletesEveryMethod(t *testing.T) {
	for _, m := range model.AllMethods() {
		s := model.ManufacturingSpec{Method: m}.WithDefaults()
		if s.OverhangDeg != 45 || s.ToolDiameterMM != 6 || s.DraftAngleDeg != 3 || s.MillingAxes != 3 || m.Label() == string(m) {
			t.Errorf("%s: %+v, label %q (expected defaults and a display name)", m, s, m.Label())
		}
		if want := map[bool]int{true: 6, false: 1}[m == model.MethodMilling]; len(s.SetupDirections) != want {
			t.Errorf("%s: %d setups (expected %d)", m, len(s.SetupDirections), want)
		}
	}
	kept := model.ManufacturingSpec{Method: model.MethodMilling, MillingAxes: 5, ToolDiameterMM: 10}.WithDefaults()
	if kept.ToolDiameterMM != 10 || len(kept.SetupDirections) != 1 {
		t.Errorf("5-axis %+v (expected the user's tool and one setup)", kept)
	}
	if model.ManufacturingMethod("forging").Label() != "forging" {
		t.Error("an unknown method must show its identifier")
	}
}

func TestPrincipalAxisRejectsOtherDirections(t *testing.T) {
	spec := model.ManufacturingSpec{Method: model.MethodAdditive, SetupDirections: []types.UnitVector{{Y: -1}}}
	if axis, sign, err := spec.PrincipalAxis(); axis != 1 || sign != -1 || err != nil {
		t.Fatalf("axis %d sign %d err=%v (expected 1, -1)", axis, sign, err)
	}
	spec.SetupDirections = []types.UnitVector{{X: 0.6, Y: 0.8}}
	if _, _, err := spec.PrincipalAxis(); err == nil {
		t.Fatal("accepted an oblique direction (expected an error)")
	}
	spec.SetupDirections = nil
	if _, _, err := spec.PrincipalAxis(); err == nil {
		t.Fatal("accepted no direction (expected an error)")
	}
}

func TestMethodSelectionFallsBackToUnrestricted(t *testing.T) {
	st := model.NewStudy("S", "S")
	st.Manufacturing = nil
	if got := st.EnabledMethods(); len(got) != 1 || got[0].Method != model.MethodUnrestricted {
		t.Fatalf("methods %+v (expected Unrestricted)", got)
	}
	for _, on := range []bool{true, false, true} {
		if err := st.SetMethodEnabled(model.MethodAdditive, on); err != nil {
			t.Fatalf("SetMethodEnabled: %v", err)
		}
	}
	if got := st.EnabledMethods(); len(got) != 1 || got[0].Method != model.MethodAdditive || len(st.Manufacturing) != 1 {
		t.Fatalf("methods %+v (expected one Additive spec)", got)
	}
	if err := st.SetMethodEnabled("forging", true); err == nil {
		t.Fatal("accepted an unknown method (expected an error)")
	}
}

func TestSnapshotAndCostRatesAreIndependentOfTheStudy(t *testing.T) {
	st := model.NewStudy("S", "Study")
	if err := st.SetBatchQuantity(500); err != nil || st.EffectiveCostRates().BatchQuantity != 500 {
		t.Fatalf("quantity %d, err=%v (expected 500)", st.EffectiveCostRates().BatchQuantity, err)
	}
	for _, q := range []float64{0, 2.5} {
		if err := st.SetBatchQuantity(q); err == nil {
			t.Errorf("accepted quantity %g (expected an error)", q)
		}
	}
	snap := st.Snapshot()
	_ = st.SetBatchQuantity(7)
	st.LoadCases = append(st.LoadCases, model.LoadCase{Loads: []model.StructuralLoad{{Kind: model.LoadGravity}}})
	if snap.ID != "S" || snap.Name != "Study" || snap.EffectiveCostRates().BatchQuantity != 500 || snap.HasGravity() || !st.HasGravity() {
		t.Fatalf("snapshot %+v (expected the state before the edits)", snap)
	}
}
