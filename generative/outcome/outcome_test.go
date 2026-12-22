// SPDX-License-Identifier: Apache-2.0

package outcome_test

import (
	"slices"
	"testing"

	"oblikovati.org/generative/generative/cost"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
)

func sample(n int, method model.ManufacturingMethod, m outcome.Metrics) outcome.Outcome {
	return outcome.Outcome{
		ID: "OUT_" + string(rune('0'+n)), Number: n, Tier: outcome.TierCoarse, Status: outcome.StatusDone,
		Material: model.MaterialCandidate{ID: "AL", Name: "Aluminum"}, Spec: model.ManufacturingSpec{Method: method},
		Checkpoints: []outcome.Checkpoint{{Metrics: m, LimitsMet: true}},
	}
}

func studyResults() []outcome.Outcome {
	usd := func(v float64) cost.Estimate { return cost.Estimate{TotalUSD: v} }
	all := []outcome.Outcome{
		sample(1, model.MethodAdditive, outcome.Metrics{MassKg: 1, MaxDisplacementMM: 2, MinSafetyFactor: 2, Cost: usd(100)}),
		sample(2, model.MethodMilling, outcome.Metrics{MassKg: 2, MaxDisplacementMM: 1, MinSafetyFactor: 3, Cost: usd(50)}),
		sample(3, model.MethodMilling, outcome.Metrics{MassKg: 3, MaxDisplacementMM: 2, MinSafetyFactor: 2, Cost: usd(200)}), // worse than 2 in all goals
		sample(4, model.MethodAdditive, outcome.Metrics{MassKg: 0.1, MaxDisplacementMM: 9, MinSafetyFactor: 0.5, Cost: usd(60)}),
		{ID: "OUT_5", Number: 5, Status: outcome.StatusQueued, Spec: model.ManufacturingSpec{Method: model.MethodAdditive}},
	}
	all[3].Checkpoints[0].LimitsMet = false
	return all
}

func ids(all []outcome.Outcome) []string {
	var out []string
	for _, o := range all {
		out = append(out, o.ID)
	}
	return out
}

func TestIndexCostsUsesTheCheapestOutcome(t *testing.T) {
	all := studyResults()
	outcome.IndexCosts(all)
	if a, b := all[0].Final().Metrics.CostIndex, all[1].Final().Metrics.CostIndex; a != 200 || b != 100 {
		t.Fatalf("cost index %g and %g (expected 200 and 100)", a, b)
	}
	outcome.IndexCosts(all[4:]) // no result yet: must not fail
}

func TestParetoFrontOmitsDominatedAndUnacceptableOutcomes(t *testing.T) {
	all := studyResults()
	outcome.IndexCosts(all)
	if front := outcome.ParetoFront(all); !slices.Equal(front, []string{"OUT_2", "OUT_1"}) {
		t.Fatalf("front %v (expected OUT_2, then OUT_1)", front)
	}
	if front := outcome.ParetoFront(all[4:]); len(front) != 0 {
		t.Fatalf("front %v without results (expected none)", front)
	}
}

func TestSelectFiltersAndSorts(t *testing.T) {
	all := studyResults()
	for _, c := range []struct {
		name string
		f    outcome.Filter
		by   outcome.Axis
		want []string
	}{
		{"mass", outcome.Filter{}, outcome.AxisMass, []string{"OUT_4", "OUT_1", "OUT_2", "OUT_3", "OUT_5"}},
		{"safety factor", outcome.Filter{}, outcome.AxisSafetyFactor, []string{"OUT_2", "OUT_1", "OUT_3", "OUT_4", "OUT_5"}},
		{"method", outcome.Filter{Method: model.MethodMilling}, outcome.AxisMass, []string{"OUT_2", "OUT_3"}},
		{"mass bound", outcome.Filter{MaxMassKg: 1.5}, outcome.AxisMass, []string{"OUT_4", "OUT_1"}},
		{"factor bound", outcome.Filter{MinSafetyFactor: 2.5}, outcome.AxisMass, []string{"OUT_2"}},
		{"tier", outcome.Filter{Tier: outcome.TierFine}, outcome.AxisMass, nil},
		{"material", outcome.Filter{MaterialID: "XX"}, outcome.AxisMass, nil},
	} {
		if got := ids(outcome.Select(all, c.f, c.by)); !slices.Equal(got, c.want) {
			t.Errorf("%s: %v (expected %v)", c.name, got, c.want)
		}
	}
}

func TestLabelsAndAxesAreUsableInThePanels(t *testing.T) {
	for _, a := range outcome.Axes() {
		if got, ok := outcome.AxisByTitle(a.Title()); !ok || got.Label != a.Label {
			t.Errorf("AxisByTitle(%q) = %q, %v", a.Title(), got.Label, ok)
		}
	}
	if _, ok := outcome.AxisByTitle("Color"); ok {
		t.Error("found an unknown axis (expected none)")
	}
	if _, ok := outcome.AxisModal.Value(outcome.Metrics{}); ok {
		t.Error("a frequency of 0 means \"not evaluated\" (expected ok = false)")
	}
	o := studyResults()[1]
	if o.Name() != "Outcome 2: Aluminum, "+model.MethodMilling.Label() || outcome.TierFine.Label() == outcome.TierCoarse.Label() {
		t.Errorf("name %q (expected number, material, and method)", o.Name())
	}
	if !outcome.StatusPaused.Active() || outcome.StatusDone.Active() || (outcome.Outcome{}).Final() != nil {
		t.Error("paused is active, done is not, and an empty outcome has no final design")
	}
}

func TestTradeOffConnectsOnlyTheBestAcceptableOutcomes(t *testing.T) {
	all := studyResults() // 3 is worse than 2, 4 misses a limit, 5 has no result
	outcome.IndexCosts(all)
	if line := ids(outcome.TradeOff(all, outcome.AxisMass, outcome.AxisCost)); !slices.Equal(line, []string{"OUT_1", "OUT_2"}) {
		t.Fatalf("mass and cost line %v (expected OUT_1, then OUT_2)", line)
	}
	if line := ids(outcome.TradeOff(all[:2], outcome.AxisCost, outcome.AxisMass)); !slices.Equal(line, []string{"OUT_2", "OUT_1"}) {
		t.Fatalf("cost and mass line %v (expected OUT_2, then OUT_1)", line)
	}
	if line := outcome.TradeOff(all[4:], outcome.AxisMass, outcome.AxisCost); len(line) != 0 {
		t.Fatalf("line %v without results (expected none)", line)
	}
}
