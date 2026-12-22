// SPDX-License-Identifier: Apache-2.0

package outcome

import (
	"cmp"
	"math"
	"slices"

	"oblikovati.org/generative/generative/model"
)

// Axis is one metric that the scatter plot, the table, and the filters can show.
type Axis struct {
	Label string
	Unit  string
	// Better is -1 when small values are better and +1 when large values are better.
	Better int
	value  func(Metrics) float64
}

// Value returns the metric; ok is false when it was not evaluated.
//
//	kg, ok := outcome.AxisMass.Value(cp.Metrics)
func (a Axis) Value(m Metrics) (value float64, ok bool) {
	v := a.value(m)
	return v, v > 0 && !math.IsInf(v, 0)
}

// Title returns the label with the unit.
//
//	text := outcome.AxisMass.Title() // "Mass (kg)"
func (a Axis) Title() string {
	if a.Unit == "" {
		return a.Label
	}
	return a.Label + " (" + a.Unit + ")"
}

// The metrics of a study.
var (
	AxisMass         = Axis{"Mass", "kg", -1, func(m Metrics) float64 { return m.MassKg }}
	AxisVolume       = Axis{"Volume", "cm³", -1, func(m Metrics) float64 { return m.VolumeCM3 }}
	AxisSafetyFactor = Axis{"Min Safety Factor", "", 1, func(m Metrics) float64 { return m.MinSafetyFactor }}
	AxisStress       = Axis{"Max von Mises Stress", "MPa", -1, func(m Metrics) float64 { return m.MaxStressMPa }}
	AxisDisplacement = Axis{"Max Displacement", "mm", -1, func(m Metrics) float64 { return m.MaxDisplacementMM }}
	AxisModal        = Axis{"Fundamental Frequency", "Hz", 1, func(m Metrics) float64 { return m.ModalHz }}
	AxisBuckling     = Axis{"Buckling Factor", "", 1, func(m Metrics) float64 { return m.BucklingFactor }}
	AxisCost         = Axis{"Relative Cost Index", "", -1, func(m Metrics) float64 { return m.CostIndex }}
)

// Axes lists all metrics in display order.
//
//	for _, a := range outcome.Axes() { ... }
func Axes() []Axis {
	return []Axis{AxisMass, AxisVolume, AxisSafetyFactor, AxisStress, AxisDisplacement, AxisModal, AxisBuckling, AxisCost}
}

// AxisByTitle finds an axis from its title.
//
//	axis, ok := outcome.AxisByTitle("Mass (kg)")
func AxisByTitle(title string) (Axis, bool) {
	for _, a := range Axes() {
		if a.Title() == title {
			return a, true
		}
	}
	return Axis{}, false
}

// Filter selects outcomes. A zero field does not filter.
type Filter struct {
	Method          model.ManufacturingMethod
	MaterialID      string
	Tier            Tier
	MaxMassKg       float64
	MinSafetyFactor float64
}

// Accepts reports whether o passes. Bounds on metrics reject outcomes without a result.
//
//	if filter.Accepts(o) { ... }
func (f Filter) Accepts(o Outcome) bool {
	if !f.acceptsKind(o) {
		return false
	}
	if f.MaxMassKg <= 0 && f.MinSafetyFactor <= 0 {
		return true
	}
	cp := o.Final()
	if cp == nil {
		return false
	}
	return (f.MaxMassKg <= 0 || cp.Metrics.MassKg <= f.MaxMassKg) && cp.Metrics.MinSafetyFactor >= f.MinSafetyFactor
}

func (f Filter) acceptsKind(o Outcome) bool {
	return (f.Method == "" || o.Spec.Method == f.Method) && (f.MaterialID == "" || o.Material.ID == f.MaterialID) && (f.Tier == 0 || o.Tier == f.Tier)
}

// Select returns the accepted outcomes, sorted by axis with the best value first.
// Outcomes without a value come last, in study order.
//
//	rows := outcome.Select(all, filter, outcome.AxisMass)
func Select(all []Outcome, f Filter, by Axis) []Outcome {
	var out []Outcome
	for _, o := range all {
		if f.Accepts(o) {
			out = append(out, o)
		}
	}
	slices.SortStableFunc(out, func(a, b Outcome) int {
		if c := cmp.Compare(rankValue(a, by), rankValue(b, by)); c != 0 {
			return c
		}
		return cmp.Compare(a.Number, b.Number)
	})
	return out
}

// rankValue is small for a good value.
func rankValue(o Outcome, by Axis) float64 {
	cp := o.Final()
	if cp == nil {
		return math.MaxFloat64
	}
	v, ok := by.Value(cp.Metrics)
	if !ok {
		return math.MaxFloat64
	}
	return -float64(by.Better) * v
}
