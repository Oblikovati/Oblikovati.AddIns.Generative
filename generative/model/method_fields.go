// SPDX-License-Identifier: Apache-2.0

package model

import (
	"fmt"
	"slices"
	"strconv"

	"oblikovati.org/api/types"
)

// MethodField is one editable parameter of a manufacturing method.
type MethodField string

const (
	// FieldEnabled adds the method to the study matrix.
	FieldEnabled MethodField = "enabled"
	// FieldOverhang is the steepest self-supporting angle of additive parts, in degrees.
	FieldOverhang MethodField = "overhang"
	// FieldMinThickness is the smallest wall, in mm.
	FieldMinThickness MethodField = "minThickness"
	// FieldToolDiameter is the milling cutter diameter, in mm.
	FieldToolDiameter MethodField = "toolDiameter"
	// FieldDraft is the draft angle of cast walls, in degrees.
	FieldDraft MethodField = "draft"
	// FieldAxes is the number of milling axes, 3 or 5.
	FieldAxes MethodField = "axes"
	// FieldDirection is the build, tool, cutting, or die direction.
	FieldDirection MethodField = "direction"
)

// AllDirections is the direction text of 3-axis milling with six setups.
const AllDirections = "All"

// setupDirections pairs the direction texts with their vectors.
var setupDirections = []struct {
	text string
	dir  types.UnitVector
}{
	{"+X", types.UnitVector{X: 1}}, {"-X", types.UnitVector{X: -1}},
	{"+Y", types.UnitVector{Y: 1}}, {"-Y", types.UnitVector{Y: -1}},
	{"+Z", types.UnitVector{Z: 1}}, {"-Z", types.UnitVector{Z: -1}},
}

// fieldLimits are the exclusive upper bounds of the numeric parameters.
var fieldLimits = map[MethodField]float64{FieldOverhang: 90, FieldDraft: 45, FieldToolDiameter: 200, FieldMinThickness: 1000, FieldAxes: 6}

// Fields lists the parameters that have an effect on the method, without FieldEnabled.
//
//	for _, f := range model.MethodMilling.Fields() { ... }
func (m ManufacturingMethod) Fields() []MethodField {
	switch m {
	case MethodAdditive:
		return []MethodField{FieldDirection, FieldOverhang, FieldMinThickness}
	case MethodMilling:
		return []MethodField{FieldDirection, FieldAxes, FieldToolDiameter}
	case MethodTwoAxisCut:
		return []MethodField{FieldDirection, FieldMinThickness}
	case MethodDieCasting:
		return []MethodField{FieldDirection, FieldDraft, FieldMinThickness}
	default:
		return nil
	}
}

// DirectionOptions lists the valid texts of FieldDirection for the method.
//
//	options := model.MethodMilling.DirectionOptions()
func (m ManufacturingMethod) DirectionOptions() []string {
	var out []string
	if m == MethodMilling {
		out = append(out, AllDirections)
	}
	for _, d := range setupDirections {
		out = append(out, d.text)
	}
	return out
}

// MethodSpec returns the spec of a method with defaults. A method that the study does not
// have yet is disabled.
//
//	spec := study.MethodSpec(model.MethodMilling)
func (st *Study) MethodSpec(method ManufacturingMethod) ManufacturingSpec {
	for _, s := range st.Manufacturing {
		if s.Method == method {
			return s.WithDefaults()
		}
	}
	return ManufacturingSpec{Method: method}.WithDefaults()
}

// Direction returns the text of the setup direction.
//
//	text := spec.WithDefaults().Direction() // "+Z"
func (s ManufacturingSpec) Direction() string {
	if len(s.SetupDirections) > 1 {
		return AllDirections
	}
	for _, d := range setupDirections {
		if len(s.SetupDirections) == 1 && s.SetupDirections[0] == d.dir {
			return d.text
		}
	}
	return "Custom"
}

// SetMethodField changes one parameter from its text form.
//
//	err := study.SetMethodField(model.MethodAdditive, model.FieldOverhang, "50")
func (st *Study) SetMethodField(method ManufacturingMethod, field MethodField, value string) error {
	if field == FieldEnabled {
		enabled, err := strconv.ParseBool(value)
		if err != nil {
			return fmt.Errorf("model: %s enabled=%q (expected true or false)", method, value)
		}
		return st.SetMethodEnabled(method, enabled)
	}
	if !slices.Contains(method.Fields(), field) {
		return fmt.Errorf("model: %s has no parameter %q (expected one of %v)", method, field, method.Fields())
	}
	spec, err := st.MethodSpec(method).withField(field, value)
	if err != nil {
		return err
	}
	st.putMethodSpec(spec)
	return nil
}

func (st *Study) putMethodSpec(spec ManufacturingSpec) {
	i := slices.IndexFunc(st.Manufacturing, func(s ManufacturingSpec) bool { return s.Method == spec.Method })
	if i < 0 {
		st.Manufacturing = append(st.Manufacturing, spec)
		return
	}
	st.Manufacturing[i] = spec
}

func (s ManufacturingSpec) withField(field MethodField, value string) (ManufacturingSpec, error) {
	if field == FieldDirection {
		return s.withDirection(value)
	}
	v, err := strconv.ParseFloat(value, 64)
	if limit := fieldLimits[field]; err != nil || !(v > 0 && v < limit) {
		return s, fmt.Errorf("model: %s %s=%q (expected a number > 0 and < %g)", s.Method, field, value, limit)
	}
	return s.withNumber(field, v)
}

func (s ManufacturingSpec) withNumber(field MethodField, v float64) (ManufacturingSpec, error) {
	switch field {
	case FieldOverhang:
		s.OverhangDeg = v
	case FieldDraft:
		s.DraftAngleDeg = v
	case FieldToolDiameter:
		s.ToolDiameterMM = v
	case FieldMinThickness:
		s.MinThicknessMM = v
	default:
		return s.withAxes(v)
	}
	return s, nil
}

// withAxes also resets the directions, because the default setups depend on the machine.
func (s ManufacturingSpec) withAxes(v float64) (ManufacturingSpec, error) {
	if v != 3 && v != 5 {
		return s, fmt.Errorf("model: milling axes=%g (expected 3 or 5)", v)
	}
	s.MillingAxes, s.SetupDirections = int(v), nil
	return s, nil
}

func (s ManufacturingSpec) withDirection(text string) (ManufacturingSpec, error) {
	if text == AllDirections && s.Method == MethodMilling {
		s.SetupDirections = nil
		return s, nil
	}
	for _, d := range setupDirections {
		if d.text == text {
			s.SetupDirections = []types.UnitVector{d.dir}
			return s, nil
		}
	}
	return s, fmt.Errorf("model: %s direction=%q (expected one of %v)", s.Method, text, s.Method.DirectionOptions())
}
