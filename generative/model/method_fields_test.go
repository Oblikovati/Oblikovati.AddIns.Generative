// SPDX-License-Identifier: Apache-2.0

package model_test

import (
	"testing"

	"oblikovati.org/generative/generative/model"
)

func TestSetMethodFieldChangesOneParameter(t *testing.T) {
	st := model.NewStudy("S", "S")
	for _, edit := range []struct {
		method model.ManufacturingMethod
		field  model.MethodField
		value  string
	}{
		{model.MethodAdditive, model.FieldEnabled, "true"},
		{model.MethodAdditive, model.FieldOverhang, "50"},
		{model.MethodAdditive, model.FieldMinThickness, "2.5"},
		{model.MethodAdditive, model.FieldDirection, "-Y"},
		{model.MethodMilling, model.FieldToolDiameter, "10"},
		{model.MethodMilling, model.FieldDirection, "+X"},
		{model.MethodDieCasting, model.FieldDraft, "2"},
	} {
		if err := st.SetMethodField(edit.method, edit.field, edit.value); err != nil {
			t.Fatal(err)
		}
	}
	add := st.MethodSpec(model.MethodAdditive)
	if !add.Enabled || add.OverhangDeg != 50 || add.MinThicknessMM != 2.5 || add.Direction() != "-Y" {
		t.Errorf("additive spec: %+v", add)
	}
	mill := st.MethodSpec(model.MethodMilling)
	if mill.Enabled || mill.ToolDiameterMM != 10 || mill.Direction() != "+X" {
		t.Errorf("milling spec: %+v (expected a disabled method with a 10 mm tool along +X)", mill)
	}
	if st.MethodSpec(model.MethodDieCasting).DraftAngleDeg != 2 {
		t.Error("the draft angle was not stored")
	}
}

func TestMillingAxesResetTheSetups(t *testing.T) {
	st := model.NewStudy("S", "S")
	if got := st.MethodSpec(model.MethodMilling).Direction(); got != model.AllDirections {
		t.Fatalf("default 3-axis direction %q (expected %q)", got, model.AllDirections)
	}
	if err := st.SetMethodField(model.MethodMilling, model.FieldAxes, "5"); err != nil {
		t.Fatal(err)
	}
	if spec := st.MethodSpec(model.MethodMilling); spec.MillingAxes != 5 || spec.Direction() != "+Z" {
		t.Errorf("5-axis spec: %+v", spec)
	}
}

func TestSetMethodFieldRejectsInvalidValues(t *testing.T) {
	st := model.NewStudy("S", "S")
	for _, edit := range [][3]string{
		{"additive", "enabled", "maybe"}, {"additive", "overhang", "90"}, {"additive", "overhang", "NaN"},
		{"additive", "draft", "3"}, {"additive", "direction", "All"}, {"milling", "axes", "4"},
		{"milling", "toolDiameter", "-1"}, {"laser", "enabled", "true"},
	} {
		if err := st.SetMethodField(model.ManufacturingMethod(edit[0]), model.MethodField(edit[1]), edit[2]); err == nil {
			t.Errorf("%v was accepted", edit)
		}
	}
	if len(st.Manufacturing) != 1 {
		t.Errorf("rejected edits changed the study: %+v", st.Manufacturing)
	}
}
