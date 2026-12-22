// SPDX-License-Identifier: Apache-2.0

package report

import (
	"fmt"

	"oblikovati.org/generative/generative/model"
)

func objectiveTable(st *model.Study) table {
	obj := st.Objective
	t := table{Title: "Objective and limits", Header: []string{"Item", "Value"}}
	goal := "Minimum mass"
	if obj.Goal == model.GoalMaximizeStiffness {
		goal = "Maximum stiffness"
	}
	t.Rows = append(t.Rows, []string{"Goal", goal}, []string{"Safety factor", "≥ " + number(obj.SafetyFactor)})
	for _, limit := range []struct {
		name, form string
		value      float64
	}{
		{"Target mass", "%s kg", obj.TargetMassKg}, {"Displacement", "≤ %s mm", obj.MaxDisplacementMM},
		{"First natural frequency", "≥ %s Hz", obj.MinModalHz}, {"Buckling factor", "≥ %s", obj.MinBucklingFactor},
	} {
		if limit.value > 0 {
			t.Rows = append(t.Rows, []string{limit.name, fmt.Sprintf(limit.form, number(limit.value))})
		}
	}
	t.Rows = append(t.Rows, []string{"Batch quantity", fmt.Sprint(st.EffectiveCostRates().BatchQuantity)})
	return t
}

func geometryTable(st *model.Study) table {
	t := table{Title: "Design space", Header: []string{"Body", "Role", "Clearance (mm)"}}
	for _, b := range st.DesignSpace.Bodies {
		t.Rows = append(t.Rows, []string{b.Name, model.StyleForRole(b.Role).Label, number(b.ObstacleOffset)})
	}
	for _, s := range st.DesignSpace.SymmetryPlanes {
		t.Rows = append(t.Rows, []string{s.Name, "Symmetry", ""})
	}
	return t
}

func loadTable(st *model.Study) table {
	t := table{Title: "Load cases", Header: []string{"Load case", "Constraints", "Loads"}}
	for _, lc := range st.LoadCases {
		var supports, loads []string
		for _, c := range lc.Constraints {
			supports = append(supports, fmt.Sprintf("%s (%s)", c.Name, c.Kind))
		}
		for _, l := range lc.Loads {
			loads = append(loads, fmt.Sprintf("%s: %s %s along (%s, %s, %s)", l.Name, number(l.Magnitude), loadUnit(l.Kind), number(l.Direction.X), number(l.Direction.Y), number(l.Direction.Z)))
		}
		t.Rows = append(t.Rows, []string{lc.Name, joined(supports), joined(loads)})
	}
	return t
}

func loadUnit(kind model.LoadKind) string {
	switch kind {
	case model.LoadPressure:
		return "MPa"
	case model.LoadMoment:
		return "N·mm"
	case model.LoadGravity:
		return "mm/s²"
	default:
		return "N"
	}
}

func materialTable(st *model.Study) table {
	t := table{Title: "Materials", Header: []string{"Material", "E (GPa)", "Poisson's ratio", "Yield strength (MPa)", "Density (kg/m³)"}}
	for _, m := range st.Materials {
		t.Rows = append(t.Rows, []string{m.Name, number(m.YoungsMPa / 1000), number(m.Poisson), number(m.YieldMPa), number(m.DensityKgM3)})
	}
	return t
}

func methodTable(st *model.Study) table {
	t := table{Title: "Manufacturing methods", Header: []string{"Method", "Parameters"}}
	for _, s := range st.EnabledMethods() {
		t.Rows = append(t.Rows, []string{s.Method.Label(), joined(methodParameters(s))})
	}
	return t
}

func methodParameters(s model.ManufacturingSpec) []string {
	texts := map[model.MethodField]string{
		model.FieldDirection:    "direction " + s.Direction(),
		model.FieldOverhang:     fmt.Sprintf("overhang %s°", number(s.OverhangDeg)),
		model.FieldMinThickness: fmt.Sprintf("minimum thickness %s mm", number(s.MinThicknessMM)),
		model.FieldToolDiameter: fmt.Sprintf("tool diameter %s mm", number(s.ToolDiameterMM)),
		model.FieldAxes:         fmt.Sprintf("%d axes", s.MillingAxes),
		model.FieldDraft:        fmt.Sprintf("draft %s°", number(s.DraftAngleDeg)),
	}
	var out []string
	for _, f := range s.Method.Fields() {
		if f != model.FieldMinThickness || s.MinThicknessMM > 0 {
			out = append(out, texts[f])
		}
	}
	return out
}
