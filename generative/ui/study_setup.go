// SPDX-License-Identifier: Apache-2.0

package ui

import (
	"fmt"
	"slices"
	"strings"

	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	materials "oblikovati.org/generative/generative/study"
)

const (
	// CtrlMaterialTable lists the host materials; a click adds or removes a candidate.
	CtrlMaterialTable = "table:materials"
	// CtrlBatchQuantity is the number of parts that share the tooling cost.
	CtrlBatchQuantity = "study:batchQuantity"

	methodControlPrefix = "mfg"
)

// fieldLabels gives the caption and unit of each method parameter.
var fieldLabels = map[model.MethodField][2]string{
	model.FieldOverhang:     {"Overhang Angle", "deg"},
	model.FieldMinThickness: {"Min Thickness", "mm"},
	model.FieldToolDiameter: {"Tool Diameter", "mm"},
	model.FieldDraft:        {"Draft Angle", "deg"},
	model.FieldAxes:         {"Machine Axes", ""},
	model.FieldDirection:    {"Direction", ""},
}

// MethodControlID names the control of one method parameter.
//
//	id := ui.MethodControlID(model.MethodMilling, model.FieldEnabled) // "mfg:milling:enabled"
func MethodControlID(method model.ManufacturingMethod, field model.MethodField) string {
	return strings.Join([]string{methodControlPrefix, string(method), string(field)}, ":")
}

// ParseMethodControlID is the inverse of MethodControlID.
//
//	method, field, ok := ui.ParseMethodControlID("mfg:milling:enabled")
func ParseMethodControlID(id string) (model.ManufacturingMethod, model.MethodField, bool) {
	parts := strings.Split(id, ":")
	if len(parts) != 3 || parts[0] != methodControlPrefix {
		return "", "", false
	}
	return model.ManufacturingMethod(parts[1]), model.MethodField(parts[2]), true
}

func buildMethodSection(st *model.Study) wire.PanelControlSpec {
	section := wire.PanelControlSpec{Kind: types.PanelAccordion, ID: "acc:manufacturing", Title: "Manufacturing"}
	for _, method := range model.AllMethods() {
		spec := st.MethodSpec(method)
		section.Children = append(section.Children, wire.PanelControlSpec{
			Kind: types.PanelCheckBox, ID: MethodControlID(method, model.FieldEnabled), Text: method.Label(), Value: fmt.Sprint(spec.Enabled),
		})
		for _, field := range method.Fields() {
			control := methodFieldControl(spec, field)
			control.Visible = &spec.Enabled
			section.Children = append(section.Children, control)
		}
	}
	section.Children = append(section.Children, wire.PanelControlSpec{
		Kind: types.PanelValueEditor, ID: CtrlBatchQuantity, Text: "Batch Quantity", Min: 1, Max: 1e6,
		Value: fmt.Sprint(st.EffectiveCostRates().BatchQuantity), Tooltip: "Number of parts that share the die cost in the cost estimate",
	})
	return section
}

func methodFieldControl(spec model.ManufacturingSpec, field model.MethodField) wire.PanelControlSpec {
	control := wire.PanelControlSpec{
		Kind: types.PanelValueEditor, ID: MethodControlID(spec.Method, field), Text: fieldLabels[field][0], Unit: fieldLabels[field][1],
	}
	switch field {
	case model.FieldDirection:
		control.Kind, control.Value, control.Options = types.PanelDropdown, spec.Direction(), spec.Method.DirectionOptions()
	case model.FieldAxes:
		control.Kind, control.Value, control.Options = types.PanelSegmented, fmt.Sprint(spec.MillingAxes), []string{"3", "5"}
	case model.FieldOverhang:
		control.Value = formatNumber(spec.OverhangDeg)
	case model.FieldMinThickness:
		control.Value = formatNumber(spec.MinThicknessMM)
	case model.FieldToolDiameter:
		control.Value = formatNumber(spec.ToolDiameterMM)
	case model.FieldDraft:
		control.Value = formatNumber(spec.DraftAngleDeg)
	}
	return control
}

func buildMaterialSection(st *model.Study, catalog []materials.CatalogEntry) wire.PanelControlSpec {
	return wire.PanelControlSpec{
		Kind: types.PanelAccordion, ID: "acc:materials", Title: fmt.Sprintf("Materials (%d of %d)", len(st.Materials), materials.MaxCandidates),
		Children: []wire.PanelControlSpec{{
			Kind: types.PanelTable, ID: CtrlMaterialTable, Tooltip: "Click a row to add or remove a candidate material",
			TableColumns: []string{"Use", "Material", "E (GPa)", "Yield (MPa)", "Density (kg/m³)", "Remark"}, TableRows: materialRows(st, catalog),
		}},
	}
}

// materialRows shows the candidates first. A candidate can be absent from the host library,
// for example the default material of a new study.
func materialRows(st *model.Study, catalog []materials.CatalogEntry) []wire.TableRow {
	rows := make([]wire.TableRow, 0, len(catalog)+len(st.Materials))
	for _, m := range st.Materials {
		rows = append(rows, materialRow("✓", m, ""))
	}
	for _, entry := range catalog {
		if slices.ContainsFunc(st.Materials, func(m model.MaterialCandidate) bool { return m.ID == entry.ID }) {
			continue
		}
		mat := entry.Material
		mat.ID, mat.Name = entry.ID, entry.Name
		rows = append(rows, materialRow("", mat, entry.Problem))
	}
	if len(rows) == 0 {
		rows = append(rows, wire.TableRow{Cells: []string{"", "No material", "", "", "", "Open a document with a material library"}})
	}
	return rows
}

func materialRow(mark string, m model.MaterialCandidate, remark string) wire.TableRow {
	if m.Orthotropic != nil && remark == "" {
		remark = "Orthotropic"
	}
	return wire.TableRow{Key: m.ID, Cells: []string{
		mark, m.Name, formatNumber(m.YoungsMPa / 1000), formatNumber(m.YieldMPa), formatNumber(m.DensityKgM3), remark,
	}}
}

// formatNumber writes four significant digits without an exponent for common magnitudes.
func formatNumber(v float64) string {
	if v >= 1000 && v < 1e9 {
		return fmt.Sprintf("%.0f", v)
	}
	return fmt.Sprintf("%.4g", v)
}
