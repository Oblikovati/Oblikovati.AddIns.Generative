// SPDX-License-Identifier: Apache-2.0

package ui

import (
	"fmt"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	materials "oblikovati.org/generative/generative/study"
)

const (
	// CtrlSafetyFactor identifies the Safety Factor editor control in the inspector.
	CtrlSafetyFactor = string(model.FieldSafetyFactor)
	// CtrlTargetMass identifies the Target Mass (kg) editor control in the inspector.
	CtrlTargetMass = string(model.FieldTargetMass)
	// CtrlMaxDisplacement identifies the Max Displacement (mm) editor control.
	CtrlMaxDisplacement = string(model.FieldMaxDisplacement)
	// CtrlMinModalHz identifies the Minimum Modal Frequency (Hz) editor control.
	CtrlMinModalHz = string(model.FieldMinModalHz)
	// CtrlMinBuckling identifies the Minimum Buckling Factor editor control.
	CtrlMinBuckling = string(model.FieldMinBuckling)
	// CtrlResolution identifies the Synthesis Resolution segmented control.
	CtrlResolution = "study:resolution"
)

// RefreshStudyInspector updates the Right-dock Study Property Inspector using
// StartupWithEnvironment placement, breadcrumbs, tabbed 40%/60% accordion rows,
// and pinned Footer CTAs (#3).
//
//	err := ui.RefreshStudyInspector(cli, study, catalog, false)
func RefreshStudyInspector(c *client.Client, study *model.Study, catalog []materials.CatalogEntry, visible bool) error {
	if c == nil {
		return fmt.Errorf("ui: RefreshStudyInspector got nil client (expected non-nil *client.Client)")
	}
	if study == nil {
		return nil
	}
	_, err := c.DockableWindows().Set(buildInspectorSpec(study, catalog, visible))
	return err
}

func buildInspectorSpec(study *model.Study, catalog []materials.CatalogEntry, visible bool) wire.DockableWindowSpec {
	return wire.DockableWindowSpec{
		ID:      InspectorDockID,
		Title:   fmt.Sprintf("Study Inspector — %s", study.Name),
		IconSVG: glyphSmall,
		Dock:    types.DockRight,
		Visible: visible,
		Breadcrumbs: []wire.BreadcrumbItem{
			{ID: "study:" + study.ID, Label: study.Name},
			{ID: "criteria:" + study.ID, Label: "Objectives & Limits"},
		},
		Placement: &wire.DockPlacementSpec{
			Slot: types.DockRight, Startup: types.StartupWithEnvironment, EnvironmentID: EnvironmentID,
		},
		Controls: []wire.PanelControlSpec{buildInspectorTabs(study, catalog)},
		Footer: &wire.PanelFooterSpec{
			PrimaryLabel: "Generate", PrimaryCommandID: CmdGenerate, SecondaryLabel: "Run Pre-Check", SecondaryCommandID: CmdRunPreCheck,
		},
	}
}

func buildInspectorTabs(st *model.Study, catalog []materials.CatalogEntry) wire.PanelControlSpec {
	return wire.PanelControlSpec{
		Kind: types.PanelTabs,
		ID:   "tabs:inspector",
		Children: []wire.PanelControlSpec{
			{Kind: types.PanelAccordion, Title: "Objectives & Limits", Children: []wire.PanelControlSpec{buildObjectiveGrid(st)}},
			buildMaterialSection(st, catalog),
			buildMethodSection(st),
			{Kind: types.PanelAccordion, Title: "Synthesis Resolution", Children: []wire.PanelControlSpec{
				{Kind: types.PanelSegmented, ID: CtrlResolution, Text: "Resolution", Value: string(st.Resolution), Options: []string{string(model.ResolutionCoarse), string(model.ResolutionMedium), string(model.ResolutionFine)}},
			}},
		},
	}
}

func buildObjectiveGrid(st *model.Study) wire.PanelControlSpec {
	return wire.PanelControlSpec{
		Kind:      types.PanelGrid,
		Columns:   []types.GridTrack{{Kind: types.GridTrackFraction, Value: 40}, {Kind: types.GridTrackFraction, Value: 60}},
		ColumnGap: 8,
		RowGap:    6,
		Children: []wire.PanelControlSpec{
			{Kind: types.PanelValueEditor, ID: CtrlSafetyFactor, Text: "Safety Factor", Value: fmt.Sprintf("%.3g", st.Objective.SafetyFactor), Min: 0.5, Max: 20, Unit: "x"},
			{Kind: types.PanelValueEditor, ID: CtrlTargetMass, Text: "Target Mass", Value: fmt.Sprintf("%.4g", st.Objective.TargetMassKg), Min: 0, Max: 10000, Unit: "kg"},
			{Kind: types.PanelValueEditor, ID: CtrlMaxDisplacement, Text: "Max Displacement", Value: fmt.Sprintf("%.4g", st.Objective.MaxDisplacementMM), Min: 0, Max: 1000, Unit: "mm"},
			{Kind: types.PanelValueEditor, ID: CtrlMinModalHz, Text: "Min Modal Freq", Value: fmt.Sprintf("%.4g", st.Objective.MinModalHz), Min: 0, Max: 50000, Unit: "Hz"},
			{Kind: types.PanelValueEditor, ID: CtrlMinBuckling, Text: "Min Buckling", Value: fmt.Sprintf("%.3g", st.Objective.MinBucklingFactor), Min: 0, Max: 50, Unit: "x"},
		},
	}
}
