// SPDX-License-Identifier: Apache-2.0

package ui

import (
	"fmt"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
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
)

// RefreshStudyInspector updates the Right-dock Study Property Inspector using
// StartupWithEnvironment placement so it never opens at cold startup (#3).
//
//	err := ui.RefreshStudyInspector(cli, study, false)
func RefreshStudyInspector(c *client.Client, study *model.Study, visible bool) error {
	if c == nil {
		return fmt.Errorf("ui: nil host client (expected non-nil *client.Client)")
	}
	if study == nil {
		return nil
	}
	_, err := c.DockableWindows().Set(buildInspectorSpec(study, visible))
	return err
}

func buildInspectorSpec(study *model.Study, visible bool) wire.DockableWindowSpec {
	return wire.DockableWindowSpec{
		ID:      InspectorDockID,
		Title:   fmt.Sprintf("Study Inspector — %s", study.Name),
		IconSVG: glyphSmall,
		Dock:    types.DockRight,
		Visible: visible,
		Placement: &wire.DockPlacementSpec{
			Slot:          types.DockRight,
			Startup:       types.StartupWithEnvironment,
			EnvironmentID: EnvironmentID,
		},
		Controls: buildStudyControls(study),
		Footer: &wire.PanelFooterSpec{
			PrimaryLabel:       "Run Pre-Check",
			PrimaryCommandID:   CmdRunPreCheck,
			SecondaryLabel:     "Save Studies",
			SecondaryCommandID: CmdSaveStudies,
		},
	}
}

func buildStudyControls(st *model.Study) []wire.PanelControlSpec {
	return []wire.PanelControlSpec{
		{Kind: types.PanelValueEditor, ID: CtrlSafetyFactor, Text: "Safety Factor", Value: fmt.Sprintf("%.3g", st.Objective.SafetyFactor), Min: 0.5, Max: 20, Unit: "x"},
		{Kind: types.PanelValueEditor, ID: CtrlTargetMass, Text: "Target Mass", Value: fmt.Sprintf("%.4g", st.Objective.TargetMassKg), Min: 0, Max: 10000, Unit: "kg"},
		{Kind: types.PanelValueEditor, ID: CtrlMaxDisplacement, Text: "Max Displacement", Value: fmt.Sprintf("%.4g", st.Objective.MaxDisplacementMM), Min: 0, Max: 1000, Unit: "mm"},
		{Kind: types.PanelValueEditor, ID: CtrlMinModalHz, Text: "Min Modal Freq", Value: fmt.Sprintf("%.4g", st.Objective.MinModalHz), Min: 0, Max: 50000, Unit: "Hz"},
		{Kind: types.PanelValueEditor, ID: CtrlMinBuckling, Text: "Min Buckling", Value: fmt.Sprintf("%.3g", st.Objective.MinBucklingFactor), Min: 0, Max: 50, Unit: "x"},
	}
}
