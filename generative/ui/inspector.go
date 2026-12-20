// SPDX-License-Identifier: Apache-2.0

package ui

import (
	"fmt"
	"strings"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
)

const (
	// CtrlSafetyFactor identifies the Safety Factor editor control in the inspector.
	CtrlSafetyFactor = "obj:safetyFactor"
	// CtrlTargetMass identifies the Target Mass (kg) editor control in the inspector.
	CtrlTargetMass = "obj:targetMassKg"
	// CtrlMaxDisplacement identifies the Max Displacement (mm) editor control.
	CtrlMaxDisplacement = "obj:maxDisplacementMm"
	// CtrlMinModalHz identifies the Minimum Modal Frequency (Hz) editor control.
	CtrlMinModalHz = "obj:minModalHz"
	// CtrlMinBuckling identifies the Minimum Buckling Factor editor control.
	CtrlMinBuckling = "obj:minBucklingFactor"
)

// RefreshStudyInspector updates the Right-dock Study Property Inspector with
// editable engineering objectives, limits, and action buttons.
//
//	err := ui.RefreshStudyInspector(cli, study)
func RefreshStudyInspector(c *client.Client, study *model.Study) error {
	if c == nil {
		return fmt.Errorf("ui: nil host client (expected non-nil *client.Client)")
	}
	if study == nil {
		return nil
	}
	win := wire.DockableWindowSpec{
		ID:       InspectorDockID,
		Title:    fmt.Sprintf("Study Inspector — %s", study.Name),
		Dock:     types.DockRight,
		Visible:  true,
		Controls: buildStudyControls(study),
	}
	_, err := c.DockableWindows().Set(win)
	return err
}

func buildStudyControls(st *model.Study) []wire.PanelControlSpec {
	return []wire.PanelControlSpec{
		{Kind: types.PanelValueEditor, ID: CtrlSafetyFactor, Text: "Safety Factor", Value: fmt.Sprintf("%.3g", st.Objective.SafetyFactor), Min: 0.5, Max: 20, Unit: "x"},
		{Kind: types.PanelValueEditor, ID: CtrlTargetMass, Text: "Target Mass", Value: fmt.Sprintf("%.4g", st.Objective.TargetMassKg), Min: 0, Max: 10000, Unit: "kg"},
		{Kind: types.PanelValueEditor, ID: CtrlMaxDisplacement, Text: "Max Displacement", Value: fmt.Sprintf("%.4g", st.Objective.MaxDisplacementMM), Min: 0, Max: 1000, Unit: "mm"},
		{Kind: types.PanelValueEditor, ID: CtrlMinModalHz, Text: "Min Modal Freq", Value: fmt.Sprintf("%.4g", st.Objective.MinModalHz), Min: 0, Max: 50000, Unit: "Hz"},
		{Kind: types.PanelValueEditor, ID: CtrlMinBuckling, Text: "Min Buckling", Value: fmt.Sprintf("%.3g", st.Objective.MinBucklingFactor), Min: 0, Max: 50, Unit: "x"},
		{Kind: types.PanelButton, ID: "btn:precheck", Text: "Run Pre-Check", CommandID: CmdRunPreCheck},
		{Kind: types.PanelButton, ID: "btn:previewer", Text: "Run 64^3 Previewer", CommandID: CmdRunPreviewer},
	}
}

// ShowPreCheckDiagnostics renders Pre-Check findings in the Bottom-dock panel.
//
//	err := ui.ShowPreCheckDiagnostics(cli, report)
func ShowPreCheckDiagnostics(c *client.Client, rep model.PreCheckReport) error {
	if c == nil {
		return fmt.Errorf("ui: nil host client (expected non-nil *client.Client)")
	}
	rows := make([]wire.TableRow, 0, len(rep.Diagnostics))
	for i, d := range rep.Diagnostics {
		rows = append(rows, wire.TableRow{
			Key:   fmt.Sprintf("%s_%d", d.Code, i),
			Cells: []string{strings.ToUpper(string(d.Severity)), d.Code, d.EntityID, d.Message, d.Remediation},
		})
	}
	status := "READY"
	if !rep.Ready {
		status = fmt.Sprintf("BLOCKED (%d errors, %d warnings)", rep.ErrorCount, rep.WarnCount)
	}
	win := wire.DockableWindowSpec{
		ID:      DiagnosticsDockID,
		Title:   "Generative Pre-Check — " + status,
		Dock:    types.DockBottom,
		Visible: true,
		Controls: []wire.PanelControlSpec{{
			Kind:         types.PanelTable,
			ID:           "table:precheck",
			TableColumns: []string{"Severity", "Code", "Entity", "Message", "Remediation"},
			TableRows:    rows,
		}},
	}
	_, err := c.DockableWindows().Set(win)
	return err
}
