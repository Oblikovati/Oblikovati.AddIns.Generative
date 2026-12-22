// SPDX-License-Identifier: Apache-2.0

package ui

import (
	"fmt"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/brep"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
)

const (
	// OutcomeDockID identifies the right dock with the metrics of the selected outcome.
	OutcomeDockID = "generative.outcome.inspector"

	ctrlOutcomeState = "outcome:state"
	ctrlOutcomeBar   = "outcome:progress"
	ctrlMetricTable  = "outcome:metrics"
	ctrlCostTable    = "outcome:cost"
)

// ShowOutcomeDock creates or replaces the inspector of the selected outcome.
//
//	err := ui.ShowOutcomeDock(cli, view, outcomes, study, true)
func ShowOutcomeDock(c *client.Client, v ExploreView, all []outcome.Outcome, st *model.Study, visible bool) error {
	if c == nil {
		return fmt.Errorf("ui: ShowOutcomeDock got nil client (expected non-nil *client.Client)")
	}
	_, err := c.DockableWindows().Set(outcomeDock(v, all, st, visible))
	return err
}

// PatchOutcomeDock updates the inspector without a new layout.
//
//	err := ui.PatchOutcomeDock(cli, view, outcomes, study)
func PatchOutcomeDock(c *client.Client, v ExploreView, all []outcome.Outcome, st *model.Study) error {
	controls := stateControls(v, all)
	controls = append(controls, displayControls(v, st)...)
	controls = append(controls, compareControls(v, all)...)
	controls = append(controls, designControls(v)...)
	controls = append(controls, metricTable(v, all, st), costTable(v, all))
	_, err := c.DockableWindows().PatchControls(OutcomeDockID, controls)
	return err
}

func outcomeDock(v ExploreView, all []outcome.Outcome, st *model.Study, visible bool) wire.DockableWindowSpec {
	section := func(title string, children ...wire.PanelControlSpec) wire.PanelControlSpec {
		return wire.PanelControlSpec{Kind: types.PanelAccordion, ID: "acc:" + title, Title: title, Children: children}
	}
	controls := stateControls(v, all)
	controls = append(controls,
		section("Display", displayControls(v, st)...),
		section("Metrics", metricTable(v, all, st)),
		section("Compare", compareControls(v, all)...),
		section("Design from Outcome", designControls(v)...),
		section("Relative Cost", costTable(v, all)),
	)
	return wire.DockableWindowSpec{
		ID: OutcomeDockID, Title: "Outcome", IconSVG: glyphSmall, Dock: types.DockRight, Visible: visible,
		Placement: &wire.DockPlacementSpec{Slot: types.DockRight, Startup: types.StartupWithEnvironment, EnvironmentID: EnvironmentID},
		Controls:  controls,
		Footer: &wire.PanelFooterSpec{
			PrimaryLabel: "Pause / Resume", PrimaryCommandID: CmdPauseOutcome, SecondaryLabel: "Cancel Outcome", SecondaryCommandID: CmdCancelOutcome,
		},
	}
}

func stateControls(v ExploreView, all []outcome.Outcome) []wire.PanelControlSpec {
	callout := wire.PanelControlSpec{Kind: types.PanelCallout, ID: ctrlOutcomeState, Title: "No outcome selected", Text: emptySelectionText(all), CalloutSeverity: types.CalloutInfo}
	bar := wire.PanelControlSpec{Kind: types.PanelProgressBar, ID: ctrlOutcomeBar, Text: "Idle"}
	o := FindOutcome(all, v.SelectedID)
	if o == nil {
		return []wire.PanelControlSpec{callout, bar}
	}
	callout.Title = o.Name()
	callout.Text, callout.CalloutSeverity = outcomeSummary(o, v.Design(o))
	bar.Progress = o.Progress
	bar.Text = choose(o.Phase != "" && o.Status == outcome.StatusRunning, o.Phase, statusText(*o))
	return []wire.PanelControlSpec{callout, bar}
}

func emptySelectionText(all []outcome.Outcome) string {
	return choose(len(all) == 0, "Click Generate to compute the study.", "Click a row in the outcome table.")
}

func outcomeSummary(o *outcome.Outcome, cp *outcome.Checkpoint) (string, types.CalloutSeverity) {
	switch {
	case o.Status == outcome.StatusFailed:
		return "The computation failed: " + o.Message, types.CalloutError
	case cp == nil:
		return statusText(*o) + ". There is no result yet.", types.CalloutInfo
	case !cp.LimitsMet:
		return withRemark(fmt.Sprintf("Checkpoint %d does not meet all limits of the study.", cp.Step), o.Message), types.CalloutWarning
	case o.Message != "":
		return o.Message, types.CalloutWarning
	default:
		return fmt.Sprintf("Checkpoint %d meets all limits of the study.", cp.Step), types.CalloutSuccess
	}
}

func withRemark(text, remark string) string {
	return choose(remark == "", text, text+" "+remark)
}

func displayControls(v ExploreView, st *model.Study) []wire.PanelControlSpec {
	modes := make([]string, len(displayModes))
	for i, m := range displayModes {
		modes[i] = string(m)
	}
	cases := loadCaseOptions(st)
	return []wire.PanelControlSpec{
		{Kind: types.PanelSegmented, ID: CtrlDisplayMode, Text: "Field", Value: string(v.Display), Options: modes},
		dropdown(CtrlLoadCase, "Load Case", cases[min(v.LoadCase+1, len(cases)-1)], cases),
		{Kind: types.PanelSlider, ID: CtrlCheckpoint, Text: "Checkpoint", Value: fmt.Sprint(v.Checkpoint), Min: 1, Max: outcome.CheckpointCount, Step: 1, Tooltip: "1 is the heaviest design; 4 is the final design"},
		{Kind: types.PanelCheckBox, ID: CtrlShowPreserve, Text: "Preserve overlay", Value: fmt.Sprint(v.ShowPreserve)},
		{Kind: types.PanelCheckBox, ID: CtrlShowObstacle, Text: "Obstacle overlay", Value: fmt.Sprint(v.ShowObstacle)},
	}
}

func compareControls(v ExploreView, all []outcome.Outcome) []wire.PanelControlSpec {
	options, value := []string{noCompare}, noCompare
	for _, o := range all {
		if o.ID != v.SelectedID && len(o.Checkpoints) > 0 {
			options = append(options, o.Name())
		}
		if o.ID == v.CompareID {
			value = o.Name()
		}
	}
	return []wire.PanelControlSpec{
		dropdown(CtrlCompare, "Compare With", value, options),
		{Kind: types.PanelSegmented, ID: CtrlCompareMode, Text: "Layout", Value: choose(v.CompareOverlay, compareOverlay, compareBeside), Options: []string{compareBeside, compareOverlay}},
	}
}

func designControls(v ExploreView) []wire.PanelControlSpec {
	var densities []string
	for _, d := range brep.PatchDensities() {
		densities = append(densities, d.Label())
	}
	return []wire.PanelControlSpec{
		{Kind: types.PanelSegmented, ID: CtrlPatchDensity, Text: "Patch Density", Value: v.Density.Label(), Options: densities, Tooltip: "Number of faces of the solid: a fine body is more accurate, but slower to edit"},
		{Kind: types.PanelButton, ID: "outcome:designSolid", Text: "Design from Outcome", CommandID: CmdDesignSolid},
		{Kind: types.PanelButton, ID: "outcome:designPlate", Text: "Sketch and Extrude", CommandID: CmdDesignPlate},
		{Kind: types.PanelButton, ID: "outcome:exportMesh", Text: "Export Mesh", CommandID: CmdExportMesh},
	}
}

func metricTable(v ExploreView, all []outcome.Outcome, st *model.Study) wire.PanelControlSpec {
	table := wire.PanelControlSpec{Kind: types.PanelTable, ID: ctrlMetricTable, TableColumns: []string{"Metric", "Selected", "Compared", "Limit"}}
	selected, compared := v.Design(FindOutcome(all, v.SelectedID)), v.Design(FindOutcome(all, v.CompareID))
	for _, a := range outcome.Axes() {
		limit := ""
		if st != nil {
			limit = limitText(a, st.Objective)
		}
		table.TableRows = append(table.TableRows, wire.TableRow{Key: a.Label, Cells: []string{a.Title(), metricText(selected, a), metricText(compared, a), limit}})
	}
	return table
}

// costTable shows shares, because the estimate is relative and not a quotation.
func costTable(v ExploreView, all []outcome.Outcome) wire.PanelControlSpec {
	table := wire.PanelControlSpec{Kind: types.PanelTable, ID: ctrlCostTable, TableColumns: []string{"Cost Driver", "Share"}}
	if cp := v.Design(FindOutcome(all, v.SelectedID)); cp != nil && cp.Metrics.Cost.TotalUSD > 0 {
		for _, item := range cp.Metrics.Cost.Items {
			table.TableRows = append(table.TableRows, wire.TableRow{Key: item.Label, Cells: []string{item.Label, fmt.Sprintf("%.0f %%", 100*item.USD/cp.Metrics.Cost.TotalUSD)}})
		}
	}
	if len(table.TableRows) == 0 {
		table.TableRows = []wire.TableRow{{Cells: []string{"No estimate", ""}}}
	}
	return table
}
