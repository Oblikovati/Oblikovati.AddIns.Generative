// SPDX-License-Identifier: Apache-2.0

// Package ui builds the Oblikovati Design System Tier 4 Generative Design
// Parallel Environment, 1+1+1 dock panels, Study BrowserPane, Property
// Inspector, and collapsible Bottom Monitor/Pre-Check viewer (Issue #3).
package ui

import (
	"fmt"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/meta"
)

const (
	// EnvironmentID identifies the Generative Design Tier 4 Parallel Environment (#3).
	EnvironmentID = meta.EnvironmentID
	// BrowserPaneID identifies the Left-dock Study hierarchy BrowserPane.
	BrowserPaneID = "generative.study.browser"
	// InspectorDockID identifies the Right-dock Study Property Inspector.
	InspectorDockID = "generative.study.inspector"
	// MonitorDockID identifies the Bottom-dock collapsible Monitor & Pre-Check panel.
	MonitorDockID = "generative.monitor.dock"

	// Ribbon command identifiers registered under the Generative Design contextual tab.
	CmdNewStudy       = "generative.newStudy"
	CmdCloneStudy     = "generative.cloneStudy"
	CmdEditModel      = "generative.editModel"
	CmdAssignPreserve = "generative.assignPreserve"
	CmdAssignObstacle = "generative.assignObstacle"
	CmdObstacleOffset = "generative.obstacleOffset"
	CmdAssignStarting = "generative.assignStarting"
	CmdAddSymmetry    = "generative.addSymmetry"
	CmdAddConstraint  = "generative.addConstraint"
	CmdAddLoad        = "generative.addLoad"
	CmdCriteria       = "generative.criteria"
	CmdRunPreCheck    = "generative.runPreCheck"
	CmdPreviewer      = "generative.previewer"
	CmdGenerate       = "generative.generate"
	CmdPauseOutcome   = "generative.pauseOutcome"
	CmdCancelOutcome  = "generative.cancelOutcome"
	CmdStopAll        = "generative.stopAll"
	CmdExplore        = "generative.explore"
	CmdReport         = "generative.report"
	CmdDesignSolid    = "generative.designSolid"
	CmdDesignPlate    = "generative.designPlate"
	CmdExportMesh     = "generative.exportMesh"
	CmdFinish         = "generative.finish"
)

type commandDef struct {
	id, label, category, tooltip, icon, smallIcon string
	style                                         types.ButtonStyle
	kind                                          types.ControlKind
}

var generativeRibbons = []types.RibbonKey{types.PartRibbon, types.AssemblyRibbon}

var ribbonCommands = []commandDef{
	{CmdNewStudy, "New Study", "Study", "Create a new Generative Design study", glyphStudy, glyphSmall, types.LargeIconButton, types.ButtonControl},
	{CmdCloneStudy, "Clone Study", "Study", "Duplicate the active study", glyphStudy, glyphSmall, types.SmallIconButton, types.ButtonControl},
	{CmdEditModel, "Edit Model", "Edit Model", "Defeature and simplify study geometry", glyphEditModel, glyphSmall, types.LargeIconButton, types.ButtonControl},
	{CmdAssignPreserve, "Preserve Geometry", "Design Space", "Tag Preserve solid bodies", glyphPreserve, glyphSmall, types.LargeIconButton, types.ButtonControl},
	{CmdAssignObstacle, "Obstacle Geometry", "Design Space", "Tag Obstacle keep-out bodies", glyphObstacle, glyphSmall, types.LargeIconButton, types.ButtonControl},
	{CmdObstacleOffset, "Obstacle Offset", "Design Space", "Inflate keep-out clearance on Obstacles", glyphObstacle, glyphSmall, types.SmallIconButton, types.ButtonControl},
	{CmdAssignStarting, "Starting Shape", "Design Space", "Tag optional initial seed body", glyphStarting, glyphSmall, types.SmallIconButton, types.ButtonControl},
	{CmdAddSymmetry, "Symmetry", "Design Space", "Configure planar or cyclic symmetry", glyphSymmetry, glyphSmall, types.SmallIconButton, types.ButtonControl},
	{CmdAddConstraint, "Structural Constraints", "Conditions", "Apply Fixed, Pin, Frictionless, or Remote constraints", glyphConditions, glyphSmall, types.LargeIconButton, types.ButtonControl},
	{CmdAddLoad, "Structural Loads", "Conditions", "Apply Force, Pressure, Moment, Bearing, or Gravity loads", glyphConditions, glyphSmall, types.LargeIconButton, types.ButtonControl},
	{CmdCriteria, "Criteria", "Criteria", "Edit objectives, limits, and materials", glyphCriteria, glyphSmall, types.LargeIconButton, types.ButtonControl},
	{CmdRunPreCheck, "Pre-Check", "Generate", "Validate study readiness", glyphPreCheck, glyphSmall, types.LargeIconButton, types.ButtonControl},
	{CmdPreviewer, "Previewer", "Generate", "Toggle fast 64^3 15-step live 3D topology preview", glyphPreviewer, glyphPreviewerSmall, types.LargeIconButton, types.ToggleControl},
	{CmdGenerate, "Generate", "Generate", "Compute all materials and manufacturing methods of the study", glyphGenerate, glyphSmall, types.LargeIconButton, types.ButtonControl},
	{CmdPauseOutcome, "Pause / Resume", "Generate", "Pause or resume the selected outcome", glyphPause, glyphSmall, types.SmallIconButton, types.ButtonControl},
	{CmdCancelOutcome, "Cancel Outcome", "Generate", "Cancel the selected outcome", glyphStop, glyphSmall, types.SmallIconButton, types.ButtonControl},
	{CmdStopAll, "Stop All", "Generate", "Cancel all outcomes that are not complete", glyphStop, glyphSmall, types.SmallIconButton, types.ButtonControl},
	{CmdExplore, "Explore", "Explore", "Compare the outcomes of the study", glyphExplore, glyphSmall, types.LargeIconButton, types.ToggleControl},
	{CmdReport, "Report", "Explore", "Save an HTML and Markdown comparison report", glyphStudy, glyphSmall, types.SmallIconButton, types.ButtonControl},
	{CmdDesignSolid, "Design from Outcome", "Create", "Add the selected outcome to the Part as a solid with exact Preserves", glyphDesign, glyphSmall, types.LargeIconButton, types.ButtonControl},
	{CmdDesignPlate, "Sketch and Extrude", "Create", "Rebuild a 2-Axis Cutting outcome as constrained sketches and extrusions", glyphDesign, glyphSmall, types.SmallIconButton, types.ButtonControl},
	{CmdExportMesh, "Export Mesh", "Create", "Save the selected outcome as a watertight STL or OBJ file", glyphDesign, glyphSmall, types.SmallIconButton, types.ButtonControl},
	{CmdFinish, "Finish Generative", "Exit", "Exit Generative Design environment", glyphFinish, glyphSmall, types.LargeIconButton, types.ButtonControl},
}

// RegisterWorkbench registers the Generative Design Tier 4 Parallel Environment
// (with 1+1+1 WorkspaceLayoutSpec) and all contextual ribbon commands.
//
//	err := ui.RegisterWorkbench(cli)
func RegisterWorkbench(c *client.Client) error {
	if c == nil {
		return fmt.Errorf("ui: RegisterWorkbench got nil client (expected non-nil *client.Client)")
	}
	if _, err := c.UI().RegisterParallelEnvironment(buildEnvironmentSpec()); err != nil {
		return fmt.Errorf("ui: register parallel environment: %w", err)
	}
	return registerRibbonCommands(c)
}

func buildEnvironmentSpec() wire.EnvironmentSpec {
	return wire.EnvironmentSpec{
		ID:          EnvironmentID,
		DisplayName: "Generative Design",
		ExitLabel:   "Finish Generative",
		IconSVG:     glyphWorkbench,
		Ribbons:     generativeRibbons,
		Layout: &wire.WorkspaceLayoutSpec{
			EnvironmentID:     EnvironmentID,
			LeftBrowserPaneID: BrowserPaneID,
			RightWindowIDs:    []string{InspectorDockID, OutcomeDockID},
			RightActiveID:     InspectorDockID,
			BottomWindowIDs:   []string{MonitorDockID, ExploreDockID},
			BottomActiveID:    MonitorDockID,
		},
	}
}

func registerRibbonCommands(c *client.Client) error {
	for _, cmd := range ribbonCommands {
		args := wire.CreateCommandArgs{
			ID:            cmd.id,
			DisplayName:   cmd.label,
			Tab:           "Generative Design",
			Category:      cmd.category,
			Tooltip:       cmd.tooltip,
			Placement:     types.PlacementRibbon,
			Ribbons:       generativeRibbons,
			ButtonStyle:   cmd.style,
			Kind:          cmd.kind,
			IconSVG:       cmd.icon,
			IconSmallSVG:  cmd.smallIcon,
			EnvironmentID: EnvironmentID,
		}
		if _, err := c.Commands().Create(args); err != nil {
			return fmt.Errorf("ui: create command %q: %w", cmd.id, err)
		}
	}
	return nil
}
