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
	CmdExplore        = "generative.explore"
	CmdFinish         = "generative.finish"
)

type commandDef struct {
	id, label, category, tooltip, icon string
	style                              types.ButtonStyle
	kind                               types.ControlKind
}

var generativeRibbons = []types.RibbonKey{types.PartRibbon, types.AssemblyRibbon}

var ribbonCommands = []commandDef{
	{CmdNewStudy, "New Study", "Study", "Create a new Generative Design study", glyphStudy, types.LargeIconButton, types.ButtonControl},
	{CmdCloneStudy, "Clone Study", "Study", "Duplicate the active study", glyphStudy, types.SmallIconButton, types.ButtonControl},
	{CmdEditModel, "Edit Model", "Edit Model", "Defeature and simplify study geometry", glyphEditModel, types.LargeIconButton, types.ButtonControl},
	{CmdAssignPreserve, "Preserve Geometry", "Design Space", "Tag Preserve solid bodies", glyphPreserve, types.LargeIconButton, types.ButtonControl},
	{CmdAssignObstacle, "Obstacle Geometry", "Design Space", "Tag Obstacle keep-out bodies", glyphObstacle, types.LargeIconButton, types.ButtonControl},
	{CmdObstacleOffset, "Obstacle Offset", "Design Space", "Inflate keep-out clearance on Obstacles", glyphObstacle, types.SmallIconButton, types.ButtonControl},
	{CmdAssignStarting, "Starting Shape", "Design Space", "Tag optional initial seed body", glyphStarting, types.SmallIconButton, types.ButtonControl},
	{CmdAddSymmetry, "Symmetry", "Design Space", "Configure planar or cyclic symmetry", glyphSymmetry, types.SmallIconButton, types.ButtonControl},
	{CmdAddConstraint, "Structural Constraints", "Conditions", "Apply Fixed, Pin, Frictionless, or Remote constraints", glyphConditions, types.LargeIconButton, types.ButtonControl},
	{CmdAddLoad, "Structural Loads", "Conditions", "Apply Force, Pressure, Moment, Bearing, or Gravity loads", glyphConditions, types.LargeIconButton, types.ButtonControl},
	{CmdCriteria, "Criteria", "Criteria", "Edit objectives, limits, and materials", glyphCriteria, types.LargeIconButton, types.ButtonControl},
	{CmdRunPreCheck, "Pre-Check", "Generate", "Validate study readiness", glyphPreCheck, types.LargeIconButton, types.ButtonControl},
	{CmdPreviewer, "Previewer", "Generate", "Toggle fast 64^3 15-step live 3D topology preview", glyphPreviewer, types.LargeIconButton, types.ToggleControl},
	{CmdExplore, "Explore", "Explore", "Inspect generated outcomes", glyphExplore, types.LargeIconButton, types.ButtonControl},
	{CmdFinish, "Finish Generative", "Exit", "Exit Generative Design environment", glyphFinish, types.LargeIconButton, types.ButtonControl},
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
			RightWindowIDs:    []string{InspectorDockID},
			RightActiveID:     InspectorDockID,
			BottomWindowIDs:   []string{MonitorDockID},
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
			IconSmallSVG:  glyphSmall,
			EnvironmentID: EnvironmentID,
		}
		if _, err := c.Commands().Create(args); err != nil {
			return fmt.Errorf("ui: create command %q: %w", cmd.id, err)
		}
	}
	return nil
}
