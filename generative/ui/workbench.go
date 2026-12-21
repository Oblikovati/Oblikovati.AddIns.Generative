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
	CmdSaveStudies    = "generative.saveStudies"
	CmdEditModel      = "generative.editModel"
	CmdAssignPreserve = "generative.assignPreserve"
	CmdAssignObstacle = "generative.assignObstacle"
	CmdAssignStarting = "generative.assignStarting"
	CmdAddSymmetry    = "generative.addSymmetry"
	CmdCriteria       = "generative.criteria"
	CmdRunPreCheck    = "generative.runPreCheck"
	CmdExplore        = "generative.explore"
	CmdFinish         = "generative.finish"
)

type commandDef struct {
	id, label, category, tooltip string
	style                        types.ButtonStyle
}

var generativeRibbons = []types.RibbonKey{types.PartRibbon, types.AssemblyRibbon}

var ribbonCommands = []commandDef{
	{CmdNewStudy, "New Study", "Study", "Create a new Generative Design study", types.LargeIconButton},
	{CmdCloneStudy, "Clone Study", "Study", "Duplicate the active study", types.SmallIconButton},
	{CmdSaveStudies, "Save Studies", "Study", "Persist studies to .opd attributes", types.SmallIconButton},
	{CmdEditModel, "Edit Model", "Edit Model", "Defeature and simplify study geometry", types.LargeIconButton},
	{CmdAssignPreserve, "Preserve Geometry", "Design Space", "Tag Preserve solid bodies", types.LargeIconButton},
	{CmdAssignObstacle, "Obstacle Geometry", "Design Space", "Tag Obstacle keep-out bodies", types.LargeIconButton},
	{CmdAssignStarting, "Starting Shape", "Design Space", "Tag optional initial seed body", types.SmallIconButton},
	{CmdAddSymmetry, "Symmetry", "Design Space", "Configure planar or cyclic symmetry", types.SmallIconButton},
	{CmdCriteria, "Criteria", "Criteria", "Edit objectives, limits, and materials", types.LargeIconButton},
	{CmdRunPreCheck, "Pre-Check", "Generate", "Validate study readiness", types.LargeIconButton},
	{CmdExplore, "Explore", "Explore", "Inspect generated outcomes", types.LargeIconButton},
	{CmdFinish, "Finish Generative", "Exit", "Exit Generative Design environment", types.LargeIconButton},
}

// RegisterWorkbench registers the Generative Design Tier 4 Parallel Environment
// (with 1+1+1 WorkspaceLayoutSpec) and all contextual ribbon commands.
//
//	err := ui.RegisterWorkbench(cli)
func RegisterWorkbench(c *client.Client) error {
	if c == nil {
		return fmt.Errorf("ui: nil host client (expected non-nil *client.Client)")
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
			IconSVG:       glyphWorkbench,
			IconSmallSVG:  glyphSmall,
			EnvironmentID: EnvironmentID,
		}
		if _, err := c.Commands().Create(args); err != nil {
			return fmt.Errorf("ui: create command %q: %w", cmd.id, err)
		}
	}
	return nil
}
