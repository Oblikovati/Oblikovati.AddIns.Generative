// SPDX-License-Identifier: Apache-2.0

// Package ui builds the Oblikovati Design System Tier 4 Generative Design
// Parallel Environment, 1+1+1 dock panels, Study BrowserPane, Property
// Inspector, and Pre-Check Diagnostics viewer (Issue #3).
package ui

import (
	"fmt"

	"oblikovati.org/api/client"
	"oblikovati.org/api/wire"
)

const (
	// EnvironmentID identifies the Generative Design Tier 4 Parallel Environment.
	EnvironmentID = "org.oblikovati.generative.env"
	// BrowserPaneID identifies the Left-dock Study hierarchy BrowserPane.
	BrowserPaneID = "generative.study.browser"
	// InspectorDockID identifies the Right-dock Study Property Inspector.
	InspectorDockID = "generative.study.inspector"
	// DiagnosticsDockID identifies the Bottom-dock Pre-Check & Solver Log viewer.
	DiagnosticsDockID = "generative.diagnostics.dock"

	// Ribbon command identifiers registered under the Generative Design tab.
	CmdNewStudy       = "generative.newStudy"
	CmdCloneStudy     = "generative.cloneStudy"
	CmdSaveStudies    = "generative.saveStudies"
	CmdAssignPreserve = "generative.assignPreserve"
	CmdAssignObstacle = "generative.assignObstacle"
	CmdAssignStarting = "generative.assignStarting"
	CmdAddSymmetry    = "generative.addSymmetry"
	CmdAddConstraint  = "generative.addConstraint"
	CmdAddLoad        = "generative.addLoad"
	CmdRunPreCheck    = "generative.runPreCheck"
	CmdRunPreviewer   = "generative.runPreviewer"
	CmdRunGenerate    = "generative.runGenerate"
)

type commandDef struct {
	id, label, category, tooltip string
}

var ribbonCommands = []commandDef{
	{CmdNewStudy, "New Study", "Study", "Create a new structural Generative Design study"},
	{CmdCloneStudy, "Clone Study", "Study", "Duplicate the active study for parameter comparison"},
	{CmdSaveStudies, "Save Studies", "Study", "Persist all studies into document .opd attributes"},
	{CmdAssignPreserve, "Preserve Geometry", "Design Space", "Tag selected bodies as solid Preserve regions"},
	{CmdAssignObstacle, "Obstacle Geometry", "Design Space", "Tag selected bodies as keep-out Obstacle regions"},
	{CmdAssignStarting, "Starting Shape", "Design Space", "Tag selected body as initial material seed"},
	{CmdAddSymmetry, "Symmetry Plane", "Design Space", "Add an orthogonal mirror symmetry plane"},
	{CmdAddConstraint, "Structural Constraints", "Design Conditions", "Apply Fixed, Pin, Frictionless, or Remote constraints"},
	{CmdAddLoad, "Structural Loads", "Design Conditions", "Apply Force, Pressure, Moment, Bearing, or Gravity loads"},
	{CmdRunPreCheck, "Pre-Check", "Generate", "Validate design space, loads, limits, and materials"},
	{CmdRunPreviewer, "Previewer", "Generate", "Run fast 64^3 local Vulkan GPU topology preview"},
	{CmdRunGenerate, "Generate", "Generate", "Launch local 3-tier Vulkan GPU generative cascade"},
}

// RegisterWorkbench registers the Generative Design Tier 4 Parallel Environment
// and all ribbon commands with the Oblikovati host.
//
//	err := ui.RegisterWorkbench(cli)
func RegisterWorkbench(c *client.Client) error {
	if c == nil {
		return fmt.Errorf("ui: nil host client (expected non-nil *client.Client)")
	}
	spec := wire.EnvironmentSpec{
		ID:          EnvironmentID,
		DisplayName: "Generative Design",
	}
	if _, err := c.UI().RegisterParallelEnvironment(spec); err != nil {
		return fmt.Errorf("ui: register parallel environment: %w", err)
	}
	for _, cmd := range ribbonCommands {
		args := wire.CreateCommandArgs{
			ID:            cmd.id,
			DisplayName:   cmd.label,
			Tab:           "Generative Design",
			Category:      cmd.category,
			Tooltip:       cmd.tooltip,
			EnvironmentID: EnvironmentID,
		}
		if _, err := c.Commands().Create(args); err != nil {
			return fmt.Errorf("ui: create command %q: %w", cmd.id, err)
		}
	}
	return nil
}
