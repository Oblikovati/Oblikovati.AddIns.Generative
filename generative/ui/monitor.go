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
	// MonitorLogControlID identifies the collapsible PanelLogView in the bottom dock.
	MonitorLogControlID = "log:generative.monitor"
	// CtrlPreCheckTable identifies the clickable Pre-Check diagnostics PanelTable.
	CtrlPreCheckTable = "table:precheck"
)

// ParsePreCheckRowEntity extracts the CAD EntityID embedded in a Pre-Check table row key.
//
//	entityID := ui.ParsePreCheckRowEntity("PRESERVE_OBSTACLE_OVERLAP:0:B1")
func ParsePreCheckRowEntity(rowKey string) string {
	parts := strings.SplitN(rowKey, ":", 3)
	if len(parts) < 3 {
		return ""
	}
	return parts[2]
}

// ShowMonitorAndPreCheck updates the Bottom-dock tabbed Monitor & Pre-Check
// window using StartupWithEnvironment placement so it never clutters cold startup.
//
//	err := ui.ShowMonitorAndPreCheck(cli, report, nil, false)
func ShowMonitorAndPreCheck(c *client.Client, rep model.PreCheckReport, logs []wire.LogLineSpec, visible bool) error {
	if c == nil {
		return fmt.Errorf("ui: ShowMonitorAndPreCheck got nil client (expected non-nil *client.Client)")
	}
	_, err := c.DockableWindows().Set(buildMonitorSpec(rep, logs, visible))
	return err
}

// HighlightDiagnosticEntity draws a temporary danger-token ClientGraphics
// highlight on an offending Pre-Check body or face when clicked (#4).
//
//	err := ui.HighlightDiagnosticEntity(cli, "B1")
func HighlightDiagnosticEntity(c *client.Client, entityID string) error {
	if c == nil || entityID == "" {
		return fmt.Errorf("ui: HighlightDiagnosticEntity got client=%v entityID=%q (expected non-nil client and entityID)", c != nil, entityID)
	}
	_, err := c.Graphics().Set(wire.SetClientGraphicsArgs{
		ClientId: "generative.precheck.highlight",
		Nodes: []wire.GraphicsNode{{
			Id: "highlight." + entityID,
			Primitives: []wire.GraphicsPrimitive{{
				Kind:       string(types.GraphicsSurface),
				BodyKey:    entityID,
				ColorToken: types.TokenChromeDanger,
				Opacity:    0.65,
			}},
		}},
	})
	return err
}

func buildMonitorSpec(rep model.PreCheckReport, logs []wire.LogLineSpec, visible bool) wire.DockableWindowSpec {
	return wire.DockableWindowSpec{
		ID:      MonitorDockID,
		Title:   fmt.Sprintf("Generative Monitor — %s", rep.Badge),
		IconSVG: glyphSmall,
		Dock:    types.DockBottom,
		Visible: visible,
		Placement: &wire.DockPlacementSpec{
			Slot: types.DockBottom, Startup: types.StartupWithEnvironment, EnvironmentID: EnvironmentID,
		},
		Controls: []wire.PanelControlSpec{{
			Kind: types.PanelTabs,
			ID:   "tabs:monitor",
			Children: []wire.PanelControlSpec{
				{Kind: types.PanelTable, ID: CtrlPreCheckTable, Title: "Pre-Check", TableColumns: []string{"Severity", "Code", "Entity", "Message", "Remediation"}, TableRows: preCheckRows(rep)},
				{Kind: types.PanelPlot, ID: "plot:convergence", Title: "Convergence"},
				{Kind: types.PanelLogView, ID: MonitorLogControlID, Title: "Solver Log", Collapsed: true, LogLines: logs, MaxLogLines: 500},
			},
		}},
	}
}

func preCheckRows(rep model.PreCheckReport) []wire.TableRow {
	rows := make([]wire.TableRow, 0, len(rep.Diagnostics))
	for i, d := range rep.Diagnostics {
		rows = append(rows, wire.TableRow{
			Key:   fmt.Sprintf("%s:%d:%s", d.Code, i, d.EntityID),
			Cells: []string{strings.ToUpper(string(d.Severity)), d.Code, d.EntityID, d.Message, d.Remediation},
		})
	}
	return rows
}
