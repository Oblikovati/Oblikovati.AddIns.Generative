// SPDX-License-Identifier: Apache-2.0

// Package space implements non-destructive Study Model Prep interactive tools
// (role assignment with viewport picking and translucent ClientGraphics overlays,
// Obstacle Offset via TransientBRep.OffsetFaces, defeaturing, and WorkPlane/cyclic
// symmetry; Issue #5).
package space

import (
	"fmt"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
)

const (
	// TaskAssignRoleID identifies the floating body-role assignment TaskPanel.
	TaskAssignRoleID = "generative.task.assignRole"
	// PickRoleBodyID identifies the active viewport picking session for body roles.
	PickRoleBodyID = "generative.pick.bodyRole"
)

// BeginRolePick opens the floating role-assignment TaskPanel and starts a 3D
// viewport picking session via Interaction.BeginPick.
//
//	err := space.BeginRolePick(cli, model.RolePreserve)
func BeginRolePick(c *client.Client, role model.BodyRole) error {
	if c == nil {
		return fmt.Errorf("space: nil host client (expected non-nil *client.Client)")
	}
	style := model.StyleForRole(role)
	panel := wire.TaskPanelSpec{
		ID:      TaskAssignRoleID,
		Title:   "Assign " + style.Label,
		OKLabel: "Apply",
		Controls: []wire.PanelControlSpec{{
			Kind:    types.PanelReferenceList,
			ID:      "refs:bodies",
			Text:    style.Label,
			Accepts: []string{"body", "face"},
		}},
	}
	if _, err := c.TaskPanels().Show(panel); err != nil {
		return fmt.Errorf("space: show role task panel: %w", err)
	}
	_, err := c.Interaction().BeginPick(wire.BeginPickArgs{PickID: PickRoleBodyID})
	return err
}

// ApplyRoleOverlay updates study body role, draws a translucent ClientGraphics
// overlay for the role, and toggles host body visibility when unassigned.
//
//	err := space.ApplyRoleOverlay(cli, study, "B1", "Boss", 0, model.RolePreserve)
func ApplyRoleOverlay(c *client.Client, study *model.Study, bodyID, name string, bodyIndex int, role model.BodyRole) error {
	if c == nil {
		return fmt.Errorf("space: nil host client (expected non-nil *client.Client)")
	}
	if err := model.AssignBodyRole(study, bodyID, name, role); err != nil {
		return err
	}
	overlayID := "generative.role." + bodyID
	if role == model.RoleUnassigned {
		_ = c.Graphics().Delete(overlayID)
		_, err := c.Body().SetVisible(bodyIndex, true)
		return err
	}
	style := model.StyleForRole(role)
	_, err := c.Graphics().AddBodyOverlay(overlayID, bodyID, style.RGBA)
	return err
}
