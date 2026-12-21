// SPDX-License-Identifier: Apache-2.0

// Package space implements non-destructive Study Model Prep interactive tools
// (role assignment with viewport picking and ColorToken ClientGraphics overlays,
// Obstacle Offset via TransientBRep.OffsetFaces, B-Rep defeaturing, and
// WorkPlane/cyclic symmetry with translucent plane glyphs; Issue #5).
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

// BodyTarget groups a CAD body's persistent key, display name, and host index.
type BodyTarget struct {
	Key   string
	Name  string
	Index int
}

// BeginRolePick opens the floating role-assignment TaskPanel and starts a 3D
// viewport picking session via Interaction.BeginPick.
//
//	err := space.BeginRolePick(cli, model.RolePreserve)
func BeginRolePick(c *client.Client, role model.BodyRole) error {
	if c == nil {
		return fmt.Errorf("space: BeginRolePick got nil client for role %q (expected non-nil *client.Client)", role)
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

// ApplyRoleOverlay updates study body role, hides the opaque source CAD body so
// the translucent ColorToken ClientGraphics overlay is not occluded, and restores
// source visibility when unassigned (#5).
//
//	err := space.ApplyRoleOverlay(cli, study, space.BodyTarget{Key: "B1", Name: "Boss", Index: 0}, model.RolePreserve)
func ApplyRoleOverlay(c *client.Client, study *model.Study, target BodyTarget, role model.BodyRole) error {
	if c == nil || study == nil {
		return fmt.Errorf("space: ApplyRoleOverlay got client=%v study=%v (expected both non-nil)", c != nil, study != nil)
	}
	if err := study.AssignBodyRole(target.Key, target.Name, role); err != nil {
		return err
	}
	overlayID := "generative.role." + target.Key
	if role == model.RoleUnassigned {
		_ = c.Graphics().Delete(overlayID)
		_, err := c.Body().SetVisible(target.Index, true)
		return err
	}
	if _, err := c.Body().SetVisible(target.Index, false); err != nil {
		return fmt.Errorf("space: hide source body %d for overlay: %w", target.Index, err)
	}
	return setRoleOverlayGraphic(c, overlayID, target.Key, model.StyleForRole(role))
}

// RefreshRoleOverlays re-submits themed ColorToken overlays for every assigned
// body in study (invoked when the host fires EventThemeChanged).
//
//	err := space.RefreshRoleOverlays(cli, study)
func RefreshRoleOverlays(c *client.Client, study *model.Study) error {
	if c == nil || study == nil {
		return nil
	}
	for _, b := range study.DesignSpace.Bodies {
		if err := setRoleOverlayGraphic(c, "generative.role."+b.BodyID, b.BodyID, model.StyleForRole(b.Role)); err != nil {
			return err
		}
	}
	return nil
}

func setRoleOverlayGraphic(c *client.Client, overlayID, bodyKey string, style model.RoleStyle) error {
	_, err := c.Graphics().Set(wire.SetClientGraphicsArgs{
		ClientId: overlayID,
		Nodes: []wire.GraphicsNode{{
			Id: overlayID + ".node",
			Primitives: []wire.GraphicsPrimitive{{
				Kind:       string(types.GraphicsSurface),
				BodyKey:    bodyKey,
				Color:      style.RGBA,
				ColorToken: style.Token,
				Opacity:    style.Opacity,
			}},
		}},
	})
	return err
}
