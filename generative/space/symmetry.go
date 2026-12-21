// SPDX-License-Identifier: Apache-2.0

package space

import (
	"fmt"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
)

// TaskSymmetryID identifies the floating Symmetry configuration TaskPanel.
const TaskSymmetryID = "generative.task.symmetry"

// ShowSymmetryPanel opens a floating TaskPanel to pick host WorkPlanes for
// planar symmetry or configure cyclic rotational symmetry.
//
//	err := space.ShowSymmetryPanel(cli, study)
func ShowSymmetryPanel(c *client.Client, study *model.Study) error {
	if c == nil || study == nil {
		return fmt.Errorf("space: ShowSymmetryPanel requires non-nil client and study")
	}
	panel := wire.TaskPanelSpec{
		ID:      TaskSymmetryID,
		Title:   "Symmetry Planes & Cyclic Axis",
		OKLabel: "Apply",
		Controls: []wire.PanelControlSpec{
			{Kind: types.PanelDropdown, ID: "sym:kind", Text: "Type", Value: string(model.SymmetryPlanar), Options: []string{string(model.SymmetryPlanar), string(model.SymmetryCyclic)}},
			{Kind: types.PanelValueEditor, ID: "sym:order", Text: "Cyclic Order", Value: "4", Min: 2, Max: 64},
		},
	}
	_, err := c.TaskPanels().Show(panel)
	return err
}

// AddWorkPlaneSymmetry queries host WorkPlanes and attaches a planar symmetry
// plane to study without mutating the CAD document.
//
//	err := space.AddWorkPlaneSymmetry(cli, study, "WP_YZ", "YZ Plane", model.Vec3{X: 1})
func AddWorkPlaneSymmetry(c *client.Client, study *model.Study, workPlaneID, name string, normal model.Vec3) error {
	if c == nil {
		return fmt.Errorf("space: nil host client (expected non-nil *client.Client)")
	}
	if _, err := c.WorkPlanes().List(); err != nil {
		return fmt.Errorf("space: query host work planes: %w", err)
	}
	return model.AddSymmetryPlane(study, model.SymmetryPlane{
		ID:          "SYM_" + workPlaneID,
		Name:        name,
		Kind:        model.SymmetryPlanar,
		WorkPlaneID: workPlaneID,
		Normal:      normal,
	})
}
