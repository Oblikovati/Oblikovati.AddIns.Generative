// SPDX-License-Identifier: Apache-2.0

package space

import (
	"fmt"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
)

const (
	// TaskSymmetryID identifies the floating Symmetry configuration TaskPanel.
	TaskSymmetryID = "generative.task.symmetry"
	// CtrlSymmetryRef identifies the WorkPlane / Axis picker control in TaskSymmetryID.
	CtrlSymmetryRef = "refs:symmetry"
	// CtrlSymmetryKind identifies the Planar/Cyclic segmented control in TaskSymmetryID.
	CtrlSymmetryKind = "sym:kind"
	// CtrlSymmetryOrder identifies the cyclic repeat count control in TaskSymmetryID.
	CtrlSymmetryOrder = "sym:order"
)

// ShowSymmetryPanel opens a floating TaskPanel using PanelSegmented for the
// 2-option Planar/Cyclic selector and a cyclic order editor (#5).
//
//	err := space.ShowSymmetryPanel(cli, study)
func ShowSymmetryPanel(c *client.Client, study *model.Study) error {
	if c == nil || study == nil {
		return fmt.Errorf("space: ShowSymmetryPanel got client=%v study=%v (expected both non-nil)", c != nil, study != nil)
	}
	panel := wire.TaskPanelSpec{
		ID:      TaskSymmetryID,
		Title:   "Symmetry Planes & Cyclic Axis",
		OKLabel: "Apply",
		Controls: []wire.PanelControlSpec{
			{Kind: types.PanelSegmented, ID: CtrlSymmetryKind, Text: "Type", Value: string(model.SymmetryPlanar), Options: []string{string(model.SymmetryPlanar), string(model.SymmetryCyclic)}},
			{Kind: types.PanelReferenceList, ID: CtrlSymmetryRef, Text: "WorkPlane / Axis", Accepts: []string{"plane", "axis"}},
			{Kind: types.PanelValueEditor, ID: CtrlSymmetryOrder, Text: "Cyclic Order", Value: "4", Min: 2, Max: 64},
		},
	}
	_, err := c.TaskPanels().Show(panel)
	return err
}

// AddWorkPlaneSymmetry resolves workPlaneRef from host WorkPlanes().List(),
// reads its origin and normal, adds the planar symmetry to study, and renders
// a translucent ClientGraphics symmetry plane glyph (#5).
//
//	err := space.AddWorkPlaneSymmetry(cli, study, "WP_YZ")
func AddWorkPlaneSymmetry(c *client.Client, study *model.Study, workPlaneRef string) error {
	if c == nil || study == nil || workPlaneRef == "" {
		return fmt.Errorf("space: AddWorkPlaneSymmetry got client=%v study=%v ref=%q (expected all non-empty)", c != nil, study != nil, workPlaneRef)
	}
	wp, err := findWorkPlane(c, workPlaneRef)
	if err != nil {
		return err
	}
	origin := vecFromSlice(wp.Origin)
	normal := vecFromSlice(wp.Normal)
	plane := model.SymmetryPlane{ID: "SYM_" + wp.Ref, Name: wp.Name, Kind: model.SymmetryPlanar, WorkPlaneID: wp.Ref, Origin: origin}
	if err := study.AddSymmetryPlane(plane, normal); err != nil {
		return err
	}
	return renderSymmetryPlaneGlyph(c, plane.ID, origin, normal)
}

func findWorkPlane(c *client.Client, ref string) (wire.WorkPlaneInfo, error) {
	list, err := c.WorkPlanes().List()
	if err != nil {
		return wire.WorkPlaneInfo{}, fmt.Errorf("space: list host work planes: %w", err)
	}
	for _, wp := range list.Planes {
		if wp.Ref == ref || wp.Name == ref {
			return wp, nil
		}
	}
	return wire.WorkPlaneInfo{}, fmt.Errorf("space: work plane %q not found in host document (expected existing WorkPlane ref or name)", ref)
}

func vecFromSlice(s []float64) types.Vector {
	if len(s) < 3 {
		return types.Vector{}
	}
	return types.Vector{X: s[0], Y: s[1], Z: s[2]}
}

func renderSymmetryPlaneGlyph(c *client.Client, planeID string, origin, normal types.Vector) error {
	coords := buildPlaneQuadCoords(origin, normal, 50.0)
	_, err := c.Graphics().Set(wire.SetClientGraphicsArgs{
		ClientId: "generative.sym." + planeID,
		Nodes: []wire.GraphicsNode{{
			Id: planeID + ".quad",
			Primitives: []wire.GraphicsPrimitive{{
				Kind:        string(types.GraphicsTriangles),
				Coordinates: coords,
				Indices:     []int{0, 1, 2, 0, 2, 3},
				ColorToken:  types.TokenPlaneFill,
				Opacity:     0.25,
			}},
		}},
	})
	return err
}

func buildPlaneQuadCoords(o, n types.Vector, half float64) []float64 {
	u, v := orthoBasis(n)
	return []float64{
		o.X - half*(u.X+v.X), o.Y - half*(u.Y+v.Y), o.Z - half*(u.Z+v.Z),
		o.X + half*(u.X-v.X), o.Y + half*(u.Y-v.Y), o.Z + half*(u.Z-v.Z),
		o.X + half*(u.X+v.X), o.Y + half*(u.Y+v.Y), o.Z + half*(u.Z+v.Z),
		o.X - half*(u.X-v.X), o.Y - half*(u.Y-v.Y), o.Z - half*(u.Z-v.Z),
	}
}

func orthoBasis(n types.Vector) (types.Vector, types.Vector) {
	ref := types.Vector{Z: 1}
	if n.Z*n.Z > 0.9*(n.X*n.X+n.Y*n.Y+n.Z*n.Z) {
		ref = types.Vector{X: 1}
	}
	u := types.Vector{X: n.Y*ref.Z - n.Z*ref.Y, Y: n.Z*ref.X - n.X*ref.Z, Z: n.X*ref.Y - n.Y*ref.X}
	v := types.Vector{X: n.Y*u.Z - n.Z*u.Y, Y: n.Z*u.X - n.X*u.Z, Z: n.X*u.Y - n.Y*u.X}
	return u, v
}

// AddCyclicSymmetry registers a rotational cyclic symmetry axis on study (#5).
//
//	err := space.AddCyclicSymmetry(study, "CYC_Z", "Z Axis", types.Vector{Z: 1}, 6)
func AddCyclicSymmetry(study *model.Study, id, name string, axis types.Vector, order int) error {
	if study == nil {
		return fmt.Errorf("space: AddCyclicSymmetry got nil study (expected non-nil *model.Study)")
	}
	plane := model.SymmetryPlane{
		ID:          id,
		Name:        name,
		Kind:        model.SymmetryCyclic,
		CyclicOrder: order,
	}
	return study.AddSymmetryPlane(plane, axis)
}
