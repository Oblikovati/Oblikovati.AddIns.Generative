// SPDX-License-Identifier: Apache-2.0

package space

import (
	"fmt"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
)

const (
	// TaskSimplifyID identifies the non-destructive Study Model Prep defeaturing TaskPanel.
	TaskSimplifyID = "generative.task.simplify"
	// CtrlSimplifyRefs identifies the body/face picker control in TaskSimplifyID.
	CtrlSimplifyRefs = "refs:simplify"
)

// SimplifySpec configures non-destructive Study Model Prep defeaturing thresholds.
type SimplifySpec struct {
	MaxFilletRadiusMM float64 `json:"maxFilletRadiusMm"`
	MaxHoleDiameterMM float64 `json:"maxHoleDiameterMm"`
}

// ValidateSimplifySpec verifies that all defeaturing thresholds are non-negative.
//
//	err := space.ValidateSimplifySpec(space.SimplifySpec{MaxFilletRadiusMM: 2.0})
func ValidateSimplifySpec(spec SimplifySpec) error {
	if spec.MaxFilletRadiusMM < 0 || spec.MaxHoleDiameterMM < 0 {
		return fmt.Errorf(
			"space: negative defeaturing threshold (fillet=%v hole=%v; expected >= 0)",
			spec.MaxFilletRadiusMM, spec.MaxHoleDiameterMM,
		)
	}
	return nil
}

// ShowSimplifyPanel opens the floating Study Model Prep defeaturing TaskPanel.
//
//	err := space.ShowSimplifyPanel(cli, space.SimplifySpec{MaxFilletRadiusMM: 2.0, MaxHoleDiameterMM: 3.0})
func ShowSimplifyPanel(c *client.Client, spec SimplifySpec) error {
	if c == nil {
		return fmt.Errorf("space: ShowSimplifyPanel got nil client (expected non-nil *client.Client)")
	}
	if err := ValidateSimplifySpec(spec); err != nil {
		return err
	}
	panel := wire.TaskPanelSpec{
		ID:      TaskSimplifyID,
		Title:   "Edit Model — Defeature & Simplify",
		OKLabel: "Apply",
		Controls: []wire.PanelControlSpec{
			{Kind: types.PanelReferenceList, ID: CtrlSimplifyRefs, Text: "Bodies / Faces", Accepts: []string{"body", "face"}},
			{Kind: types.PanelValueEditor, ID: "simp:fillet", Text: "Max Fillet Radius", Value: fmt.Sprintf("%.3g", spec.MaxFilletRadiusMM), Min: 0, Max: 50, Unit: "mm"},
			{Kind: types.PanelValueEditor, ID: "simp:hole", Text: "Max Hole Diameter", Value: fmt.Sprintf("%.3g", spec.MaxHoleDiameterMM), Min: 0, Max: 100, Unit: "mm"},
		},
	}
	_, err := c.TaskPanels().Show(panel)
	return err
}

// DefeatureBody creates a non-destructive transient study copy of bodyIndex and
// strips the requested small fillet/hole faces via TransientBRep.DeleteFaces (#5).
// Callers own the returned handle and must free it with TransientBRep.Delete.
//
//	handle, err := space.DefeatureBody(cli, 0, []string{"F_FILLET_1"})
func DefeatureBody(c *client.Client, bodyIndex int, removeFaceKeys []string) (int, error) {
	if c == nil || bodyIndex < 0 {
		return 0, fmt.Errorf("space: DefeatureBody got client=%v bodyIndex=%d (expected non-nil client and bodyIndex>=0)", c != nil, bodyIndex)
	}
	copied, err := c.TransientBRep().Copy(wire.BrepBodyRef{BodyIndex: &bodyIndex})
	if err != nil {
		return 0, fmt.Errorf("space: copy body %d for defeaturing: %w", bodyIndex, err)
	}
	if len(removeFaceKeys) == 0 {
		return copied.Handle, nil
	}
	res, err := c.TransientBRep().DeleteFaces(copied.Handle, removeFaceKeys, false)
	if err != nil {
		_ = c.TransientBRep().Delete(copied.Handle)
		return 0, fmt.Errorf("space: delete %d defeatured faces: %w", len(removeFaceKeys), err)
	}
	return res.Handle, nil
}

// PlugHolePrimitive builds a transient bounding-block plug (coordinates in mm,
// converted to host cm) to cap an internal pocket or bolt hole during Study Model Prep (#5).
//
//	handle, err := space.PlugHolePrimitive(cli, [3]float64{0, 0, 0}, [3]float64{10, 10, 5})
func PlugHolePrimitive(c *client.Client, minMM, maxMM [3]float64) (int, error) {
	if c == nil {
		return 0, fmt.Errorf("space: PlugHolePrimitive got nil client (expected non-nil *client.Client)")
	}
	res, err := c.TransientBRep().CreatePrimitive(wire.CreatePrimitiveArgs{
		Kind: "block",
		Min:  []float64{minMM[0] * mmToCm, minMM[1] * mmToCm, minMM[2] * mmToCm},
		Max:  []float64{maxMM[0] * mmToCm, maxMM[1] * mmToCm, maxMM[2] * mmToCm},
	})
	if err != nil {
		return 0, fmt.Errorf("space: create hole-plug primitive: %w", err)
	}
	return res.Handle, nil
}
