// SPDX-License-Identifier: Apache-2.0

package space

import (
	"fmt"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
)

// TaskSimplifyID identifies the non-destructive Study Model Prep defeaturing TaskPanel.
const TaskSimplifyID = "generative.task.simplify"

// SimplifySpec configures non-destructive Study Model Prep defeaturing thresholds.
type SimplifySpec struct {
	MaxFilletRadiusMM float64 `json:"maxFilletRadiusMm"`
	MaxHoleDiameterMM float64 `json:"maxHoleDiameterMm"`
	RemoveLogoEmboss  bool    `json:"removeLogoEmboss"`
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
		return fmt.Errorf("space: nil host client (expected non-nil *client.Client)")
	}
	if err := ValidateSimplifySpec(spec); err != nil {
		return err
	}
	panel := wire.TaskPanelSpec{
		ID:      TaskSimplifyID,
		Title:   "Edit Model — Defeature & Simplify",
		OKLabel: "Apply",
		Controls: []wire.PanelControlSpec{
			{Kind: types.PanelValueEditor, ID: "simp:fillet", Text: "Max Fillet Radius", Value: fmt.Sprintf("%.3g", spec.MaxFilletRadiusMM), Min: 0, Max: 50, Unit: "mm"},
			{Kind: types.PanelValueEditor, ID: "simp:hole", Text: "Max Hole Diameter", Value: fmt.Sprintf("%.3g", spec.MaxHoleDiameterMM), Min: 0, Max: 100, Unit: "mm"},
		},
	}
	_, err := c.TaskPanels().Show(panel)
	return err
}
