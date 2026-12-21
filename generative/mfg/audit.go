// SPDX-License-Identifier: Apache-2.0

package mfg

import (
	"fmt"

	"oblikovati.org/generative/generative/voxel"
)

// solidThreshold separates material from void in the audits.
const solidThreshold = 0.5

// OverhangReport counts solid cells that need a sacrificial support: neither a solid cell
// nor the build plate is below them within the overhang cone.
type OverhangReport struct {
	Design   int // cells that the optimizer controls
	Preserve int // cells of the geometry that the user prescribed
}

// AuditOverhang checks a density field without the code of the smooth filter (#14).
//
//	report, err := mfg.AuditOverhang(grid, rho, setup)
func AuditOverhang(grid *voxel.BrickGrid, rho []float64, setup AdditiveSetup) (OverhangReport, error) {
	var rep OverhangReport
	if err := setup.Validate(); err != nil {
		return rep, err
	}
	lat, err := voxel.BuildDenseLattice(grid, 0)
	if err != nil {
		return rep, err
	}
	if len(rho) != len(lat.CellOf) {
		return rep, fmt.Errorf("mfg: AuditOverhang got %d densities (expected %d elements)", len(rho), len(lat.CellOf))
	}
	order, cells := newLayerOrder(lat, setup.Axis, setup.Sign), lat.Scatter(rho, 0)
	for k := 1; k < order.layers(); k++ {
		rep.countLayer(order, cells, k, LayerRadius(k, setup.Spread()))
	}
	return rep, nil
}

func (r *OverhangReport) countLayer(order layerOrder, cells []float64, k, radius int) {
	for p := range order.layerSize() {
		u, v := order.plane(p)
		c := order.cell(k, u, v)
		if cells[c] < solidThreshold || holdsCell(order, cells, k-1, u, v, radius) {
			continue
		}
		if order.lat.Flags[c] == voxel.FlagPreserve {
			r.Preserve++
		} else {
			r.Design++
		}
	}
}

func holdsCell(order layerOrder, cells []float64, k, u, v, radius int) bool {
	held := false
	order.forDisc(k, u, v, radius, func(j int) { held = held || cells[j] >= solidThreshold })
	return held
}
