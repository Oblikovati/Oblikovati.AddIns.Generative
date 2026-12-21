// SPDX-License-Identifier: Apache-2.0

package mfg

import (
	"fmt"
	"math"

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

// UnreachableVoids counts void design cells that no spindle direction can see: a ray from
// the cell centre to the outside meets material in every direction (#15).
//
//	n, err := mfg.UnreachableVoids(grid, rho, setup.Directions)
func UnreachableVoids(grid *voxel.BrickGrid, rho []float64, directions [][3]float64) (int, error) {
	lat, err := voxel.BuildDenseLattice(grid, 0)
	if err != nil {
		return 0, err
	}
	if len(rho) != len(lat.CellOf) || len(directions) == 0 {
		return 0, fmt.Errorf("mfg: UnreachableVoids got %d densities and %d directions (expected %d elements and >= 1 direction)", len(rho), len(directions), len(lat.CellOf))
	}
	cells, count := lat.Scatter(rho, 0), 0
	for e, c := range lat.CellOf {
		if rho[e] < solidThreshold && !seesSpindle(lat, cells, int(c), directions) {
			count++
		}
	}
	return count, nil
}

func seesSpindle(lat *voxel.DenseLattice, cells []float64, cell int, directions [][3]float64) bool {
	for _, d := range directions {
		if rayIsFree(lat, cells, lat.Coord(cell), d) {
			return true
		}
	}
	return false
}

func rayIsFree(lat *voxel.DenseLattice, cells []float64, from [3]int, d [3]float64) bool {
	const step = 0.25 // cells
	for n := 1; ; n++ {
		var o [3]int
		for a := range 3 {
			o[a] = int(math.Round(step * float64(n) * d[a]))
		}
		j := offsetCell(lat, from, o)
		if j < 0 {
			return true
		}
		if cells[j] >= solidThreshold && o != [3]int{} {
			return false
		}
	}
}

// DieLockReport counts the cells that keep a die half from opening.
type DieLockReport struct {
	Trapped       int // void design cells with material on both sides along the ejection axis
	NegativeDraft int // void design cells that a drafted wall must fill
}

// AuditDieLock checks a casting against the parting surface that the filter used (#15).
//
//	report, err := mfg.AuditDieLock(grid, rho, setup, stage.Parting())
func AuditDieLock(grid *voxel.BrickGrid, rho []float64, setup CastingSetup, parting []int) (DieLockReport, error) {
	var rep DieLockReport
	lat, err := voxel.BuildDenseLattice(grid, 0)
	if err != nil {
		return rep, err
	}
	order := newLayerOrder(lat, setup.Axis, 1)
	if len(rho) != len(lat.CellOf) || len(parting) != order.layerSize() {
		return rep, fmt.Errorf("mfg: AuditDieLock got %d densities and %d columns (expected %d and %d)", len(rho), len(parting), len(lat.CellOf), order.layerSize())
	}
	cells := lat.Scatter(rho, 0)
	for p, split := range parting {
		rep.countColumn(order, cells, p, split, setup.Spread())
	}
	return rep, nil
}

func (r *DieLockReport) countColumn(order layerOrder, cells []float64, p, split int, spread float64) {
	u, v := order.plane(p)
	for k := range order.layers() {
		c := order.cell(k, u, v)
		if order.lat.ElemOf[c] < 0 || cells[c] >= solidThreshold {
			continue
		}
		below, above := columnHasSolid(order, cells, u, v, 0, k), columnHasSolid(order, cells, u, v, k+1, order.layers())
		if below && above {
			r.Trapped++
		}
		if locksDie(order, cells, k, u, v, k >= split, spread) {
			r.NegativeDraft++
		}
	}
}

func columnHasSolid(order layerOrder, cells []float64, u, v, from, to int) bool {
	for k := from; k < to; k++ {
		if cells[order.cell(k, u, v)] >= solidThreshold {
			return true
		}
	}
	return false
}

// locksDie looks one layer outward from a void cell: material there, within the reach of
// the draft angle, overhangs the void.
func locksDie(order layerOrder, cells []float64, k, u, v int, upper bool, spread float64) bool {
	outer, sweepLayer := k-1, k
	if upper {
		outer, sweepLayer = k+1, order.layers()-1-k
	}
	if outer < 0 || outer >= order.layers() {
		return false
	}
	return holdsCell(order, cells, outer, u, v, LayerRadius(sweepLayer, spread))
}
