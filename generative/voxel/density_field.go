// SPDX-License-Identifier: Apache-2.0

package voxel

import (
	"fmt"
	"math"
)

// DensityField samples an element density field at any point. The cascade scheduler uses it
// to carry a coarse design to a finer grid (#16).
type DensityField struct {
	lat   *DenseLattice
	cells []float64
}

// NewDensityField indexes one density per active element of grid.
//
//	field, err := voxel.NewDensityField(grid, physicalRho)
func NewDensityField(grid *BrickGrid, elem []float64) (*DensityField, error) {
	lat, err := BuildDenseLattice(grid, 0)
	if err != nil {
		return nil, err
	}
	if len(elem) != len(lat.CellOf) {
		return nil, fmt.Errorf("voxel: NewDensityField got %d densities (expected %d elements)", len(elem), len(lat.CellOf))
	}
	return &DensityField{lat: lat, cells: lat.Scatter(elem, 0)}, nil
}

// At interpolates trilinearly between cell centers. Cells outside the design space carry
// no weight, so a solid wall at the edge of the design space stays solid.
//
//	rho := field.At([3]float64{12.5, 3, 8})
func (f *DensityField) At(p [3]float64) float64 {
	var base [3]int
	var frac [3]float64
	for d := range 3 {
		x := (p[d]-f.lat.OriginMM[d])/f.lat.PitchMM - 0.5
		base[d] = int(math.Floor(x))
		frac[d] = x - float64(base[d])
	}
	var sum, weight float64
	for c := range 8 {
		cell, w := TrilinearCorner(c, base, frac)
		if i := f.elementCell(cell); i >= 0 {
			sum, weight = sum+w*f.cells[i], weight+w
		}
	}
	if weight < 1e-9 {
		return 0
	}
	return sum / weight
}

// TrilinearCorner returns corner c (0..7) of the cell at base, and its interpolation weight.
//
//	at, w := voxel.TrilinearCorner(7, [3]int{2, 0, 5}, [3]float64{0.5, 0, 0.25})
func TrilinearCorner(c int, base [3]int, frac [3]float64) (at [3]int, w float64) {
	w = 1
	for d := range 3 {
		bit := (c >> d) & 1
		at[d] = base[d] + bit
		w *= float64(bit)*frac[d] + float64(1-bit)*(1-frac[d])
	}
	return at, w
}

// elementCell returns the lattice index of a cell that holds an element, or -1.
func (f *DensityField) elementCell(c [3]int) int {
	for d := range 3 {
		if c[d] < 0 || c[d] >= f.lat.Dims[d] {
			return -1
		}
	}
	i := f.lat.Index(c[0], c[1], c[2])
	if f.lat.ElemOf[i] < 0 {
		return -1
	}
	return i
}

// Prolong samples the field at every element of a finer grid.
//
//	fineRho := field.Prolong(fineGrid)
func (f *DensityField) Prolong(grid *BrickGrid) []float64 {
	out := make([]float64, grid.ActiveElementCount())
	grid.ForEachSolidVoxel(func(e, vx, vy, vz int, _ VoxelFlag) {
		out[e] = f.At(grid.VoxelCenterMM(vx, vy, vz))
	})
	return out
}

// Band returns a DomainInput.Keep mask: true within margin coarse cells of any cell whose
// density reaches threshold.
//
//	in.Keep = field.Band(0.1, 3)
func (f *DensityField) Band(threshold float64, margin int) func(pMM [3]float64) bool {
	near := make([]bool, len(f.cells))
	for i, rho := range f.cells {
		near[i] = f.lat.ElemOf[i] >= 0 && rho >= threshold
	}
	for axis := range 3 {
		near = f.dilate(near, axis, margin)
	}
	return func(p [3]float64) bool {
		var c [3]int
		for d := range 3 {
			c[d] = int(math.Floor((p[d] - f.lat.OriginMM[d]) / f.lat.PitchMM))
			c[d] = min(max(c[d], 0), f.lat.Dims[d]-1)
		}
		return near[f.lat.Index(c[0], c[1], c[2])]
	}
}

func (f *DensityField) dilate(in []bool, axis, margin int) []bool {
	for range margin {
		out := make([]bool, len(in))
		for i, v := range in {
			out[i] = v || in[f.lat.Neighbor(i, axis, 1)] || in[f.lat.Neighbor(i, axis, -1)]
		}
		in = out
	}
	return in
}

// KeepBand removes design voxels for which keep is false. Preserve voxels always stay,
// because loads and supports act on them. The bricks are changed in place.
//
//	voxel.KeepBand(origin, pitch, bricks, in.Keep)
func KeepBand(origin [3]float64, pitchMM float64, bricks []ClassifiedBrick, keep func(pMM [3]float64) bool) {
	if keep == nil {
		return
	}
	for b := range bricks {
		for slot, flag := range bricks[b].Flags {
			if flag != FlagDesign && flag != FlagStartingShape {
				continue
			}
			vx, vy, vz := globalVoxelCoord(bricks[b].Coord, slot)
			var p [3]float64
			for d, v := range [3]int{vx, vy, vz} {
				p[d] = origin[d] + (float64(v)+0.5)*pitchMM
			}
			if !keep(p) {
				bricks[b].Flags[slot] = FlagVoid
			}
		}
	}
}
