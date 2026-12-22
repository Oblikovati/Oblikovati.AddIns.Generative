// SPDX-License-Identifier: Apache-2.0

package voxel

import (
	"fmt"
	"math"
)

// DenseLattice is a regular cell array over the bounding box of the active elements plus
// padding cells. Directional sweeps and distance transforms need neighbours that the
// sparse brick store does not hold (#13, #14, #15).
type DenseLattice struct {
	Dims     [3]int
	MinVoxel [3]int
	OriginMM [3]float64
	PitchMM  float64
	ElemOf   []int32 // active element per cell, or -1
	Flags    []VoxelFlag
	CellOf   []int32 // cell per active element
}

// BuildDenseLattice covers all active elements of grid with pad extra cells on each side.
//
//	lat, err := voxel.BuildDenseLattice(grid, 5)
func BuildDenseLattice(grid *BrickGrid, pad int) (*DenseLattice, error) {
	if grid == nil || grid.ActiveElementCount() == 0 || pad < 0 {
		return nil, fmt.Errorf("voxel: BuildDenseLattice got grid=%v pad=%d (expected active elements and pad >= 0)", grid != nil, pad)
	}
	lo, hi := activeVoxelBounds(grid)
	lat := &DenseLattice{PitchMM: grid.PitchMM, CellOf: make([]int32, grid.ActiveElementCount())}
	for d := range 3 {
		lat.MinVoxel[d] = lo[d] - pad
		lat.Dims[d] = hi[d] - lo[d] + 1 + 2*pad
		lat.OriginMM[d] = grid.OriginMM[d] + float64(lat.MinVoxel[d])*grid.PitchMM
	}
	lat.classify(grid)
	return lat, nil
}

func activeVoxelBounds(grid *BrickGrid) ([3]int, [3]int) {
	lo, hi := [3]int{math.MaxInt, math.MaxInt, math.MaxInt}, [3]int{}
	grid.ForEachSolidVoxel(func(_, vx, vy, vz int, _ VoxelFlag) {
		for d, v := range [3]int{vx, vy, vz} {
			lo[d], hi[d] = min(lo[d], v), max(hi[d], v)
		}
	})
	return lo, hi
}

func (l *DenseLattice) classify(grid *BrickGrid) {
	l.ElemOf, l.Flags = make([]int32, l.CellCount()), make([]VoxelFlag, l.CellCount())
	for i := range l.ElemOf {
		c := l.Coord(i)
		l.ElemOf[i] = -1
		l.Flags[i] = grid.VoxelFlagAt(c[0]+l.MinVoxel[0], c[1]+l.MinVoxel[1], c[2]+l.MinVoxel[2])
	}
	grid.ForEachSolidVoxel(func(e, vx, vy, vz int, _ VoxelFlag) {
		cell := l.Index(vx-l.MinVoxel[0], vy-l.MinVoxel[1], vz-l.MinVoxel[2])
		l.ElemOf[cell], l.CellOf[e] = int32(e), int32(cell)
	})
}

// CellCount returns the number of lattice cells.
//
//	n := lat.CellCount()
func (l *DenseLattice) CellCount() int { return l.Dims[0] * l.Dims[1] * l.Dims[2] }

// Index returns the flat index of cell (x, y, z), x fastest.
//
//	i := lat.Index(1, 2, 3)
func (l *DenseLattice) Index(x, y, z int) int { return (z*l.Dims[1]+y)*l.Dims[0] + x }

// Coord returns the cell coordinates of flat index i.
//
//	c := lat.Coord(i)
func (l *DenseLattice) Coord(i int) [3]int {
	return [3]int{i % l.Dims[0], (i / l.Dims[0]) % l.Dims[1], i / (l.Dims[0] * l.Dims[1])}
}

// Neighbor returns the index of the cell next to i along axis (step -1 or +1), or i
// itself at the lattice boundary.
//
//	right := lat.Neighbor(i, 0, 1)
func (l *DenseLattice) Neighbor(i, axis, step int) int {
	stride := [3]int{1, l.Dims[0], l.Dims[0] * l.Dims[1]}[axis]
	if next := l.Coord(i)[axis] + step; next < 0 || next >= l.Dims[axis] {
		return i
	}
	return i + step*stride
}

// Scatter copies element values to cells; cells without an element receive outside.
//
//	cells := lat.Scatter(rho, 0)
func (l *DenseLattice) Scatter(elem []float64, outside float64) []float64 {
	out := make([]float64, l.CellCount())
	for i, e := range l.ElemOf {
		out[i] = outside
		if e >= 0 {
			out[i] = elem[e]
		}
	}
	return out
}

// Gather copies cell values back to elements.
//
//	rho := lat.Gather(cells)
func (l *DenseLattice) Gather(cells []float64) []float64 {
	out := make([]float64, len(l.CellOf))
	for e, c := range l.CellOf {
		out[e] = cells[c]
	}
	return out
}
