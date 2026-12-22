// SPDX-License-Identifier: Apache-2.0

package voxel

import "fmt"

// DesignSnapshot is a compact copy of an optimized design on a regular cell lattice. The
// B-rep promotion reads it after the grid and the solver of the outcome are gone (#22).
type DesignSnapshot struct {
	OriginMM [3]float64
	PitchMM  float64
	Dims     [3]int
	Rho      []float32 // 0 for a cell without an element
	Flags    []VoxelFlag
}

// NewDesignSnapshot copies one density per active element of grid.
//
//	snapshot, err := voxel.NewDesignSnapshot(grid, physicalRho)
func NewDesignSnapshot(grid *BrickGrid, elem []float64) (*DesignSnapshot, error) {
	lat, err := BuildDenseLattice(grid, 0)
	if err != nil {
		return nil, err
	}
	if len(elem) != len(lat.CellOf) {
		return nil, fmt.Errorf("voxel: NewDesignSnapshot got %d densities (expected %d elements)", len(elem), len(lat.CellOf))
	}
	out := &DesignSnapshot{OriginMM: lat.OriginMM, PitchMM: lat.PitchMM, Dims: lat.Dims, Rho: make([]float32, lat.CellCount()), Flags: lat.Flags}
	for e, cell := range lat.CellOf {
		out.Rho[cell] = float32(elem[e])
	}
	return out, nil
}
