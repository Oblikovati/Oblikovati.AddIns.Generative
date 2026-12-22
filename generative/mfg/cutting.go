// SPDX-License-Identifier: Apache-2.0

package mfg

import (
	"fmt"

	"oblikovati.org/generative/generative/voxel"
)

// ColumnRule tells how a column of the cut profile is decided.
type ColumnRule uint8

const (
	// ColumnDesign takes the mean density of the column.
	ColumnDesign ColumnRule = iota
	// ColumnSolid holds a Preserve element, so the profile is solid there.
	ColumnSolid
	// ColumnVoid crosses an Obstacle, so the profile is cut there.
	ColumnVoid
)

// CutColumns maps every element to its column along the cutting axis.
type CutColumns struct {
	ColumnOf []int32 // column per element
	Members  []int32 // elements per column
	Rules    []ColumnRule
	// Conflicts counts columns with both a Preserve element and an Obstacle cell. A cut
	// plate cannot satisfy both; Preserve wins.
	Conflicts int
}

// NewCutColumns groups the elements of grid along axis (0 = X, 1 = Y, 2 = Z).
//
//	columns, err := mfg.NewCutColumns(grid, 2)
func NewCutColumns(grid *voxel.BrickGrid, axis int) (*CutColumns, error) {
	if axis < 0 || axis > 2 {
		return nil, fmt.Errorf("mfg: cutting axis %d (expected 0, 1, or 2)", axis)
	}
	lat, err := voxel.BuildDenseLattice(grid, 0)
	if err != nil {
		return nil, err
	}
	order := newLayerOrder(lat, axis, 1)
	out := &CutColumns{ColumnOf: make([]int32, len(lat.CellOf)), Members: make([]int32, order.layerSize()), Rules: make([]ColumnRule, order.layerSize())}
	for p := range order.layerSize() {
		out.classify(order, p)
	}
	return out, nil
}

func (c *CutColumns) classify(order layerOrder, p int) {
	u, v := order.plane(p)
	preserve, obstacle := false, false
	for k := range order.layers() {
		cell := order.cell(k, u, v)
		preserve = preserve || order.lat.Flags[cell] == voxel.FlagPreserve
		obstacle = obstacle || order.lat.Flags[cell] == voxel.FlagObstacle
		if e := order.lat.ElemOf[cell]; e >= 0 {
			c.ColumnOf[e] = int32(p)
			c.Members[p]++
		}
	}
	switch {
	case preserve:
		c.Rules[p] = ColumnSolid
	case obstacle:
		c.Rules[p] = ColumnVoid
	}
	if preserve && obstacle {
		c.Conflicts++
	}
}

// ColumnTieStage gives every element of a column the same density, so the part is a
// constant profile that a laser, waterjet, or plasma cutter can make (#15).
type ColumnTieStage struct{ columns *CutColumns }

// NewColumnTieStage ties the density along the cutting axis.
//
//	stage, err := mfg.NewColumnTieStage(grid, 2)
func NewColumnTieStage(grid *voxel.BrickGrid, axis int) (*ColumnTieStage, error) {
	columns, err := NewCutColumns(grid, axis)
	if err != nil {
		return nil, err
	}
	return &ColumnTieStage{columns: columns}, nil
}

// Forward returns the column means.
//
//	profile, err := stage.Forward(rho, 0)
func (s *ColumnTieStage) Forward(in []float64, _ float64) ([]float64, error) {
	return s.columnMeans(in, 1)
}

// Backward applies the adjoint. The mean is a symmetric operator; only the prescribed
// columns differ, because their density does not depend on the design.
//
//	dJdRho, err := stage.Backward(dJdProfile)
func (s *ColumnTieStage) Backward(grad []float64) ([]float64, error) {
	return s.columnMeans(grad, 0)
}

func (s *ColumnTieStage) columnMeans(in []float64, solidValue float64) ([]float64, error) {
	c := s.columns
	if len(in) != len(c.ColumnOf) {
		return nil, fmt.Errorf("mfg: ColumnTieStage got %d values (expected %d elements)", len(in), len(c.ColumnOf))
	}
	sums := make([]float64, len(c.Members))
	for e, p := range c.ColumnOf {
		sums[p] += in[e]
	}
	out := make([]float64, len(in))
	for e, p := range c.ColumnOf {
		switch c.Rules[p] {
		case ColumnDesign:
			out[e] = sums[p] / float64(c.Members[p])
		case ColumnSolid:
			out[e] = solidValue
		}
	}
	return out, nil
}
