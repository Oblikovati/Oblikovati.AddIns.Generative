// SPDX-License-Identifier: Apache-2.0

package mfg

import "oblikovati.org/generative/generative/voxel"

// StageFactory builds manufacturing stages for one compute backend. A stage that holds
// device memory also implements io.Closer (#16).
type StageFactory interface {
	LengthScale(grid *voxel.BrickGrid, minThicknessMM float64, etas []float64) (Stage, error)
	Additive(grid *voxel.BrickGrid, setup AdditiveSetup) (Stage, error)
	Milling(grid *voxel.BrickGrid, setup MillingSetup) (Stage, error)
	Casting(grid *voxel.BrickGrid, setup CastingSetup) (Stage, error)
	ColumnTie(grid *voxel.BrickGrid, axis int) (Stage, error)
}

// CPUStages builds the float64 reference stages.
//
//	var stages mfg.StageFactory = mfg.CPUStages{}
type CPUStages struct{}

var _ StageFactory = CPUStages{}

// LengthScale builds a LengthScaleStage.
//
//	stage, err := mfg.CPUStages{}.LengthScale(grid, 3, mfg.OpenCloseEtas)
func (CPUStages) LengthScale(grid *voxel.BrickGrid, minThicknessMM float64, etas []float64) (Stage, error) {
	return orNil(NewLengthScaleStage(grid, minThicknessMM, etas))
}

// Additive builds an AdditiveStage.
//
//	stage, err := mfg.CPUStages{}.Additive(grid, setup)
func (CPUStages) Additive(grid *voxel.BrickGrid, setup AdditiveSetup) (Stage, error) {
	return orNil(NewAdditiveStage(grid, setup))
}

// Milling builds a MillingStage.
//
//	stage, err := mfg.CPUStages{}.Milling(grid, setup)
func (CPUStages) Milling(grid *voxel.BrickGrid, setup MillingSetup) (Stage, error) {
	return orNil(NewMillingStage(grid, setup))
}

// Casting builds a CastingStage.
//
//	stage, err := mfg.CPUStages{}.Casting(grid, setup)
func (CPUStages) Casting(grid *voxel.BrickGrid, setup CastingSetup) (Stage, error) {
	return orNil(NewCastingStage(grid, setup))
}

// ColumnTie builds a ColumnTieStage.
//
//	stage, err := mfg.CPUStages{}.ColumnTie(grid, 2)
func (CPUStages) ColumnTie(grid *voxel.BrickGrid, axis int) (Stage, error) {
	return orNil(NewColumnTieStage(grid, axis))
}

// orNil keeps a failed constructor from returning a non-nil interface with a nil pointer.
func orNil[S Stage](stage S, err error) (Stage, error) {
	if err != nil {
		return nil, err
	}
	return stage, nil
}
