// SPDX-License-Identifier: Apache-2.0

package gpu

import (
	"oblikovati.org/generative/generative/mfg"
	"oblikovati.org/generative/generative/voxel"
)

// Stages builds the manufacturing stages on one device (#16).
type Stages struct{ Dev *Device }

var _ mfg.StageFactory = Stages{}

// LengthScale builds a LengthScaleStage on the device.
//
//	stage, err := gpu.Stages{Dev: dev}.LengthScale(grid, 3, mfg.OpenCloseEtas)
func (s Stages) LengthScale(grid *voxel.BrickGrid, minThicknessMM float64, etas []float64) (mfg.Stage, error) {
	return orNil(s.Dev.NewLengthScaleStage(grid, minThicknessMM, etas))
}

// Additive builds an AdditiveStage on the device.
//
//	stage, err := gpu.Stages{Dev: dev}.Additive(grid, setup)
func (s Stages) Additive(grid *voxel.BrickGrid, setup mfg.AdditiveSetup) (mfg.Stage, error) {
	return orNil(s.Dev.NewAdditiveStage(grid, setup))
}

// Milling builds a MillingStage on the device.
//
//	stage, err := gpu.Stages{Dev: dev}.Milling(grid, setup)
func (s Stages) Milling(grid *voxel.BrickGrid, setup mfg.MillingSetup) (mfg.Stage, error) {
	return orNil(s.Dev.NewMillingStage(grid, setup))
}

// Casting builds a CastingStage on the device.
//
//	stage, err := gpu.Stages{Dev: dev}.Casting(grid, setup)
func (s Stages) Casting(grid *voxel.BrickGrid, setup mfg.CastingSetup) (mfg.Stage, error) {
	return orNil(s.Dev.NewCastingStage(grid, setup))
}

// ColumnTie builds a ColumnTieStage on the device.
//
//	stage, err := gpu.Stages{Dev: dev}.ColumnTie(grid, 2)
func (s Stages) ColumnTie(grid *voxel.BrickGrid, axis int) (mfg.Stage, error) {
	return orNil(s.Dev.NewColumnTieStage(grid, axis))
}

func orNil[S mfg.Stage](stage S, err error) (mfg.Stage, error) {
	if err != nil {
		return nil, err
	}
	return stage, nil
}
