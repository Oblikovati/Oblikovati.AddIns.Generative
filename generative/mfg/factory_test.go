// SPDX-License-Identifier: Apache-2.0

package mfg_test

import (
	"testing"

	"oblikovati.org/generative/generative/mfg"
)

func TestCPUStagesBuildEveryStageAndReturnNilOnError(t *testing.T) {
	grid := blockGrid(t, [3]float64{8, 8, 8})
	var f mfg.StageFactory = mfg.CPUStages{}
	build := func(valid bool) map[string]func() (mfg.Stage, error) {
		size, axis, up := 3.0, 2, [][3]float64{{0, 0, 1}}
		if !valid {
			size, axis, up = -1, 7, nil
		}
		return map[string]func() (mfg.Stage, error){
			"length scale": func() (mfg.Stage, error) { return f.LengthScale(grid, size, mfg.OpenCloseEtas) },
			"additive": func() (mfg.Stage, error) {
				return f.Additive(grid, mfg.AdditiveSetup{Axis: axis, Sign: 1, OverhangDeg: 45})
			},
			"milling": func() (mfg.Stage, error) {
				return f.Milling(grid, mfg.MillingSetup{Directions: up, ToolDiameterMM: size})
			},
			"casting":    func() (mfg.Stage, error) { return f.Casting(grid, mfg.CastingSetup{Axis: axis, DraftDeg: 3}) },
			"column tie": func() (mfg.Stage, error) { return f.ColumnTie(grid, axis) },
		}
	}
	for name, make := range build(true) {
		if stage, err := make(); err != nil || stage == nil {
			t.Fatalf("%s: stage=%v err=%v (expected a stage)", name, stage, err)
		}
	}
	for name, make := range build(false) {
		if stage, err := make(); err == nil || stage != nil {
			t.Fatalf("%s with invalid input: stage=%v err=%v (expected nil and an error)", name, stage, err)
		}
	}
}
