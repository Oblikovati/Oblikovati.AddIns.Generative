// SPDX-License-Identifier: Apache-2.0

package mfg

import (
	"fmt"

	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

// slabRatio is d/R for a slab of thickness d whose filtered density reaches exactly
// ErodeEta at its mid plane, for the 3D conic filter of radius R: with s = d/(2R) the
// mid-plane value is 2s - 2s^3 + s^4, and it equals 0.75 at s = 0.4425.
const slabRatio = 0.885

const (
	// ErodeEta and DilateEta are the thresholds of the double-Heaviside morphology.
	ErodeEta  = 0.75
	DilateEta = 0.25
)

// OpenCloseEtas removes members, then gaps, thinner than the length scale.
var OpenCloseEtas = []float64{ErodeEta, DilateEta, DilateEta, ErodeEta}

// FilterRadiusForThickness returns the conic radius for a minimum member thickness.
//
//	r := mfg.FilterRadiusForThickness(3.0) // 3.39 mm
func FilterRadiusForThickness(minThicknessMM float64) float64 { return minThicknessMM / slabRatio }

// LengthScaleStage applies conic filtering plus Heaviside projection once per threshold.
type LengthScaleStage struct {
	flt    *cpu.ConicFilter
	etas   []float64
	frozen []bool
	slopes [][]float64
}

// NewLengthScaleStage enforces a minimum member and gap thickness (#14).
//
//	stage, err := mfg.NewLengthScaleStage(grid, 3.0, mfg.OpenCloseEtas)
func NewLengthScaleStage(grid *voxel.BrickGrid, minThicknessMM float64, etas []float64) (*LengthScaleStage, error) {
	if grid == nil || minThicknessMM <= 0 || len(etas) == 0 {
		return nil, fmt.Errorf("mfg: NewLengthScaleStage got grid=%v thickness=%g mm thresholds=%v (expected a grid, thickness > 0, >= 1 threshold)", grid != nil, minThicknessMM, etas)
	}
	return &LengthScaleStage{
		flt: cpu.BuildConicFilter(grid, FilterRadiusForThickness(minThicknessMM)), etas: etas,
		frozen: cpu.ActivePreserveFlags(grid), slopes: make([][]float64, len(etas)),
	}, nil
}

// Forward applies the filter and threshold sequence.
//
//	rho, err := stage.Forward(design, 8)
func (s *LengthScaleStage) Forward(in []float64, beta float64) ([]float64, error) {
	if len(in) != len(s.frozen) {
		return nil, fmt.Errorf("mfg: LengthScaleStage.Forward got %d values (expected %d elements)", len(in), len(s.frozen))
	}
	rho := in
	for pass, eta := range s.etas {
		next, slope := make([]float64, len(in)), make([]float64, len(in))
		s.flt.Forward(rho, next)
		for i, frozen := range s.frozen {
			if frozen {
				next[i] = 1
				continue
			}
			next[i], slope[i] = cpu.HeavisideProject(next[i], beta, eta)
		}
		rho, s.slopes[pass] = next, slope
	}
	return rho, nil
}

// Backward applies the transposed sequence.
//
//	dJdx, err := stage.Backward(dJdRho)
func (s *LengthScaleStage) Backward(grad []float64) ([]float64, error) {
	if s.slopes[0] == nil || len(grad) != len(s.frozen) {
		return nil, fmt.Errorf("mfg: LengthScaleStage.Backward got %d values, linearized=%v (expected %d after Forward)", len(grad), s.slopes[0] != nil, len(s.frozen))
	}
	for pass := len(s.etas) - 1; pass >= 0; pass-- {
		chain, next := make([]float64, len(grad)), make([]float64, len(grad))
		for i, g := range grad {
			chain[i] = g * s.slopes[pass][i]
		}
		s.flt.Adjoint(chain, next)
		grad = next
	}
	return grad, nil
}
