// SPDX-License-Identifier: Apache-2.0

package gpu

import (
	"fmt"

	"oblikovati.org/generative/generative/mfg"
	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/voxel"
)

// LengthScaleStage is the Vulkan version of mfg.LengthScaleStage. It runs the conic
// filter and Heaviside shaders once per threshold (#14).
type LengthScaleStage struct {
	passes []opt.DensityProjector
	etas   []float64
}

var _ mfg.Stage = (*LengthScaleStage)(nil)

// NewLengthScaleStage enforces a minimum member and gap thickness on the device.
//
//	stage, err := dev.NewLengthScaleStage(grid, 3.0, mfg.OpenCloseEtas)
func (d *Device) NewLengthScaleStage(grid *voxel.BrickGrid, minThicknessMM float64, etas []float64) (*LengthScaleStage, error) {
	if grid == nil || minThicknessMM <= 0 || len(etas) == 0 {
		return nil, fmt.Errorf("gpu: NewLengthScaleStage got grid=%v thickness=%g mm thresholds=%v (expected a grid, thickness > 0, >= 1 threshold)", grid != nil, minThicknessMM, etas)
	}
	s := &LengthScaleStage{etas: etas}
	for range etas {
		pass, err := d.newGPUConicHeavisideProjector(grid, mfg.FilterRadiusForThickness(minThicknessMM))
		if err != nil {
			return nil, err
		}
		s.passes = append(s.passes, pass)
	}
	return s, nil
}

// Forward applies the filter and threshold sequence.
//
//	rho, err := stage.Forward(design, 8)
func (s *LengthScaleStage) Forward(in []float64, beta float64) ([]float64, error) {
	rho := in
	for i, pass := range s.passes {
		_, next, err := pass.Forward(rho, beta, s.etas[i])
		if err != nil {
			return nil, err
		}
		rho = next
	}
	return rho, nil
}

// Backward applies the transposed sequence. Frozen elements get a zero gradient.
//
//	dJdx, err := stage.Backward(dJdRho)
func (s *LengthScaleStage) Backward(grad []float64) ([]float64, error) {
	for i := len(s.passes) - 1; i >= 0; i-- {
		next, err := s.passes[i].Backward(grad, 0, 0)
		if err != nil {
			return nil, err
		}
		grad = next
	}
	return grad, nil
}

// Close releases nothing: the filter allocates its buffers per call.
//
//	err := stage.Close()
func (s *LengthScaleStage) Close() error { return nil }
