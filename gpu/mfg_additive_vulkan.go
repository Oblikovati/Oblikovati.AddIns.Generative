// SPDX-License-Identifier: Apache-2.0

package gpu

import (
	"oblikovati.org/generative/generative/mfg"
	"oblikovati.org/generative/generative/voxel"
)

// AdditiveStage is the Vulkan version of mfg.AdditiveStage (#14).
type AdditiveStage struct {
	*latticeStage
	pipe  PipelineHandle
	setup mfg.AdditiveSetup
}

var _ mfg.Stage = (*AdditiveStage)(nil)

// NewAdditiveStage prepares the layer sweep on the device. Close releases its buffers.
//
//	stage, err := dev.NewAdditiveStage(grid, mfg.AdditiveSetup{Axis: 2, Sign: 1, OverhangDeg: 45})
func (d *Device) NewAdditiveStage(grid *voxel.BrickGrid, setup mfg.AdditiveSetup) (*AdditiveStage, error) {
	if err := setup.Validate(); err != nil {
		return nil, err
	}
	pipe, err := d.cachedPipeline("mfg_additive", 7, 36, mfgAdditiveSpv)
	if err != nil {
		return nil, err
	}
	lat, err := voxel.BuildDenseLattice(grid, 0)
	if err != nil {
		return nil, err
	}
	base, err := newLatticeStage(d, lat, []int{1, 1, 1, 4, 1, 1, 1})
	if err != nil {
		return nil, err
	}
	return &AdditiveStage{latticeStage: base, pipe: pipe, setup: setup}, base.uploadClasses(base.handles[0])
}

// layerOp processes one layer; upper is the higher layer of the pair that it couples.
func (s *AdditiveStage) layerOp(mode, layer, upper int) DispatchOp {
	d, a := s.lat.Dims, s.setup.Axis
	radius := mfg.LayerRadius(upper, s.setup.Spread())
	pc := pushWords([]int{d[0], d[1], d[2], mode, a, s.setup.Sign, layer, radius}, mfg.SupportRatio(radius))
	return DispatchOp{Pipeline: s.pipe, Buffers: s.handles, PushConstants: pc, GroupX: groupsOf64(d[(a+1)%3] * d[(a+2)%3]), GroupY: 1, GroupZ: 1}
}

// Forward returns the printable density.
//
//	printed, err := stage.Forward(rho, 0)
func (s *AdditiveStage) Forward(in []float64, _ float64) ([]float64, error) {
	var ops []DispatchOp
	for k := range s.lat.Dims[s.setup.Axis] {
		ops = append(ops, s.layerOp(0, k, k))
	}
	return s.runForward(in, s.handles[1], s.handles[2], ops)
}

// Backward applies the reverse layer sweep.
//
//	dJdRho, err := stage.Backward(dJdPrinted)
func (s *AdditiveStage) Backward(grad []float64) ([]float64, error) {
	var ops []DispatchOp
	for k := s.lat.Dims[s.setup.Axis] - 1; k >= 0; k-- {
		ops = append(ops, s.layerOp(1, k, k+1))
	}
	return s.runBackward(grad, s.handles[1], s.handles[6], ops)
}
