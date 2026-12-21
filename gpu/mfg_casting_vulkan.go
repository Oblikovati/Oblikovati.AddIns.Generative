// SPDX-License-Identifier: Apache-2.0

package gpu

import (
	"oblikovati.org/generative/generative/mfg"
	"oblikovati.org/generative/generative/voxel"
)

// Modes of mfg_casting.comp.
const (
	castSweep = iota
	castSelect
	castPull
	castProbe
)

// CastingStage is the Vulkan version of mfg.CastingStage (#15).
type CastingStage struct {
	*latticeStage
	pipe    PipelineHandle
	setup   mfg.CastingSetup
	parting []int
	beta    float64
}

var _ mfg.Stage = (*CastingStage)(nil)

func (d *Device) castingPipeline() (PipelineHandle, error) {
	return d.cachedPipeline("mfg_casting", 10, 36, mfgCastingSpv)
}

// NewCastingStage prepares the two draft sweeps on the device.
//
//	stage, err := dev.NewCastingStage(grid, mfg.CastingSetup{Axis: 2, DraftDeg: 3})
func (d *Device) NewCastingStage(grid *voxel.BrickGrid, setup mfg.CastingSetup) (*CastingStage, error) {
	if err := setup.Validate(); err != nil {
		return nil, err
	}
	pipe, err := d.castingPipeline()
	if err != nil {
		return nil, err
	}
	lat, err := voxel.BuildDenseLattice(grid, 0)
	if err != nil {
		return nil, err
	}
	base, err := newLatticeStage(d, lat, []int{1, 1, 2, 8, 1, 1, 1, 2, 1, 0})
	if err != nil {
		return nil, err
	}
	return &CastingStage{latticeStage: base, pipe: pipe, setup: setup}, base.uploadClasses(base.handles[0])
}

func (s *CastingStage) layerOp(mode, die, layer, inner int) DispatchOp {
	d, a := s.lat.Dims, s.setup.Axis
	pc := pushWords([]int{d[0], d[1], d[2], mode, a, die, layer, mfg.LayerRadius(inner, s.setup.Spread()), 0})
	return DispatchOp{Pipeline: s.pipe, Buffers: s.handles, PushConstants: pc, GroupX: groupsOf64(s.lat.CellCount() / d[a]), GroupY: 1, GroupZ: 1}
}

// Forward returns the castable density; see mfg.CastingStage for the parting surface.
//
//	cast, err := stage.Forward(rho, 8)
func (s *CastingStage) Forward(in []float64, beta float64) ([]float64, error) {
	if err := s.updateParting(in, beta); err != nil {
		return nil, err
	}
	var ops []DispatchOp
	for die := range 2 {
		for k := range s.lat.Dims[s.setup.Axis] {
			ops = append(ops, s.layerOp(castSweep, die, k, k))
		}
	}
	combine := s.layerOp(castSelect, 0, 0, 0)
	combine.GroupX = groupsOf64(s.lat.CellCount())
	return s.runForward(in, s.handles[1], s.handles[5], append(ops, combine))
}

func (s *CastingStage) updateParting(in []float64, beta float64) error {
	if err := expectElements(len(in), len(s.lat.CellOf)); err != nil {
		return err
	}
	if s.parting != nil && beta == s.beta {
		return nil
	}
	s.parting, s.beta = mfg.PartingLayers(s.lat, s.setup.Axis, s.lat.Scatter(in, 0)), beta
	layers := make([]int32, len(s.parting))
	for p, k := range s.parting {
		layers[p] = int32(k)
	}
	return s.dev.UploadInt32(s.handles[4], layers)
}

// Parting returns the first layer of the positive die for each column.
//
//	layers := stage.Parting()
func (s *CastingStage) Parting() []int { return append([]int(nil), s.parting...) }

// Backward applies the exact adjoint for the current parting surface.
//
//	dJdRho, err := stage.Backward(dJdCast)
func (s *CastingStage) Backward(grad []float64) ([]float64, error) {
	var ops []DispatchOp
	for die := range 2 {
		for k := s.lat.Dims[s.setup.Axis] - 1; k >= 0; k-- {
			ops = append(ops, s.layerOp(castPull, die, k, k+1))
		}
	}
	return s.runBackward(grad, s.handles[6], s.handles[8], ops)
}

// ThicknessProbe computes the probe-ball mean of mfg.MaxThicknessLimit on the device.
type ThicknessProbe struct {
	*latticeStage
	op DispatchOp
}

// NewThicknessProbe moves the convolution of limit to the device (#15).
//
//	probe, err := dev.NewThicknessProbe(limit)
//	limit.ProbeMean = probe.Mean
func (d *Device) NewThicknessProbe(limit *mfg.MaxThicknessLimit) (*ThicknessProbe, error) {
	pipe, err := d.castingPipeline()
	if err != nil {
		return nil, err
	}
	base, err := newLatticeStage(d, limit.Lat, []int{1, 1, 0, 0, 0, 1, 0, 0, 0, 0})
	if err != nil {
		return nil, err
	}
	p, dims := &ThicknessProbe{latticeStage: base}, limit.Lat.Dims
	if err := p.replaceBuffer(9, appendOffsets(nil, limit.Probe)); err != nil {
		_ = p.Close()
		return nil, err
	}
	pc := pushWords([]int{dims[0], dims[1], dims[2], castProbe, 0, 0, 0, 0, len(limit.Probe)})
	p.op = DispatchOp{Pipeline: pipe, Buffers: p.handles, PushConstants: pc, GroupX: groupsOf64(limit.Lat.CellCount()), GroupY: 1, GroupZ: 1}
	return p, p.uploadClasses(p.handles[0])
}

// Mean returns the part of the probe ball around each element that elem fills.
//
//	frac, err := probe.Mean(rho)
func (p *ThicknessProbe) Mean(elem []float64) ([]float64, error) {
	p.linearized = true // the operator is linear and symmetric
	return p.runBackward(elem, p.handles[1], p.handles[5], []DispatchOp{p.op})
}
