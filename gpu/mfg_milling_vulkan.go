// SPDX-License-Identifier: Apache-2.0

package gpu

import (
	"oblikovati.org/generative/generative/mfg"
	"oblikovati.org/generative/generative/voxel"
)

// Modes of mfg_milling.comp.
const (
	millShadow = iota
	millTerrace
	millBlocked
	millCover
	millCombine
	millSeed
	millPullCover
	millPullBlocked
	millPullTerrace
	millPullShadow
)

// MillingStage is the Vulkan version of mfg.MillingStage (#15). Only the result of each
// direction is stored; Backward computes the other fields of a direction again, so the
// memory grows by one float per cell and direction.
type MillingStage struct {
	*latticeStage
	pipe   PipelineHandle
	paths  []mfg.CutterPath
	starts [][2]int // first tool and head offset of each path in the stencil buffer
	pad    int
}

var _ mfg.Stage = (*MillingStage)(nil)

// NewMillingStage prepares the accessibility filter on the device.
//
//	stage, err := dev.NewMillingStage(grid, mfg.MillingSetup{Directions: [][3]float64{{0, 0, 1}}, ToolDiameterMM: 4})
func (d *Device) NewMillingStage(grid *voxel.BrickGrid, setup mfg.MillingSetup) (*MillingStage, error) {
	if err := setup.Validate(); err != nil {
		return nil, err
	}
	pipe, err := d.cachedPipeline("mfg_milling", 15, 68, mfgMillingSpv)
	if err != nil {
		return nil, err
	}
	pad := setup.PaddingCells(grid.PitchMM)
	lat, err := voxel.BuildDenseLattice(grid, pad)
	if err != nil {
		return nil, err
	}
	s := &MillingStage{pipe: pipe, paths: setup.Paths(grid.PitchMM), pad: pad}
	return s, s.open(d, lat)
}

func (s *MillingStage) open(d *Device, lat *voxel.DenseLattice) (err error) {
	if s.latticeStage, err = newLatticeStage(d, lat, []int{1, 1, 1, 1, 1, len(s.paths), 1, 0, 4, 4, 4, 1, 1, 1, 1}); err != nil {
		return err
	}
	if err = s.uploadTables(); err != nil {
		_ = s.Close()
	}
	return err
}

func (s *MillingStage) uploadTables() error {
	var offsets []int32
	for _, p := range s.paths {
		s.starts = append(s.starts, [2]int{len(offsets) / 4, len(offsets)/4 + len(p.Tool)})
		offsets = appendOffsets(appendOffsets(offsets, p.Tool), p.Head)
	}
	if err := s.replaceBuffer(7, offsets); err != nil {
		return err
	}
	return s.uploadClasses(s.handles[0])
}

func (s *MillingStage) op(mode, path, layer int) DispatchOp {
	d, p, at := s.lat.Dims, s.paths[path], s.starts[path]
	count := s.lat.CellCount()
	if mode == millShadow || mode == millPullShadow {
		count /= d[p.Axis]
	}
	pc := pushWords([]int{
		d[0], d[1], d[2], mode, p.Axis, p.Sign, layer, path, len(s.paths),
		at[0], len(p.Tool), at[1], len(p.Head), p.TerraceCells, s.pad,
	}, p.Drift[0], p.Drift[1])
	return DispatchOp{Pipeline: s.pipe, Buffers: s.handles, PushConstants: pc, GroupX: groupsOf64(count), GroupY: 1, GroupZ: 1}
}

func (s *MillingStage) forwardOps(path int) []DispatchOp {
	var ops []DispatchOp
	for k := range s.lat.Dims[s.paths[path].Axis] {
		ops = append(ops, s.op(millShadow, path, k))
	}
	return append(ops, s.op(millTerrace, path, 0), s.op(millBlocked, path, 0), s.op(millCover, path, 0))
}

func (s *MillingStage) backwardOps(path int) []DispatchOp {
	ops := s.forwardOps(path)
	for mode := millSeed; mode <= millPullTerrace; mode++ {
		ops = append(ops, s.op(mode, path, 0))
	}
	for k := s.lat.Dims[s.paths[path].Axis] - 1; k >= 0; k-- {
		ops = append(ops, s.op(millPullShadow, path, k))
	}
	return ops
}

// Forward returns the density that the setups can mill.
//
//	milled, err := stage.Forward(rho, 0)
func (s *MillingStage) Forward(in []float64, _ float64) ([]float64, error) {
	var ops []DispatchOp
	for m := range s.paths {
		ops = append(ops, s.forwardOps(m)...)
	}
	return s.runForward(in, s.handles[1], s.handles[6], append(ops, s.op(millCombine, 0, 0)))
}

// Backward applies the exact adjoint, one direction after the other.
//
//	dJdRho, err := stage.Backward(dJdMilled)
func (s *MillingStage) Backward(grad []float64) ([]float64, error) {
	var ops []DispatchOp
	for m := range s.paths {
		ops = append(ops, s.backwardOps(m)...)
	}
	return s.runBackward(grad, s.handles[11], s.handles[14], ops)
}
