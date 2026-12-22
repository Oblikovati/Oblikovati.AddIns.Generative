// SPDX-License-Identifier: Apache-2.0

package gpu

import (
	"oblikovati.org/generative/generative/mfg"
	"oblikovati.org/generative/generative/voxel"
)

// ColumnTieStage is the Vulkan version of mfg.ColumnTieStage (#15).
type ColumnTieStage struct {
	dev     *Device
	pipe    PipelineHandle
	handles []BufferHandle
	columns *mfg.CutColumns
}

var _ mfg.Stage = (*ColumnTieStage)(nil)

// NewColumnTieStage ties the density along the cutting axis on the device.
//
//	stage, err := dev.NewColumnTieStage(grid, 2)
func (d *Device) NewColumnTieStage(grid *voxel.BrickGrid, axis int) (*ColumnTieStage, error) {
	columns, err := mfg.NewCutColumns(grid, axis)
	if err != nil {
		return nil, err
	}
	pipe, err := d.cachedPipeline("mfg_cutting2d", 7, 12, mfgCutting2DSpv)
	if err != nil {
		return nil, err
	}
	n, m := 4*len(columns.ColumnOf), 4*len(columns.Members)
	hs, err := d.allocBatchSizes([]int{m + 4, n, m, n, n, m, n})
	if err != nil {
		return nil, err
	}
	s := &ColumnTieStage{dev: d, pipe: pipe, handles: hs, columns: columns}
	if err := s.uploadTables(); err != nil {
		_ = s.Close()
		return nil, err
	}
	return s, nil
}

// uploadTables sorts the elements by column, so each column is a contiguous range.
func (s *ColumnTieStage) uploadTables() error {
	c := s.columns
	start, rules := make([]uint32, len(c.Members)+1), make([]uint32, len(c.Members))
	for p, n := range c.Members {
		start[p+1], rules[p] = start[p]+uint32(n), uint32(c.Rules[p])
	}
	next := append([]uint32(nil), start...)
	members, columnOf := make([]uint32, len(c.ColumnOf)), make([]uint32, len(c.ColumnOf))
	for e, p := range c.ColumnOf {
		members[next[p]], columnOf[e] = uint32(e), uint32(p)
		next[p]++
	}
	for i, table := range [][]uint32{start, members, rules, columnOf} {
		if err := s.dev.UploadUint32(s.handles[i], table); err != nil {
			return err
		}
	}
	return nil
}

// Forward returns the column means.
//
//	profile, err := stage.Forward(rho, 0)
func (s *ColumnTieStage) Forward(in []float64, _ float64) ([]float64, error) {
	return s.columnMeans(in, 1, 1)
}

// Backward applies the adjoint.
//
//	dJdRho, err := stage.Backward(dJdProfile)
func (s *ColumnTieStage) Backward(grad []float64) ([]float64, error) {
	return s.columnMeans(grad, maxAbsSliceVal(grad), 0)
}

func (s *ColumnTieStage) columnMeans(in []float64, scale, solidValue float64) ([]float64, error) {
	if err := expectElements(len(in), len(s.columns.ColumnOf)); err != nil {
		return nil, err
	}
	scaled := make([]float32, len(in))
	for i, v := range in {
		scaled[i] = float32(v / scale)
	}
	if err := s.dev.UploadFloat32(s.handles[4], scaled); err != nil {
		return nil, err
	}
	ops := []DispatchOp{s.op(0, len(s.columns.Members), solidValue), s.op(1, len(in), solidValue)}
	if err := s.dev.SubmitBatch(ops, DefaultSliceDispatches); err != nil {
		return nil, err
	}
	return s.readScaled(scaled, scale)
}

func (s *ColumnTieStage) readScaled(tmp []float32, scale float64) ([]float64, error) {
	if err := s.dev.DownloadFloat32(s.handles[6], tmp); err != nil {
		return nil, err
	}
	out := f32SliceToF64(tmp)
	for i := range out {
		out[i] *= scale
	}
	return out, nil
}

func (s *ColumnTieStage) op(mode, count int, solidValue float64) DispatchOp {
	return DispatchOp{Pipeline: s.pipe, Buffers: s.handles, PushConstants: pushWords([]int{count, mode}, solidValue), GroupX: groupsOf64(count), GroupY: 1, GroupZ: 1}
}

// Close returns the buffers of the stage to the device.
//
//	err := stage.Close()
func (s *ColumnTieStage) Close() error {
	s.dev.freeHandles(s.handles)
	s.handles = nil
	s.dev.TrimIdleBuffers()
	return nil
}
