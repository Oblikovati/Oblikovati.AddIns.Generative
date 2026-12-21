// SPDX-License-Identifier: Apache-2.0

package gpu

import (
	"encoding/binary"
	"fmt"
	"math"

	"oblikovati.org/generative/generative/voxel"
)

// latticeStage holds what every manufacturing stage on a dense lattice shares: the device
// buffers and the transfer between element values and cell values (#14, #15).
type latticeStage struct {
	dev        *Device
	lat        *voxel.DenseLattice
	handles    []BufferHandle
	cells      []float32
	linearized bool
}

// newLatticeStage allocates one buffer per entry of floatsPerCell.
func newLatticeStage(dev *Device, lat *voxel.DenseLattice, floatsPerCell []int) (*latticeStage, error) {
	sizes := make([]int, len(floatsPerCell))
	for i, n := range floatsPerCell {
		sizes[i] = 4 * n * lat.CellCount()
	}
	hs, err := dev.allocBatchSizes(sizes)
	if err != nil {
		return nil, err
	}
	return &latticeStage{dev: dev, lat: lat, handles: hs, cells: make([]float32, lat.CellCount())}, nil
}

// uploadClasses writes 0 for empty cells, 1 for Preserve, and 2 for design cells.
func (s *latticeStage) uploadClasses(buf BufferHandle) error {
	class := make([]uint32, len(s.lat.ElemOf))
	for c, e := range s.lat.ElemOf {
		switch {
		case e < 0:
		case s.lat.Flags[c] == voxel.FlagPreserve:
			class[c] = 1
		default:
			class[c] = 2
		}
	}
	return s.dev.UploadUint32(buf, class)
}

func (s *latticeStage) uploadElements(buf BufferHandle, elem []float64, scale float64) error {
	if err := expectElements(len(elem), len(s.lat.CellOf)); err != nil {
		return err
	}
	clear(s.cells)
	for e, c := range s.lat.CellOf {
		s.cells[c] = float32(elem[e] * scale)
	}
	return s.dev.UploadFloat32(buf, s.cells)
}

func (s *latticeStage) downloadElements(buf BufferHandle, scale float64) ([]float64, error) {
	if err := s.dev.DownloadFloat32(buf, s.cells); err != nil {
		return nil, err
	}
	out := make([]float64, len(s.lat.CellOf))
	for e, c := range s.lat.CellOf {
		out[e] = float64(s.cells[c]) * scale
	}
	return out, nil
}

// runForward uploads elem, runs ops, and reads the result.
func (s *latticeStage) runForward(elem []float64, in, out BufferHandle, ops []DispatchOp) ([]float64, error) {
	if err := s.uploadElements(in, elem, 1); err != nil {
		return nil, err
	}
	if err := s.dev.SubmitBatch(ops, DefaultSliceDispatches); err != nil {
		return nil, err
	}
	s.linearized = true
	return s.downloadElements(out, 1)
}

// runBackward scales the adjoint to unit size, because sensitivities can be far below the
// float32 range.
func (s *latticeStage) runBackward(grad []float64, in, out BufferHandle, ops []DispatchOp) ([]float64, error) {
	if !s.linearized {
		return nil, fmt.Errorf("gpu: manufacturing stage Backward before Forward (expected a linearization)")
	}
	peak := maxAbsSliceVal(grad)
	if err := s.uploadElements(in, grad, 1/peak); err != nil {
		return nil, err
	}
	if err := s.dev.SubmitBatch(ops, DefaultSliceDispatches); err != nil {
		return nil, err
	}
	return s.downloadElements(out, peak)
}

// Close returns the buffers of the stage to the device.
//
//	err := stage.Close()
func (s *latticeStage) Close() error {
	s.dev.freeHandles(s.handles)
	s.handles = nil
	s.dev.TrimIdleBuffers()
	return nil
}

// pushWords packs int, int32, and float64 values as consecutive 32-bit push constants.
func pushWords(ints []int, floats ...float64) []byte {
	pc := make([]byte, 0, 4*(len(ints)+len(floats)))
	for _, v := range ints {
		pc = binary.LittleEndian.AppendUint32(pc, uint32(int32(v)))
	}
	for _, v := range floats {
		pc = binary.LittleEndian.AppendUint32(pc, math.Float32bits(float32(v)))
	}
	return pc
}

func groupsOf64(n int) uint32 { return uint32((n + 63) / 64) }

func expectElements(got, want int) error {
	if got != want {
		return fmt.Errorf("gpu: manufacturing stage got %d values (expected %d elements)", got, want)
	}
	return nil
}

// appendOffsets packs cell offsets as ivec4.
func appendOffsets(dst []int32, offsets [][3]int) []int32 {
	for _, o := range offsets {
		dst = append(dst, int32(o[0]), int32(o[1]), int32(o[2]), 0)
	}
	return dst
}

// replaceBuffer gives slot a buffer of the exact size of a table and uploads the table.
func (s *latticeStage) replaceBuffer(slot int, table []int32) error {
	h, err := s.dev.AllocBuffer(4 * max(len(table), 4))
	if err != nil {
		return err
	}
	s.dev.freeHandles(s.handles[slot : slot+1])
	s.handles[slot] = h
	return s.dev.UploadInt32(h, table)
}
