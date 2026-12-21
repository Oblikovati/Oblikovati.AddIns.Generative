// SPDX-License-Identifier: Apache-2.0

package gpu

import (
	"encoding/binary"
	"fmt"
	"math"
	"unsafe"
)

// UploadFloat32 uploads a float32 slice into device-local SSBO buf.
//
//	err := dev.UploadFloat32(buf, values)
func (d *Device) UploadFloat32(buf BufferHandle, src []float32) error {
	if len(src) == 0 {
		return nil
	}
	return d.UploadBytes(buf, unsafe.Slice((*byte)(unsafe.Pointer(&src[0])), len(src)*4))
}

// DownloadFloat32 reads len(dst) float32 values from device-local SSBO buf.
//
//	err := dev.DownloadFloat32(buf, out)
func (d *Device) DownloadFloat32(buf BufferHandle, dst []float32) error {
	if len(dst) == 0 {
		return nil
	}
	return d.DownloadBytes(buf, unsafe.Slice((*byte)(unsafe.Pointer(&dst[0])), len(dst)*4))
}

// UploadUint32 uploads a uint32 slice into device-local SSBO buf.
//
//	err := dev.UploadUint32(buf, words)
func (d *Device) UploadUint32(buf BufferHandle, src []uint32) error {
	if len(src) == 0 {
		return nil
	}
	return d.UploadBytes(buf, unsafe.Slice((*byte)(unsafe.Pointer(&src[0])), len(src)*4))
}

// DownloadUint32 reads len(dst) uint32 words from device-local SSBO buf.
//
//	err := dev.DownloadUint32(buf, words)
func (d *Device) DownloadUint32(buf BufferHandle, dst []uint32) error {
	if len(dst) == 0 {
		return nil
	}
	return d.DownloadBytes(buf, unsafe.Slice((*byte)(unsafe.Pointer(&dst[0])), len(dst)*4))
}

// UploadInt32 uploads an int32 slice into device-local SSBO buf.
//
//	err := dev.UploadInt32(buf, indices)
func (d *Device) UploadInt32(buf BufferHandle, src []int32) error {
	if len(src) == 0 {
		return nil
	}
	return d.UploadBytes(buf, unsafe.Slice((*byte)(unsafe.Pointer(&src[0])), len(src)*4))
}

// DownloadInt32 reads len(dst) int32 values from device-local SSBO buf.
//
//	err := dev.DownloadInt32(buf, indices)
func (d *Device) DownloadInt32(buf BufferHandle, dst []int32) error {
	if len(dst) == 0 {
		return nil
	}
	return d.DownloadBytes(buf, unsafe.Slice((*byte)(unsafe.Pointer(&dst[0])), len(dst)*4))
}

// RunSmokeSaxpyReduce executes the smoke_reduce.comp kernel: out[i] = alpha*a[i] + b[i]
// and returns both out and the float64-accumulated subgroup reduction sum (#6).
//
//	out, total, err := dev.RunSmokeSaxpyReduce(2.5, a, b)
func (d *Device) RunSmokeSaxpyReduce(alpha float32, a, b []float32) ([]float32, float64, error) {
	if len(a) != len(b) || len(a) == 0 {
		return nil, 0, fmt.Errorf("gpu: RunSmokeSaxpyReduce mismatched or empty slices (len(a)=%d len(b)=%d; expected equal > 0)", len(a), len(b))
	}
	pipe, err := d.ensureSmokePipeline()
	if err != nil {
		return nil, 0, err
	}
	return d.execSmokeSaxpyReduce(pipe, alpha, a, b)
}

func (d *Device) execSmokeSaxpyReduce(pipe PipelineHandle, alpha float32, a, b []float32) ([]float32, float64, error) {
	n := len(a)
	groups := uint32((n + 63) / 64)
	bufs, err := d.allocBatchSizes([]int{n * 4, n * 4, n * 4, int(groups) * 4})
	if err != nil {
		return nil, 0, err
	}
	defer d.freeHandles(bufs)
	if err := d.uploadSmokeInputs(bufs[0], bufs[1], a, b); err != nil {
		return nil, 0, err
	}
	if err := d.dispatchSmokeOp(pipe, bufs, n, groups, alpha); err != nil {
		return nil, 0, err
	}
	return d.readSmokeOutputs(bufs[2], bufs[3], n, int(groups))
}

func (d *Device) allocBatchSizes(sizes []int) ([]BufferHandle, error) {
	hs := make([]BufferHandle, 0, len(sizes))
	for _, sz := range sizes {
		h, err := d.AllocBuffer(max(sz, 16))
		if err != nil {
			d.freeHandles(hs)
			return nil, err
		}
		hs = append(hs, h)
	}
	return hs, nil
}

func (d *Device) uploadSmokeInputs(bufA, bufB BufferHandle, a, b []float32) error {
	if err := d.UploadFloat32(bufA, a); err != nil {
		return err
	}
	return d.UploadFloat32(bufB, b)
}

func (d *Device) dispatchSmokeOp(pipe PipelineHandle, bufs []BufferHandle, n int, groups uint32, alpha float32) error {
	var pc [8]byte
	binary.LittleEndian.PutUint32(pc[0:4], uint32(n))
	binary.LittleEndian.PutUint32(pc[4:8], math.Float32bits(alpha))
	op := DispatchOp{Pipeline: pipe, Buffers: bufs, PushConstants: pc[:], GroupX: groups, GroupY: 1, GroupZ: 1}
	return d.SubmitBatch([]DispatchOp{op}, DefaultSliceDispatches)
}

func (d *Device) readSmokeOutputs(bufOut, bufPart BufferHandle, n, groups int) ([]float32, float64, error) {
	out := make([]float32, n)
	if err := d.DownloadFloat32(bufOut, out); err != nil {
		return nil, 0, err
	}
	sum, err := d.readPartials64(bufPart, groups)
	return out, sum, err
}

func (d *Device) ensureSmokePipeline() (PipelineHandle, error) {
	d.pipeMu.Lock()
	defer d.pipeMu.Unlock()
	if d.hasSmokePipe {
		return d.smokePipe, nil
	}
	pipe, err := d.CreatePipeline(4, 8, smokeReduceSpv)
	if err != nil {
		return -1, err
	}
	d.smokePipe = pipe
	d.hasSmokePipe = true
	return pipe, nil
}
