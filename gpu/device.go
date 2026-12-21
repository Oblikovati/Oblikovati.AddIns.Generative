// SPDX-License-Identifier: Apache-2.0

package gpu

/*
#cgo linux pkg-config: vulkan
#cgo darwin pkg-config: vulkan
#cgo windows LDFLAGS: -lvulkan-1
#include "vk_backend.h"
#include <stdlib.h>
#include <string.h>
*/
import "C"

import (
	"encoding/binary"
	"fmt"
	"math"
	"sync"
	"unsafe"
)

// DefaultSliceDispatches caps dispatches per Vulkan command-buffer submission so
// single queue submissions stay well below the <50 ms OS WDDM/DRM watchdog TDR window.
const DefaultSliceDispatches = 32

// DeviceInfo reports the discovered Vulkan 1.3 physical device properties.
type DeviceInfo struct {
	Name                  string
	DeviceType            uint32
	APIVersion            uint32
	SubgroupSize          uint32
	HasSubgroupArithmetic bool
	HasValidationLayer    bool
}

// BufferHandle identifies an allocated device-local SSBO inside a Device pool.
type BufferHandle int32

// PipelineHandle identifies a compiled compute pipeline on a Device.
type PipelineHandle int32

// DispatchOp describes one compute shader dispatch within a synchronized batch.
type DispatchOp struct {
	Pipeline      PipelineHandle
	Buffers       []BufferHandle
	PushConstants []byte
	GroupX        uint32
	GroupY        uint32
	GroupZ        uint32
}

type solverPipelines struct {
	ready        bool
	matvec       PipelineHandle
	smooth       PipelineHandle
	restrict     PipelineHandle
	prolong      PipelineHandle
	cgAxpyDot    PipelineHandle
	sensitivity  PipelineHandle
	filter3D     PipelineHandle
	heaviside    PipelineHandle
	remoteCouple PipelineHandle
}

// Device owns an isolated Vulkan 1.3 compute instance, logical device, SSBO pool,
// and 4-slot fence-synchronized staging upload/readback ring buffer (#6).
type Device struct {
	mu           sync.Mutex
	pipeMu       sync.Mutex
	raw          *C.VkGenDevice
	info         DeviceInfo
	smokePipe    PipelineHandle
	hasSmokePipe bool
	voxPipe      PipelineHandle
	hasVoxPipe   bool
	pipes        solverPipelines
}

// NewDevice initializes an isolated Vulkan 1.3 compute device ranked by
// DISCRETE_GPU > INTEGRATED_GPU > VIRTUAL_GPU > CPU.
//
//	dev, err := gpu.NewDevice(false)
func NewDevice(enableValidation bool) (*Device, error) {
	var valFlag C.int32_t
	if enableValidation {
		valFlag = 1
	}
	var cInfo C.VkGenDeviceInfo
	var cErr *C.char
	raw := C.vkgen_create(valFlag, &cInfo, &cErr)
	if raw == nil {
		return nil, wrapVkErr("create Vulkan 1.3 compute device", cErr)
	}
	info := DeviceInfo{
		Name:                  C.GoString(&cInfo.deviceName[0]),
		DeviceType:            uint32(cInfo.deviceType),
		APIVersion:            uint32(cInfo.apiVersion),
		SubgroupSize:          uint32(cInfo.subgroupSize),
		HasSubgroupArithmetic: cInfo.hasSubgroupArithmetic != 0,
		HasValidationLayer:    cInfo.hasValidationLayer != 0,
	}
	return &Device{raw: raw, info: info}, nil
}

// Info returns the physical device metadata captured during initialization.
//
//	info := dev.Info()
func (d *Device) Info() DeviceInfo {
	return d.info
}

// IsHardwareGPU reports whether the selected Vulkan device is a discrete or integrated hardware GPU.
//
//	hw := dev.IsHardwareGPU()
func (d *Device) IsHardwareGPU() bool {
	return d.info.DeviceType == 1 || d.info.DeviceType == 2
}

// ValidationErrors returns the count of Khronos validation warnings or errors recorded.
//
//	n := dev.ValidationErrors()
func (d *Device) ValidationErrors() int {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.raw == nil {
		return 0
	}
	return int(C.vkgen_validation_errors(d.raw))
}

// Close waits for the compute queue and destroys all Vulkan resources cleanly.
//
//	err := dev.Close()
func (d *Device) Close() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.raw != nil {
		C.vkgen_destroy(d.raw)
		d.raw = nil
	}
	return nil
}

// AllocBuffer reserves a device-local SSBO of at least byteSize bytes from the pool.
//
//	buf, err := dev.AllocBuffer(4096)
func (d *Device) AllocBuffer(byteSize int) (BufferHandle, error) {
	if byteSize < 0 {
		return -1, fmt.Errorf("gpu: AllocBuffer got negative size %d (expected >= 0)", byteSize)
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.raw == nil {
		return -1, fmt.Errorf("gpu: AllocBuffer(size=%d) on closed Device (expected open *gpu.Device)", byteSize)
	}
	var cErr *C.char
	id := C.vkgen_alloc_buffer(d.raw, C.uint64_t(byteSize), &cErr)
	if id < 0 {
		return -1, wrapVkErr("alloc SSBO", cErr)
	}
	return BufferHandle(id), nil
}

// FreeBuffer returns a device-local SSBO to the Device pool for reuse.
//
//	err := dev.FreeBuffer(buf)
func (d *Device) FreeBuffer(buf BufferHandle) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.raw == nil {
		return nil
	}
	var cErr *C.char
	if C.vkgen_free_buffer(d.raw, C.int32_t(buf), &cErr) != 0 {
		return wrapVkErr("free SSBO", cErr)
	}
	return nil
}

// ZeroBuffer fills [0, byteSize) of buf with zeros on the GPU.
//
//	err := dev.ZeroBuffer(buf, 1024)
func (d *Device) ZeroBuffer(buf BufferHandle, byteSize int) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.raw == nil {
		return fmt.Errorf("gpu: ZeroBuffer(buf=%d, size=%d) on closed Device (expected open *gpu.Device)", buf, byteSize)
	}
	var cErr *C.char
	if C.vkgen_zero_buffer(d.raw, C.int32_t(buf), C.uint64_t(max(byteSize, 0)), &cErr) != 0 {
		return wrapVkErr("zero SSBO", cErr)
	}
	return nil
}

// UploadBytes copies raw bytes from host memory into device-local SSBO buf.
//
//	err := dev.UploadBytes(buf, payload)
func (d *Device) UploadBytes(buf BufferHandle, src []byte) error {
	if len(src) == 0 {
		return nil
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.raw == nil {
		return fmt.Errorf("gpu: UploadBytes(buf=%d, len=%d) on closed Device (expected open *gpu.Device)", buf, len(src))
	}
	var cErr *C.char
	rc := C.vkgen_upload(d.raw, C.int32_t(buf), unsafe.Pointer(&src[0]), C.uint64_t(len(src)), &cErr)
	if rc != 0 {
		return wrapVkErr("upload SSBO", cErr)
	}
	return nil
}

// DownloadBytes copies raw bytes from device-local SSBO buf into dst.
//
//	err := dev.DownloadBytes(buf, dst)
func (d *Device) DownloadBytes(buf BufferHandle, dst []byte) error {
	if len(dst) == 0 {
		return nil
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.raw == nil {
		return fmt.Errorf("gpu: DownloadBytes(buf=%d, len=%d) on closed Device (expected open *gpu.Device)", buf, len(dst))
	}
	var cErr *C.char
	rc := C.vkgen_download(d.raw, C.int32_t(buf), unsafe.Pointer(&dst[0]), C.uint64_t(len(dst)), &cErr)
	if rc != 0 {
		return wrapVkErr("download SSBO", cErr)
	}
	return nil
}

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

// CreatePipeline compiles embedded SPIR-V bytes into a compute pipeline.
//
//	pipe, err := dev.CreatePipeline(4, 8, spvBytes)
func (d *Device) CreatePipeline(bindingCount, pushBytes int, spv []byte) (PipelineHandle, error) {
	if len(spv) == 0 || len(spv)%4 != 0 {
		return -1, fmt.Errorf("gpu: invalid SPIR-V byte length %d (expected positive multiple of 4)", len(spv))
	}
	if pushBytes < 0 || pushBytes > int(C.OBK_VK_MAX_PUSH_BYTES) {
		return -1, fmt.Errorf("gpu: invalid pushConstantBytes %d (expected 0..%d)", pushBytes, int(C.OBK_VK_MAX_PUSH_BYTES))
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.raw == nil {
		return -1, fmt.Errorf("gpu: CreatePipeline(bindings=%d, pushBytes=%d) on closed Device (expected open *gpu.Device)", bindingCount, pushBytes)
	}
	var cErr *C.char
	id := C.vkgen_create_pipeline(
		d.raw,
		C.uint32_t(bindingCount),
		C.uint32_t(pushBytes),
		(*C.uint32_t)(unsafe.Pointer(&spv[0])),
		C.size_t(len(spv)/4),
		&cErr,
	)
	if id < 0 {
		return -1, wrapVkErr("create compute pipeline", cErr)
	}
	return PipelineHandle(id), nil
}

// SubmitBatch dispatches ops with VkMemoryBarrier2 synchronization, time-slicing
// command buffer submissions into maxOpsPerSlice chunks (<50 ms TDR budget).
//
//	err := dev.SubmitBatch(ops, gpu.DefaultSliceDispatches)
func (d *Device) SubmitBatch(ops []DispatchOp, maxOpsPerSlice int) error {
	if len(ops) == 0 {
		return nil
	}
	cOps := make([]C.VkGenDispatchOp, len(ops))
	for i, op := range ops {
		if len(op.Buffers) > int(C.OBK_VK_MAX_BINDINGS) {
			return fmt.Errorf("gpu: op %d has %d bindings (expected <= %d)", i, len(op.Buffers), int(C.OBK_VK_MAX_BINDINGS))
		}
		if len(op.PushConstants) > int(C.OBK_VK_MAX_PUSH_BYTES) {
			return fmt.Errorf("gpu: op %d push constants %d bytes (expected <= %d)", i, len(op.PushConstants), int(C.OBK_VK_MAX_PUSH_BYTES))
		}
		cOps[i].pipelineId = C.int32_t(op.Pipeline)
		cOps[i].bindingCount = C.int32_t(len(op.Buffers))
		for b, h := range op.Buffers {
			cOps[i].bufferIds[b] = C.int32_t(h)
		}
		cOps[i].pushBytes = C.uint32_t(len(op.PushConstants))
		for k, v := range op.PushConstants {
			cOps[i].pushConstants[k] = C.uint8_t(v)
		}
		cOps[i].groupX = C.uint32_t(max(op.GroupX, 1))
		cOps[i].groupY = C.uint32_t(max(op.GroupY, 1))
		cOps[i].groupZ = C.uint32_t(max(op.GroupZ, 1))
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.raw == nil {
		return fmt.Errorf("gpu: SubmitBatch(ops=%d) on closed Device (expected open *gpu.Device)", len(ops))
	}
	var cErr *C.char
	rc := C.vkgen_submit_batch(d.raw, &cOps[0], C.int32_t(len(cOps)), C.int32_t(maxOpsPerSlice), &cErr)
	if rc != 0 {
		return wrapVkErr("submit compute batch", cErr)
	}
	return nil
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
	n := len(a)
	groups := uint32((n + 63) / 64)
	bufA, err := d.AllocBuffer(n * 4)
	if err != nil {
		return nil, 0, err
	}
	defer func() { _ = d.FreeBuffer(bufA) }()
	bufB, err := d.AllocBuffer(n * 4)
	if err != nil {
		return nil, 0, err
	}
	defer func() { _ = d.FreeBuffer(bufB) }()
	bufC, err := d.AllocBuffer(n * 4)
	if err != nil {
		return nil, 0, err
	}
	defer func() { _ = d.FreeBuffer(bufC) }()
	bufPart, err := d.AllocBuffer(int(groups) * 4)
	if err != nil {
		return nil, 0, err
	}
	defer func() { _ = d.FreeBuffer(bufPart) }()

	if err := d.UploadFloat32(bufA, a); err != nil {
		return nil, 0, err
	}
	if err := d.UploadFloat32(bufB, b); err != nil {
		return nil, 0, err
	}
	var pc [8]byte
	binary.LittleEndian.PutUint32(pc[0:4], uint32(n))
	binary.LittleEndian.PutUint32(pc[4:8], math.Float32bits(alpha))
	op := DispatchOp{
		Pipeline:      pipe,
		Buffers:       []BufferHandle{bufA, bufB, bufC, bufPart},
		PushConstants: pc[:],
		GroupX:        groups,
		GroupY:        1,
		GroupZ:        1,
	}
	if err := d.SubmitBatch([]DispatchOp{op}, DefaultSliceDispatches); err != nil {
		return nil, 0, err
	}
	out := make([]float32, n)
	partials := make([]float32, groups)
	if err := d.DownloadFloat32(bufC, out); err != nil {
		return nil, 0, err
	}
	if err := d.DownloadFloat32(bufPart, partials); err != nil {
		return nil, 0, err
	}
	var sum float64
	for _, p := range partials {
		sum += float64(p)
	}
	return out, sum, nil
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

func wrapVkErr(action string, cErr *C.char) error {
	if cErr == nil {
		return fmt.Errorf("gpu: %s failed (expected VK_SUCCESS)", action)
	}
	msg := C.GoString(cErr)
	C.vkgen_free_error(cErr)
	return fmt.Errorf("gpu: %s: %s", action, msg)
}
