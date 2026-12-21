// SPDX-License-Identifier: Apache-2.0

// Package solver defines the CGO_ENABLED=0 elasticity and SIMP solver Backend
// contract with automatic runtime selection (Vulkan 1.3 GPU when available,
// graceful fallback with diagnostic to the pure-Go float64 CPU backend; #6).
package solver

import "fmt"

// BackendKind identifies whether a Backend runs on Vulkan 1.3 GPU or pure-Go CPU.
type BackendKind string

const (
	// KindVulkan13 runs compute kernels on an isolated Vulkan 1.3 device.
	KindVulkan13 BackendKind = "vulkan-1.3"
	// KindCPUFloat64 runs deterministic float64 matrix-free kernels in pure Go.
	KindCPUFloat64 BackendKind = "cpu-float64"
)

// BackendInfo describes the selected compute backend and any fallback diagnostic.
type BackendInfo struct {
	Kind           BackendKind `json:"kind"`
	DeviceName     string      `json:"deviceName"`
	FallbackReason string      `json:"fallbackReason,omitempty"`
}

// Backend is the CGO_ENABLED=0 compute backend abstraction shared by the engine,
// live 3D Previewer, and solver pipelines (#6).
type Backend interface {
	Info() BackendInfo
	Close() error
}

// Provider attempts to open a hardware/software compute Backend (e.g. Vulkan 1.3).
type Provider func() (Backend, error)

var gpuProvider Provider

// RegisterGPUProvider wires the cgo Vulkan 1.3 Backend constructor at init time
// when built with CGO_ENABLED=1.
//
//	solver.RegisterGPUProvider(openVulkanBackend)
func RegisterGPUProvider(p Provider) {
	gpuProvider = p
}

// SelectBackend opens the preferred Vulkan 1.3 GPU backend when available and
// falls back cleanly to a pure-Go CPU backend with an explicit diagnostic reason
// when CGO is disabled or no Vulkan 1.3 compute device is present (#6).
//
//	backend := solver.SelectBackend(nil)
func SelectBackend(customGPU Provider) Backend {
	prov := customGPU
	if prov == nil {
		prov = gpuProvider
	}
	if prov == nil {
		return &cpuFallbackBackend{reason: "Vulkan cgo provider disabled (CGO_ENABLED=0 or js/wasm build)"}
	}
	b, err := prov()
	if err != nil {
		return &cpuFallbackBackend{reason: fmt.Sprintf("Vulkan 1.3 unavailable: %v", err)}
	}
	return b
}

type cpuFallbackBackend struct {
	reason string
}

func (c *cpuFallbackBackend) Info() BackendInfo {
	return BackendInfo{
		Kind:           KindCPUFloat64,
		DeviceName:     "Pure-Go float64 CPU Backend",
		FallbackReason: c.reason,
	}
}

func (c *cpuFallbackBackend) Close() error { return nil }
