// SPDX-License-Identifier: Apache-2.0

// Package solver defines the CGO_ENABLED=0 voxelization, matrix-free H8 MGCG
// elasticity, and modified-SIMP topology optimization Backend contract with
// automatic runtime selection (Vulkan 1.3 GPU when available, graceful
// fallback with explicit diagnostic reason to pure-Go float64 CPU; #6, #9, #10).
package solver

import (
	"fmt"

	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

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
// live 3D Previewer, and solver pipelines (#6, #9, #10).
type Backend interface {
	Info() BackendInfo
	IsHardwareGPU() bool
	Voxelize(in voxel.DomainInput) (*voxel.BrickGrid, error)
	SolveElasticity(grid *voxel.BrickGrid, k0 cpu.Stiffness24, elemModuliMPa []float64, cset *bc.ConstraintSet, rhs []float64, cfg cpu.SolveConfig) ([]float64, cpu.SolveStats, error)
	RunSIMP(grid *voxel.BrickGrid, loadCases []*bc.AssembledLoadCase, cfg cpu.SIMPConfig) (*cpu.SIMPResult, error)
	Accelerator
	Close() error
}

// Provider attempts to open a hardware/software compute Backend (e.g. Vulkan 1.3).
type Provider func() (Backend, error)

// SelectBackend opens the preferred Vulkan 1.3 GPU backend when available (or
// customGPU when non-nil) and falls back cleanly to a pure-Go float64 CPU
// backend with an explicit diagnostic reason when CGO is disabled or no Vulkan
// 1.3 compute device is present (#6).
//
//	backend := solver.SelectBackend(nil)
func SelectBackend(customGPU Provider) Backend {
	prov := customGPU
	if prov == nil {
		prov = defaultGPUProvider()
	}
	if prov == nil {
		return NewCPUBackend("Vulkan cgo provider disabled (CGO_ENABLED=0 or js/wasm build)")
	}
	b, err := prov()
	if err != nil {
		return NewCPUBackend(fmt.Sprintf("Vulkan 1.3 unavailable: %v", err))
	}
	return b
}

// NewCPUBackend constructs the deterministic pure-Go float64 CPU Backend with an optional fallback reason.
//
//	cpuBackend := solver.NewCPUBackend("explicit CPU request")
func NewCPUBackend(reason string) Backend {
	return &cpuFallbackBackend{reason: reason}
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

func (c *cpuFallbackBackend) IsHardwareGPU() bool { return false }

func (c *cpuFallbackBackend) Voxelize(in voxel.DomainInput) (*voxel.BrickGrid, error) {
	return voxel.BuildBrickGridCPU(in)
}

func (c *cpuFallbackBackend) SolveElasticity(grid *voxel.BrickGrid, k0 cpu.Stiffness24, elemModuliMPa []float64, cset *bc.ConstraintSet, rhs []float64, cfg cpu.SolveConfig) ([]float64, cpu.SolveStats, error) {
	return cpu.SolveElasticity(grid, k0, elemModuliMPa, cset, rhs, cfg)
}

func (c *cpuFallbackBackend) RunSIMP(grid *voxel.BrickGrid, loadCases []*bc.AssembledLoadCase, cfg cpu.SIMPConfig) (*cpu.SIMPResult, error) {
	return cpu.RunSIMP(grid, loadCases, cfg)
}

func (c *cpuFallbackBackend) Close() error { return nil }
