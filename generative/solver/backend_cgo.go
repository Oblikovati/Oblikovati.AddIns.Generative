// SPDX-License-Identifier: Apache-2.0

//go:build cgo && !js

package solver

import (
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/mfg"
	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
	"oblikovati.org/generative/gpu"
)

func defaultGPUProvider() Provider {
	return openDefaultVulkanBackend
}

type vulkanBackend struct {
	dev *gpu.Device
}

func openDefaultVulkanBackend() (Backend, error) {
	dev, err := gpu.NewDevice(false)
	if err != nil {
		return nil, err
	}
	return &vulkanBackend{dev: dev}, nil
}

func (v *vulkanBackend) Info() BackendInfo {
	return BackendInfo{
		Kind:       KindVulkan13,
		DeviceName: v.dev.Info().Name,
	}
}

func (v *vulkanBackend) IsHardwareGPU() bool {
	return v.dev.IsHardwareGPU()
}

func (v *vulkanBackend) Voxelize(in voxel.DomainInput) (*voxel.BrickGrid, error) {
	return v.dev.VoxelizeDomain(in)
}

func (v *vulkanBackend) SolveElasticity(grid *voxel.BrickGrid, k0 cpu.Stiffness24, elemModuliMPa []float64, cset *bc.ConstraintSet, rhs []float64, cfg cpu.SolveConfig) ([]float64, cpu.SolveStats, error) {
	return v.dev.SolveElasticityMGCG(grid, k0, elemModuliMPa, cset, rhs, cfg)
}

func (v *vulkanBackend) RunSIMP(grid *voxel.BrickGrid, loadCases []*bc.AssembledLoadCase, cfg cpu.SIMPConfig) (*cpu.SIMPResult, error) {
	return v.dev.RunSIMPGPU(grid, loadCases, cfg)
}

func (v *vulkanBackend) Close() error {
	return v.dev.Close()
}

func (v *vulkanBackend) ConfigureOptimize(grid *voxel.BrickGrid, cfg opt.OptimizeConfig) (opt.OptimizeConfig, error) {
	return v.dev.ConfigureOptimize(grid, cfg)
}

func (v *vulkanBackend) ConfigureLevelSet(cfg opt.LevelSetConfig) opt.LevelSetConfig {
	cfg.Kernel = v.dev.NewLevelSetKernel
	return cfg
}

func (v *vulkanBackend) ConfigureStability(cfg StabilityConfig) StabilityConfig {
	return WithVulkanStability(cfg, v.dev)
}

func (v *vulkanBackend) Stages() mfg.StageFactory { return gpu.Stages{Dev: v.dev} }
