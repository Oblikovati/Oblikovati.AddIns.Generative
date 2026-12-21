// SPDX-License-Identifier: Apache-2.0

//go:build cgo && !js

package preview

import (
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
	"oblikovati.org/generative/gpu"
)

func init() {
	RegisterAccelerator(openVulkanPreviewer)
}

type vulkanPreviewAccel struct {
	dev *gpu.Device
}

func openVulkanPreviewer() (Accelerator, func(), error) {
	dev, err := gpu.NewDevice(false)
	if err != nil {
		return nil, nil, err
	}
	return &vulkanPreviewAccel{dev: dev}, func() { _ = dev.Close() }, nil
}

func (v *vulkanPreviewAccel) IsHardwareGPU() bool {
	dt := v.dev.Info().DeviceType
	return dt == 1 || dt == 2 // INTEGRATED_GPU (1) or DISCRETE_GPU (2)
}

func (v *vulkanPreviewAccel) Voxelize(in voxel.DomainInput) (*voxel.BrickGrid, error) {
	return v.dev.VoxelizeDomain(in)
}

func (v *vulkanPreviewAccel) RunSIMP(grid *voxel.BrickGrid, cases []*bc.AssembledLoadCase, cfg cpu.SIMPConfig) (*cpu.SIMPResult, error) {
	return v.dev.RunSIMPGPU(grid, cases, cfg)
}
