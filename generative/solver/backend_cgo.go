// SPDX-License-Identifier: Apache-2.0

//go:build cgo && !js

package solver

import "oblikovati.org/generative/gpu"

func init() {
	RegisterGPUProvider(openDefaultVulkanBackend)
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

func (v *vulkanBackend) Close() error {
	return v.dev.Close()
}
