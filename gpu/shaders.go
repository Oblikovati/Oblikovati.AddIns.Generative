// SPDX-License-Identifier: Apache-2.0

// Package gpu implements the isolated Vulkan 1.3 compute backend for
// Oblikovati.AddIns.Generative (M2-F06 #6, M2-F07 #7, M2-F10 #10).
package gpu

import _ "embed"

//go:embed shaders/smoke_reduce.comp.spv
var smokeReduceSpv []byte

//go:embed shaders/voxelize_bvh.comp.spv
var voxelizeBVHSpv []byte
