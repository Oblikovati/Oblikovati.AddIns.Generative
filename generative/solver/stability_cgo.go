// SPDX-License-Identifier: Apache-2.0

//go:build cgo && !js

package solver

import (
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
	"oblikovati.org/generative/gpu"
)

// vulkanRankTol and vulkanEigenTol match the float32 precision of the Vulkan operators.
const (
	vulkanRankTol  = 1e-5
	vulkanEigenTol = 1e-4
)

// WithVulkanStability returns cfg with its operators and adjoint solves on dev (#12).
//
//	cfg = solver.WithVulkanStability(cfg, dev)
func WithVulkanStability(cfg StabilityConfig, dev *gpu.Device) StabilityConfig {
	cfg.Elastic = dev.SolveElasticityMGCG
	cfg.Eigen.RankTol = max(cfg.Eigen.RankTol, vulkanRankTol)
	cfg.Eigen.Tol = max(cfg.Eigen.Tol, vulkanEigenTol)
	cfg.Kernel = func(grid *voxel.BrickGrid, k0 cpu.Stiffness24, unitModuli []float64, cset *bc.ConstraintSet, basis *cpu.NodalBasis, field cpu.NodalField, solve cpu.SolveConfig) (EigenKernel, error) {
		return dev.NewEigenKernel(grid, k0, unitModuli, cset, basis, field, solve)
	}
	return cfg
}
