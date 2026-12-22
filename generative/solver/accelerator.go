// SPDX-License-Identifier: Apache-2.0

package solver

import (
	"oblikovati.org/generative/generative/mfg"
	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/voxel"
)

// Accelerator moves the kernels of the generative pipeline to one backend. The pipeline
// itself is the same on all backends (#16).
type Accelerator interface {
	ConfigureOptimize(grid *voxel.BrickGrid, cfg opt.OptimizeConfig) (opt.OptimizeConfig, error)
	ConfigureLevelSet(cfg opt.LevelSetConfig) opt.LevelSetConfig
	ConfigureStability(cfg StabilityConfig) StabilityConfig
	Stages() mfg.StageFactory
}

// The CPU kernels are the defaults of each configuration, so the CPU backend changes nothing.

func (c *cpuFallbackBackend) ConfigureOptimize(_ *voxel.BrickGrid, cfg opt.OptimizeConfig) (opt.OptimizeConfig, error) {
	return cfg, nil
}

func (c *cpuFallbackBackend) ConfigureLevelSet(cfg opt.LevelSetConfig) opt.LevelSetConfig { return cfg }

func (c *cpuFallbackBackend) ConfigureStability(cfg StabilityConfig) StabilityConfig { return cfg }

func (c *cpuFallbackBackend) Stages() mfg.StageFactory { return mfg.CPUStages{} }
