// SPDX-License-Identifier: Apache-2.0

// Package gpu implements the isolated Vulkan 1.3 compute backend for
// Oblikovati.AddIns.Generative (M2-F06 #6, M2-F07 #7, M2-F10 #10).
package gpu

import _ "embed"

//go:embed shaders/smoke_reduce.comp.spv
var smokeReduceSpv []byte

//go:embed shaders/voxelize_bvh.comp.spv
var voxelizeBVHSpv []byte

//go:embed shaders/matvec_h8.comp.spv
var matvecH8Spv []byte

//go:embed shaders/mg_smooth_chebyshev.comp.spv
var mgSmoothSpv []byte

//go:embed shaders/mg_restrict.comp.spv
var mgRestrictSpv []byte

//go:embed shaders/mg_prolong.comp.spv
var mgProlongSpv []byte

//go:embed shaders/cg_axpy_dot.comp.spv
var cgAxpyDotSpv []byte

//go:embed shaders/sensitivity_simp.comp.spv
var sensitivitySimpSpv []byte

//go:embed shaders/filter_3d.comp.spv
var filter3DSpv []byte

//go:embed shaders/heaviside.comp.spv
var heavisideSpv []byte

//go:embed shaders/remote_couple.comp.spv
var remoteCoupleSpv []byte

//go:embed shaders/stress_pnorm.comp.spv
var stressPNormSpv []byte

//go:embed shaders/stress_adjoint.comp.spv
var stressAdjointSpv []byte

//go:embed shaders/mass_geo_matvec.comp.spv
var massGeoMatvecSpv []byte

//go:embed shaders/eikonal_sweep.comp.spv
var eikonalSweepSpv []byte

//go:embed shaders/levelset_hj.comp.spv
var levelsetHJSpv []byte

//go:embed shaders/mfg_additive.comp.spv
var mfgAdditiveSpv []byte

//go:embed shaders/mfg_milling.comp.spv
var mfgMillingSpv []byte

//go:embed shaders/mfg_cutting2d.comp.spv
var mfgCutting2DSpv []byte

//go:embed shaders/mfg_casting.comp.spv
var mfgCastingSpv []byte
