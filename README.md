# Oblikovati.AddIns.Generative

Apache-2.0, local-first GPU-accelerated (Vulkan 1.3 compute) Generative Design
workbench add-in for Oblikovati (`module oblikovati.org/generative`, `Go 1.27`).

## Architecture

- **Host Contract:** Links only `oblikovati.org/api v0.171.0` (Apache-2.0) over the
  C ABI (`-buildmode=c-shared`) and browser WebAssembly (`wasmaddin`). Enforced by
  `gplpurity/gplpurity_test.go`.
- **Pure-Go Core (`CGO_ENABLED=0`):**
  - `generative/model`, `generative/space`, `generative/ui`, `generative/engine`:
    Multi-study model, `.opd` attribute persistence, Pre-Check diagnostics,
    non-destructive Study Model Prep, and Tier 4 Parallel Environment UI.
  - `generative/voxel`: $8 \times 8 \times 8$ narrow-band sparse brick grid,
    watertight `FaceKey` facet welder, binned-SAH BVH, symmetry reflections,
    and 4-level geometric multigrid ($h \to 2h \to 4h \to 8h$) restriction maps.
  - `generative/bc`: Multi-load-case structural constraints (`Fixed`, `Frictionless`,
    `Pin`, `Remote`) via per-node $3 \times 3$ orthogonal projectors $\mathbf{P}_i$,
    structural loads (`Force`, `Pressure`, `Moment`, `Bearing`, `Gravity`,
    `Remote Force`), interactive `TaskPanels`, and 3D `ClientGraphics` glyphs.
  - `generative/solver/cpu`: Deterministic `float64` matrix-free `H8` finite-element
    elasticity solver (with 4-level MGCG + banded Cholesky coarse solver) and
    modified-SIMP + 3D conic density filter + $\beta$-Heaviside + OC oracle.
  - `generative/preview`: One-click $<1.5\text{ s}$ 15-step $64^3$ Live 3D Previewer
    streaming crack-free Marching-Cubes meshes to `ClientGraphics.AddMesh`.
- **Vulkan 1.3 Compute Backend (`gpu/`, `CGO_ENABLED=1`):** Isolated plain-C
  Vulkan 1.3 compute backend (`vk_backend.h`, `vk_backend.c`, `vk_dispatch.c`)
  with device-local SSBO pool, time-sliced `VkMemoryBarrier2` dispatches, and
  embedded SPIR-V shaders (`voxelize_bvh.comp`, `matvec_h8.comp`, `mg_restrict.comp`,
  `mg_prolong.comp`, `mg_smooth_chebyshev.comp`, `cg_axpy_dot.comp`,
  `sensitivity_simp.comp`, `filter_3d.comp`, `heaviside.comp`) validated on local GPUs
  (`make test-gpu`) and Mesa `lavapipe` (`make ci-gpu`).

## Build and Verification

```bash
make ci-local
```

Live `Oblikovati.AddIns.MCPBridge` viewport preview verification lives in
`livetest/e2e_m2_previewer.py` (gated upstream on `Oblikovati#4378` host alignment
to `oblikovati.org/api v0.171.0`).
