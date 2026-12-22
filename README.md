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
  - `generative/opt`: Method of Moving Asymptotes with safety-factor, displacement,
    modal, buckling, and wall-thickness limits, plus the Stage-B level-set refinement
    that replaces the voxel staircase by a smooth signed-distance boundary.
  - `generative/solver`: LOBPCG modal and linear-buckling analysis with adjoint
    gradients, and runtime selection of the Vulkan or CPU backend.
  - `generative/mfg`: Differentiable manufacturing filters (minimum thickness,
    additive overhang, 2.5/3/5-axis milling, 2-axis cutting, die casting) with exact
    adjoints, and independent audits for supports, tool access, and die lock.
  - `generative/study`, `generative/scheduler`: Candidate materials (up to 8) from the host
    library and the local cascade. Tier 1 computes all material and method pairs on 96 cells
    and shares optimizer steps between similar materials. Tier 2 refines the best outcomes,
    and each outcome that the user selects, on 256 cells. Each outcome can be paused,
    resumed, and cancelled. An outcome is acceptable only when it meets all limits and solid
    material connects its loads to the supports.
  - `generative/outcome`, `generative/cost`, `generative/report`: Metrics, four checkpoints
    per outcome, Pareto front, surface fields, part cost, and self-contained HTML and
    Markdown reports.
  - `generative/brep`: CAD models from an outcome. The solid path makes a quad cage from the
    isosurface, converts it to tangent-continuous NURBS patches, cuts the Obstacles, and joins the
    Preserves. The plate path (2-axis cutting) makes a fully constrained sketch with
    parameters, one extrusion, and one combine. The status line gives the measured distance
    to the design. There is no limit on the number of patches.
  - `generative/preview`: One-click $<1.5\text{ s}$ 15-step $64^3$ Live 3D Previewer
    streaming crack-free Marching-Cubes meshes to `ClientGraphics.AddMesh`.
- **Vulkan 1.3 Compute Backend (`gpu/`, `CGO_ENABLED=1`):** Isolated plain-C
  Vulkan 1.3 compute backend (`vk_backend.h`, `vk_backend.c`, `vk_dispatch.c`)
  with device-local SSBO pool, time-sliced `VkMemoryBarrier2` dispatches, and
  embedded SPIR-V shaders (`voxelize_bvh.comp`, `matvec_h8.comp`, `mg_restrict.comp`,
  `mg_prolong.comp`, `mg_smooth_chebyshev.comp`, `cg_axpy_dot.comp`,
  `sensitivity_simp.comp`, `filter_3d.comp`, `heaviside.comp`, `stress_pnorm.comp`,
  `stress_adjoint.comp`, `mass_geo_matvec.comp`, `eikonal_sweep.comp`,
  `levelset_hj.comp`, `mfg_additive.comp`, `mfg_milling.comp`, `mfg_cutting2d.comp`,
  `mfg_casting.comp`) validated on local GPUs
  (`make test-gpu`) and Mesa `lavapipe` (`make ci-gpu`).

**Generate** starts the cascade and opens the Explore workspace: a scatter plot, a table with
filters, checkpoints, a comparison of two outcomes, and heatmaps of stress, safety factor,
displacement, and design role. The studies are saved in the document; the outcomes exist only
in the session. Select an outcome in the table or in the study browser, because the host API
has no event for a click in a plot.

The outcome panel has three commands for the selected outcome. *Design from Outcome* makes one
B-rep body with the selected patch density: Coarse gives fewer faces, Standard and Fine keep
the full detail of the lattice. *Sketch and Extrude* rebuilds a 2-axis cutting outcome as
native features. *Export Mesh* writes STL or OBJ. If the host refuses the joined solid, the
result is a separate body that overlaps the exact Preserves, and the status line gives the
reason.

## Build and Verification

```bash
make ci-local
```

`livetest/e2e_m4_explore.py` runs a study with 3 materials and 3 methods on the bodies and
materials of a running Rust host, writes the report, and captures each outcome in the
viewport. `livetest/e2e_m5_design.py` makes native features, a solid, and mesh files from
two computed outcomes; it skips the solid until `Oblikovati.AddIns.MCPBridge#112` is closed.
Both need `Oblikovati.AddIns.MCPBridge`. `livetest/e2e_m2_previewer.py` drives the
workbench itself; it is blocked until the host keeps the UI state of add-ins between calls
(`Oblikovati#4387`).
