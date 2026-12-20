# Oblikovati.AddIns.Generative

Apache-2.0, local-first GPU-accelerated (Vulkan 1.3 compute) Generative Design
workbench add-in for Oblikovati (`module oblikovati.org/generative`, `Go 1.27`).

## Architecture

- **Host Contract:** Links only `oblikovati.org/api v0.171.0` (Apache-2.0) over the
  C ABI (`-buildmode=c-shared`) and browser WebAssembly (`wasmaddin`). Enforced by
  `gplpurity/gplpurity_test.go`.
- **Pure-Go Core (`CGO_ENABLED=0`):** Study model, `.opd` attribute persistence,
  Pre-Check diagnostics, Study Model Prep, Tier 4 workbench UI, CPU reference
  oracle, MMA optimizer, and CAD reconstruction.
- **Vulkan 1.3 Compute Backend (`gpu/`, `CGO_ENABLED=1`):** Isolated plain-C
  Vulkan 1.3 compute harness with embedded SPIR-V shaders validated on local GPUs
  (`make test-gpu`) and Mesa lavapipe (`make ci-gpu`).

## Build and Verification

```bash
make ci-local
```
