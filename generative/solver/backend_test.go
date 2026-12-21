// SPDX-License-Identifier: Apache-2.0

package solver_test

import (
	"errors"
	"strings"
	"testing"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/solver"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

type fakeGPUBackend struct {
	closed bool
}

func (f *fakeGPUBackend) Info() solver.BackendInfo {
	return solver.BackendInfo{Kind: solver.KindVulkan13, DeviceName: "Fake Vulkan 1.3 GPU"}
}

func (f *fakeGPUBackend) IsHardwareGPU() bool { return true }

func (f *fakeGPUBackend) Voxelize(in voxel.DomainInput) (*voxel.BrickGrid, error) {
	return voxel.BuildBrickGridCPU(in)
}

func (f *fakeGPUBackend) SolveElasticity(grid *voxel.BrickGrid, k0 cpu.Stiffness24, elemModuliMPa []float64, cset *bc.ConstraintSet, rhs []float64, cfg cpu.SolveConfig) ([]float64, cpu.SolveStats, error) {
	return cpu.SolveElasticity(grid, k0, elemModuliMPa, cset, rhs, cfg)
}

func (f *fakeGPUBackend) RunSIMP(grid *voxel.BrickGrid, loadCases []*bc.AssembledLoadCase, cfg cpu.SIMPConfig) (*cpu.SIMPResult, error) {
	return cpu.RunSIMP(grid, loadCases, cfg)
}

func (f *fakeGPUBackend) Close() error {
	f.closed = true
	return nil
}

func TestSelectBackendPrefersVulkanAndFallsBackToCPU(t *testing.T) {
	fake := &fakeGPUBackend{}
	selected := solver.SelectBackend(func() (solver.Backend, error) {
		return fake, nil
	})
	if selected.Info().Kind != solver.KindVulkan13 || !selected.IsHardwareGPU() {
		t.Fatalf("got kind=%q hw=%v, want vulkan-1.3 hw=true", selected.Info().Kind, selected.IsHardwareGPU())
	}
	if err := selected.Close(); err != nil || !fake.closed {
		t.Fatalf("Close failed (err=%v closed=%v)", err, fake.closed)
	}

	fallback := solver.SelectBackend(func() (solver.Backend, error) {
		return nil, errors.New("no ICD")
	})
	info := fallback.Info()
	if info.Kind != solver.KindCPUFloat64 || fallback.IsHardwareGPU() {
		t.Fatalf("fallback kind=%q hw=%v, want cpu-float64 hw=false", info.Kind, fallback.IsHardwareGPU())
	}
	if !strings.Contains(info.FallbackReason, "no ICD") {
		t.Fatalf("expected fallback diagnostic mentioning cause, got %q", info.FallbackReason)
	}

	box := voxel.BuildBoxMesh("B1", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{8, 8, 8})
	grid, err := fallback.Voxelize(voxel.DomainInput{Meshes: []*voxel.WeldedMesh{box}, PitchMM: 2.0, ExactEnvelope: true})
	if err != nil {
		t.Fatalf("fallback Voxelize: %v", err)
	}
	lc, err := bc.AssembleLoadCase(grid, map[string]*voxel.WeldedMesh{"B1": box}, model.LoadCase{
		ID:          "LC1",
		Constraints: []model.StructuralConstraint{{ID: "C1", Kind: model.ConstraintFixed, BodyID: "B1", FaceKey: "F_XMIN"}},
		Loads:       []model.StructuralLoad{{ID: "L1", Kind: model.LoadForce, BodyID: "B1", FaceKey: "F_XMAX", Magnitude: 500, Direction: types.Vector{X: 1}}},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase: %v", err)
	}
	k0, err := cpu.UnitHex8Stiffness(0.33, grid.PitchMM)
	if err != nil {
		t.Fatalf("UnitHex8Stiffness: %v", err)
	}
	mod := make([]float64, grid.ActiveElementCount())
	for i := range mod {
		mod[i] = 68900
	}
	if _, _, err := fallback.SolveElasticity(grid, k0, mod, lc.Constraints, lc.StaticForcesN, cpu.DefaultSolveConfig()); err != nil {
		t.Fatalf("fallback SolveElasticity: %v", err)
	}
	simpCfg := cpu.DefaultSIMPConfig(68900, 0.33, 0.5)
	simpCfg.MaxSteps = 2
	if _, err := fallback.RunSIMP(grid, []*bc.AssembledLoadCase{lc}, simpCfg); err != nil {
		t.Fatalf("fallback RunSIMP: %v", err)
	}
	if err := fallback.Close(); err != nil {
		t.Fatalf("fallback Close: %v", err)
	}
}

func TestSelectBackendDefaultProviderWorksInAllBuildModes(t *testing.T) {
	b := solver.SelectBackend(nil)
	defer func() { _ = b.Close() }()
	info := b.Info()
	if info.Kind != solver.KindVulkan13 && info.Kind != solver.KindCPUFloat64 {
		t.Fatalf("unexpected backend kind %q", info.Kind)
	}
	if info.DeviceName == "" {
		t.Fatal("expected non-empty DeviceName")
	}
	_ = b.IsHardwareGPU()
	box := voxel.BuildBoxMesh("B1", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{8, 8, 8})
	grid, err := b.Voxelize(voxel.DomainInput{Meshes: []*voxel.WeldedMesh{box}, PitchMM: 4.0, ExactEnvelope: true})
	if err != nil {
		t.Fatalf("default backend Voxelize: %v", err)
	}
	lc, err := bc.AssembleLoadCase(grid, map[string]*voxel.WeldedMesh{"B1": box}, model.LoadCase{
		ID:          "LC_DEF",
		Constraints: []model.StructuralConstraint{{ID: "C1", Kind: model.ConstraintFixed, BodyID: "B1", FaceKey: "F_XMIN"}},
		Loads:       []model.StructuralLoad{{ID: "L1", Kind: model.LoadForce, BodyID: "B1", FaceKey: "F_XMAX", Magnitude: 500, Direction: types.Vector{X: 1}}},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase: %v", err)
	}
	k0, err := cpu.UnitHex8Stiffness(0.33, grid.PitchMM)
	if err != nil {
		t.Fatalf("UnitHex8Stiffness: %v", err)
	}
	mod := make([]float64, grid.ActiveElementCount())
	for i := range mod {
		mod[i] = 68900
	}
	if _, _, err := b.SolveElasticity(grid, k0, mod, lc.Constraints, lc.StaticForcesN, cpu.DefaultSolveConfig()); err != nil {
		t.Fatalf("default backend SolveElasticity: %v", err)
	}
	sc := cpu.DefaultSIMPConfig(68900, 0.33, 0.5)
	sc.MaxSteps = 1
	if _, err := b.RunSIMP(grid, []*bc.AssembledLoadCase{lc}, sc); err != nil {
		t.Fatalf("default backend RunSIMP: %v", err)
	}
}
