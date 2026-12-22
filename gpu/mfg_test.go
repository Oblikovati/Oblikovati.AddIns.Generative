// SPDX-License-Identifier: Apache-2.0

package gpu_test

import (
	"math"
	"math/rand"
	"testing"

	"oblikovati.org/generative/generative/mfg"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

type closableStage interface {
	mfg.Stage
	Close() error
}

func randomField(n int, lo, hi float64, seed int64) []float64 {
	rng := rand.New(rand.NewSource(seed))
	out := make([]float64, n)
	for i := range out {
		out[i] = lo + (hi-lo)*rng.Float64()
	}
	return out
}

// assertStageParity compares density and gradient of a Vulkan stage with the CPU reference.
func assertStageParity(t *testing.T, name string, grid *voxel.BrickGrid, dev closableStage, ref mfg.Stage) {
	t.Helper()
	defer func() { _ = dev.Close() }()
	n := grid.ActiveElementCount()
	if _, err := dev.Backward(make([]float64, n)); err == nil {
		t.Fatalf("%s: Backward before Forward succeeded (expected an error)", name)
	}
	rho, seed := randomField(n, 0, 1, 11), randomField(n, -1e-9, 1e-9, 12)
	want, err := ref.Forward(rho, 2)
	if err != nil {
		t.Fatalf("%s: CPU Forward: %v", name, err)
	}
	got, err := dev.Forward(rho, 2)
	if err != nil {
		t.Fatalf("%s: GPU Forward: %v", name, err)
	}
	assertRelativeError(t, name+" density", got, want, 1e-4)
	wantGrad, _ := ref.Backward(seed)
	gotGrad, err := dev.Backward(seed)
	if err != nil {
		t.Fatalf("%s: GPU Backward: %v", name, err)
	}
	assertRelativeError(t, name+" gradient", gotGrad, wantGrad, 1e-3)
	if _, err := dev.Forward(rho[:1], 2); err == nil {
		t.Fatalf("%s: accepted 1 density (expected an error)", name)
	}
}

func assertRelativeError(t *testing.T, name string, got, want []float64, limit float64) {
	t.Helper()
	var diff, norm float64
	for i := range want {
		diff += (got[i] - want[i]) * (got[i] - want[i])
		norm += want[i] * want[i]
	}
	if rel := math.Sqrt(diff / max(norm, 1e-300)); !(rel < limit) {
		t.Fatalf("%s: relative L2 error %.2e (expected < %.0e)", name, rel, limit)
	} else {
		t.Logf("%s: relative L2 error %.2e", name, rel)
	}
}

func TestGPUAdditiveStageMatchesCPUReference(t *testing.T) {
	dev := openDevice(t, true)
	grid, _ := cantilever(t, [3]float64{18, 11, 14})
	for axis := range 3 {
		for _, sign := range []int{1, -1} {
			setup := mfg.AdditiveSetup{Axis: axis, Sign: sign, OverhangDeg: []float64{25, 45, 70}[axis]}
			ref, err := mfg.NewAdditiveStage(grid, setup)
			if err != nil {
				t.Fatalf("mfg.NewAdditiveStage: %v", err)
			}
			stage, err := dev.NewAdditiveStage(grid, setup)
			if err != nil {
				t.Fatalf("NewAdditiveStage: %v", err)
			}
			assertStageParity(t, "additive", grid, stage, ref)
		}
	}
	if _, err := dev.NewAdditiveStage(grid, mfg.AdditiveSetup{}); err == nil {
		t.Fatal("accepted an empty setup (expected an error)")
	}
	if n := dev.ValidationErrors(); n != 0 {
		t.Fatalf("Khronos validation errors = %d (expected 0)", n)
	}
}

func TestGPUSubtractiveStagesMatchCPUReference(t *testing.T) {
	dev := openDevice(t, true)
	grid, _ := cantilever(t, [3]float64{18, 11, 14})
	top := [3]float64{0, 0, 1}
	setups := map[string]mfg.MillingSetup{
		"3-axis":   {Directions: [][3]float64{top, {-1, 0, 0}, {0, 1, 0}}, ToolDiameterMM: 3, ShoulderMM: 5, HeadDiameterMM: 7},
		"2.5-axis": {Directions: [][3]float64{top, {0, 0, -1}}, ToolDiameterMM: 3, TerraceMM: 4},
		"5-axis":   {Directions: mfg.HemisphereDirections(top, 60, 1), ToolDiameterMM: 3, ShoulderMM: 5, HeadDiameterMM: 5},
	}
	for name, setup := range setups {
		ref, err := mfg.NewMillingStage(grid, setup)
		if err != nil {
			t.Fatalf("mfg.NewMillingStage(%s): %v", name, err)
		}
		stage, err := dev.NewMillingStage(grid, setup)
		if err != nil {
			t.Fatalf("NewMillingStage(%s): %v", name, err)
		}
		assertStageParity(t, name, grid, stage, ref)
	}
	for axis := range 3 {
		setup := mfg.CastingSetup{Axis: axis, DraftDeg: 10}
		ref, _ := mfg.NewCastingStage(grid, setup)
		stage, err := dev.NewCastingStage(grid, setup)
		if err != nil {
			t.Fatalf("NewCastingStage: %v", err)
		}
		assertStageParity(t, "casting", grid, stage, ref)
	}
	if _, err := dev.NewMillingStage(grid, mfg.MillingSetup{}); err == nil {
		t.Fatal("accepted an empty milling setup (expected an error)")
	}
	if _, err := dev.NewCastingStage(grid, mfg.CastingSetup{}); err == nil {
		t.Fatal("accepted an empty casting setup (expected an error)")
	}
	if n := dev.ValidationErrors(); n != 0 {
		t.Fatalf("Khronos validation errors = %d (expected 0)", n)
	}
}

func TestGPUColumnTieAndThicknessProbeMatchCPUReference(t *testing.T) {
	dev := openDevice(t, true)
	grid, _ := cantilever(t, [3]float64{18, 11, 14})
	rho, seed := randomField(grid.ActiveElementCount(), 0, 1, 31), randomField(grid.ActiveElementCount(), -1e-9, 1e-9, 32)
	for axis := range 3 {
		ref, _ := mfg.NewColumnTieStage(grid, axis)
		stage, err := dev.NewColumnTieStage(grid, axis)
		if err != nil {
			t.Fatalf("NewColumnTieStage: %v", err)
		}
		defer func() { _ = stage.Close() }()
		want, _ := ref.Forward(rho, 0)
		got, err := stage.Forward(rho, 0)
		if err != nil {
			t.Fatalf("Forward: %v", err)
		}
		assertRelativeError(t, "column density", got, want, 1e-5)
		want, _ = ref.Backward(seed)
		if got, err = stage.Backward(seed); err != nil {
			t.Fatalf("Backward: %v", err)
		}
		assertRelativeError(t, "column gradient", got, want, 1e-4)
	}
	limit, err := mfg.NewMaxThicknessLimit(grid, 5)
	if err != nil {
		t.Fatalf("NewMaxThicknessLimit: %v", err)
	}
	want, _ := limit.Fractions(rho)
	probe, err := dev.NewThicknessProbe(limit)
	if err != nil {
		t.Fatalf("NewThicknessProbe: %v", err)
	}
	defer func() { _ = probe.Close() }()
	limit.ProbeMean = probe.Mean
	got, err := limit.Fractions(rho)
	if err != nil {
		t.Fatalf("Fractions: %v", err)
	}
	assertRelativeError(t, "wall thickness", got, want, 1e-5)
	if n := dev.ValidationErrors(); n != 0 {
		t.Fatalf("Khronos validation errors = %d (expected 0)", n)
	}
}

func TestGPULengthScaleStageMatchesCPUReference(t *testing.T) {
	dev := openDevice(t, true)
	grid, _ := cantilever(t, [3]float64{18, 11, 14})
	ref, err := mfg.NewLengthScaleStage(grid, 3, mfg.OpenCloseEtas)
	if err != nil {
		t.Fatalf("mfg.NewLengthScaleStage: %v", err)
	}
	stage, err := dev.NewLengthScaleStage(grid, 3, mfg.OpenCloseEtas)
	if err != nil {
		t.Fatalf("NewLengthScaleStage: %v", err)
	}
	frozen := cpu.ActivePreserveFlags(grid)
	rho, seed := randomField(len(frozen), 0, 1, 21), randomField(len(frozen), -1, 1, 22)
	cpuChain, gpuChain := mfg.NewProjector(frozen, ref), mfg.NewProjector(frozen, stage)
	_, want, _ := cpuChain.Forward(rho, 3, 0.5)
	_, got, err := gpuChain.Forward(rho, 3, 0.5)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	assertRelativeError(t, "length-scale density", got, want, 1e-4)
	wantGrad, _ := cpuChain.Backward(seed, 3, 0.5)
	gotGrad, err := gpuChain.Backward(seed, 3, 0.5)
	if err != nil {
		t.Fatalf("Backward: %v", err)
	}
	assertRelativeError(t, "length-scale gradient", gotGrad, wantGrad, 1e-3)
	if err := stage.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if _, err := dev.NewLengthScaleStage(grid, 0, nil); err == nil {
		t.Fatal("accepted thickness 0 (expected an error)")
	}
}
