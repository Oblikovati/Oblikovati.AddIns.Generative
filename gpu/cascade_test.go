// SPDX-License-Identifier: Apache-2.0

package gpu_test

import (
	"math"
	"testing"

	"oblikovati.org/generative/generative/mfg"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/voxel"
	"oblikovati.org/generative/gpu"
)

func TestDeviceStagesMatchTheReferenceFactory(t *testing.T) {
	dev := openDevice(t, false)
	grid, _ := bridgeStudy(t)
	rho := make([]float64, grid.ActiveElementCount())
	for i := range rho {
		rho[i] = 0.5 + 0.5*math.Sin(float64(i))
	}
	for name, build := range map[string]func(f mfg.StageFactory) (mfg.Stage, error){
		"length scale": func(f mfg.StageFactory) (mfg.Stage, error) { return f.LengthScale(grid, 3, mfg.OpenCloseEtas) },
		"additive": func(f mfg.StageFactory) (mfg.Stage, error) {
			return f.Additive(grid, mfg.AdditiveSetup{Axis: 2, Sign: 1, OverhangDeg: 45})
		},
		"milling": func(f mfg.StageFactory) (mfg.Stage, error) {
			return f.Milling(grid, mfg.MillingSetup{Directions: [][3]float64{{0, 0, 1}}, ToolDiameterMM: 3})
		},
		"casting": func(f mfg.StageFactory) (mfg.Stage, error) {
			return f.Casting(grid, mfg.CastingSetup{Axis: 2, DraftDeg: 3})
		},
		"column tie": func(f mfg.StageFactory) (mfg.Stage, error) { return f.ColumnTie(grid, 1) },
	} {
		want, got := forwardWith(t, mfg.CPUStages{}, build, rho), forwardWith(t, gpu.Stages{Dev: dev}, build, rho)
		for e := range want {
			if math.Abs(want[e]-got[e]) > 2e-3 {
				t.Fatalf("%s: element %d = %g on the device (expected %g)", name, e, got[e], want[e])
			}
		}
	}
	if stage, err := (gpu.Stages{Dev: dev}).ColumnTie(grid, 9); err == nil || stage != nil {
		t.Fatalf("axis 9: stage=%v err=%v (expected nil and an error)", stage, err)
	}
}

func forwardWith(t *testing.T, f mfg.StageFactory, build func(mfg.StageFactory) (mfg.Stage, error), rho []float64) []float64 {
	t.Helper()
	stage, err := build(f)
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	out, err := stage.Forward(rho, 4)
	if err != nil {
		t.Fatalf("Forward: %v", err)
	}
	return out
}

// TestDeviceHoldsTheBuffersOfParallelOutcomes needs more buffers than one solve: with the
// former limit of 256, the fourth outcome of a sweep failed (#16).
func TestDeviceHoldsTheBuffersOfParallelOutcomes(t *testing.T) {
	dev := openDevice(t, false)
	var held []gpu.BufferHandle
	for i := range 1000 {
		buf, err := dev.AllocBuffer(64)
		if err != nil {
			t.Fatalf("buffer %d: %v (expected 1000 live buffers)", i, err)
		}
		held = append(held, buf)
	}
	for _, buf := range held {
		if err := dev.FreeBuffer(buf); err != nil {
			t.Fatalf("FreeBuffer: %v", err)
		}
	}
	dev.TrimIdleBuffers()
}

func TestVoxelizeDomainHonorsTheBand(t *testing.T) {
	dev := openDevice(t, false)
	pad := voxel.BuildBoxMesh("PAD", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{4, 16, 16})
	seed := voxel.BuildBoxMesh("SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{40, 16, 16})
	in := voxel.DomainInput{Meshes: []*voxel.WeldedMesh{pad, seed}, PitchMM: 1, ExactEnvelope: true}
	in.Keep = func(p [3]float64) bool { return p[2] < 5 }
	want, err := voxel.BuildBrickGridCPU(in)
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	got, err := dev.VoxelizeDomain(in)
	if err != nil {
		t.Fatalf("VoxelizeDomain: %v", err)
	}
	if got.ActiveElementCount() != want.ActiveElementCount() || want.ActiveElementCount() != 40*16*5+4*16*11 {
		t.Fatalf("device %d, reference %d elements (expected %d)", got.ActiveElementCount(), want.ActiveElementCount(), 40*16*5+4*16*11)
	}
}
