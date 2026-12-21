// SPDX-License-Identifier: Apache-2.0

package gpu_test

import (
	"math"
	"testing"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/voxel"
	"oblikovati.org/generative/gpu"
)

const (
	bracketArmMM   = 16.0 // the re-entrant corner is at x = z = bracketArmMM
	bracketThickMM = 0.5
	bracketYield   = 276.0
)

func buildLBracket(t *testing.T) (*voxel.BrickGrid, []*bc.AssembledLoadCase) {
	t.Helper()
	const size, thick = 40.0, bracketThickMM
	top := voxel.BuildBoxMesh("P_TOP", model.RolePreserve, [3]float64{0, 0, 38}, [3]float64{bracketArmMM, thick, size})
	tip := voxel.BuildBoxMesh("P_TIP", model.RolePreserve, [3]float64{37, 0, 9}, [3]float64{size, thick, bracketArmMM})
	cut := voxel.BuildBoxMesh("O_CUT", model.RoleObstacle, [3]float64{bracketArmMM, -2, bracketArmMM}, [3]float64{42, thick + 2, 42})
	seed := voxel.BuildBoxMesh("SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{size, thick, size})
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{Meshes: []*voxel.WeldedMesh{top, tip, cut, seed}, PitchMM: 0.5, ExactEnvelope: true})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	alc, err := bc.AssembleLoadCase(grid, map[string]*voxel.WeldedMesh{"P_TOP": top, "P_TIP": tip}, model.LoadCase{
		ID:          "BRACKET",
		Constraints: []model.StructuralConstraint{{ID: "C", Kind: model.ConstraintFixed, BodyID: "P_TOP", FaceKey: "F_ZMAX"}},
		Loads:       []model.StructuralLoad{{ID: "F", Kind: model.LoadForce, BodyID: "P_TIP", FaceKey: "F_XMAX", Magnitude: 20, Direction: types.Vector{Z: -1}}},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase: %v", err)
	}
	return grid, []*bc.AssembledLoadCase{alc}
}

func lBracketConfig() opt.OptimizeConfig {
	mat := model.MaterialCandidate{ID: "AL", YoungsMPa: 68900, Poisson: 0.33, DensityKgM3: 2700, YieldMPa: bracketYield}
	cfg := opt.DefaultOptimizeConfig(mat, model.Objective{Goal: model.GoalMinimizeMass, SafetyFactor: 2})
	cfg.InitVolFrac, cfg.FilterRadiusMM, cfg.MaxSteps, cfg.BetaMax, cfg.BetaPeriod = 1, 1.25, 200, 4, 60
	cfg.StressPNorm, cfg.MMA.MoveLimit, cfg.Solve.MGLevels, cfg.Solve.Tol = 12, 0.05, 3, 1e-5
	return cfg
}

// cornerReport describes the material and the stress at the re-entrant corner.
type cornerReport struct{ volFrac, peakMPa, cornerPeakMPa, cornerRho float64 }

func inspectCorner(grid *voxel.BrickGrid, res *opt.OptimizeResult) cornerReport {
	var rep cornerReport
	corners := 0.0
	grid.ForEachSolidVoxel(func(e, vx, vy, vz int, _ voxel.VoxelFlag) {
		p, s, r := grid.VoxelCenterMM(vx, vy, vz), res.ElemStressMPa[0][e], res.PhysicalRho[e]
		rep.volFrac += r / float64(len(res.PhysicalRho))
		rep.peakMPa = max(rep.peakMPa, s)
		dist := math.Hypot(p[0]-bracketArmMM, p[2]-bracketArmMM)
		if dist < 1.5 {
			rep.cornerPeakMPa = max(rep.cornerPeakMPa, s)
		}
		if p[0] > 14 && p[0] < 16 && p[2] > 14 && p[2] < 16 {
			rep.cornerRho += r
			corners++
		}
	})
	rep.cornerRho /= corners
	return rep
}

// TestStressLimitRemovesReEntrantCornerConcentration is the acceptance benchmark of #11:
// at equal mass, the stress limit removes the concentration and thins the sharp corner,
// while the stiffness-only design exceeds the limit there. How far the inner contour
// retreats depends on the filter radius and the p-norm exponent, so no fillet radius is
// asserted.
func TestStressLimitRemovesReEntrantCornerConcentration(t *testing.T) {
	dev, err := gpu.NewDevice(false)
	if err != nil {
		t.Fatalf("NewDevice: %v", err)
	}
	defer func() { _ = dev.Close() }()
	if !dev.IsHardwareGPU() {
		t.Skipf("%s is a software device; 400 optimization steps run only on hardware (make test-gpu)", dev.Info().Name)
	}
	grid, cases := buildLBracket(t)
	cfg := lBracketConfig()
	limited, err := dev.RunMMAOptimizeGPU(grid, cases, cfg)
	if err != nil {
		t.Fatalf("RunMMAOptimizeGPU(stress limit): %v", err)
	}
	got := inspectCorner(grid, limited)
	cfg.Goal, cfg.YieldMPa, cfg.TargetVolFrac = model.GoalMaximizeStiffness, 0, got.volFrac
	stiff, err := dev.RunMMAOptimizeGPU(grid, cases, cfg)
	if err != nil {
		t.Fatalf("RunMMAOptimizeGPU(stiffness only): %v", err)
	}
	ref := inspectCorner(grid, stiff)
	t.Logf("stress limit: %+v; stiffness only: %+v", got, ref)
	if allow := bracketYield / 2; !limited.LimitsMet || got.peakMPa > 1.05*allow {
		t.Fatalf("peak stress %.1f MPa, limits met=%v (expected <= %.1f MPa)", got.peakMPa, limited.LimitsMet, 1.05*allow)
	}
	if ref.cornerPeakMPa < ref.peakMPa {
		t.Fatalf("stiffness-only peak %.1f MPa is not at the corner (%.1f MPa); the benchmark lost its concentration", ref.peakMPa, ref.cornerPeakMPa)
	}
	if got.cornerPeakMPa > 0.95*ref.cornerPeakMPa || got.cornerRho > 0.9*ref.cornerRho {
		t.Fatalf("corner: stress %.1f vs %.1f MPa, density %.3f vs %.3f (expected at least 5%% and 10%% lower)", got.cornerPeakMPa, ref.cornerPeakMPa, got.cornerRho, ref.cornerRho)
	}
}
