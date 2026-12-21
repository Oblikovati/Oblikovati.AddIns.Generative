// SPDX-License-Identifier: Apache-2.0

package mfg_test

import (
	"testing"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/mfg"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

// bridgeStudy is a shallow span on two feet with a load in the middle of the top. Its
// stiffest shape is a flat arch, which cannot be printed without supports.
func bridgeStudy(t *testing.T) (*voxel.BrickGrid, []*bc.AssembledLoadCase) {
	t.Helper()
	const length, width, height = 48.0, 4.0, 16.0
	left := voxel.BuildBoxMesh("LEFT", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{4, width, 1})
	right := voxel.BuildBoxMesh("RIGHT", model.RolePreserve, [3]float64{length - 4, 0, 0}, [3]float64{length, width, 1})
	pad := voxel.BuildBoxMesh("PAD", model.RolePreserve, [3]float64{22, 0, height - 1}, [3]float64{26, width, height})
	seed := voxel.BuildBoxMesh("SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{length, width, height})
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{Meshes: []*voxel.WeldedMesh{left, right, pad, seed}, PitchMM: 1, ExactEnvelope: true})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	alc, err := bc.AssembleLoadCase(grid, map[string]*voxel.WeldedMesh{"LEFT": left, "RIGHT": right, "PAD": pad}, model.LoadCase{
		ID: "BRIDGE",
		Constraints: []model.StructuralConstraint{
			{ID: "L", Kind: model.ConstraintFixed, BodyID: "LEFT", FaceKey: "F_ZMIN"},
			{ID: "R", Kind: model.ConstraintFixed, BodyID: "RIGHT", FaceKey: "F_ZMIN"},
		},
		Loads: []model.StructuralLoad{{ID: "F", Kind: model.LoadForce, BodyID: "PAD", FaceKey: "F_ZMAX", Magnitude: 200, Direction: types.Vector{Z: -1}}},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase: %v", err)
	}
	return grid, []*bc.AssembledLoadCase{alc}
}

func bridgeConfig(projector *mfg.Projector) opt.OptimizeConfig {
	mat := model.MaterialCandidate{ID: "AL", YoungsMPa: 68900, Poisson: 0.33, DensityKgM3: 2700}
	cfg := opt.DefaultOptimizeConfig(mat, model.Objective{Goal: model.GoalMaximizeStiffness})
	cfg.TargetVolFrac, cfg.InitVolFrac, cfg.MaxSteps, cfg.BetaMax, cfg.BetaPeriod = 0.3, 0.5, 60, 16, 12
	cfg.MMA.MoveLimit, cfg.Solve.Tol, cfg.Projector = 0.2, 1e-5, projector
	return cfg
}

// TestAdditiveArchNeedsNoSacrificialSupport is the acceptance benchmark of #14.
func TestAdditiveArchNeedsNoSacrificialSupport(t *testing.T) {
	grid, cases := bridgeStudy(t)
	setup := mfg.AdditiveSetup{Axis: 2, Sign: 1, OverhangDeg: 45}
	scale, err := mfg.NewLengthScaleStage(grid, 2, []float64{0.5})
	if err != nil {
		t.Fatalf("NewLengthScaleStage: %v", err)
	}
	printing, err := mfg.NewAdditiveStage(grid, setup)
	if err != nil {
		t.Fatalf("NewAdditiveStage: %v", err)
	}
	frozen := cpu.ActivePreserveFlags(grid)
	reports := make([]mfg.OverhangReport, 2)
	for i, projector := range []*mfg.Projector{mfg.NewProjector(frozen, scale), mfg.NewProjector(frozen, scale, printing)} {
		res, err := opt.RunMMAOptimize(grid, cases, bridgeConfig(projector))
		if err != nil {
			t.Fatalf("RunMMAOptimize: %v", err)
		}
		if reports[i], err = mfg.AuditOverhang(grid, res.PhysicalRho, setup); err != nil {
			t.Fatalf("AuditOverhang: %v", err)
		}
		t.Logf("additive=%v: %+v, unsupported %+v", i == 1, res.Final, reports[i])
		logSection(t, grid, res.PhysicalRho)
	}
	if reports[0].Design == 0 {
		t.Fatal("the free design needs no support; the benchmark has lost its overhang")
	}
	if reports[1] != (mfg.OverhangReport{}) {
		t.Fatalf("unsupported cells with the additive filter: %+v (expected none)", reports[1])
	}
}

// logSection prints the density at mid width, one digit per cell.
func logSection(t *testing.T, grid *voxel.BrickGrid, rho []float64) {
	t.Helper()
	lat, _ := voxel.BuildDenseLattice(grid, 0)
	cells := lat.Scatter(rho, 0)
	for z := lat.Dims[2] - 1; z >= 0; z-- {
		row := make([]byte, lat.Dims[0])
		for x := range row {
			row[x] = " .:-=+*#%@"[min(int(10*cells[lat.Index(x, lat.Dims[1]/2, z)]), 9)]
		}
		t.Log(string(row))
	}
}
