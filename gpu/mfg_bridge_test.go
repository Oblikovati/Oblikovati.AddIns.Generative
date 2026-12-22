// SPDX-License-Identifier: Apache-2.0

package gpu_test

import (
	"testing"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/mfg"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
	"oblikovati.org/generative/gpu"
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

// optimizeBridge runs the bridge study on the device with manufacturing stages after the
// length scale.
func optimizeBridge(t *testing.T, dev *gpu.Device, volFrac float64, stages ...mfg.Stage) (*voxel.BrickGrid, []float64) {
	t.Helper()
	grid, cases := bridgeStudy(t)
	scale, err := dev.NewLengthScaleStage(grid, 2, []float64{0.5})
	if err != nil {
		t.Fatalf("NewLengthScaleStage: %v", err)
	}
	projector := mfg.NewProjector(cpu.ActivePreserveFlags(grid), append([]mfg.Stage{scale}, stages...)...)
	cfg := bridgeConfig(projector)
	cfg.TargetVolFrac = volFrac
	res, err := dev.RunMMAOptimizeGPU(grid, cases, cfg)
	if err != nil {
		t.Fatalf("RunMMAOptimizeGPU: %v", err)
	}
	t.Logf("%d stages: %+v", len(projector.Stages), res.Final)
	logSection(t, grid, res.PhysicalRho)
	return grid, res.PhysicalRho
}

// TestAdditiveArchNeedsNoSacrificialSupport is the acceptance benchmark of #14.
func TestAdditiveArchNeedsNoSacrificialSupport(t *testing.T) {
	dev := openDevice(t, false)
	grid, _ := bridgeStudy(t)
	setup := mfg.AdditiveSetup{Axis: 2, Sign: 1, OverhangDeg: 45}
	printing, err := dev.NewAdditiveStage(grid, setup)
	if err != nil {
		t.Fatalf("NewAdditiveStage: %v", err)
	}
	defer func() { _ = printing.Close() }()
	_, free := optimizeBridge(t, dev, 0.3)
	_, printed := optimizeBridge(t, dev, 0.3, printing)
	before, _ := mfg.AuditOverhang(grid, free, setup)
	after, err := mfg.AuditOverhang(grid, printed, setup)
	if err != nil {
		t.Fatalf("AuditOverhang: %v", err)
	}
	t.Logf("unsupported cells: free %+v, additive %+v", before, after)
	if before.Design == 0 || after != (mfg.OverhangReport{}) {
		t.Fatalf("unsupported cells: free %+v, additive %+v (expected some, then none)", before, after)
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
