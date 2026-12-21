// SPDX-License-Identifier: Apache-2.0

package gpu_test

import (
	"math"
	"testing"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
	"oblikovati.org/generative/gpu"
)

func TestGPUPNormStressAdjointAndMMAMatchCPUOracle(t *testing.T) {
	dev, err := gpu.NewDevice(true)
	if err != nil {
		t.Fatalf("NewDevice: %v", err)
	}
	defer func() { _ = dev.Close() }()

	pRoot := voxel.BuildBoxMesh("P_ROOT", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{4, 12, 12})
	pTip := voxel.BuildBoxMesh("P_TIP", model.RolePreserve, [3]float64{16, 0, 0}, [3]float64{20, 12, 12})
	seed := voxel.BuildBoxMesh("SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{20, 12, 12})
	grid, err := dev.VoxelizeDomain(voxel.DomainInput{
		Meshes: []*voxel.WeldedMesh{pRoot, pTip, seed}, PitchMM: 4.0, ExactEnvelope: true,
	})
	if err != nil {
		t.Fatalf("VoxelizeDomain: %v", err)
	}
	meshes := map[string]*voxel.WeldedMesh{"P_ROOT": pRoot, "P_TIP": pTip}
	alc, err := bc.AssembleLoadCase(grid, meshes, model.LoadCase{
		ID:          "LC_STRESS",
		Constraints: []model.StructuralConstraint{{ID: "C1", Kind: model.ConstraintFixed, BodyID: "P_ROOT", FaceKey: "F_XMIN"}},
		Loads: []model.StructuralLoad{
			{ID: "L1", Kind: model.LoadForce, BodyID: "P_TIP", FaceKey: "F_XMAX", Magnitude: 950, Direction: types.Vector{Z: -1, Y: 0.3}},
			{ID: "LG", Kind: model.LoadGravity, Magnitude: 9810, Direction: types.Vector{Z: -1}},
		},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase: %v", err)
	}

	const e0, nu, penalty = 68900.0, 0.33, 3.0
	k0, _ := cpu.UnitHex8Stiffness(nu, grid.PitchMM)
	c0, _ := opt.ResolveSolidConstitutiveTensor(cpu.SIMPConfig{YoungsMPa: e0, Poisson: nu})
	s0, _ := opt.BuildCentroidStressMatrix(c0, grid.PitchMM)

	nElem := grid.ActiveElementCount()
	rho := make([]float64, nElem)
	mod := make([]float64, nElem)
	dE := make([]float64, nElem)
	for i := range nElem {
		rho[i] = 0.25 + 0.70*math.Cos(float64(i)*0.37)*math.Cos(float64(i)*0.37)
		mod[i], dE[i] = cpu.ModifiedSIMPModulus(rho[i], e0, e0*1e-6, penalty)
	}
	sCfg := cpu.DefaultSolveConfig()
	sCfg.Tol = 1e-6
	u, _, err := cpu.SolveElasticity(grid, k0, mod, alc.Constraints, alc.TotalForces(grid, rho), sCfg)
	if err != nil {
		t.Fatalf("cpu.SolveElasticity: %v", err)
	}

	// CPU stress + adjoint oracle:
	elems := grid.Levels[0].ElemNodes
	dfGrav := alc.ElementGravityDerivative()
	evCPU := opt.EvalPNormStressCPU(elems, len(u), s0, rho, u, 8.0, e0*1e-9)
	lamCPU, _, err := cpu.SolveElasticity(grid, k0, mod, alc.Constraints, evCPU.AdjointRHS, sCfg)
	if err != nil {
		t.Fatalf("cpu adjoint solve: %v", err)
	}
	sensCPU := opt.CompleteAdjointSensitivity(elems, k0, u, lamCPU, dE, evCPU.PartialDRho, dfGrav)

	// GPU stress + adjoint:
	maxGPU, pnGPU, sensGPU, _, err := dev.EvalPNormStressAdjointGPU(grid, k0, s0, alc.Constraints, mod, dE, rho, u, dfGrav, 8.0, sCfg)
	if err != nil {
		t.Fatalf("EvalPNormStressAdjointGPU: %v", err)
	}
	if math.Abs(maxGPU-evCPU.MaxStressMPa)/evCPU.MaxStressMPa > 1e-4 {
		t.Fatalf("MaxStress GPU=%f vs CPU=%f (>1e-4)", maxGPU, evCPU.MaxStressMPa)
	}
	if math.Abs(pnGPU-evCPU.PNormMPa)/evCPU.PNormMPa > 1e-4 {
		t.Fatalf("PNormStress GPU=%f vs CPU=%f (>1e-4)", pnGPU, evCPU.PNormMPa)
	}
	if diff := relL2Error(sensGPU, sensCPU); diff > 1e-4 {
		t.Fatalf("Stress adjoint sensitivity GPU vs CPU relL2=%e > 1e-4", diff)
	}

	// End-to-end RunMMAOptimizeGPU vs CPU parity over 4 MMA steps:
	mat := model.MaterialCandidate{ID: "AL", YoungsMPa: e0, Poisson: nu, DensityKgM3: 2700, YieldMPa: 276}
	optCfg := opt.DefaultOptimizeConfig(mat, model.Objective{Goal: model.GoalMinimizeMass, SafetyFactor: 2.0})
	optCfg.MaxSteps = 4
	optCfg.FilterRadiusMM = 4.5
	optCfg.Solve.Tol = 1e-6

	resCPU, err := opt.RunMMAOptimize(grid, []*bc.AssembledLoadCase{alc}, optCfg)
	if err != nil {
		t.Fatalf("opt.RunMMAOptimize: %v", err)
	}
	resGPU, err := dev.RunMMAOptimizeGPU(grid, []*bc.AssembledLoadCase{alc}, optCfg)
	if err != nil {
		t.Fatalf("dev.RunMMAOptimizeGPU: %v", err)
	}
	if diff := relL2Error(resGPU.PhysicalRho, resCPU.PhysicalRho); diff > 5e-4 {
		t.Fatalf("RunMMAOptimizeGPU vs CPU PhysicalRho relL2=%e > 5e-4", diff)
	}
	if dev.LiveVRAMBytes() > gpu.MaxStagingRingTotalBytes {
		t.Fatalf("RunMMAOptimizeGPU left SSBOs allocated: live=%d", dev.LiveVRAMBytes())
	}
	if errs := dev.ValidationErrors(); errs != 0 {
		t.Fatalf("Khronos validation errors=%d, want 0", errs)
	}
}
