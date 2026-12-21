// SPDX-License-Identifier: Apache-2.0

package opt_test

import (
	"math"
	"testing"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

func TestMMASolverConvergesOnNonlinearConstrainedBenchmark(t *testing.T) {
	// Minimize f0(x) = x0^2 + x1^2 + 2*x2^2 subject to:
	//   g0(x) = 3 - x0 - 2*x1 - x2 <= 0
	//   g1(x) = 1.5 - x0*x2 <= 0
	xMin := []float64{0.1, 0.1, 0.1}
	xMax := []float64{3.0, 3.0, 3.0}
	mma, err := opt.NewMMASolver(xMin, xMax, 2, opt.DefaultMMAConfig())
	if err != nil {
		t.Fatalf("NewMMASolver: %v", err)
	}
	if _, err := opt.NewMMASolver(nil, nil, 1, opt.DefaultMMAConfig()); err == nil {
		t.Fatal("expected error on empty bounds")
	}
	if _, err := opt.NewMMASolver([]float64{2.0}, []float64{1.0}, 1, opt.DefaultMMAConfig()); err == nil {
		t.Fatal("expected error on inverted xMin > xMax")
	}

	x := []float64{0.4, 0.4, 0.4} // starts infeasible on both g0 and g1!
	for range 40 {
		df0 := []float64{2 * x[0], 2 * x[1], 4 * x[2]}
		f := []float64{3.0 - x[0] - 2*x[1] - x[2], 1.5 - x[0]*x[2]}
		df := [][]float64{{-1, -2, -1}, {-x[2], 0, -x[0]}}
		x, err = mma.Step(x, df0, f, df)
		if err != nil {
			t.Fatalf("Step: %v", err)
		}
	}
	g0 := 3.0 - x[0] - 2*x[1] - x[2]
	g1 := 1.5 - x[0]*x[2]
	if g0 > 1e-4 || g1 > 1e-4 {
		t.Fatalf("MMA failed to satisfy constraints: g0=%e g1=%e x=%v", g0, g1, x)
	}
	if len(mma.LastDualMultipliers()) != 2 {
		t.Fatalf("expected 2 dual multipliers, got %d", len(mma.LastDualMultipliers()))
	}
}

func TestPNormStressAndDisplacementAdjointGradientsMatchFiniteDifference(t *testing.T) {
	pRoot := voxel.BuildBoxMesh("P_ROOT", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{4, 8, 8})
	pTip := voxel.BuildBoxMesh("P_TIP", model.RolePreserve, [3]float64{12, 0, 0}, [3]float64{16, 8, 8})
	seed := voxel.BuildBoxMesh("SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{16, 8, 8})
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{
		Meshes: []*voxel.WeldedMesh{pRoot, pTip, seed}, PitchMM: 4.0, ExactEnvelope: true,
	})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	meshes := map[string]*voxel.WeldedMesh{"P_ROOT": pRoot, "P_TIP": pTip}
	alc, err := bc.AssembleLoadCase(grid, meshes, model.LoadCase{
		ID:          "LC_FD",
		Constraints: []model.StructuralConstraint{{ID: "C1", Kind: model.ConstraintFixed, BodyID: "P_ROOT", FaceKey: "F_XMIN"}},
		Loads: []model.StructuralLoad{
			{ID: "L1", Kind: model.LoadForce, BodyID: "P_TIP", FaceKey: "F_XMAX", Magnitude: 800, Direction: types.Vector{Z: -1, Y: 0.4}},
			{ID: "LG", Kind: model.LoadGravity, Magnitude: 9810, Direction: types.Vector{Z: -1}},
		},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase: %v", err)
	}

	const e0, nu, penalty = 68900.0, 0.33, 3.0
	eMin := e0 * 1e-6
	k0, _ := cpu.UnitHex8Stiffness(nu, grid.PitchMM)
	c0, _ := opt.ResolveSolidConstitutiveTensor(cpu.SIMPConfig{YoungsMPa: e0, Poisson: nu})
	s0, _ := opt.BuildCentroidStressMatrix(c0, grid.PitchMM)

	nElem := grid.ActiveElementCount()
	rho := make([]float64, nElem)
	mod := make([]float64, nElem)
	dE := make([]float64, nElem)
	for i := range nElem {
		rho[i] = 0.35 + 0.55*math.Sin(float64(i)*0.73+0.4)*math.Sin(float64(i)*0.73+0.4)
		mod[i], dE[i] = cpu.ModifiedSIMPModulus(rho[i], e0, eMin, penalty)
	}
	sCfg := cpu.DefaultSolveConfig()
	sCfg.Tol = 1e-11
	sCfg.MaxIters = 400

	u, _, err := cpu.SolveElasticity(grid, k0, mod, alc.Constraints, alc.TotalForces(grid, rho), sCfg)
	if err != nil {
		t.Fatalf("SolveElasticity: %v", err)
	}
	elems := grid.Levels[0].ElemNodes
	dfGrav := alc.ElementGravityDerivative()

	// 1) Analytic p-norm von Mises stress sensitivity:
	stEval := opt.EvalPNormStressCPU(elems, len(u), s0, rho, u, 8.0, 1e-6)
	lamS, _, err := cpu.SolveElasticity(grid, k0, mod, alc.Constraints, stEval.AdjointRHS, sCfg)
	if err != nil {
		t.Fatalf("Adjoint stress solve: %v", err)
	}
	// Verify via OptimizeConfig hook / CompleteAdjointSensitivity against central finite differences!
	// Use StressEvaluator path via single-element perturbations:
	var tipNodes []int32
	for nid, pt := range grid.NodeCoords {
		if pt[0] >= 15.9 {
			tipNodes = append(tipNodes, int32(nid))
		}
	}
	dEval := opt.EvalPNormDisplacementCPU(u, tipNodes, 8.0, 1e-6)
	lamD, _, err := cpu.SolveElasticity(grid, k0, mod, alc.Constraints, dEval.AdjointRHS, sCfg)
	if err != nil {
		t.Fatalf("Adjoint disp solve: %v", err)
	}
	gradDisp := opt.CompleteAdjointSensitivity(elems, k0, u, lamD, dE, nil, dfGrav)

	// Also verify stress gradient via RunMMAOptimize's internal CPU evaluator by checking central FD on 5 elements:
	const eps = 1e-6
	var errStressSq, refStressSq, errDispSq, refDispSq float64
	// Compute analytic stress gradient by calling EvalPNormStressCPU at rho+-eps:
	for _, idx := range []int{0, nElem / 4, nElem / 2, (3 * nElem) / 4, nElem - 1} {
		rhoP := append([]float64(nil), rho...)
		rhoM := append([]float64(nil), rho...)
		rhoP[idx] += eps
		rhoM[idx] -= eps
		modP, modM := append([]float64(nil), mod...), append([]float64(nil), mod...)
		modP[idx], _ = cpu.ModifiedSIMPModulus(rhoP[idx], e0, eMin, penalty)
		modM[idx], _ = cpu.ModifiedSIMPModulus(rhoM[idx], e0, eMin, penalty)
		uP, _, _ := cpu.SolveElasticity(grid, k0, modP, alc.Constraints, alc.TotalForces(grid, rhoP), sCfg)
		uM, _, _ := cpu.SolveElasticity(grid, k0, modM, alc.Constraints, alc.TotalForces(grid, rhoM), sCfg)

		sP := opt.EvalPNormStressCPU(elems, len(u), s0, rhoP, uP, 8.0, 1e-6).PNormMPa
		sM := opt.EvalPNormStressCPU(elems, len(u), s0, rhoM, uM, 8.0, 1e-6).PNormMPa
		fdS := (sP - sM) / (2 * eps)

		// Analytic partial + implicit:
		rt := rho[idx]
		vm := stEval.ElemStressMPa[idx] / math.Sqrt(rt)
		we := (1.0 / float64(nElem)) * math.Pow(stEval.ElemStressMPa[idx]/stEval.PNormMPa, 7.0)
		partial := 0.5 * we * vm / math.Sqrt(rt)
		partials := make([]float64, nElem)
		partials[idx] = partial
		anS := opt.CompleteAdjointSensitivity(elems, k0, u, lamS, dE, partials, dfGrav)[idx]

		errStressSq += (anS - fdS) * (anS - fdS)
		refStressSq += fdS * fdS

		dP := opt.EvalPNormDisplacementCPU(uP, tipNodes, 8.0, 1e-6).PNormMM
		dM := opt.EvalPNormDisplacementCPU(uM, tipNodes, 8.0, 1e-6).PNormMM
		fdD := (dP - dM) / (2 * eps)
		anD := gradDisp[idx]
		errDispSq += (anD - fdD) * (anD - fdD)
		refDispSq += fdD * fdD
	}
	relStressErr := math.Sqrt(errStressSq / max(refStressSq, 1e-30))
	relDispErr := math.Sqrt(errDispSq / max(refDispSq, 1e-30))
	t.Logf("FD vs Adjoint relative error: stress=%e, displacement=%e", relStressErr, relDispErr)
	if relStressErr > 1e-5 || relDispErr > 1e-5 {
		t.Fatalf("expected <1e-5 FD vs adjoint gradient error, got stress=%e disp=%e", relStressErr, relDispErr)
	}
	_ = lamS
}

// TestStressConstrained3DLBracketMeetsSafetyFactor checks the limit and the mass reduction
// on a coarse mesh. The 2 mm elements cannot resolve a rounded corner; the fine-mesh
// comparison is TestStressLimitRemovesReEntrantCornerConcentration in package gpu (#11).
func TestStressConstrained3DLBracketMeetsSafetyFactor(t *testing.T) {
	// Classic 3D L-Bracket benchmark (#11 Acceptance Criterion):
	// Outer 40 x 8 x 40 mm envelope minus upper-right [16..40] x [0..8] x [16..40] mm Obstacle,
	// forming a sharp 90-degree re-entrant inner corner at (x=16, z=16).
	pTop := voxel.BuildBoxMesh("P_TOP", model.RolePreserve, [3]float64{0, 0, 36}, [3]float64{16, 8, 40})
	pTip := voxel.BuildBoxMesh("P_TIP", model.RolePreserve, [3]float64{36, 0, 8}, [3]float64{40, 8, 16})
	obsCut := voxel.BuildBoxMesh("O_CUT", model.RoleObstacle, [3]float64{16, -2, 16}, [3]float64{42, 10, 42})
	seed := voxel.BuildBoxMesh("S_FULL", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{40, 8, 40})

	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{
		Meshes: []*voxel.WeldedMesh{pTop, pTip, obsCut, seed}, PitchMM: 2.0, ExactEnvelope: true,
	})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU(L-bracket): %v", err)
	}
	meshes := map[string]*voxel.WeldedMesh{"P_TOP": pTop, "P_TIP": pTip}
	alc, err := bc.AssembleLoadCase(grid, meshes, model.LoadCase{
		ID:          "LC_LBRACKET",
		Constraints: []model.StructuralConstraint{{ID: "C_TOP", Kind: model.ConstraintFixed, BodyID: "P_TOP", FaceKey: "F_ZMAX"}},
		Loads:       []model.StructuralLoad{{ID: "L_TIP", Kind: model.LoadForce, BodyID: "P_TIP", FaceKey: "F_XMAX", Magnitude: 1150, Direction: types.Vector{Z: -1}}},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase: %v", err)
	}

	mat := model.MaterialCandidate{ID: "AL", YoungsMPa: 68900, Poisson: 0.33, DensityKgM3: 2700, YieldMPa: 276}
	cfg := opt.DefaultOptimizeConfig(mat, model.Objective{Goal: model.GoalMinimizeMass, SafetyFactor: 2.0})
	cfg.InitVolFrac = 0.85
	cfg.FilterRadiusMM = 3.2
	cfg.MaxSteps = 32
	cfg.BetaStart = 1.0
	cfg.BetaMax = 4.0
	cfg.BetaPeriod = 10
	cfg.MMA.MoveLimit = 0.15

	res, err := opt.RunMMAOptimize(grid, []*bc.AssembledLoadCase{alc}, cfg)
	if err != nil {
		t.Fatalf("RunMMAOptimize(L-bracket): %v", err)
	}
	first := res.History[0]
	last := res.Final
	allowMPa := mat.YieldMPa / 2.0 // 138.0 MPa

	// Measure sharp 90-deg re-entrant vertex voxel at (x in [14..16], z in [14..16])
	// vs the rounded diagonal inner arch band (x in [9..14], z in [9..14]):
	var sharpCornerRho, inboardFilletRho float64
	var nSharp, nInboard int
	grid.ForEachSolidVoxel(func(eIdx, vx, vy, vz int, _ voxel.VoxelFlag) {
		pt := grid.VoxelCenterMM(vx, vy, vz)
		_ = vy
		if pt[0] > 14 && pt[0] < 16 && pt[2] > 14 && pt[2] < 16 {
			sharpCornerRho += res.PhysicalRho[eIdx]
			nSharp++
		}
		if pt[0] > 9 && pt[0] < 14 && pt[2] > 9 && pt[2] < 14 {
			inboardFilletRho += res.PhysicalRho[eIdx]
			nInboard++
		}
	})
	avgSharp := sharpCornerRho / float64(max(nSharp, 1))
	avgInboard := inboardFilletRho / float64(max(nInboard, 1))
	t.Logf("3D L-Bracket MinimizeMass(SF>=2.0): step1(vol=%.3f maxStress=%.1f MPa SF=%.2f) -> final(vol=%.3f maxStress=%.1f MPa SF=%.2f allow=%.1f MPa) sharpCornerRho=%.3f inboardFilletRho=%.3f",
		first.VolFrac, first.MaxStressMPa, first.MinSafetyFactor, last.VolFrac, last.MaxStressMPa, last.MinSafetyFactor, allowMPa, avgSharp, avgInboard)

	if last.MaxStressMPa > allowMPa*1.05 {
		t.Fatalf("expected max von Mises stress <= 1.05 * (sigma_yield / 2.0) = %.2f MPa, got %.2f MPa (SF=%.2f)",
			allowMPa*1.05, last.MaxStressMPa, last.MinSafetyFactor)
	}
	if last.VolFrac >= 0.85 {
		t.Fatalf("expected Minimize Mass to remove significant non-load-bearing mass, got volFrac=%.3f", last.VolFrac)
	}
	if avgInboard <= 0.30 {
		t.Fatalf("expected substantial inboard arch reinforcement around re-entrant corner, got inboardFilletRho=%.3f", avgInboard)
	}
}

func TestMultiLoadCaseMaximizeStiffnessWithMassAndDisplacementLimits(t *testing.T) {
	pRoot := voxel.BuildBoxMesh("P_ROOT", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{4, 12, 12})
	pTip := voxel.BuildBoxMesh("P_TIP", model.RolePreserve, [3]float64{20, 0, 0}, [3]float64{24, 12, 12})
	seed := voxel.BuildBoxMesh("SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{24, 12, 12})
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{
		Meshes: []*voxel.WeldedMesh{pRoot, pTip, seed}, PitchMM: 4.0, ExactEnvelope: true,
	})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	meshes := map[string]*voxel.WeldedMesh{"P_ROOT": pRoot, "P_TIP": pTip}
	lc1, _ := bc.AssembleLoadCase(grid, meshes, model.LoadCase{
		ID:          "LC_Z",
		Constraints: []model.StructuralConstraint{{ID: "C1", Kind: model.ConstraintFixed, BodyID: "P_ROOT", FaceKey: "F_XMIN"}},
		Loads:       []model.StructuralLoad{{ID: "LZ", Kind: model.LoadForce, BodyID: "P_TIP", FaceKey: "F_XMAX", Magnitude: 60, Direction: types.Vector{Z: -1}}},
	}, 2700, nil)
	lc2, _ := bc.AssembleLoadCase(grid, meshes, model.LoadCase{
		ID:          "LC_Y",
		Constraints: []model.StructuralConstraint{{ID: "C2", Kind: model.ConstraintFixed, BodyID: "P_ROOT", FaceKey: "F_XMIN"}},
		Loads:       []model.StructuralLoad{{ID: "LY", Kind: model.LoadForce, BodyID: "P_TIP", FaceKey: "F_XMAX", Magnitude: 60, Direction: types.Vector{Y: 1}}},
	}, 2700, nil)

	mat := model.MaterialCandidate{ID: "AL", YoungsMPa: 68900, Poisson: 0.33, DensityKgM3: 2700, YieldMPa: 276}
	cfg := opt.DefaultOptimizeConfig(mat, model.Objective{
		Goal: model.GoalMaximizeStiffness, SafetyFactor: 2.0, MaxDisplacementMM: 0.30,
	})
	cfg.TargetVolFrac = 0.45
	cfg.InitVolFrac = 0.45
	cfg.MaxSteps = 40
	cfg.FilterRadiusMM = 4.5

	res, err := opt.RunMMAOptimize(grid, []*bc.AssembledLoadCase{lc1, lc2}, cfg)
	if err != nil {
		t.Fatalf("RunMMAOptimize(MaximizeStiffness): %v", err)
	}
	last := res.Final
	t.Logf("best design: %+v", last)
	if !res.LimitsMet || last.MinSafetyFactor < 1.98 {
		t.Fatalf("limits met=%v SF=%.3f (expected every limit met and SF >= 1.98)", res.LimitsMet, last.MinSafetyFactor)
	}
	if last.VolFrac > 0.46 || last.MaxDisplacementMM > 0.305 {
		t.Fatalf("expected mass & displacement limits satisfied, got volFrac=%.3f maxDisp=%.4f mm", last.VolFrac, last.MaxDisplacementMM)
	}
}
