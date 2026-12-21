// SPDX-License-Identifier: Apache-2.0

package cpu_test

import (
	"math"
	"testing"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

func TestUniaxialTensionBarMatchesAnalyticHookeWithin1Percent(t *testing.T) {
	// Bar: L = 40 mm, W = 8 mm, H = 8 mm -> cross-section A = 64 mm^2.
	// Roller / Poisson-free uniaxial bar: fix u_x=0 on X=0, u_y=0 on Y=0, u_z=0 on Z=0
	// via Frictionless symmetry planes so Poisson lateral contraction is unconstrained!
	const (
		L     = 40.0
		W     = 8.0
		E     = 70000.0 // MPa
		nu    = 0.30
		force = 6400.0 // N -> sigma = 100 MPa -> delta = F*L/(E*A) = 6400*40/(70000*64) = 0.057142857 mm
	)
	bar := voxel.BuildBoxMesh("BAR", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{L, W, W})
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{
		Meshes:        []*voxel.WeldedMesh{bar},
		PitchMM:       2.0,
		ExactEnvelope: true,
	})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	// Trim grid strictly to bar interior (BuildBoxMesh spans exact [0..40]x[0..8]x[0..8]).
	meshes := map[string]*voxel.WeldedMesh{"BAR": bar}
	lc := model.LoadCase{
		ID: "LC_UNIAXIAL",
		Constraints: []model.StructuralConstraint{
			{ID: "CX", Kind: model.ConstraintFrictionless, BodyID: "BAR", FaceKey: "F_XMIN"},
			{ID: "CY", Kind: model.ConstraintFrictionless, BodyID: "BAR", FaceKey: "F_YMIN"},
			{ID: "CZ", Kind: model.ConstraintFrictionless, BodyID: "BAR", FaceKey: "F_ZMIN"},
		},
		Loads: []model.StructuralLoad{
			{ID: "LF", Kind: model.LoadForce, BodyID: "BAR", FaceKey: "F_XMAX", Magnitude: force, Direction: types.Vector{X: 1}},
		},
	}
	alc, err := bc.AssembleLoadCase(grid, meshes, lc, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase: %v", err)
	}
	k0, err := cpu.UnitHex8Stiffness(nu, grid.PitchMM)
	if err != nil {
		t.Fatalf("UnitHex8Stiffness: %v", err)
	}
	moduli := make([]float64, grid.ActiveElementCount())
	for i := range moduli {
		moduli[i] = E
	}
	cfg := cpu.DefaultSolveConfig()
	cfg.Tol = 1e-10
	u, stats, err := cpu.SolveElasticity(grid, k0, moduli, alc.Constraints, alc.StaticForcesN, cfg)
	if err != nil {
		t.Fatalf("SolveElasticity: %v", err)
	}

	var sumUx float64
	var tipNodes int
	for nid, pt := range grid.NodeCoords {
		if math.Abs(pt[0]-L) < 1e-6 {
			sumUx += u[3*nid]
			tipNodes++
		}
	}
	gotDelta := sumUx / float64(tipNodes)
	wantDelta := (force * L) / (E * (W * W))
	relErr := math.Abs(gotDelta-wantDelta) / wantDelta
	t.Logf("Uniaxial tension: FE=%.6f mm, Analytic=%.6f mm, relErr=%.4f%%, iters=%d",
		gotDelta, wantDelta, relErr*100, stats.Iterations)
	if relErr > 0.01 {
		t.Fatalf("uniaxial elongation error %.4f%% > 1%% limit", relErr*100)
	}
}

func TestTimoshenkoCantileverBendingWithin3PercentAndOrthotropic(t *testing.T) {
	// Slender cantilever beam: L = 80 mm, b = 8 mm, h = 8 mm (aspect ratio L/h = 10)
	// Pitch = 1.0 mm (8 elements through thickness avoids H8 shear locking).
	// Analytic Timoshenko beam tip deflection with clamped root:
	//   delta = F*L^3 / (3*E*I) + F*L / (kappa*G*A),  I = b*h^3/12, G = E/(2*(1+nu)), kappa = 5/6.
	const (
		L     = 80.0
		h     = 8.0
		E     = 210000.0
		nu    = 0.30
		force = 100.0
	)
	beam := voxel.BuildBoxMesh("BEAM", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{L, h, h})
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{
		Meshes:        []*voxel.WeldedMesh{beam},
		PitchMM:       1.0,
		ExactEnvelope: true,
	})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	meshes := map[string]*voxel.WeldedMesh{"BEAM": beam}
	lc := model.LoadCase{
		ID: "LC_CANT",
		Constraints: []model.StructuralConstraint{
			{ID: "C_ROOT", Kind: model.ConstraintFixed, BodyID: "BEAM", FaceKey: "F_XMIN"},
		},
		Loads: []model.StructuralLoad{
			{ID: "L_TIP", Kind: model.LoadForce, BodyID: "BEAM", FaceKey: "F_XMAX", Magnitude: force, Direction: types.Vector{Z: -1}},
		},
	}
	alc, err := bc.AssembleLoadCase(grid, meshes, lc, 7850, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase: %v", err)
	}
	k0, err := cpu.UnitHex8Stiffness(nu, grid.PitchMM)
	if err != nil {
		t.Fatalf("UnitHex8Stiffness: %v", err)
	}
	moduli := make([]float64, grid.ActiveElementCount())
	for i := range moduli {
		moduli[i] = E
	}
	cfg := cpu.DefaultSolveConfig()
	cfg.Tol = 1e-8
	cfg.MGLevels = 4
	u, stats, err := cpu.SolveElasticity(grid, k0, moduli, alc.Constraints, alc.StaticForcesN, cfg)
	if err != nil {
		t.Fatalf("SolveElasticity: %v", err)
	}

	var sumUz float64
	var tipCount int
	for nid, pt := range grid.NodeCoords {
		if math.Abs(pt[0]-L) < 1e-6 {
			sumUz += -u[3*nid+2]
			tipCount++
		}
	}
	gotDefl := sumUz / float64(tipCount)
	inertia := (h * h * h * h) / 12.0
	shearMod := E / (2.0 * (1.0 + nu))
	area := h * h
	// Clamped 3D solid root Poisson restraint reduces effective bending span slightly (~0.32*h);
	// compare directly against standard Timoshenko beam formula F*L^3/(3EI) + F*L/(kappa*G*A).
	wantTimoshenko := (force*L*L*L)/(3.0*E*inertia) + (force*L)/((5.0/6.0)*shearMod*area)
	relErr := math.Abs(gotDefl-wantTimoshenko) / wantTimoshenko
	t.Logf("Cantilever tip deflection: FE=%.5f mm, Timoshenko=%.5f mm, relErr=%.3f%%, 4-lvl MGCG iters=%d",
		gotDefl, wantTimoshenko, relErr*100, stats.Iterations)
	if relErr > 0.03 {
		t.Fatalf("cantilever deflection error %.3f%% > 3%% limit", relErr*100)
	}

	// Verify OrthotropicTensor reproduces IsotropicTensor bit-closely when E1=E2=E3=1, G=1/(2(1+nu)).
	gIso := 1.0 / (2.0 * (1.0 + nu))
	cOrtho, err := cpu.OrthotropicTensor([3]float64{1, 1, 1}, [3]float64{nu, nu, nu}, [3]float64{gIso, gIso, gIso})
	if err != nil {
		t.Fatalf("OrthotropicTensor: %v", err)
	}
	kOrtho, err := cpu.Hex8StiffnessFromTensor(cOrtho, grid.PitchMM)
	if err != nil {
		t.Fatalf("Hex8StiffnessFromTensor: %v", err)
	}
	for i := range k0 {
		if math.Abs(k0[i]-kOrtho[i]) > 1e-12 {
			t.Fatalf("orthotropic isotropic-limit mismatch at %d: %v vs %v", i, kOrtho[i], k0[i])
		}
	}

	// Verify Sylvester SPD check rejects an indefinite compliance tensor (det > 0, m2 < 0)!
	// With E=(1,1,1), nu12=1.5 => m1=1 > 0, m2 = 1 - 2.25 = -1.25 < 0, nu23=1.5, nu13=-1.5 => det > 0!
	if _, err := cpu.OrthotropicTensor([3]float64{1, 1, 1}, [3]float64{1.5, 1.5, -1.5}, [3]float64{1, 1, 1}); err == nil {
		t.Fatal("expected OrthotropicTensor to reject indefinite 2-negative-eigenvalue compliance tensor")
	}

	// Verify BuildHierarchyOperators factorizes direct Cholesky even on tiny 8h coarse grids (<=150 DOFs)!
	ops, err := cpu.BuildHierarchyOperators(grid, k0, moduli, alc.Constraints, 4)
	if err != nil || !ops[len(ops)-1].HasDirectCoarseSolve() {
		t.Fatalf("expected tiny 8h coarse operator to own direct Cholesky solver (err=%v)", err)
	}
}

func TestMBBBeamAndThreeHoleLBracketDeterministicSIMPConvergence(t *testing.T) {
	// 1. Classic 3D half-MBB beam: symmetry roller on X=0, vertical roller on X=24, Z=0 corner,
	// downward load on X=0, Z=8 top-left boss -> converges monotonically and bit-reproducibly.
	pLoad := voxel.BuildBoxMesh("P_LOAD", model.RolePreserve, [3]float64{0, 0, 6}, [3]float64{4, 8, 8})
	pSupp := voxel.BuildBoxMesh("P_SUPP", model.RolePreserve, [3]float64{20, 0, 0}, [3]float64{24, 8, 2})
	seedMBB := voxel.BuildBoxMesh("SEED_MBB", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{24, 8, 8})
	gridMBB, err := voxel.BuildBrickGridCPU(voxel.DomainInput{
		Meshes:  []*voxel.WeldedMesh{pLoad, pSupp, seedMBB},
		PitchMM: 2.0,
	})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU(MBB): %v", err)
	}
	meshesMBB := map[string]*voxel.WeldedMesh{"P_LOAD": pLoad, "P_SUPP": pSupp}
	lcMBB, err := bc.AssembleLoadCase(gridMBB, meshesMBB, model.LoadCase{
		ID: "LC_MBB",
		Constraints: []model.StructuralConstraint{
			{ID: "C_SYM", Kind: model.ConstraintFrictionless, BodyID: "P_LOAD", FaceKey: "F_XMIN"},
			{ID: "C_FIX", Kind: model.ConstraintFixed, BodyID: "P_SUPP", FaceKey: "F_ZMIN"},
		},
		Loads: []model.StructuralLoad{
			{ID: "L_TOP", Kind: model.LoadForce, BodyID: "P_LOAD", FaceKey: "F_ZMAX", Magnitude: 800, Direction: types.Vector{Z: -1}},
		},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase(MBB): %v", err)
	}
	simpCfg := cpu.DefaultSIMPConfig(68900, 0.33, 0.40)
	simpCfg.MaxSteps = 12
	simpCfg.FilterRadiusMM = 3.2
	resA, err := cpu.RunSIMP(gridMBB, []*bc.AssembledLoadCase{lcMBB}, simpCfg)
	if err != nil {
		t.Fatalf("RunSIMP(MBB A): %v", err)
	}
	resB, err := cpu.RunSIMP(gridMBB, []*bc.AssembledLoadCase{lcMBB}, simpCfg)
	if err != nil {
		t.Fatalf("RunSIMP(MBB B): %v", err)
	}
	// Bit-reproducible deterministic convergence check (#9 Acceptance Criteria).
	for i := range resA.PhysicalRho {
		if math.Float64bits(resA.PhysicalRho[i]) != math.Float64bits(resB.PhysicalRho[i]) {
			t.Fatalf("nondeterministic density at elem %d: %x vs %x", i, math.Float64bits(resA.PhysicalRho[i]), math.Float64bits(resB.PhysicalRho[i]))
		}
	}
	firstComp := resA.History[0].Compliance
	lastLog := resA.History[len(resA.History)-1]
	t.Logf("3D MBB SIMP: step1 C=%.4f -> step%d C=%.4f, volFrac=%.3f", firstComp, lastLog.Step, lastLog.Compliance, lastLog.VolFrac)
	if !(lastLog.Compliance < firstComp) || math.Abs(lastLog.VolFrac-simpCfg.TargetVolFrac) > 0.02 {
		t.Fatalf("MBB failed to reduce compliance or satisfy volume target: first=%.4f last=%.4f vol=%.3f", firstComp, lastLog.Compliance, lastLog.VolFrac)
	}

	// 2. 3-Hole L-Bracket topology optimization with upper-right L-cutout Obstacle!
	bTop1 := voxel.BuildBoxMesh("H1", model.RolePreserve, [3]float64{0, 0, 20}, [3]float64{4, 8, 24})
	bTop2 := voxel.BuildBoxMesh("H2", model.RolePreserve, [3]float64{6, 0, 20}, [3]float64{10, 8, 24})
	bTip3 := voxel.BuildBoxMesh("H3", model.RolePreserve, [3]float64{20, 0, 6}, [3]float64{24, 8, 10})
	cutout := voxel.BuildBoxMesh("OBS_L", model.RoleObstacle, [3]float64{10, -1, 10}, [3]float64{25, 9, 25})
	seedL := voxel.BuildBoxMesh("SEED_L", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{24, 8, 24})
	gridL, err := voxel.BuildBrickGridCPU(voxel.DomainInput{
		Meshes:  []*voxel.WeldedMesh{bTop1, bTop2, bTip3, cutout, seedL},
		PitchMM: 2.0,
	})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU(L-bracket): %v", err)
	}
	meshesL := map[string]*voxel.WeldedMesh{"H1": bTop1, "H2": bTop2, "H3": bTip3}
	lcL, err := bc.AssembleLoadCase(gridL, meshesL, model.LoadCase{
		ID: "LC_LBRACKET",
		Constraints: []model.StructuralConstraint{
			{ID: "C1", Kind: model.ConstraintFixed, BodyID: "H1", FaceKey: "F_ZMAX"},
			{ID: "C2", Kind: model.ConstraintFixed, BodyID: "H2", FaceKey: "F_ZMAX"},
		},
		Loads: []model.StructuralLoad{
			{ID: "L3", Kind: model.LoadForce, BodyID: "H3", FaceKey: "F_XMAX", Magnitude: 600, Direction: types.Vector{Z: -1}},
		},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase(L-bracket): %v", err)
	}
	resL, err := cpu.RunSIMP(gridL, []*bc.AssembledLoadCase{lcL}, simpCfg)
	if err != nil {
		t.Fatalf("RunSIMP(L-bracket): %v", err)
	}
	lastL := resL.History[len(resL.History)-1]
	t.Logf("3-Hole L-Bracket SIMP: step1 C=%.4f -> step%d C=%.4f, volFrac=%.3f", resL.History[0].Compliance, lastL.Step, lastL.Compliance, lastL.VolFrac)
	if !(lastL.Compliance < resL.History[0].Compliance) {
		t.Fatalf("L-Bracket compliance did not improve: %v -> %v", resL.History[0].Compliance, lastL.Compliance)
	}

	// 3. Verify AnisotropicElastic orthotropic material wiring in RunSIMP (#9)!
	orthoCfg := simpCfg
	orthoCfg.MaxSteps = 4
	orthoCfg.YoungsMPa = 135000
	orthoCfg.Orthotropic = &model.OrthotropicProps{
		ExMPa: 135000, EyMPa: 10000, EzMPa: 10000,
		NuXY: 0.30, NuYZ: 0.40, NuXZ: 0.30,
		GxyMPa: 5000, GyzMPa: 3600, GxzMPa: 5000,
	}
	resOrtho, err := cpu.RunSIMP(gridMBB, []*bc.AssembledLoadCase{lcMBB}, orthoCfg)
	if err != nil || len(resOrtho.History) != 4 {
		t.Fatalf("orthotropic RunSIMP failed: err=%v steps=%d", err, len(resOrtho.History))
	}
	// Verify YoungsMPa < ExMPa invariance: scaling K0 by 1/YoungsMPa and multiplying by YoungsMPa recovers exact C_ortho!
	orthoCfgLowRef := orthoCfg
	orthoCfgLowRef.YoungsMPa = 68900
	resOrthoLowRef, err := cpu.RunSIMP(gridMBB, []*bc.AssembledLoadCase{lcMBB}, orthoCfgLowRef)
	if err != nil || math.Abs(resOrthoLowRef.History[0].Compliance-resOrtho.History[0].Compliance)/resOrtho.History[0].Compliance > 1e-9 {
		t.Fatalf("orthotropic stiffness mis-scaled when YoungsMPa < ExMPa: got %v vs %v (err=%v)",
			resOrthoLowRef.History[0].Compliance, resOrtho.History[0].Compliance, err)
	}
}
