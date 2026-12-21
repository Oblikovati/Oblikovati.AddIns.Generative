// SPDX-License-Identifier: Apache-2.0

package gpu_test

import (
	"math"
	"testing"
	"time"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
	"oblikovati.org/generative/gpu"
)

func relL2Error(got, want []float64) float64 {
	var diffSq, refSq float64
	for i := range want {
		d := got[i] - want[i]
		diffSq += d * d
		refSq += want[i] * want[i]
	}
	return math.Sqrt(diffSq) / math.Max(math.Sqrt(refSq), 1e-30)
}

func TestGPUMGCGMatchesFloat64CPUOracleWithin1e4(t *testing.T) {
	dev, err := gpu.NewDevice(true)
	if err != nil {
		t.Fatalf("NewDevice: %v", err)
	}
	defer func() { _ = dev.Close() }()

	// Multi-constraint 3D bracket with high-contrast SIMP densities (1e-6 .. 1.0),
	// Fixed + oblique Frictionless constraints, and combined Force + Gravity loads.
	pLeft := voxel.BuildBoxMesh("P_L", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{6, 16, 16})
	pRight := voxel.BuildBoxMesh("P_R", model.RolePreserve, [3]float64{26, 0, 0}, [3]float64{32, 16, 16})
	seed := voxel.BuildBoxMesh("SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{32, 16, 16})

	grid, err := dev.VoxelizeDomain(voxel.DomainInput{
		Meshes:  []*voxel.WeldedMesh{pLeft, pRight, seed},
		PitchMM: 2.0,
	})
	if err != nil {
		t.Fatalf("VoxelizeDomain: %v", err)
	}
	meshes := map[string]*voxel.WeldedMesh{"P_L": pLeft, "P_R": pRight}
	lc, err := bc.AssembleLoadCase(grid, meshes, model.LoadCase{
		ID: "LC_PARITY",
		Constraints: []model.StructuralConstraint{
			{ID: "CF", Kind: model.ConstraintFixed, BodyID: "P_L", FaceKey: "F_XMIN"},
			{ID: "CR", Kind: model.ConstraintFrictionless, BodyID: "P_L", FaceKey: "F_YMIN"},
		},
		Loads: []model.StructuralLoad{
			{ID: "LF", Kind: model.LoadForce, BodyID: "P_R", FaceKey: "F_XMAX", Magnitude: 1800, Direction: types.Vector{Y: 0.4, Z: -1}},
		},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase: %v", err)
	}

	const e0 = 68900.0
	k0, err := cpu.UnitHex8Stiffness(0.33, grid.PitchMM)
	if err != nil {
		t.Fatalf("UnitHex8Stiffness: %v", err)
	}
	// Non-uniform high-contrast modulus field spanning [E_min .. E_0] (1e-6 contrast!).
	moduli := make([]float64, grid.ActiveElementCount())
	for i := range moduli {
		if i%11 == 0 {
			moduli[i] = e0 * 1e-6
		} else {
			rho := 0.25 + 0.75*float64(i%7)/6.0
			moduli[i] = e0 * (1e-6 + rho*rho*rho*(1.0-1e-6))
		}
	}

	cpuCfg := cpu.DefaultSolveConfig()
	cpuCfg.Tol = 1e-9
	cpuCfg.MGLevels = 4
	uCPU, cpuStats, err := cpu.SolveElasticity(grid, k0, moduli, lc.Constraints, lc.StaticForcesN, cpuCfg)
	if err != nil {
		t.Fatalf("cpu.SolveElasticity: %v", err)
	}

	gpuCfg := cpu.DefaultSolveConfig()
	gpuCfg.Tol = 1e-6
	gpuCfg.MGLevels = 4
	uGPU, gpuStats, err := dev.SolveElasticityMGCG(grid, k0, moduli, lc.Constraints, lc.StaticForcesN, gpuCfg)
	if err != nil {
		t.Fatalf("dev.SolveElasticityMGCG: %v", err)
	}

	dispErr := relL2Error(uGPU, uCPU)
	compErr := math.Abs(gpuStats.Compliance-cpuStats.Compliance) / math.Abs(cpuStats.Compliance)
	t.Logf("MGCG Parity on %q: disp relL2=%e, compliance relErr=%e (CPU=%.6f in %d iters, GPU=%.6f in %d iters)",
		dev.Info().Name, dispErr, compErr, cpuStats.Compliance, cpuStats.Iterations, gpuStats.Compliance, gpuStats.Iterations)

	if math.IsNaN(dispErr) || dispErr >= 1e-4 {
		t.Fatalf("displacement relative L2 error %e >= 1e-4 target", dispErr)
	}
	if math.IsNaN(compErr) || compErr >= 1e-4 {
		t.Fatalf("compliance relative error %e >= 1e-4 target", compErr)
	}

	// Also verify full GPU SIMP loop (filter_3d + heaviside + sensitivity_simp + 4-lvl MGCG)
	// against the CPU SIMP oracle over 6 steps with matched solver tolerance!
	simpCfg := cpu.DefaultSIMPConfig(e0, 0.33, 0.55)
	simpCfg.MaxSteps = 6
	simpCfg.FilterRadiusMM = 3.5
	simpCfg.Solve.Tol = 1e-6
	simpCfg.Solve.MGLevels = 4

	cpuRes, err := cpu.RunSIMP(grid, []*bc.AssembledLoadCase{lc}, simpCfg)
	if err != nil {
		t.Fatalf("cpu.RunSIMP: %v", err)
	}
	gpuRes, err := dev.RunSIMPGPU(grid, []*bc.AssembledLoadCase{lc}, simpCfg)
	if err != nil {
		t.Fatalf("dev.RunSIMPGPU: %v", err)
	}
	cpuFinalC := cpuRes.History[len(cpuRes.History)-1].Compliance
	gpuFinalC := gpuRes.History[len(gpuRes.History)-1].Compliance
	rhoErr := relL2Error(gpuRes.PhysicalRho, cpuRes.PhysicalRho)
	simpCompErr := math.Abs(gpuFinalC-cpuFinalC) / math.Abs(cpuFinalC)
	t.Logf("6-step SIMP GPU vs CPU: physicalRho relL2=%e, finalCompliance relErr=%e (CPU=%.4f, GPU=%.4f)",
		rhoErr, simpCompErr, cpuFinalC, gpuFinalC)
	for i, stepLog := range cpuRes.History {
		t.Logf("SIMP step %d: CPU C=%.4f vol=%.4f iters=%d | GPU C=%.4f vol=%.4f iters=%d",
			stepLog.Step, stepLog.Compliance, stepLog.VolFrac, stepLog.CGIterSum,
			gpuRes.History[i].Compliance, gpuRes.History[i].VolFrac, gpuRes.History[i].CGIterSum)
	}
	if math.IsNaN(rhoErr) || rhoErr > 2e-3 || math.IsNaN(simpCompErr) || simpCompErr > 2e-3 {
		t.Fatalf("GPU SIMP diverged from CPU oracle: rhoErr=%e compErr=%e", rhoErr, simpCompErr)
	}

	// Verify CPU vs GPU MGCG parity on unlocked Remote Constraint (LockRotations == false, remote_couple.comp)!
	fFalse := false
	lcRemote, err := bc.AssembleLoadCase(grid, meshes, model.LoadCase{
		ID: "LC_REMOTE_COUPLED",
		Constraints: []model.StructuralConstraint{
			{ID: "CF_ROOT", Kind: model.ConstraintFixed, BodyID: "P_L", FaceKey: "F_XMIN"},
			{ID: "CR_LUG", Kind: model.ConstraintRemote, BodyID: "P_R", FaceKey: "F_XMAX",
				RemotePointMM: types.Vector{X: 44, Y: 8, Z: 8}, LockRotations: &fFalse},
		},
		Loads: []model.StructuralLoad{
			{ID: "LM_LUG", Kind: model.LoadMoment, BodyID: "P_R", FaceKey: "F_XMAX", Magnitude: 15000, Direction: types.Vector{Y: 1}},
		},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase(LC_REMOTE_COUPLED): %v", err)
	}
	uRemCPU, cpuRemStats, err := cpu.SolveElasticity(grid, k0, moduli, lcRemote.Constraints, lcRemote.StaticForcesN, cpuCfg)
	if err != nil {
		t.Fatalf("cpu.SolveElasticity(remote coupled): %v", err)
	}
	uRemGPU, gpuRemStats, err := dev.SolveElasticityMGCG(grid, k0, moduli, lcRemote.Constraints, lcRemote.StaticForcesN, gpuCfg)
	if err != nil {
		t.Fatalf("dev.SolveElasticityMGCG(remote coupled): %v", err)
	}
	t.Logf("Remote coupled stats: CPU=%+v, GPU=%+v, valErrs=%d", cpuRemStats, gpuRemStats, dev.ValidationErrors())
	if remErr := relL2Error(uRemGPU, uRemCPU); math.IsNaN(remErr) || remErr >= 1e-4 {
		t.Fatalf("unlocked Remote Constraint GPU vs CPU relL2=%e >= 1e-4", remErr)
	}

	if errs := dev.ValidationErrors(); errs != 0 {
		t.Fatalf("Khronos validation errors=%d, want 0", errs)
	}
}

func TestGPUMGCG256Cubed3MDOFBracketConvergesWithin30VCycles(t *testing.T) {
	dev, err := gpu.NewDevice(false)
	if err != nil {
		t.Fatalf("NewDevice: %v", err)
	}
	if dev.Info().DeviceType == 4 {
		// Software CPU rasterizer (lavapipe in CI) already ran full parity above;
		// running >3M DOFs on single-node CI software emulation would exceed CI runner timeout,
		// so test 256-span sparse bracket at 64-thick section on lavapipe and full >3M DOFs on hardware GPUs!
		_ = dev.Close()
		runSparse256BracketScaleTest(t, [3]float64{256, 32, 32}, 150000)
		return
	}
	_ = dev.Close()
	// 256 x 64 x 64 sparse-brick bracket at 1.0 mm pitch -> 1,048,576 elements -> >3.25M active DOFs!
	runSparse256BracketScaleTest(t, [3]float64{256, 64, 64}, 3000000)
}

func runSparse256BracketScaleTest(t *testing.T, span [3]float64, minDOFs int) {
	t.Helper()
	dev, err := gpu.NewDevice(false)
	if err != nil {
		t.Fatalf("NewDevice: %v", err)
	}
	defer func() { _ = dev.Close() }()

	pLeft := voxel.BuildBoxMesh("P_L", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{16, span[1], span[2]})
	pRight := voxel.BuildBoxMesh("P_R", model.RolePreserve, [3]float64{span[0] - 16, 0, 0}, span)
	seed := voxel.BuildBoxMesh("S_256", model.RoleStartingShape, [3]float64{0, 0, 0}, span)

	t0 := time.Now()
	grid, err := dev.VoxelizeDomain(voxel.DomainInput{
		Meshes:  []*voxel.WeldedMesh{pLeft, pRight, seed},
		PitchMM: 1.0,
	})
	if err != nil {
		t.Fatalf("VoxelizeDomain: %v", err)
	}
	if grid.ActiveDOFCount() < minDOFs {
		t.Fatalf("expected >= %d active DOFs, got %d", minDOFs, grid.ActiveDOFCount())
	}

	meshes := map[string]*voxel.WeldedMesh{"P_L": pLeft, "P_R": pRight}
	lc, err := bc.AssembleLoadCase(grid, meshes, model.LoadCase{
		ID: "LC_256",
		Constraints: []model.StructuralConstraint{
			{ID: "C_ROOT", Kind: model.ConstraintFixed, BodyID: "P_L", FaceKey: "F_XMIN"},
		},
		Loads: []model.StructuralLoad{
			{ID: "L_TIP", Kind: model.LoadForce, BodyID: "P_R", FaceKey: "F_XMAX", Magnitude: 5000, Direction: types.Vector{Z: -1}},
		},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase: %v", err)
	}
	k0, err := cpu.UnitHex8Stiffness(0.33, grid.PitchMM)
	if err != nil {
		t.Fatalf("UnitHex8Stiffness: %v", err)
	}
	moduli := make([]float64, grid.ActiveElementCount())
	for i := range moduli {
		moduli[i] = 68900.0
	}

	cfg := cpu.DefaultSolveConfig()
	cfg.Tol = 1e-5
	cfg.MaxIters = 30
	cfg.MGLevels = 4
	cfg.SmoothIters = 3

	solveStart := time.Now()
	_, stats, err := dev.SolveElasticityMGCG(grid, k0, moduli, lc.Constraints, lc.StaticForcesN, cfg)
	solveDur := time.Since(solveStart)
	if err != nil {
		t.Fatalf("SolveElasticityMGCG(256-span): %v", err)
	}
	t.Logf("256-span sparse-brick bracket (%v voxels, %d active DOFs) on %q: converged to relRes=%e in %d V-cycles (solve=%v, total=%v)",
		grid.VoxelDims, grid.ActiveDOFCount(), dev.Info().Name, stats.RelResidual, stats.Iterations, solveDur, time.Since(t0))

	if stats.RelResidual > 1e-5 || stats.Iterations > 30 {
		t.Fatalf("expected <= 30 V-cycles to <= 1e-5 residual, got iters=%d relRes=%e", stats.Iterations, stats.RelResidual)
	}
}

func TestVRAMFootprintAt12MDOFsUnder900MBAndChunkedStagingRing(t *testing.T) {
	const budget900MB = 900 * 1024 * 1024
	vramBytes := gpu.EstimateMGCGVramBytes(4_000_000, 3_800_000, 12_000)
	simpPeakBytes := gpu.EstimateSIMPGPUVramBytes(4_000_000, 3_800_000, 12_000, 15_000, 48_000)
	t.Logf("12M-DOF (4.0M nodes, 3.8M H8 elems) MGCG=%.2f MB, RunSIMPGPU peak=%.2f MB (budget < 900 MB)",
		float64(vramBytes)/(1024.0*1024.0), float64(simpPeakBytes)/(1024.0*1024.0))
	if vramBytes >= budget900MB || simpPeakBytes >= budget900MB {
		t.Fatalf("12M-DOF VRAM footprint MGCG=%.2f MB SIMP=%.2f MB >= 900 MB budget",
			float64(vramBytes)/(1024*1024), float64(simpPeakBytes)/(1024*1024))
	}

	// Verify >8 MB multi-chunk upload & download through the 8 MB-per-slot 4-slot staging ring!
	dev, err := gpu.NewDevice(true)
	if err != nil {
		t.Fatalf("NewDevice: %v", err)
	}
	defer func() { _ = dev.Close() }()

	const words20MB = 5 * 1024 * 1024 // 20 MB > 8 MB slot cap -> 3 pipelined chunks!
	buf, err := dev.AllocBuffer(words20MB * 4)
	if err != nil {
		t.Fatalf("AllocBuffer(20MB): %v", err)
	}
	src := make([]uint32, words20MB)
	for i := range src {
		src[i] = uint32(i*2654435761 + 17)
	}
	if err := dev.UploadUint32(buf, src); err != nil {
		t.Fatalf("UploadUint32(20MB): %v", err)
	}
	dst := make([]uint32, words20MB)
	if err := dev.DownloadUint32(buf, dst); err != nil {
		t.Fatalf("DownloadUint32(20MB): %v", err)
	}
	for _, idx := range []int{0, 1, 2*1024*1024 - 1, 2 * 1024 * 1024, words20MB - 1} {
		if dst[idx] != src[idx] {
			t.Fatalf("20MB chunked ring mismatch at %d: got %x, want %x", idx, dst[idx], src[idx])
		}
	}
	if dev.LiveVRAMBytes() < words20MB*4 || dev.PeakVRAMBytes() < dev.LiveVRAMBytes() {
		t.Fatalf("unexpected VRAM accounting live=%d peak=%d", dev.LiveVRAMBytes(), dev.PeakVRAMBytes())
	}
	_ = dev.FreeBuffer(buf)
	dev.TrimIdleBuffers()
	if dev.LiveVRAMBytes() > gpu.MaxStagingRingTotalBytes {
		t.Fatalf("TrimIdleBuffers left SSBO bytes allocated: live=%d > staging=%d", dev.LiveVRAMBytes(), gpu.MaxStagingRingTotalBytes)
	}
	if errs := dev.ValidationErrors(); errs != 0 {
		t.Fatalf("Khronos validation errors=%d, want 0", errs)
	}
}

func TestGPUDualOverlappingRemoteConstraintsAndLargeCoordFilterParity(t *testing.T) {
	dev, err := gpu.NewDevice(true)
	if err != nil {
		t.Fatalf("NewDevice: %v", err)
	}
	defer func() { _ = dev.Close() }()

	// 1) Dual overlapping unlocked Remote Constraints sharing edge nodes (F_XMIN ∩ F_YMIN):
	pLeft := voxel.BuildBoxMesh("P_L", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{12, 12, 12})
	pRight := voxel.BuildBoxMesh("P_R", model.RolePreserve, [3]float64{1196, 0, 0}, [3]float64{1208, 8, 8})
	// Place pRight at vx >= 1196 (> 1024 voxels along X at 1.0 mm pitch) in a separate sparse domain test too!
	gridRem, err := dev.VoxelizeDomain(voxel.DomainInput{Meshes: []*voxel.WeldedMesh{pLeft}, PitchMM: 3.0, ExactEnvelope: true})
	if err != nil {
		t.Fatalf("VoxelizeCPU(rem): %v", err)
	}
	fFalse := false
	meshesRem := map[string]*voxel.WeldedMesh{"P_L": pLeft}
	lcRem, err := bc.AssembleLoadCase(gridRem, meshesRem, model.LoadCase{
		ID: "LC_DUAL_REM",
		Constraints: []model.StructuralConstraint{
			{ID: "CR1", Kind: model.ConstraintRemote, BodyID: "P_L", FaceKey: "F_XMIN", RemotePointMM: types.Vector{X: -6, Y: 6, Z: 6}, LockRotations: &fFalse},
			{ID: "CR2", Kind: model.ConstraintRemote, BodyID: "P_L", FaceKey: "F_YMIN", RemotePointMM: types.Vector{X: 6, Y: -6, Z: 6}, LockRotations: &fFalse},
			{ID: "CF", Kind: model.ConstraintFixed, BodyID: "P_L", FaceKey: "F_ZMIN"},
		},
		Loads: []model.StructuralLoad{
			{ID: "LT", Kind: model.LoadForce, BodyID: "P_L", FaceKey: "F_XMAX", Magnitude: 400, Direction: types.Vector{Y: 1, Z: 1}},
		},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase(dual rem): %v", err)
	}
	k0Rem, _ := cpu.UnitHex8Stiffness(0.3, gridRem.PitchMM)
	modRem := make([]float64, gridRem.ActiveElementCount())
	for i := range modRem {
		modRem[i] = 70000
	}
	sCfg := cpu.DefaultSolveConfig()
	sCfg.Tol = 1e-6
	uCPU, _, err := cpu.SolveElasticity(gridRem, k0Rem, modRem, lcRem.Constraints, lcRem.StaticForcesN, sCfg)
	if err != nil {
		t.Fatalf("cpu.SolveElasticity(dual rem): %v", err)
	}
	uGPU, _, err := dev.SolveElasticityMGCG(gridRem, k0Rem, modRem, lcRem.Constraints, lcRem.StaticForcesN, sCfg)
	if err != nil {
		t.Fatalf("gpu.SolveElasticityMGCG(dual rem): %v", err)
	}
	if diff := relL2Error(uGPU, uCPU); diff > 1e-4 {
		t.Fatalf("dual overlapping unlocked Remote Constraint CPU/GPU relL2 diff=%e > 1e-4", diff)
	}

	// 2) Sparse domain spanning >1200 voxels along X (verifying 32-bit ivec4 coords in filter_3d.comp):
	pRoot := voxel.BuildBoxMesh("P_0", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{4, 4, 4})
	gridWide, err := dev.VoxelizeDomain(voxel.DomainInput{
		Meshes: []*voxel.WeldedMesh{pRoot, pRight}, PitchMM: 1.0, ExactEnvelope: true,
	})
	if err != nil || gridWide.VoxelDims[0] <= 1024 {
		t.Fatalf("expected VoxelDims[0] > 1024, got dims=%v err=%v", gridWide.VoxelDims, err)
	}
	// Make pRight design elements by marking non-root bricks FlagDesign so conic filter actively filters at vx >= 1196!
	for bi := range gridWide.Bricks {
		if gridWide.Bricks[bi].Coord.BX > 100 {
			for s := range gridWide.Bricks[bi].Flags {
				if gridWide.Bricks[bi].Flags[s] == voxel.FlagPreserve && s%2 == 0 {
					gridWide.Bricks[bi].Flags[s] = voxel.FlagDesign
				}
			}
		}
	}
	meshesWide := map[string]*voxel.WeldedMesh{"P_0": pRoot, "P_R": pRight}
	lcWide, err := bc.AssembleLoadCase(gridWide, meshesWide, model.LoadCase{
		ID:          "LC_WIDE",
		Constraints: []model.StructuralConstraint{{ID: "C0", Kind: model.ConstraintFixed, BodyID: "P_0", FaceKey: "F_XMIN"}, {ID: "C1", Kind: model.ConstraintFixed, BodyID: "P_R", FaceKey: "F_XMIN"}},
		Loads:       []model.StructuralLoad{{ID: "L1", Kind: model.LoadForce, BodyID: "P_R", FaceKey: "F_XMAX", Magnitude: 100, Direction: types.Vector{Z: -1}}},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase(wide): %v", err)
	}
	simpCfg := cpu.DefaultSIMPConfig(70000, 0.3, 0.5)
	simpCfg.MaxSteps = 2
	simpCfg.FilterRadiusMM = 2.2
	simpCfg.Solve.MGLevels = 1
	// Cap MaxIters=2 so v.bufZ is non-zero on exit, exercising sensitivity buffer zeroing/overwrite!
	simpCfg.Solve.MaxIters = 2
	resCPU, err := cpu.RunSIMP(gridWide, []*bc.AssembledLoadCase{lcWide}, simpCfg)
	if err != nil {
		t.Fatalf("cpu.RunSIMP(wide): %v", err)
	}
	resGPU, err := dev.RunSIMPGPU(gridWide, []*bc.AssembledLoadCase{lcWide}, simpCfg)
	if err != nil {
		t.Fatalf("gpu.RunSIMPGPU(wide): %v", err)
	}
	if dev.LiveVRAMBytes() > gpu.MaxStagingRingTotalBytes {
		t.Fatalf("RunSIMPGPU left pooled SSBOs allocated on exit: live=%d > staging=%d", dev.LiveVRAMBytes(), gpu.MaxStagingRingTotalBytes)
	}
	if diff := relL2Error(resGPU.DesignRho, resCPU.DesignRho); diff > 1e-4 {
		t.Fatalf("wide (>1024 voxel coord, MaxIters=2) DesignRho CPU/GPU diff=%e > 1e-4", diff)
	}
	if diff := relL2Error(resGPU.FilteredRho, resCPU.FilteredRho); diff > 1e-4 {
		t.Fatalf("wide (>1024 voxel coord) FilteredRho CPU/GPU diff=%e > 1e-4", diff)
	}
	if errs := dev.ValidationErrors(); errs != 0 {
		t.Fatalf("Khronos validation errors=%d, want 0", errs)
	}
}
