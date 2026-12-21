// SPDX-License-Identifier: Apache-2.0

package opt_test

import (
	"math"
	"testing"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/voxel"
)

// boxGrid builds a solid box of elements with an optional clamped root and loaded tip.
func boxGrid(t *testing.T, size [3]float64, pitch float64, force types.Vector) (*voxel.BrickGrid, []*bc.AssembledLoadCase) {
	t.Helper()
	root := voxel.BuildBoxMesh("ROOT", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{2 * pitch, size[1], size[2]})
	tip := voxel.BuildBoxMesh("TIP", model.RolePreserve, [3]float64{size[0] - 2*pitch, 0, 0}, [3]float64{size[0], size[1], 4 * pitch})
	seed := voxel.BuildBoxMesh("SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, size)
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{Meshes: []*voxel.WeldedMesh{root, tip, seed}, PitchMM: pitch, ExactEnvelope: true})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	alc, err := bc.AssembleLoadCase(grid, map[string]*voxel.WeldedMesh{"ROOT": root, "TIP": tip}, model.LoadCase{
		ID:          "LC",
		Constraints: []model.StructuralConstraint{{ID: "C", Kind: model.ConstraintFixed, BodyID: "ROOT", FaceKey: "F_XMIN"}},
		Loads:       []model.StructuralLoad{{ID: "F", Kind: model.LoadForce, BodyID: "TIP", FaceKey: "F_XMAX", Magnitude: force.Length(), Direction: force}},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase: %v", err)
	}
	return grid, []*bc.AssembledLoadCase{alc}
}

func sphereField(lat *voxel.DenseLattice, radius float64) []float64 {
	phi := make([]float64, lat.CellCount())
	for i := range phi {
		c := lat.Coord(i)
		var sq float64
		for d := range 3 {
			x := float64(c[d]) - 0.5*float64(lat.Dims[d]-1)
			sq += x * x
		}
		phi[i] = math.Sqrt(sq) - radius
	}
	return phi
}

func TestRedistanceRecoversUnitGradientInTheBand(t *testing.T) {
	grid, _ := boxGrid(t, [3]float64{24, 24, 24}, 1, types.Vector{Z: -1})
	lat, err := voxel.BuildDenseLattice(grid, 5)
	if err != nil {
		t.Fatalf("BuildDenseLattice: %v", err)
	}
	clear(lat.Flags) // free field: only the exterior bound remains
	kernel, _ := opt.NewCPULevelSetKernel(lat, opt.NewSurfaceCurvature(lat, 6))
	exact := sphereField(lat, 7.3)
	distorted := make([]float64, len(exact))
	for i, v := range exact {
		distorted[i] = v * (2 + math.Sin(0.3*float64(i%17)))
	}
	phi, err := kernel.Redistance(distorted)
	if err != nil {
		t.Fatalf("Redistance: %v", err)
	}
	for i, v := range exact {
		if math.Abs(v) < 3 && math.Abs(phi[i]-v) > 0.35 {
			t.Fatalf("cell %v: phi=%.3f (expected %.3f +- 0.35 cells)", lat.Coord(i), phi[i], v)
		}
	}
}

func TestCurvatureOfSphereAndMemberThicknessUnderSmoothing(t *testing.T) {
	grid, _ := boxGrid(t, [3]float64{24, 24, 24}, 1, types.Vector{Z: -1})
	lat, _ := voxel.BuildDenseLattice(grid, 5)
	clear(lat.Flags)
	phi := sphereField(lat, 6)
	if r := opt.NewSurfaceCurvature(lat, 6).Roughness(phi); r > 0.015 {
		t.Fatalf("exact sphere roughness = %.4f (expected < 0.015: constant curvature has no excess)", r)
	}
	kernel, _ := opt.NewCPULevelSetKernel(lat, opt.NewSurfaceCurvature(lat, 6))
	speed := make([]float64, len(phi))
	for range 72 {
		phi, _ = kernel.Advect(phi, speed, opt.AdvectParams{Dt: 1, Smoothing: 0.15})
	}
	// Plain mean-curvature flow would shrink R^2 by 4*72*0.15 = 43 and remove the sphere.
	center := lat.Index(lat.Dims[0]/2, lat.Dims[1]/2, lat.Dims[2]/2)
	if phi[center+5] > 0 {
		t.Fatalf("sphere of radius 6 shrank below 5 cells (phi=%.3f)", phi[center+5])
	}
}

func TestAdvectMovesPlaneBySpeed(t *testing.T) {
	grid, _ := boxGrid(t, [3]float64{24, 16, 16}, 1, types.Vector{Z: -1})
	lat, _ := voxel.BuildDenseLattice(grid, 5)
	clear(lat.Flags)
	kernel, _ := opt.NewCPULevelSetKernel(lat, opt.NewSurfaceCurvature(lat, 6))
	phi, speed := make([]float64, lat.CellCount()), make([]float64, lat.CellCount())
	for i := range phi {
		phi[i], speed[i] = float64(lat.Coord(i)[0])-15, 0.4
	}
	next, err := kernel.Advect(phi, speed, opt.AdvectParams{Dt: 0.5})
	if err != nil {
		t.Fatalf("Advect: %v", err)
	}
	i := lat.Index(16, 12, 12)
	if math.Abs(next[i]-(phi[i]-0.2)) > 1e-12 {
		t.Fatalf("phi went %v -> %v (expected the surface to move out by 0.2 cells)", phi[i], next[i])
	}
}

// drilledBar is a solid bar with a voxelized cylindrical hole: a pure staircase surface.
func drilledBar(grid *voxel.BrickGrid) []float64 {
	rho := make([]float64, grid.ActiveElementCount())
	grid.ForEachSolidVoxel(func(e, vx, vy, vz int, _ voxel.VoxelFlag) {
		p := grid.VoxelCenterMM(vx, vy, vz)
		rho[e] = 1
		if math.Hypot(p[0]-14.3, p[2]-10.2) < 5.5 {
			rho[e] = 0
		}
	})
	return rho
}

func drilledBarConfig(yieldMPa float64) opt.LevelSetConfig {
	mat := model.MaterialCandidate{ID: "AL", YoungsMPa: 68900, Poisson: 0.33, DensityKgM3: 2700, YieldMPa: yieldMPa}
	cfg := opt.DefaultOptimizeConfig(mat, model.Objective{Goal: model.GoalMinimizeMass, SafetyFactor: 2})
	cfg.Solve.Tol = 1e-4
	return opt.DefaultLevelSetConfig(cfg)
}

// The acceptance benchmark of #13 on an optimized design runs on the GPU
// (TestLevelSetRefinementMeetsAcceptanceCriteria); this test covers the CPU fallback.
func TestRefineLevelSetSmoothsStaircaseAtConstantVolume(t *testing.T) {
	grid, cases := boxGrid(t, [3]float64{28, 9, 20}, 1, types.Vector{Z: -300})
	rho := drilledBar(grid)
	res, err := opt.RefineLevelSet(grid, cases, rho, drilledBarConfig(276))
	if err != nil {
		t.Fatalf("RefineLevelSet: %v", err)
	}
	t.Logf("roughness %.4f -> %.4f, %+v", res.InitialRoughness, res.Final.Roughness, res.Final)
	if !res.LimitsMet || res.InitialRoughness < 0.05 || res.Final.Roughness > 0.25*res.InitialRoughness {
		t.Fatalf("roughness %.4f -> %.4f, limits met=%v (expected a reduction > 75%%)", res.InitialRoughness, res.Final.Roughness, res.LimitsMet)
	}
	var before, after float64
	for e, f := range res.VolumeFraction {
		before, after = before+rho[e], after+f
	}
	if math.Abs(after-before) > 1e-3*before {
		t.Fatalf("volume %.2f -> %.2f cells (expected no change)", before, after)
	}
	for i, phi := range res.PhiMM {
		if res.Lattice.Flags[i] == voxel.FlagPreserve && phi > -res.Lattice.PitchMM {
			t.Fatalf("Preserve cell %v has phi=%.3f mm (expected <= -%.1f)", res.Lattice.Coord(i), phi, res.Lattice.PitchMM)
		}
	}
}

func TestRefineLevelSetReportsUnmetLimit(t *testing.T) {
	grid, cases := boxGrid(t, [3]float64{28, 9, 20}, 1, types.Vector{Z: -300})
	cfg := drilledBarConfig(1e-3)
	cfg.Steps = 2
	res, err := opt.RefineLevelSet(grid, cases, drilledBar(grid), cfg)
	if err != nil {
		t.Fatalf("RefineLevelSet: %v", err)
	}
	if res.LimitsMet {
		t.Fatalf("limits met with a yield stress of 1 kPa: %+v (expected LimitsMet=false)", res.Final)
	}
}

func TestRefineLevelSetRejectsWrongDensityCount(t *testing.T) {
	grid, cases := boxGrid(t, [3]float64{28, 9, 20}, 1, types.Vector{Z: -300})
	if _, err := opt.RefineLevelSet(grid, cases, []float64{1}, drilledBarConfig(276)); err == nil {
		t.Fatal("accepted 1 density for a full grid (expected an error)")
	}
}
