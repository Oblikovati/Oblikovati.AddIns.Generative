// SPDX-License-Identifier: Apache-2.0

package gpu_test

import (
	"math"
	"testing"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/preview"
	"oblikovati.org/generative/generative/voxel"
	"oblikovati.org/generative/gpu"
)

func cantilever(t *testing.T, size [3]float64) (*voxel.BrickGrid, []*bc.AssembledLoadCase) {
	t.Helper()
	root := voxel.BuildBoxMesh("ROOT", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{2, size[1], size[2]})
	tip := voxel.BuildBoxMesh("TIP", model.RolePreserve, [3]float64{size[0] - 2, 0, 0}, [3]float64{size[0], size[1], 6})
	seed := voxel.BuildBoxMesh("SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, size)
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{Meshes: []*voxel.WeldedMesh{root, tip, seed}, PitchMM: 1, ExactEnvelope: true})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	alc, err := bc.AssembleLoadCase(grid, map[string]*voxel.WeldedMesh{"ROOT": root, "TIP": tip}, model.LoadCase{
		ID:          "CANT",
		Constraints: []model.StructuralConstraint{{ID: "C", Kind: model.ConstraintFixed, BodyID: "ROOT", FaceKey: "F_XMIN"}},
		Loads:       []model.StructuralLoad{{ID: "F", Kind: model.LoadForce, BodyID: "TIP", FaceKey: "F_XMAX", Magnitude: 1500, Direction: types.Vector{Z: -1}}},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase: %v", err)
	}
	return grid, []*bc.AssembledLoadCase{alc}
}

func openDevice(t *testing.T, validation bool) *gpu.Device {
	t.Helper()
	dev, err := gpu.NewDevice(validation)
	if err != nil {
		t.Fatalf("NewDevice: %v", err)
	}
	t.Cleanup(func() { _ = dev.Close() })
	return dev
}

func TestGPULevelSetKernelMatchesCPUOracle(t *testing.T) {
	dev := openDevice(t, true)
	grid, _ := cantilever(t, [3]float64{24, 14, 20})
	lat, err := voxel.BuildDenseLattice(grid, 5)
	if err != nil {
		t.Fatalf("BuildDenseLattice: %v", err)
	}
	curv := opt.NewSurfaceCurvature(lat, 6)
	ref, _ := opt.NewCPULevelSetKernel(lat, curv)
	kernel, err := dev.NewLevelSetKernel(lat, curv)
	if err != nil {
		t.Fatalf("NewLevelSetKernel: %v", err)
	}
	defer func() { _ = kernel.Close() }()
	implicit, speed := make([]float64, lat.CellCount()), make([]float64, lat.CellCount())
	for i := range implicit {
		c := lat.Coord(i)
		implicit[i] = 0.3 * (math.Hypot(float64(c[0])-14.2, float64(c[2])-13.7) - 5.4 + 0.6*math.Sin(0.9*float64(c[1])))
		speed[i] = 0.1 * math.Cos(0.4*float64(c[0]+c[1]))
	}
	want, _ := ref.Redistance(implicit)
	got, err := kernel.Redistance(implicit)
	if err != nil {
		t.Fatalf("Redistance: %v", err)
	}
	assertFieldsMatch(t, "Redistance", got, want)
	params := opt.AdvectParams{Dt: 0.25, Smoothing: 0.15}
	wantNext, _ := ref.Advect(want, speed, params)
	gotNext, err := kernel.Advect(want, speed, params)
	if err != nil {
		t.Fatalf("Advect: %v", err)
	}
	assertFieldsMatch(t, "Advect", gotNext, wantNext)
	if n := dev.ValidationErrors(); n != 0 {
		t.Fatalf("Khronos validation errors = %d (expected 0)", n)
	}
}

func assertFieldsMatch(t *testing.T, name string, got, want []float64) {
	t.Helper()
	for i := range want {
		if math.Abs(got[i]-want[i]) > 2e-4 {
			t.Fatalf("%s cell %d: GPU %.6f, CPU %.6f (expected difference < 2e-4 cells)", name, i, got[i], want[i])
		}
	}
}

type meshFacet struct {
	center, normal [3]float64
	area           float64
}

// meshNormalScatter is a roughness measure that is independent of the level-set code: the
// area-weighted RMS angle (degrees) between each output triangle and the mean normal of
// the triangles within 2.5 cells on the same side of the member.
func meshNormalScatter(lat *voxel.DenseLattice, field []float64) float64 {
	facets := interiorFacets(lat, preview.ExtractIsoSurface(lat.OriginMM, lat.PitchMM, lat.Dims, field, 0.5))
	var sum, total float64
	for _, f := range facets {
		var mean [3]float64
		for _, g := range facets {
			if voxel.Norm3(voxel.Sub3(f.center, g.center)) < 2.5*lat.PitchMM && voxel.Dot3(f.normal, g.normal) > 0 {
				mean = voxel.Add3(mean, voxel.Scale3(g.normal, g.area))
			}
		}
		angle := math.Acos(min(voxel.Dot3(voxel.Normalize3(mean), f.normal), 1)) * 180 / math.Pi
		sum += f.area * angle * angle
		total += f.area
	}
	return math.Sqrt(sum / total)
}

func interiorFacets(lat *voxel.DenseLattice, mesh preview.Mesh) []meshFacet {
	const margin = 9 // 5 padding cells and 4 cells next to prescribed boundaries
	var out []meshFacet
	for i := 0; i < len(mesh.Indices); i += 3 {
		var p [3][3]float64
		for k := range 3 {
			copy(p[k][:], mesh.CoordsCM[3*mesh.Indices[i+k]:])
			p[k] = voxel.Scale3(p[k], voxel.CMToMM)
		}
		cross := voxel.Cross3Vec(voxel.Sub3(p[1], p[0]), voxel.Sub3(p[2], p[0]))
		f := meshFacet{center: voxel.Scale3(voxel.Add3(voxel.Add3(p[0], p[1]), p[2]), 1.0/3), normal: voxel.Normalize3(cross), area: 0.5 * voxel.Norm3(cross)}
		inside := f.area > 1e-9
		for d := range 3 {
			x := (f.center[d] - lat.OriginMM[d]) / lat.PitchMM
			inside = inside && x > margin && x < float64(lat.Dims[d]-margin)
		}
		if inside {
			out = append(out, f)
		}
	}
	return out
}

// TestLevelSetRefinementMeetsAcceptanceCriteria is the acceptance benchmark of #13.
func TestLevelSetRefinementMeetsAcceptanceCriteria(t *testing.T) {
	dev := openDevice(t, false)
	if !dev.IsHardwareGPU() {
		t.Skipf("%s is a software device; the refinement benchmark runs only on hardware (make test-gpu)", dev.Info().Name)
	}
	grid, cases := cantilever(t, [3]float64{56, 20, 32})
	mat := model.MaterialCandidate{ID: "AL", YoungsMPa: 68900, Poisson: 0.33, DensityKgM3: 2700, YieldMPa: 276}
	cfg := opt.DefaultOptimizeConfig(mat, model.Objective{Goal: model.GoalMinimizeMass, SafetyFactor: 2})
	cfg.InitVolFrac, cfg.FilterRadiusMM, cfg.MaxSteps, cfg.BetaMax, cfg.BetaPeriod = 0.5, 4, 100, 16, 20
	cfg.Solve.Tol = 1e-5
	stageA, err := dev.RunMMAOptimizeGPU(grid, cases, cfg)
	if err != nil {
		t.Fatalf("RunMMAOptimizeGPU: %v", err)
	}
	cfg.ElasticSolver = dev.SolveElasticityMGCG
	lsCfg := opt.DefaultLevelSetConfig(cfg)
	lsCfg.Kernel = dev.NewLevelSetKernel
	res, err := opt.RefineLevelSet(grid, cases, stageA.PhysicalRho, lsCfg)
	if err != nil {
		t.Fatalf("RefineLevelSet: %v", err)
	}
	for _, h := range res.History {
		t.Logf("%+v", h)
	}
	refined := make([]float64, len(res.PhiMM))
	for i, phi := range res.PhiMM {
		refined[i] = min(max(0.5-0.25*phi/res.Lattice.PitchMM, 0), 1)
	}
	rawScatter, scatter := meshNormalScatter(res.Lattice, res.Lattice.Scatter(stageA.PhysicalRho, 0)), meshNormalScatter(res.Lattice, refined)
	t.Logf("Stage A: %+v; roughness %.4f -> %.4f; mesh normal scatter %.2f -> %.2f deg", stageA.Final, res.InitialRoughness, res.Final.Roughness, rawScatter, scatter)
	if res.Final.Roughness > 0.25*res.InitialRoughness {
		t.Fatalf("roughness %.4f -> %.4f (expected a reduction > 75%%)", res.InitialRoughness, res.Final.Roughness)
	}
	if rel := math.Abs(res.Final.VolFrac-stageA.Final.VolFrac) / stageA.Final.VolFrac; rel > 0.02 {
		t.Fatalf("mass changed by %.2f%% (expected <= 2%%)", 100*rel)
	}
	if sf := cfg.YieldMPa / res.Final.MaxStressMPa; !stageA.LimitsMet || !res.LimitsMet || sf < 0.98*cfg.SafetyFactor {
		t.Fatalf("SF = %.3f, limits met: stage A %v, refined %v (expected >= %.3f)", sf, stageA.LimitsMet, res.LimitsMet, 0.98*cfg.SafetyFactor)
	}
}
