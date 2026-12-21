// SPDX-License-Identifier: Apache-2.0

package preview

import (
	"fmt"
	"math"
	"time"

	"oblikovati.org/api/client"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

const (
	// PreviewGraphicsID identifies the live 3D Previewer ClientGraphics mesh group (#10).
	PreviewGraphicsID = "generative.preview.mesh"
	// DefaultPreviewSteps is Fusion's 15-step fast coarse preview iteration count (#10).
	DefaultPreviewSteps = 15
	// MaxCoarseAxisVoxels bounds the Previewer grid along its longest axis to <= 64 voxels (#10).
	MaxCoarseAxisVoxels = 64
)

var previewColorRGBA = []float32{0.20, 0.82, 0.74, 0.88}

// Accelerator runs fast GPU voxelization and GPU MGCG-SIMP steps when a Vulkan 1.3
// device is available, falling back seamlessly to pure-Go CPU when nil (#10).
type Accelerator interface {
	IsHardwareGPU() bool
	Voxelize(in voxel.DomainInput) (*voxel.BrickGrid, error)
	RunSIMP(grid *voxel.BrickGrid, cases []*bc.AssembledLoadCase, cfg cpu.SIMPConfig) (*cpu.SIMPResult, error)
}

var registeredAccel func() (Accelerator, func(), error)

// RegisterAccelerator wires the optional cgo Vulkan 1.3 previewer accelerator.
//
//	preview.RegisterAccelerator(openVulkanPreviewer)
func RegisterAccelerator(openFn func() (Accelerator, func(), error)) {
	registeredAccel = openFn
}

// Config customizes the Live 3D Previewer execution.
type Config struct {
	Steps         int
	TargetVolFrac float64
	IsoLevel      float64
	MaxAxisVoxels int
}

// DefaultConfig returns the <1.5 s 15-step 64^3 Live 3D Previewer configuration (#10).
//
//	cfg := preview.DefaultConfig()
func DefaultConfig() Config {
	return Config{
		Steps:         DefaultPreviewSteps,
		TargetVolFrac: 0.38,
		IsoLevel:      0.22,
		MaxAxisVoxels: MaxCoarseAxisVoxels,
	}
}

// Result reports the generated preview surface mesh, SIMP convergence log, and wall time (#10).
type Result struct {
	Grid        *voxel.BrickGrid
	SIMP        *cpu.SIMPResult
	Surface     Mesh
	Elapsed     time.Duration
	UsedGPU     bool
	HardwareGPU bool
}

// RunFromMeshes runs the 15-step <=64^3 coarse MGCG-SIMP Previewer over pre-extracted
// WeldedMeshes and returns the Marching-Cubes preview surface (#10).
//
//	res, err := preview.RunFromMeshes(study, meshes, nil, preview.DefaultConfig())
func RunFromMeshes(study *model.Study, meshes []*voxel.WeldedMesh, eval bc.NormalEvaluator, cfg Config) (*Result, error) {
	t0 := time.Now()
	if study == nil || len(study.Materials) == 0 {
		return nil, fmt.Errorf("preview: study requires >= 1 candidate material")
	}
	pitch, err := chooseCoarsePitch(meshes, max(cfg.MaxAxisVoxels, 16))
	if err != nil {
		return nil, err
	}
	domIn := voxel.DomainInput{Meshes: meshes, PitchMM: pitch, SymmetryPlanes: study.DesignSpace.SymmetryPlanes}
	grid, simpRes, usedGPU, hwGPU, err := runAccelOrCPU(study, domIn, meshes, eval, cfg)
	if err != nil {
		return nil, err
	}
	iso := cfg.IsoLevel
	if iso <= 0 {
		iso = 0.22
	}
	cellField := unpackDenseVoxelDensities(grid, simpRes.PhysicalRho)
	surf := ExtractIsoSurface(grid.OriginMM, grid.PitchMM, grid.VoxelDims, cellField, iso)
	return &Result{Grid: grid, SIMP: simpRes, Surface: surf, Elapsed: time.Since(t0), UsedGPU: usedGPU, HardwareGPU: hwGPU}, nil
}

// RunAndStreamToHost fetches welded meshes for all assigned study bodies from the
// Oblikovati host, runs the <1.5 s 15-step 64^3 Live 3D Previewer, renders BC
// glyphs, and streams the Marching-Cubes mesh via ClientGraphics.AddMesh (#10).
//
//	res, err := preview.RunAndStreamToHost(cli, study, preview.DefaultConfig())
func RunAndStreamToHost(c *client.Client, study *model.Study, cfg Config) (*Result, error) {
	if c == nil || study == nil {
		return nil, fmt.Errorf("preview: RunAndStreamToHost got client=%v study=%v (expected non-nil)", c != nil, study != nil)
	}
	meshes, err := fetchAssignedBodyMeshes(c, study)
	if err != nil {
		return nil, err
	}
	res, err := RunFromMeshes(study, meshes, bc.HostNormalEvaluator{Client: c}, cfg)
	if err != nil {
		return nil, err
	}
	if _, err := c.Graphics().AddMesh(PreviewGraphicsID, res.Surface.CoordsCM, res.Surface.Indices, previewColorRGBA); err != nil {
		return nil, fmt.Errorf("preview: stream mesh to ClientGraphics.AddMesh: %w", err)
	}
	meshMap := indexMeshesByKey(meshes)
	if cases, bcErr := bc.AssembleAllLoadCases(res.Grid, meshMap, study, study.Materials[0], nil); bcErr == nil && len(cases) > 0 {
		_ = bc.RenderBoundaryGlyphs(c, res.Grid, cases[0])
	}
	return res, nil
}

func fetchAssignedBodyMeshes(c *client.Client, study *model.Study) ([]*voxel.WeldedMesh, error) {
	list, err := c.Body().List()
	if err != nil {
		return nil, fmt.Errorf("preview: list host bodies: %w", err)
	}
	byKey := mapBodyIndices(list.Bodies)
	var meshes []*voxel.WeldedMesh
	for _, ba := range study.DesignSpace.Bodies {
		if wm, err := extractPreviewRoleMesh(c, list.Bodies, byKey, ba); err != nil {
			return nil, err
		} else if wm != nil {
			meshes = append(meshes, wm)
		}
	}
	if len(meshes) == 0 {
		return nil, fmt.Errorf("preview: study %q has 0 extractable Preserve/StartingShape/Obstacle bodies", study.ID)
	}
	return meshes, nil
}

func mapBodyIndices(bodies []wire.BodyInfo) map[string]int {
	out := make(map[string]int, len(bodies))
	for i, b := range bodies {
		out[b.Key] = i
	}
	return out
}

func extractPreviewRoleMesh(c *client.Client, bodies []wire.BodyInfo, byKey map[string]int, ba model.BodyAssignment) (*voxel.WeldedMesh, error) {
	idx, ok := byKey[ba.BodyID]
	if !ok || (ba.Role != model.RolePreserve && ba.Role != model.RoleObstacle && ba.Role != model.RoleStartingShape) {
		return nil, nil
	}
	return voxel.ExtractBodyMesh(c, bodies[idx], idx, ba.Role, 0.5)
}

func chooseCoarsePitch(meshes []*voxel.WeldedMesh, maxVoxels int) (float64, error) {
	var lo, hi [3]float64
	ok := false
	for _, m := range meshes {
		if m == nil || (m.Role != model.RolePreserve && m.Role != model.RoleStartingShape) {
			continue
		}
		if !ok {
			lo, hi, ok = m.MinMM, m.MaxMM, true
			continue
		}
		for a := range 3 {
			lo[a], hi[a] = min(lo[a], m.MinMM[a]), max(hi[a], m.MaxMM[a])
		}
	}
	if !ok {
		return 0, fmt.Errorf("preview: study has no Preserve or StartingShape geometry")
	}
	maxSpan := max(hi[0]-lo[0], max(hi[1]-lo[1], hi[2]-lo[2]))
	// Round bricks up to <= maxVoxels (e.g. 64 voxels = 8 bricks across longest span).
	targetVoxels := float64(min(maxVoxels, MaxCoarseAxisVoxels) - 4)
	return max(maxSpan/max(targetVoxels, 8.0), 0.25), nil
}

func runAccelOrCPU(study *model.Study, domIn voxel.DomainInput, meshes []*voxel.WeldedMesh, eval bc.NormalEvaluator, cfg Config) (*voxel.BrickGrid, *cpu.SIMPResult, bool, bool, error) {
	mat := study.Materials[0]
	simpCfg := buildPreviewSIMPConfig(mat, domIn.PitchMM, cfg)
	meshMap := indexMeshesByKey(meshes)
	if grid, res, ok, hw, err := tryAccelPreview(study, domIn, meshMap, mat, simpCfg, eval); ok || err != nil {
		return grid, res, ok, hw, err
	}
	grid, err := voxel.BuildBrickGridCPU(domIn)
	if err != nil {
		return nil, nil, false, false, err
	}
	cases, err := bc.AssembleAllLoadCases(grid, meshMap, study, mat, eval)
	if err != nil {
		return nil, nil, false, false, err
	}
	res, err := cpu.RunSIMP(grid, cases, simpCfg)
	return grid, res, false, false, err
}

func tryAccelPreview(study *model.Study, domIn voxel.DomainInput, meshMap map[string]*voxel.WeldedMesh, mat model.MaterialCandidate, simpCfg cpu.SIMPConfig, eval bc.NormalEvaluator) (*voxel.BrickGrid, *cpu.SIMPResult, bool, bool, error) {
	acc, closeFn, ok := openRegisteredAccel()
	if !ok {
		return nil, nil, false, false, nil
	}
	defer closeFn()
	grid, err := acc.Voxelize(domIn)
	if err != nil {
		return nil, nil, false, false, nil
	}
	cases, err := bc.AssembleAllLoadCases(grid, meshMap, study, mat, eval)
	if err != nil {
		return nil, nil, false, false, err
	}
	res, err := acc.RunSIMP(grid, cases, simpCfg)
	return grid, res, err == nil, acc.IsHardwareGPU(), nil
}

func openRegisteredAccel() (Accelerator, func(), bool) {
	if registeredAccel == nil {
		return nil, nil, false
	}
	acc, closeFn, err := registeredAccel()
	return acc, closeFn, err == nil && acc != nil
}

func buildPreviewSIMPConfig(mat model.MaterialCandidate, pitchMM float64, cfg Config) cpu.SIMPConfig {
	vol := cfg.TargetVolFrac
	if vol <= 0 {
		vol = 0.38
	}
	steps := cfg.Steps
	if steps <= 0 {
		steps = DefaultPreviewSteps
	}
	sc := cpu.DefaultSIMPConfig(mat.YoungsMPa, mat.Poisson, vol)
	sc.MaxSteps = steps
	sc.FilterRadiusMM = 1.6 * pitchMM
	sc.BetaStart = 1.0
	sc.BetaMax = 4.0
	sc.BetaPeriod = 6
	sc.Solve.Tol = 1e-4
	sc.Solve.MaxIters = 25
	sc.Solve.MGLevels = 4
	return sc
}

func indexMeshesByKey(meshes []*voxel.WeldedMesh) map[string]*voxel.WeldedMesh {
	out := make(map[string]*voxel.WeldedMesh, len(meshes))
	for _, m := range meshes {
		if m != nil && m.BodyKey != "" {
			out[m.BodyKey] = m
		}
	}
	return out
}

func unpackDenseVoxelDensities(grid *voxel.BrickGrid, activeRho []float64) []float64 {
	nx, ny, nz := grid.VoxelDims[0], grid.VoxelDims[1], grid.VoxelDims[2]
	dense := make([]float64, nx*ny*nz)
	cursor := 0
	for bi := range grid.Bricks {
		bc := grid.Bricks[bi].Coord
		for slot, f := range grid.Bricks[bi].Flags {
			if !voxel.IsSolidElement(f) {
				continue
			}
			vx := bc.BX*voxel.BrickEdge + slot%voxel.BrickEdge
			vy := bc.BY*voxel.BrickEdge + (slot/voxel.BrickEdge)%voxel.BrickEdge
			vz := bc.BZ*voxel.BrickEdge + slot/(voxel.BrickEdge*voxel.BrickEdge)
			if cursor < len(activeRho) && !math.IsNaN(activeRho[cursor]) {
				dense[(vz*ny+vy)*nx+vx] = activeRho[cursor]
			}
			cursor++
		}
	}
	return dense
}
