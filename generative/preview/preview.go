// SPDX-License-Identifier: Apache-2.0

package preview

import (
	"fmt"
	"io"
	"log/slog"
	"math"
	"time"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/solver"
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

// Config customizes the Live 3D Previewer execution and accepts an optional
// injected solver.Backend and structured logger (#6, #10).
type Config struct {
	Steps            int
	TargetVolFrac    float64
	IsoLevel         float64
	MaxAxisVoxels    int
	Theme            types.ThemeKind
	ActiveLoadCaseID string
	Backend          solver.Backend
	Logger           *slog.Logger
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
		Theme:         types.ThemeDark,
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
		return nil, fmt.Errorf("preview: study=%v requires >= 1 candidate material (got 0)", study != nil)
	}
	pitch, err := chooseCoarsePitch(meshes, max(cfg.MaxAxisVoxels, 16))
	if err != nil {
		return nil, err
	}
	domIn := voxel.DomainInput{Meshes: meshes, PitchMM: pitch, SymmetryPlanes: study.DesignSpace.SymmetryPlanes}
	grid, simpRes, usedGPU, hwGPU, err := runWithBackend(study, domIn, meshes, eval, cfg)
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

// StreamPreviewMesh submits surf to ClientGraphics.Set bound to OverlayRoleSupport for theme.
//
//	err := preview.StreamPreviewMesh(cli, surf, types.ThemeDark)
func StreamPreviewMesh(c *client.Client, surf Mesh, theme types.ThemeKind) error {
	if c == nil {
		return fmt.Errorf("preview: StreamPreviewMesh got client=nil (expected non-nil *client.Client)")
	}
	role := types.OverlayRoleSupport
	color := bc.OverlayRoleFloats(role, theme)
	color[3] = 0.88
	_, err := c.Graphics().Set(wire.SetClientGraphicsArgs{
		ClientId: PreviewGraphicsID,
		Nodes: []wire.GraphicsNode{{
			Id:      PreviewGraphicsID + ".node",
			Opacity: 0.88,
			Primitives: []wire.GraphicsPrimitive{{
				Kind: string(types.GraphicsTriangles), Coordinates: surf.CoordsCM, Indices: surf.Indices,
				Color: color, ColorRole: role, ColorBinding: string(types.GraphicsColorOverall),
			}},
		}},
	})
	return err
}

// RunAndStreamToHost fetches welded meshes for all assigned study bodies from the
// Oblikovati host (including inflated ObstacleOffset envelopes), reports status-bar
// progress (>500 ms telemetry), runs the <1.5 s 15-step 64^3 Live 3D Previewer,
// renders theme-calibrated BC glyphs, and streams the Marching-Cubes mesh (#10).
//
//	res, err := preview.RunAndStreamToHost(cli, study, preview.DefaultConfig())
func RunAndStreamToHost(c *client.Client, study *model.Study, cfg Config) (*Result, error) {
	if c == nil || study == nil {
		return nil, fmt.Errorf("preview: RunAndStreamToHost got client=%v study=%v (expected both non-nil)", c != nil, study != nil)
	}
	endProgress, stepProgress := beginPreviewProgress(c)
	defer endProgress()
	meshes, err := FetchAssignedBodyMeshes(c, study)
	if err != nil {
		return nil, err
	}
	stepProgress(1, "Solving 15-step 3D topology preview…")
	eval := bc.HostNormalEvaluator{Client: c, Logger: cfg.Logger}
	res, err := RunFromMeshes(study, meshes, eval, cfg)
	if err != nil {
		return nil, err
	}
	if err := publishPreviewAndGlyphs(c, study, res, meshes, eval, cfg, stepProgress); err != nil {
		return nil, err
	}
	return res, nil
}

func publishPreviewAndGlyphs(c *client.Client, study *model.Study, res *Result, meshes []*voxel.WeldedMesh, eval bc.NormalEvaluator, cfg Config, stepProgress func(int, string)) error {
	stepProgress(2, "Streaming Marching-Cubes preview mesh…")
	if err := StreamPreviewMesh(c, res.Surface, cfg.Theme); err != nil {
		return fmt.Errorf("preview: stream mesh to ClientGraphics.Set: %w", err)
	}
	renderPreviewBCGlyphs(c, study, res.Grid, meshes, eval, cfg)
	stepProgress(3, "Preview complete")
	return nil
}

func beginPreviewProgress(c *client.Client) (func(), func(int, string)) {
	bar, err := c.Progress().Begin(3, "Extracting generative design space…")
	if err != nil {
		return func() {}, func(int, string) {}
	}
	return func() { _, _ = c.Progress().End(bar.ID) },
		func(step int, msg string) { _, _ = c.Progress().Update(bar.ID, step, msg) }
}

func renderPreviewBCGlyphs(c *client.Client, study *model.Study, grid *voxel.BrickGrid, meshes []*voxel.WeldedMesh, eval bc.NormalEvaluator, cfg Config) {
	lcIdx := 0
	for i, lc := range study.LoadCases {
		if lc.ID == cfg.ActiveLoadCaseID {
			lcIdx = i
			break
		}
	}
	alc, err := bc.AssembleLoadCase(grid, IndexMeshesByKey(meshes), study.LoadCases[lcIdx], study.Materials[0].DensityKgM3, eval)
	if err != nil {
		if cfg.Logger != nil {
			cfg.Logger.Warn("preview: assemble load case for boundary glyphs failed", "err", err)
		}
		return
	}
	if err := bc.RenderBoundaryGlyphsWithTheme(c, grid, alc, cfg.Theme); err != nil && cfg.Logger != nil {
		cfg.Logger.Warn("preview: render boundary glyphs failed", "err", err)
	}
}

// FetchAssignedBodyMeshes extracts welded meshes for all Preserve, Obstacle (inflated
// by ObstacleOffset when > 0), and StartingShape bodies assigned in study.
//
//	meshes, err := preview.FetchAssignedBodyMeshes(cli, study)
func FetchAssignedBodyMeshes(c *client.Client, study *model.Study) ([]*voxel.WeldedMesh, error) {
	list, err := c.Body().List()
	if err != nil {
		return nil, fmt.Errorf("preview: list host bodies: %w", err)
	}
	byKey := mapBodyIndices(list.Bodies)
	var meshes []*voxel.WeldedMesh
	for _, ba := range study.DesignSpace.Bodies {
		wm, err := extractPreviewRoleMesh(c, list.Bodies, byKey, ba)
		if err != nil {
			return nil, err
		}
		if wm != nil {
			meshes = append(meshes, wm)
		}
	}
	if len(meshes) == 0 {
		return nil, fmt.Errorf("preview: study %q has 0 extractable Preserve/StartingShape/Obstacle bodies (expected >= 1)", study.ID)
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
	wm, err := voxel.ExtractBodyMesh(c, bodies[idx], idx, ba.Role, 0.5)
	if err != nil || wm == nil {
		return wm, err
	}
	if ba.Role == model.RoleObstacle && ba.ObstacleOffset > 0 {
		wm = voxel.InflateMeshOutward(wm, ba.ObstacleOffset)
	}
	return wm, nil
}

func chooseCoarsePitch(meshes []*voxel.WeldedMesh, maxVoxels int) (float64, error) {
	lo, hi, _, ok := voxel.UnionActiveEnvelope(meshes)
	if !ok {
		return 0, fmt.Errorf("preview: %d meshes contain 0 Preserve or StartingShape bodies (expected >= 1)", len(meshes))
	}
	maxSpan := max(hi[0]-lo[0], max(hi[1]-lo[1], hi[2]-lo[2]))
	targetVoxels := float64(min(maxVoxels, MaxCoarseAxisVoxels) - 4)
	return max(maxSpan/max(targetVoxels, 8.0), 0.25), nil
}

func resolveBackendAndLogger(cfg Config) (solver.Backend, func(), *slog.Logger) {
	log := cfg.Logger
	if log == nil {
		log = slog.New(slog.NewJSONHandler(io.Discard, nil))
	}
	if cfg.Backend != nil {
		return cfg.Backend, func() {}, log
	}
	b := solver.SelectBackend(nil)
	if info := b.Info(); info.FallbackReason != "" {
		log.Info("preview: selected CPU solver backend", "reason", info.FallbackReason)
	}
	return b, func() { _ = b.Close() }, log
}

func runWithBackend(study *model.Study, domIn voxel.DomainInput, meshes []*voxel.WeldedMesh, eval bc.NormalEvaluator, cfg Config) (*voxel.BrickGrid, *cpu.SIMPResult, bool, bool, error) {
	b, closeFn, log := resolveBackendAndLogger(cfg)
	defer closeFn()
	mat := study.Materials[0]
	simpCfg := buildPreviewSIMPConfig(mat, domIn.PitchMM, cfg)
	meshMap := IndexMeshesByKey(meshes)

	if b.Info().Kind == solver.KindVulkan13 {
		grid, res, err := executeOnBackend(b, study, domIn, meshMap, mat, simpCfg, eval)
		if err == nil {
			return grid, res, true, b.IsHardwareGPU(), nil
		}
		log.Warn("preview: Vulkan 1.3 preview failed; falling back to pure-Go CPU backend", "device", b.Info().DeviceName, "err", err)
		b = solver.NewCPUBackend(err.Error())
	}
	grid, res, err := executeOnBackend(b, study, domIn, meshMap, mat, simpCfg, eval)
	return grid, res, false, false, err
}

func executeOnBackend(b solver.Backend, study *model.Study, domIn voxel.DomainInput, meshMap map[string]*voxel.WeldedMesh, mat model.MaterialCandidate, simpCfg cpu.SIMPConfig, eval bc.NormalEvaluator) (*voxel.BrickGrid, *cpu.SIMPResult, error) {
	grid, err := b.Voxelize(domIn)
	if err != nil {
		return nil, nil, err
	}
	cases, err := bc.AssembleAllLoadCases(grid, meshMap, study, mat, eval)
	if err != nil {
		return nil, nil, err
	}
	res, err := b.RunSIMP(grid, cases, simpCfg)
	return grid, res, err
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
	sc.Orthotropic, sc.MaxSteps, sc.FilterRadiusMM = mat.Orthotropic, steps, 1.6*pitchMM
	sc.BetaStart, sc.BetaMax, sc.BetaPeriod = 1.0, 4.0, 6
	sc.Solve.Tol, sc.Solve.MaxIters, sc.Solve.MGLevels = 1e-4, 25, 4
	return sc
}

// IndexMeshesByKey indexes non-nil WeldedMeshes by their persistent BodyKey.
//
//	meshMap := preview.IndexMeshesByKey(meshes)
func IndexMeshesByKey(meshes []*voxel.WeldedMesh) map[string]*voxel.WeldedMesh {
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
