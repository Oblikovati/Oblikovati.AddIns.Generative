// SPDX-License-Identifier: Apache-2.0

package voxel_test

import (
	"encoding/json"
	"math"
	"testing"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/voxel"
)

type fakeVoxelHost struct {
	facets     wire.FacetSetResult
	faceFacets map[string]wire.FacetSetResult
}

func (f *fakeVoxelHost) Call(method string, raw []byte) ([]byte, error) {
	switch method {
	case wire.MethodBodyCalculateFacets:
		return json.Marshal(f.facets)
	case wire.MethodFaceCalculateFacets:
		var args wire.FaceFacetsArgs
		_ = json.Unmarshal(raw, &args)
		return json.Marshal(f.faceFacets[args.FaceKey])
	default:
		return json.Marshal(struct{}{})
	}
}

func TestWeldFacetSoupAndExtractBodyMesh(t *testing.T) {
	box := voxel.BuildBoxMesh("B1", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{20, 10, 10})
	if len(box.Vertices) != 8 || len(box.Tris) != 12 {
		t.Fatalf("welded box got %d verts %d tris, want 8 verts 12 tris", len(box.Vertices), len(box.Tris))
	}
	samples := box.SamplesForFace("F_XMAX")
	if len(samples) != 2 {
		t.Fatalf("F_XMAX samples=%d, want 2", len(samples))
	}
	totalArea := samples[0].AreaMM2 + samples[1].AreaMM2
	if math.Abs(totalArea-100.0) > 1e-6 {
		t.Fatalf("F_XMAX area=%.6f mm^2, want 100", totalArea)
	}

	// Verify ExtractBodyMesh with per-face fallback when IndexCountPerFace is omitted.
	faceOnly := wire.FacetSetResult{
		VertexCoordinates: []float64{0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1},
		VertexIndices:     []int{0, 1, 2, 0, 2, 3, 0, 1, 5},
	}
	fh := &fakeVoxelHost{
		facets: faceOnly,
		faceFacets: map[string]wire.FacetSetResult{
			"F1": {VertexCoordinates: []float64{0, 0, 0, 1, 0, 0, 1, 1, 0}, VertexIndices: []int{0, 1, 2}},
			"F2": {VertexCoordinates: []float64{0, 0, 0, 1, 1, 0, 0, 1, 0}, VertexIndices: []int{0, 1, 2}},
		},
	}
	cli := client.New(fh)
	extracted, err := voxel.ExtractBodyMesh(cli, wire.BodyInfo{Key: "B1", FaceKeys: []string{"F1", "F2"}}, 0, model.RolePreserve, 0.2)
	if err != nil {
		t.Fatalf("ExtractBodyMesh: %v", err)
	}
	if len(extracted.SamplesForFace("F1")) != 1 || len(extracted.SamplesForFace("F2")) != 1 {
		t.Fatalf("expected 1 triangle per face after FaceCalculateFacets merge")
	}
}

func TestSparseBrickGridPrunesObstacleBricksAndBuilds4LevelMG(t *testing.T) {
	// Two Preserve bosses bridged by an explicit StartingShape, with an Obstacle block
	// covering an entire 8x8x8 brick corner so that brick must be completely pruned.
	p1 := voxel.BuildBoxMesh("P1", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{8, 8, 8})
	p2 := voxel.BuildBoxMesh("P2", model.RolePreserve, [3]float64{24, 0, 0}, [3]float64{32, 8, 8})
	seed := voxel.BuildBoxMesh("S1", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{32, 16, 8})
	// Pure-obstacle brick occupying [8..16, 8..16, 0..8] completely.
	obs := voxel.BuildBoxMesh("O1", model.RoleObstacle, [3]float64{7.5, 7.5, -0.5}, [3]float64{16.5, 16.5, 8.5})

	symPlane := model.SymmetryPlane{
		ID:     "SYM_X",
		Name:   "YZ Midplane",
		Kind:   model.SymmetryPlanar,
		Origin: types.Vector{X: 1.6, Y: 0, Z: 0}, // 1.6 cm = 16 mm midplane
		Normal: types.UnitVector{X: 1, Y: 0, Z: 0},
	}

	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{
		Meshes:         []*voxel.WeldedMesh{p1, p2, seed, obs},
		PitchMM:        1.0,
		SymmetryPlanes: []model.SymmetryPlane{symPlane},
	})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	// Brick (1, 1, 0) spans [8..16, 8..16, 0..8], which is 100% inside obs -> must be nil!
	if b := grid.BrickAt(voxel.BrickCoord{BX: 1, BY: 1, BZ: 0}); b != nil {
		t.Fatalf("expected pure-Obstacle brick (1,1,0) to allocate zero storage, got brick %d", b.Index)
	}
	if grid.ActiveElementCount() == 0 || grid.ActiveDOFCount() == 0 {
		t.Fatalf("expected active elements and DOFs, got elems=%d dofs=%d", grid.ActiveElementCount(), grid.ActiveDOFCount())
	}
	// Brick (1,1,0) [8..16, 8..16, 0..8] is 100% Obstacle, AND symmetry across X=16 mm
	// mirrors it onto Brick (2,1,0) [16..24, 8..16, 0..8], pruning BOTH keep-out bricks!
	if b := grid.BrickAt(voxel.BrickCoord{BX: 2, BY: 1, BZ: 0}); b != nil {
		t.Fatalf("expected mirror-reflected keep-out brick (2,1,0) to be pruned too, got brick %d", b.Index)
	}
	if got := grid.VoxelFlagAt(19, 12, 4); got != voxel.FlagVoid {
		t.Fatalf("expected pruned mirror-reflected voxel (19,12,4) to report FlagVoid, got %v", got)
	}
	// Verify all 4 multigrid levels (h, 2h, 4h, 8h) have monotonic coarsening.
	for lvl := range voxel.MultigridLevels {
		if len(grid.Levels[lvl].ElemNodes) == 0 || len(grid.Levels[lvl].NodeCoords) == 0 {
			t.Fatalf("MG level %d is empty", lvl)
		}
		if lvl > 0 && len(grid.Levels[lvl].ElemNodes) > len(grid.Levels[lvl-1].ElemNodes) {
			t.Fatalf("MG level %d elems (%d) > level %d (%d)", lvl, len(grid.Levels[lvl].ElemNodes), lvl-1, len(grid.Levels[lvl-1].ElemNodes))
		}
	}
}

func TestAnalyticSphereAndHollowCylinderCPUClassification(t *testing.T) {
	sphere := voxel.BuildSphereMesh("SPH", model.RoleStartingShape, [3]float64{16, 16, 16}, 10.0, 24, 48)
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{
		Meshes:  []*voxel.WeldedMesh{sphere},
		PitchMM: 2.0,
	})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU(sphere): %v", err)
	}
	// Sphere center (16, 16, 16) relative to grid.OriginMM must be StartingShape.
	scx := int((16.0 - grid.OriginMM[0]) / grid.PitchMM)
	scy := int((16.0 - grid.OriginMM[1]) / grid.PitchMM)
	scz := int((16.0 - grid.OriginMM[2]) / grid.PitchMM)
	if got := grid.VoxelFlagAt(scx, scy, scz); got != voxel.FlagStartingShape {
		t.Fatalf("sphere center voxel flag=%v, want FlagStartingShape", got)
	}
	if got := grid.VoxelFlagAt(0, 0, 0); got != voxel.FlagVoid {
		t.Fatalf("sphere exterior corner flag=%v, want FlagVoid", got)
	}

	cyl := voxel.BuildHollowCylinderMesh("CYL", model.RolePreserve, [3]float64{16, 16, 0}, 5.0, 11.0, 16.0, 48)
	cGrid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{
		Meshes:    []*voxel.WeldedMesh{cyl},
		PitchMM:   1.0,
		PaddingMM: 0,
	})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU(hollow cylinder): %v", err)
	}
	// Bore center (16, 16, 8) -> local voxel (11, 11, 8) relative to origin (5, 5, 0) must NOT be Preserve.
	cx := int((16.0 - cGrid.OriginMM[0]) / cGrid.PitchMM)
	cy := int((16.0 - cGrid.OriginMM[1]) / cGrid.PitchMM)
	if got := cGrid.VoxelFlagAt(cx, cy, 8); got == voxel.FlagPreserve {
		t.Fatalf("hollow cylinder bore center should not be Preserve")
	}
	// Annulus wall (16+8, 16, 8) must be Preserve.
	wx := int((24.0 - cGrid.OriginMM[0]) / cGrid.PitchMM)
	if got := cGrid.VoxelFlagAt(wx, cy, 8); got != voxel.FlagPreserve {
		t.Fatalf("hollow cylinder wall flag=%v, want FlagPreserve", got)
	}
}

func TestPlanarSymmetrySnapshotPreservesStartingShapeAndPropagatesSDFAndInflate(t *testing.T) {
	// Asymmetric StartingShape on +X [16..32] + Preserve boss on -X [0..6], mirrored across X=16 mm
	// with a non-unit normal (2.5, 0, 0): StartingShape on [16..26] mirrors onto [6..16],
	// Preserve on [0..6] mirrors onto [26..32], and interior narrow-band Phi0MM preserves exact
	// surface gradient (e.g. -0.5 mm at x=5.5 mm, NOT clamped to -band=-3.0 mm)!
	pLeft := voxel.BuildBoxMesh("P_L", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{6, 8, 8})
	seedRight := voxel.BuildBoxMesh("S_R", model.RoleStartingShape, [3]float64{16, 0, 0}, [3]float64{32, 8, 8})
	sym := model.SymmetryPlane{
		ID: "SYM_NONUNIT", Name: "Mid", Kind: model.SymmetryPlanar,
		Origin: types.Vector{X: 1.6}, Normal: types.UnitVector{X: 2.5},
	}
	g, err := voxel.BuildBrickGridCPU(voxel.DomainInput{
		Meshes:         []*voxel.WeldedMesh{pLeft, seedRight},
		PitchMM:        1.0,
		SymmetryPlanes: []model.SymmetryPlane{sym},
	})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	if got := g.VoxelFlagAt(20, 4, 4); got != voxel.FlagStartingShape {
		t.Fatalf("expected StartingShape at (20,4,4), got %v", got)
	}
	if got := g.VoxelFlagAt(11, 4, 4); got != voxel.FlagStartingShape {
		t.Fatalf("expected mirrored StartingShape at (11,4,4), got %v", got)
	}
	if got := g.VoxelFlagAt(29, 4, 4); got != voxel.FlagPreserve {
		t.Fatalf("expected mirrored Preserve at (29,4,4), got %v", got)
	}
	b0 := g.BrickAt(voxel.BrickCoord{BX: 0, BY: 0, BZ: 0})
	phiBoundary := b0.Phi0MM[voxel.LocalVoxelOffset(5, 4, 4)] // center x=5.5, 0.5 mm inside x=6 face!
	if math.Abs(float64(phiBoundary)+0.5) > 1e-4 {
		t.Fatalf("expected interior narrow-band SDF phi=-0.5 mm at x=5.5, got %v", phiBoundary)
	}
	b := g.BrickAt(voxel.BrickCoord{BX: 3, BY: 0, BZ: 0})
	if b == nil || !(b.Phi0MM[voxel.LocalVoxelOffset(5, 4, 4)] < 0) {
		t.Fatalf("expected negative interior Phi0MM on mirrored Preserve voxel, got brick=%v", b)
	}

	// Verify WeldFacetSoup rejects out-of-range facet indices cleanly.
	if _, err := voxel.WeldFacetSoup("BAD", model.RolePreserve, wire.FacetSetResult{
		VertexCoordinates: []float64{0, 0, 0, 1, 0, 0, 0, 1, 0},
		VertexIndices:     []int{0, 1, 9},
	}, []string{"F1"}); err == nil {
		t.Fatal("expected WeldFacetSoup to reject out-of-range vertex index 9")
	}

	// Verify InflateMeshOutward expands Obstacle bounding box cleanly.
	obs := voxel.BuildBoxMesh("OBS", model.RoleObstacle, [3]float64{10, 10, 10}, [3]float64{20, 20, 20})
	inf := voxel.InflateMeshOutward(obs, 3.0)
	if !(inf.MinMM[0] < 7.1 && inf.MaxMM[0] > 22.9) {
		t.Fatalf("expected inflated bounds ~[7..23], got [%v .. %v]", inf.MinMM, inf.MaxMM)
	}
}
