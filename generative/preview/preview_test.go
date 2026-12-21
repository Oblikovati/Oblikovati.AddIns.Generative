// SPDX-License-Identifier: Apache-2.0

package preview_test

import (
	"encoding/json"
	"testing"
	"time"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/preview"
	"oblikovati.org/generative/generative/voxel"
)

type fakePreviewHost struct {
	bodies   []wire.BodyInfo
	facets   map[int]wire.FacetSetResult
	graphics map[string]wire.SetClientGraphicsArgs
}

func (f *fakePreviewHost) Call(method string, raw []byte) ([]byte, error) {
	switch method {
	case wire.MethodBodyList:
		return json.Marshal(wire.BodyListResult{Bodies: f.bodies})
	case wire.MethodBodyCalculateFacets:
		var args wire.CalculateFacetsArgs
		_ = json.Unmarshal(raw, &args)
		return json.Marshal(f.facets[args.BodyIndex])
	case wire.MethodClientGraphicsSet:
		var args wire.SetClientGraphicsArgs
		_ = json.Unmarshal(raw, &args)
		if f.graphics == nil {
			f.graphics = make(map[string]wire.SetClientGraphicsArgs)
		}
		f.graphics[args.ClientId] = args
		return json.Marshal(wire.SetClientGraphicsResult{ClientId: args.ClientId, NodeCount: len(args.Nodes)})
	default:
		return json.Marshal(struct{}{})
	}
}

func boxFacetsCM(loMM, hiMM [3]float64) wire.FacetSetResult {
	x0, y0, z0 := loMM[0]/10, loMM[1]/10, loMM[2]/10
	x1, y1, z1 := hiMM[0]/10, hiMM[1]/10, hiMM[2]/10
	return wire.FacetSetResult{
		VertexCount: 8,
		FacetCount:  12,
		VertexCoordinates: []float64{
			x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0,
			x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1,
		},
		VertexIndices: []int{
			0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5,
			0, 1, 5, 0, 5, 4, 3, 7, 6, 3, 6, 2,
			0, 3, 2, 0, 2, 1, 4, 5, 6, 4, 6, 7,
		},
		IndexCountPerFace: []int{6, 6, 6, 6, 6, 6},
	}
}

func TestLive3DPreviewer15Steps64CubedUnder1500msAndStreamsMesh(t *testing.T) {
	faceKeys := []string{"F_XMIN", "F_XMAX", "F_YMIN", "F_YMAX", "F_ZMIN", "F_ZMAX"}
	fh := &fakePreviewHost{
		bodies: []wire.BodyInfo{
			{Key: "B_LEFT", Name: "MountBoss", FaceKeys: faceKeys},
			{Key: "B_RIGHT", Name: "LoadLug", FaceKeys: faceKeys},
			{Key: "B_OBS", Name: "KeepOutShaft", FaceKeys: faceKeys},
			{Key: "B_SEED", Name: "Envelope", FaceKeys: faceKeys},
		},
		facets: map[int]wire.FacetSetResult{
			0: boxFacetsCM([3]float64{0, 0, 0}, [3]float64{12, 24, 24}),
			1: boxFacetsCM([3]float64{84, 0, 0}, [3]float64{96, 24, 24}),
			2: boxFacetsCM([3]float64{40, -2, 6}, [3]float64{56, 26, 18}),
			3: boxFacetsCM([3]float64{0, 0, 0}, [3]float64{96, 24, 24}),
		},
	}
	cli := client.New(fh)

	st := model.NewStudy("STUDY_PREVIEW", "Live Previewer Bracket")
	_ = st.AssignBodyRole("B_LEFT", "MountBoss", model.RolePreserve)
	_ = st.AssignBodyRole("B_RIGHT", "LoadLug", model.RolePreserve)
	_ = st.AssignBodyRole("B_OBS", "KeepOutShaft", model.RoleObstacle)
	_ = st.AssignBodyRole("B_SEED", "Envelope", model.RoleStartingShape)
	st.LoadCases[0].Constraints = []model.StructuralConstraint{
		{ID: "C1", Name: "Fixed Root", Kind: model.ConstraintFixed, BodyID: "B_LEFT", FaceKey: "F_XMIN"},
	}
	st.LoadCases[0].Loads = []model.StructuralLoad{
		{ID: "L1", Name: "Tip Load", Kind: model.LoadForce, BodyID: "B_RIGHT", FaceKey: "F_XMAX", Magnitude: 1200, Direction: types.Vector{Z: -1}},
	}

	res, err := preview.RunAndStreamToHost(cli, st, preview.DefaultConfig())
	if err != nil {
		t.Fatalf("RunAndStreamToHost: %v", err)
	}
	t.Logf("Live 3D Previewer (usedGPU=%v, dims=%v, steps=%d): %d mesh tris in %v",
		res.UsedGPU, res.Grid.VoxelDims, len(res.SIMP.History), len(res.Surface.Indices)/3, res.Elapsed)

	if len(res.SIMP.History) != preview.DefaultPreviewSteps {
		t.Fatalf("expected %d preview SIMP steps, got %d", preview.DefaultPreviewSteps, len(res.SIMP.History))
	}
	if len(res.Surface.Indices) == 0 || len(res.Surface.CoordsCM) == 0 {
		t.Fatal("expected non-empty Marching-Cubes preview surface mesh")
	}
	if _, ok := fh.graphics[preview.PreviewGraphicsID]; !ok {
		t.Fatalf("expected %q streamed to ClientGraphics.AddMesh", preview.PreviewGraphicsID)
	}
	if res.HardwareGPU && !raceEnabled && res.Elapsed > 1500*time.Millisecond {
		t.Errorf("Hardware GPU Live 3D Previewer took %v > 1.5 s budget", res.Elapsed)
	}

	// Verify dynamic obstacle/load adjustment AND ObstacleOffset inflation re-stream an updated mesh cleanly!
	if err := st.SetObstacleOffset("B_OBS", 3.5); err != nil {
		t.Fatalf("SetObstacleOffset: %v", err)
	}
	st.LoadCases[0].Loads[0].Direction = types.Vector{Y: 1, Z: -0.5}
	res2, err := preview.RunAndStreamToHost(cli, st, preview.DefaultConfig())
	if err != nil {
		t.Fatalf("RunAndStreamToHost (updated load + obstacle offset): %v", err)
	}
	if len(res2.Surface.Indices) == 0 {
		t.Fatal("expected updated preview mesh after load and obstacle offset adjustment")
	}
}

func TestExtractIsoSurfaceEmptyAndSingleCube(t *testing.T) {
	if empty := preview.ExtractIsoSurface([3]float64{}, 1.0, [3]int{0, 0, 0}, nil, 0.5); len(empty.Indices) != 0 {
		t.Fatal("expected empty mesh for zero dims")
	}
	sphere := voxel.BuildSphereMesh("S", model.RoleStartingShape, [3]float64{8, 8, 8}, 5.0, 12, 24)
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{Meshes: []*voxel.WeldedMesh{sphere}, PitchMM: 1.0})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	dense := make([]float64, grid.VoxelDims[0]*grid.VoxelDims[1]*grid.VoxelDims[2])
	for z := range grid.VoxelDims[2] {
		for y := range grid.VoxelDims[1] {
			for x := range grid.VoxelDims[0] {
				if grid.VoxelFlagAt(x, y, z) != voxel.FlagVoid {
					dense[(z*grid.VoxelDims[1]+y)*grid.VoxelDims[0]+x] = 1.0
				}
			}
		}
	}
	m := preview.ExtractIsoSurface(grid.OriginMM, grid.PitchMM, grid.VoxelDims, dense, 0.25)
	if len(m.Indices) < 100 {
		t.Fatalf("expected closed sphere iso-surface triangles, got %d indices", len(m.Indices))
	}
}
