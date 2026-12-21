// SPDX-License-Identifier: Apache-2.0

package gpu_test

import (
	"testing"
	"time"

	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/voxel"
	"oblikovati.org/generative/gpu"
)

func assertVoxelParity(t *testing.T, name string, dev *gpu.Device, in voxel.DomainInput) {
	t.Helper()
	cpuGrid, err := voxel.BuildBrickGridCPU(in)
	if err != nil {
		t.Fatalf("%s BuildBrickGridCPU: %v", name, err)
	}
	gpuGrid, err := dev.VoxelizeDomain(in)
	if err != nil {
		t.Fatalf("%s VoxelizeDomain: %v", name, err)
	}
	total := cpuGrid.VoxelDims[0] * cpuGrid.VoxelDims[1] * cpuGrid.VoxelDims[2]
	matches := 0
	for vz := range cpuGrid.VoxelDims[2] {
		for vy := range cpuGrid.VoxelDims[1] {
			for vx := range cpuGrid.VoxelDims[0] {
				if cpuGrid.VoxelFlagAt(vx, vy, vz) == gpuGrid.VoxelFlagAt(vx, vy, vz) {
					matches++
				}
			}
		}
	}
	agreement := float64(matches) / float64(total)
	t.Logf("%s parity: %d/%d voxels agree (%.5f%%), bricks cpu=%d gpu=%d",
		name, matches, total, agreement*100.0, len(cpuGrid.Bricks), len(gpuGrid.Bricks))
	if agreement < 0.9999 {
		t.Fatalf("%s CPU vs GPU voxel agreement %.6f%% < required 99.99%%", name, agreement*100.0)
	}
}

func TestGPUVoxelizerParityOnSphereCylinderAndBracket(t *testing.T) {
	dev, err := gpu.NewDevice(true)
	if err != nil {
		t.Fatalf("NewDevice: %v", err)
	}
	defer func() { _ = dev.Close() }()

	sphere := voxel.BuildSphereMesh("SPH", model.RoleStartingShape, [3]float64{16.123, 16.234, 16.345}, 10.2, 24, 48)
	assertVoxelParity(t, "AnalyticSphere", dev, voxel.DomainInput{
		Meshes:  []*voxel.WeldedMesh{sphere},
		PitchMM: 1.0,
	})

	cyl := voxel.BuildHollowCylinderMesh("CYL", model.RolePreserve, [3]float64{16.05, 16.07, 0.03}, 5.1, 11.2, 15.8, 48)
	seedCyl := voxel.BuildBoxMesh("SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{32, 32, 16})
	assertVoxelParity(t, "CylinderWithBore", dev, voxel.DomainInput{
		Meshes:  []*voxel.WeldedMesh{cyl, seedCyl},
		PitchMM: 1.0,
	})

	// Multi-body bracket INCLUDING overlapping Preserve boxes (P1 + P1_OVERLAP)
	// verifying exact boolean-union parity rather than merged-soup XOR holes!
	p1 := voxel.BuildBoxMesh("P1", model.RolePreserve, [3]float64{0.1, 0.1, 0.1}, [3]float64{9.9, 7.9, 7.9})
	p1Overlap := voxel.BuildBoxMesh("P1_OVERLAP", model.RolePreserve, [3]float64{5.1, 0.1, 0.1}, [3]float64{12.9, 7.9, 7.9})
	p2 := voxel.BuildBoxMesh("P2", model.RolePreserve, [3]float64{24.1, 0.1, 0.1}, [3]float64{31.9, 7.9, 7.9})
	seed := voxel.BuildBoxMesh("S1", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{32, 16, 8})
	obs := voxel.BuildBoxMesh("O1", model.RoleObstacle, [3]float64{7.8, 7.8, -0.2}, [3]float64{16.2, 16.2, 8.2})
	bracketIn := voxel.DomainInput{
		Meshes:  []*voxel.WeldedMesh{p1, p1Overlap, p2, seed, obs},
		PitchMM: 1.0,
	}
	assertVoxelParity(t, "MultiBodyBracketWithOverlappingUnion", dev, bracketIn)

	gpuBracket, err := dev.VoxelizeDomain(bracketIn)
	if err != nil {
		t.Fatalf("VoxelizeDomain(bracket): %v", err)
	}
	if got := gpuBracket.VoxelFlagAt(7, 4, 4); got != voxel.FlagPreserve {
		t.Fatalf("expected overlapping Preserve union voxel (7,4,4) to be FlagPreserve, got %v", got)
	}
	if b := gpuBracket.BrickAt(voxel.BrickCoord{BX: 1, BY: 1, BZ: 0}); b != nil {
		t.Fatalf("expected GPU pure-Obstacle brick (1,1,0) to allocate zero storage, got %+v", b.Coord)
	}
	if errs := dev.ValidationErrors(); errs != 0 {
		t.Fatalf("Khronos validation errors=%d, want 0", errs)
	}
}

func TestGPUVoxelizer100kTriangleThroughput(t *testing.T) {
	dev, err := gpu.NewDevice(false)
	if err != nil {
		t.Fatalf("NewDevice: %v", err)
	}
	defer func() { _ = dev.Close() }()

	// Build a >=100k-triangle multi-body assembly distributed across a true 256^3
	// effective domain ([0..256] x [0..256] x [0..256] mm at PitchMM=1.0 => 32x32x32 = 32,768 candidate bricks!).
	meshes := make([]*voxel.WeldedMesh, 0, 12)
	totalTris := 0
	for k := range 10 {
		pos := 16.0 + float64(k)*24.0
		sph := voxel.BuildSphereMesh("S", model.RolePreserve, [3]float64{pos, pos, pos}, 9.5, 72, 72)
		var coords []float64
		var indices []int
		for _, v := range sph.Vertices {
			coords = append(coords, v[0]/10.0, v[1]/10.0, v[2]/10.0)
		}
		for _, tri := range sph.Tris {
			indices = append(indices, tri.V[0], tri.V[1], tri.V[2])
		}
		welded, wErr := voxel.WeldFacetSoup("BODY_10K", model.RolePreserve, wire.FacetSetResult{
			VertexCoordinates: coords,
			VertexIndices:     indices,
			IndexCountPerFace: []int{len(indices)},
		}, []string{"F_ALL"})
		if wErr != nil {
			t.Fatalf("WeldFacetSoup: %v", wErr)
		}
		totalTris += len(welded.Tris)
		meshes = append(meshes, welded)
	}
	if totalTris < 100000 {
		t.Fatalf("expected >= 100k triangles, got %d", totalTris)
	}
	// Corner Preserve anchors at (0,0,0) and (256,256,256) + diagonal truss StartingShape
	// so the effective domain is strictly 256 x 256 x 256 (16,777,216 candidate voxels)!
	cornerLo := voxel.BuildBoxMesh("P_MIN", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{16, 16, 16})
	cornerHi := voxel.BuildBoxMesh("P_MAX", model.RolePreserve, [3]float64{240, 240, 240}, [3]float64{256, 256, 256})
	meshes = append(meshes, cornerLo, cornerHi)

	in := voxel.DomainInput{
		Meshes:        meshes,
		PitchMM:       1.0,
		ExactEnvelope: true,
	}

	// Warm pipeline compilation once before end-to-end measurement.
	if _, err := dev.VoxelizeDomain(voxel.DomainInput{Meshes: []*voxel.WeldedMesh{cornerLo}, PitchMM: 8.0, ExactEnvelope: true}); err != nil {
		t.Fatalf("warmup VoxelizeDomain: %v", err)
	}

	t0 := time.Now()
	prepared, err := gpu.PrepareVoxelizerScene(in)
	if err != nil {
		t.Fatalf("PrepareVoxelizerScene: %v", err)
	}
	bvhElapsed := time.Since(t0)
	grid, gpuDur, asmDur, err := dev.VoxelizePreparedSceneTimed(prepared)
	totalElapsed := time.Since(t0)
	if err != nil {
		t.Fatalf("VoxelizePreparedSceneTimed(100k on 256^3): %v", err)
	}
	if grid.VoxelDims != [3]int{256, 256, 256} {
		t.Fatalf("expected 256^3 effective domain, got %v", grid.VoxelDims)
	}
	t.Logf("100k-tri (%d tris) onto %v effective domain (%d active sparse bricks / 32768 candidates) on %q: BVH=%v, GPU=%v, Assemble=%v, EndToEndTotal=%v",
		totalTris, grid.VoxelDims, len(grid.Bricks), dev.Info().Name, bvhElapsed, gpuDur, asmDur, totalElapsed)

	if dev.IsHardwareGPU() && !raceEnabled && totalElapsed > 250*time.Millisecond {
		t.Errorf("hardware GPU end-to-end 100k-tri 256^3 voxelization took %v > 250 ms target", totalElapsed)
	}
}
