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

	p1 := voxel.BuildBoxMesh("P1", model.RolePreserve, [3]float64{0.1, 0.1, 0.1}, [3]float64{7.9, 7.9, 7.9})
	p2 := voxel.BuildBoxMesh("P2", model.RolePreserve, [3]float64{24.1, 0.1, 0.1}, [3]float64{31.9, 7.9, 7.9})
	seed := voxel.BuildBoxMesh("S1", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{32, 16, 8})
	obs := voxel.BuildBoxMesh("O1", model.RoleObstacle, [3]float64{7.8, 7.8, -0.2}, [3]float64{16.2, 16.2, 8.2})
	bracketIn := voxel.DomainInput{
		Meshes:  []*voxel.WeldedMesh{p1, p2, seed, obs},
		PitchMM: 1.0,
	}
	assertVoxelParity(t, "MultiBodyBracket", dev, bracketIn)

	gpuBracket, err := dev.VoxelizeDomain(bracketIn)
	if err != nil {
		t.Fatalf("VoxelizeDomain(bracket): %v", err)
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

	var coords []float64
	var indices []int
	for k := range 10 {
		sph := voxel.BuildSphereMesh("S", model.RolePreserve, [3]float64{12.0 + float64(k)*25.6, 16.0, 16.0}, 9.5, 72, 72)
		base := len(coords) / 3
		for _, v := range sph.Vertices {
			coords = append(coords, v[0]/10.0, v[1]/10.0, v[2]/10.0)
		}
		for _, tri := range sph.Tris {
			indices = append(indices, base+tri.V[0], base+tri.V[1], base+tri.V[2])
		}
	}
	assembly, err := voxel.WeldFacetSoup("ASM_100K", model.RolePreserve, wire.FacetSetResult{
		VertexCoordinates: coords,
		VertexIndices:     indices,
		IndexCountPerFace: []int{len(indices)},
	}, []string{"F_ALL"})
	if err != nil {
		t.Fatalf("WeldFacetSoup(100k): %v", err)
	}
	if len(assembly.Tris) < 100000 {
		t.Fatalf("expected >= 100k triangles, got %d", len(assembly.Tris))
	}
	seed := voxel.BuildBoxMesh("ENV", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{256, 32, 32})
	in := voxel.DomainInput{
		Meshes:  []*voxel.WeldedMesh{assembly, seed},
		PitchMM: 1.0,
	}

	bvhStart := time.Now()
	prepared, err := gpu.PrepareVoxelizerScene(in)
	bvhElapsed := time.Since(bvhStart)
	if err != nil {
		t.Fatalf("PrepareVoxelizerScene: %v", err)
	}

	t0 := time.Now()
	grid, gpuDur, cpuDur, err := dev.VoxelizePreparedSceneTimed(prepared)
	elapsed := time.Since(t0)
	if err != nil {
		t.Fatalf("VoxelizePreparedSceneTimed(100k): %v", err)
	}
	t.Logf("100k-tri (%d tris) onto %v domain (%d bricks) on %q: BVH=%v, GPU=%v, Assemble=%v, Total=%v",
		len(assembly.Tris), grid.VoxelDims, len(grid.Bricks), dev.Info().Name, bvhElapsed, gpuDur, cpuDur, elapsed)

	if (dev.Info().DeviceType == 1 || dev.Info().DeviceType == 2) && elapsed > 250*time.Millisecond {
		t.Errorf("hardware GPU voxelization took %v > 250 ms target", elapsed)
	}
}
