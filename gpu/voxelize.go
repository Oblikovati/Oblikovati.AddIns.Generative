// SPDX-License-Identifier: Apache-2.0

package gpu

import (
	"encoding/binary"
	"math"
	"time"

	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/voxel"
)

const voxelizeBricksPerChunk = 4096

// PreparedVoxelScene holds pre-built SAH BVH buffers and domain bounds ready
// for upload and GPU BVH/SDF voxelization (#7).
type PreparedVoxelScene struct {
	origin        [3]float64
	pitchMM       float64
	bandMM        float64
	brickDims     [3]int
	exactEnvelope bool
	symmetry      []model.SymmetryPlane
	packed        gpuPackedBVHs
	candidates    []voxel.BrickCoord
}

// PrepareVoxelizerScene constructs the role SAH BVHs and candidate brick table
// for DomainInput prior to GPU execution (#7).
//
//	scene, err := gpu.PrepareVoxelizerScene(domainInput)
func PrepareVoxelizerScene(in voxel.DomainInput) (*PreparedVoxelScene, error) {
	origin, brickDims, err := voxel.ComputeDomainBounds(in)
	if err != nil {
		return nil, err
	}
	band := in.NarrowBandMM
	if band <= 0 {
		band = 3.0 * in.PitchMM
	}
	return &PreparedVoxelScene{
		origin:        origin,
		pitchMM:       in.PitchMM,
		bandMM:        band,
		brickDims:     brickDims,
		exactEnvelope: in.ExactEnvelope,
		symmetry:      in.SymmetryPlanes,
		packed:        packRoleBVHsForGPU(in.Meshes),
		candidates:    candidateBrickCoords(brickDims),
	}, nil
}

// VoxelizeDomain builds the role SAH BVHs and discretizes in onto an 8x8x8
// sparse brick grid on the Vulkan 1.3 GPU (#7).
//
//	grid, err := dev.VoxelizeDomain(domainInput)
func (d *Device) VoxelizeDomain(in voxel.DomainInput) (*voxel.BrickGrid, error) {
	scene, err := PrepareVoxelizerScene(in)
	if err != nil {
		return nil, err
	}
	return d.VoxelizePreparedScene(scene)
}

// VoxelizePreparedScene executes voxelize_bvh.comp on the Vulkan 1.3 GPU and
// assembles the sparse narrow-band BrickGrid (#7).
//
//	grid, err := dev.VoxelizePreparedScene(scene)
func (d *Device) VoxelizePreparedScene(sc *PreparedVoxelScene) (*voxel.BrickGrid, error) {
	g, _, _, err := d.VoxelizePreparedSceneTimed(sc)
	return g, err
}

// VoxelizePreparedSceneTimed executes voxelize_bvh.comp and returns GPU kernel
// time and CPU sparse-grid assembly time separately for profiling (#7).
//
//	grid, gpuDur, asmDur, err := dev.VoxelizePreparedSceneTimed(scene)
func (d *Device) VoxelizePreparedSceneTimed(sc *PreparedVoxelScene) (*voxel.BrickGrid, time.Duration, time.Duration, error) {
	gpuStart := time.Now()
	pipe, err := d.ensureVoxelizePipeline()
	if err != nil {
		return nil, 0, 0, err
	}
	bufBounds, err := d.AllocBuffer(max(len(sc.packed.nodeBounds)*4, 16))
	if err != nil {
		return nil, 0, 0, err
	}
	defer func() { _ = d.FreeBuffer(bufBounds) }()
	bufMeta, err := d.AllocBuffer(max(len(sc.packed.nodeMeta)*4, 16))
	if err != nil {
		return nil, 0, 0, err
	}
	defer func() { _ = d.FreeBuffer(bufMeta) }()
	bufTris, err := d.AllocBuffer(max(len(sc.packed.triVerts)*4, 16))
	if err != nil {
		return nil, 0, 0, err
	}
	defer func() { _ = d.FreeBuffer(bufTris) }()

	if err := d.UploadFloat32(bufBounds, sc.packed.nodeBounds); err != nil {
		return nil, 0, 0, err
	}
	if err := d.UploadInt32(bufMeta, sc.packed.nodeMeta); err != nil {
		return nil, 0, 0, err
	}
	if err := d.UploadFloat32(bufTris, sc.packed.triVerts); err != nil {
		return nil, 0, 0, err
	}

	chunkCap := min(len(sc.candidates), voxelizeBricksPerChunk)
	bufCoords, err := d.AllocBuffer(chunkCap * 16)
	if err != nil {
		return nil, 0, 0, err
	}
	defer func() { _ = d.FreeBuffer(bufCoords) }()
	bufFlags, err := d.AllocBuffer(chunkCap * voxel.BrickVoxels * 4)
	if err != nil {
		return nil, 0, 0, err
	}
	defer func() { _ = d.FreeBuffer(bufFlags) }()
	bufPhi, err := d.AllocBuffer(chunkCap * voxel.BrickVoxels * 4)
	if err != nil {
		return nil, 0, 0, err
	}
	defer func() { _ = d.FreeBuffer(bufPhi) }()

	t0 := sc.candidates
	var active []voxel.ClassifiedBrick
	rawFlags := make([]uint32, chunkCap*voxel.BrickVoxels)
	rawPhi := make([]float32, chunkCap*voxel.BrickVoxels)
	coordWords := make([]int32, chunkCap*4)

	for start := 0; start < len(t0); start += chunkCap {
		end := min(start+chunkCap, len(t0))
		batch := t0[start:end]
		for i, c := range batch {
			coordWords[4*i+0] = int32(c.BX)
			coordWords[4*i+1] = int32(c.BY)
			coordWords[4*i+2] = int32(c.BZ)
			coordWords[4*i+3] = 0
		}
		if err := d.UploadInt32(bufCoords, coordWords[:len(batch)*4]); err != nil {
			return nil, 0, 0, err
		}
		pc := encodeVoxelizePush(sc.origin, sc.pitchMM, sc.bandMM, sc.packed.starterRoot >= 0 || sc.exactEnvelope, len(batch), sc.packed.preserveRoot, sc.packed.obstacleRoot, sc.packed.starterRoot)
		op := DispatchOp{
			Pipeline: pipe,
			Buffers:  []BufferHandle{bufBounds, bufMeta, bufTris, bufCoords, bufFlags, bufPhi},
			PushData: pc[:],
			GroupX:   uint32(len(batch)),
			GroupY:   1,
			GroupZ:   1,
		}
		if err := d.SubmitBatch([]DispatchOp{op}, DefaultSliceDispatches); err != nil {
			return nil, 0, 0, err
		}
		nVoxels := len(batch) * voxel.BrickVoxels
		if err := d.DownloadUint32(bufFlags, rawFlags[:nVoxels]); err != nil {
			return nil, 0, 0, err
		}
		if err := d.DownloadFloat32(bufPhi, rawPhi[:nVoxels]); err != nil {
			return nil, 0, 0, err
		}
		for bi, bc := range batch {
			base := bi * voxel.BrickVoxels
			hasSolid := false
			var cb voxel.ClassifiedBrick
			cb.Coord = bc
			for s := range voxel.BrickVoxels {
				f := voxel.VoxelFlag(rawFlags[base+s])
				cb.Flags[s] = f
				cb.Phi0MM[s] = rawPhi[base+s]
				if voxel.IsSolidElement(f) {
					hasSolid = true
				}
			}
			if hasSolid {
				active = append(active, cb)
			}
		}
	}
	gpuDur := time.Since(gpuStart)
	asmStart := time.Now()
	grid := voxel.AssembleSparseGrid(sc.origin, sc.pitchMM, sc.brickDims, active, sc.symmetry)
	asmDur := time.Since(asmStart)
	return grid, gpuDur, asmDur, nil
}

func (d *Device) ensureVoxelizePipeline() (PipelineHandle, error) {
	if d.hasVoxPipe {
		return d.voxPipe, nil
	}
	pipe, err := d.CreatePipeline(6, 48, voxelizeBVHSpv)
	if err != nil {
		return -1, err
	}
	d.voxPipe = pipe
	d.hasVoxPipe = true
	return pipe, nil
}

type gpuPackedBVHs struct {
	nodeBounds   []float32
	nodeMeta     []int32
	triVerts     []float32
	preserveRoot int32
	obstacleRoot int32
	starterRoot  int32
}

func packRoleBVHsForGPU(meshes []*voxel.WeldedMesh) gpuPackedBVHs {
	out := gpuPackedBVHs{preserveRoot: -1, obstacleRoot: -1, starterRoot: -1}
	pres := mergeRoleMesh(meshes, model.RolePreserve)
	obs := mergeRoleMesh(meshes, model.RoleObstacle)
	start := mergeRoleMesh(meshes, model.RoleStartingShape)
	if pres != nil {
		out.preserveRoot = appendBVHToGPU(&out, voxel.BuildBVH(pres))
	}
	if obs != nil {
		out.obstacleRoot = appendBVHToGPU(&out, voxel.BuildBVH(obs))
	}
	if start != nil {
		out.starterRoot = appendBVHToGPU(&out, voxel.BuildBVH(start))
	}
	if len(out.nodeBounds) == 0 {
		out.nodeBounds = make([]float32, 8)
		out.nodeMeta = make([]int32, 4)
		out.triVerts = make([]float32, 12)
	}
	return out
}

func mergeRoleMesh(meshes []*voxel.WeldedMesh, role model.BodyRole) *voxel.WeldedMesh {
	var merged *voxel.WeldedMesh
	for _, m := range meshes {
		if m == nil || m.Role != role || len(m.Tris) == 0 {
			continue
		}
		if merged == nil {
			merged = &voxel.WeldedMesh{
				Role:     role,
				Vertices: append([][3]float64(nil), m.Vertices...),
				Tris:     append([]voxel.Triangle(nil), m.Tris...),
				MinMM:    m.MinMM,
				MaxMM:    m.MaxMM,
			}
			continue
		}
		base := len(merged.Vertices)
		merged.Vertices = append(merged.Vertices, m.Vertices...)
		for _, t := range m.Tris {
			merged.Tris = append(merged.Tris, voxel.Triangle{
				V:       [3]int{t.V[0] + base, t.V[1] + base, t.V[2] + base},
				FaceTag: t.FaceTag,
			})
		}
		for a := range 3 {
			merged.MinMM[a] = min(merged.MinMM[a], m.MinMM[a])
			merged.MaxMM[a] = max(merged.MaxMM[a], m.MaxMM[a])
		}
	}
	return merged
}

func appendBVHToGPU(dst *gpuPackedBVHs, bvh *voxel.BVH) int32 {
	if bvh == nil || len(bvh.Nodes) == 0 {
		return -1
	}
	nodeBase := int32(len(dst.nodeMeta) / 4)
	triBase := int32(len(dst.triVerts) / 12)
	nb, nm, tv := bvh.PackGPU()
	for i := 0; i < len(nm); i += 4 {
		count := nm[i+3]
		if count > 0 {
			nm[i+2] += triBase
		} else {
			nm[i+0] += nodeBase
			nm[i+1] += nodeBase
		}
	}
	dst.nodeBounds = append(dst.nodeBounds, nb...)
	dst.nodeMeta = append(dst.nodeMeta, nm...)
	dst.triVerts = append(dst.triVerts, tv...)
	return nodeBase
}

func candidateBrickCoords(dims [3]int) []voxel.BrickCoord {
	out := make([]voxel.BrickCoord, 0, dims[0]*dims[1]*dims[2])
	for bz := range dims[2] {
		for by := range dims[1] {
			for bx := range dims[0] {
				out = append(out, voxel.BrickCoord{BX: bx, BY: by, BZ: bz})
			}
		}
	}
	return out
}

func encodeVoxelizePush(origin [3]float64, pitch, band float64, hasStarter bool, numBricks int, pRoot, oRoot, sRoot int32) [48]byte {
	var pc [48]byte
	putF32 := func(off int, v float32) { binary.LittleEndian.PutUint32(pc[off:off+4], math.Float32bits(v)) }
	putI32 := func(off int, v int32) { binary.LittleEndian.PutUint32(pc[off:off+4], uint32(v)) }

	putF32(0, float32(origin[0]))
	putF32(4, float32(origin[1]))
	putF32(8, float32(origin[2]))
	putF32(12, float32(pitch))

	putF32(16, float32(band))
	if hasStarter {
		putF32(20, 1.0)
	}
	putF32(24, float32(numBricks))
	putF32(28, 0)

	putI32(32, pRoot)
	putI32(36, oRoot)
	putI32(40, sRoot)
	putI32(44, 0)
	return pc
}
