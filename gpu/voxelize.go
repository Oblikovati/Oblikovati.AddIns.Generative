// SPDX-License-Identifier: Apache-2.0

package gpu

import (
	"encoding/binary"
	"math"
	"sync"
	"time"

	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/voxel"
)

const voxelizeBricksPerChunk = 8192

// PreparedVoxelScene holds pre-built per-body SAH BVH buffers and domain bounds
// ready for upload and GPU BVH/SDF voxelization (#7).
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

// PrepareVoxelizerScene constructs per-body SAH BVHs (preserving exact boolean
// union on overlapping same-role bodies) and candidate brick coordinates (#7).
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

// VoxelizeDomain builds the per-body role SAH BVHs and discretizes in onto an
// 8x8x8 sparse brick grid on the Vulkan 1.3 GPU (#7).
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

// VoxelizePreparedSceneTimed executes voxelize_bvh.comp with GPU shared-memory
// active-brick compaction and returns GPU kernel time and CPU sparse-grid
// assembly time separately for profiling (#7).
//
//	grid, gpuDur, asmDur, err := dev.VoxelizePreparedSceneTimed(scene)
func (d *Device) VoxelizePreparedSceneTimed(sc *PreparedVoxelScene) (*voxel.BrickGrid, time.Duration, time.Duration, error) {
	gpuStart := time.Now()
	pipe, err := d.ensureVoxelizePipeline()
	if err != nil {
		return nil, 0, 0, err
	}

	var handles []BufferHandle
	alloc := func(sz int) (BufferHandle, error) {
		h, aErr := d.AllocBuffer(max(sz, 16))
		if aErr == nil {
			handles = append(handles, h)
		}
		return h, aErr
	}
	defer func() { d.freeHandles(handles) }()

	bufBounds, err := alloc(len(sc.packed.nodeBounds) * 4)
	if err != nil {
		return nil, 0, 0, err
	}
	bufMeta, err := alloc(len(sc.packed.nodeMeta) * 4)
	if err != nil {
		return nil, 0, 0, err
	}
	bufTris, err := alloc(len(sc.packed.triVerts) * 4)
	if err != nil {
		return nil, 0, 0, err
	}
	bufRoots, err := alloc(len(sc.packed.roleRoots) * 4)
	if err != nil {
		return nil, 0, 0, err
	}

	if err := d.UploadFloat32(bufBounds, sc.packed.nodeBounds); err != nil {
		return nil, 0, 0, err
	}
	if err := d.UploadInt32(bufMeta, sc.packed.nodeMeta); err != nil {
		return nil, 0, 0, err
	}
	if err := d.UploadFloat32(bufTris, sc.packed.triVerts); err != nil {
		return nil, 0, 0, err
	}
	if err := d.UploadInt32(bufRoots, sc.packed.roleRoots); err != nil {
		return nil, 0, 0, err
	}

	chunkCap := min(max(len(sc.candidates), 1), voxelizeBricksPerChunk)
	bufCoords, err := alloc(chunkCap * 16)
	if err != nil {
		return nil, 0, 0, err
	}
	bufActiveCnt, err := alloc(16)
	if err != nil {
		return nil, 0, 0, err
	}
	bufOutCoords, err := alloc(chunkCap * 16)
	if err != nil {
		return nil, 0, 0, err
	}
	bufFlags, err := alloc(chunkCap * voxel.BrickVoxels * 4)
	if err != nil {
		return nil, 0, 0, err
	}
	bufPhi, err := alloc(chunkCap * voxel.BrickVoxels * 4)
	if err != nil {
		return nil, 0, 0, err
	}

	t0 := sc.candidates
	var active []voxel.ClassifiedBrick
	rawFlags := make([]uint32, chunkCap*voxel.BrickVoxels)
	rawPhi := make([]float32, chunkCap*voxel.BrickVoxels)
	outCoordWords := make([]int32, chunkCap*4)
	coordWords := make([]int32, chunkCap*4)
	var cntWord [1]uint32
	keepObstacles := len(sc.symmetry) > 0
	hasStarters := sc.packed.starterCount > 0 || sc.exactEnvelope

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
		if err := d.ZeroBuffer(bufActiveCnt, 4); err != nil {
			return nil, 0, 0, err
		}
		pc := encodeVoxelizePush(sc, hasStarters, keepObstacles, len(batch))
		op := DispatchOp{
			Pipeline:      pipe,
			Buffers:       []BufferHandle{bufBounds, bufMeta, bufTris, bufRoots, bufCoords, bufActiveCnt, bufOutCoords, bufFlags, bufPhi},
			PushConstants: pc[:],
			GroupX:        uint32(len(batch)),
			GroupY:        1,
			GroupZ:        1,
		}
		if err := d.SubmitBatch([]DispatchOp{op}, DefaultSliceDispatches); err != nil {
			return nil, 0, 0, err
		}
		if err := d.DownloadUint32(bufActiveCnt, cntWord[:]); err != nil {
			return nil, 0, 0, err
		}
		nActive := int(cntWord[0])
		if nActive == 0 {
			continue
		}
		if err := d.DownloadInt32(bufOutCoords, outCoordWords[:nActive*4]); err != nil {
			return nil, 0, 0, err
		}
		nVoxels := nActive * voxel.BrickVoxels
		if err := d.DownloadUint32(bufFlags, rawFlags[:nVoxels]); err != nil {
			return nil, 0, 0, err
		}
		if err := d.DownloadFloat32(bufPhi, rawPhi[:nVoxels]); err != nil {
			return nil, 0, 0, err
		}
		for bi := range nActive {
			base := bi * voxel.BrickVoxels
			cb := voxel.ClassifiedBrick{
				Coord: voxel.BrickCoord{
					BX: int(outCoordWords[4*bi+0]),
					BY: int(outCoordWords[4*bi+1]),
					BZ: int(outCoordWords[4*bi+2]),
				},
			}
			for s := range voxel.BrickVoxels {
				cb.Flags[s] = voxel.VoxelFlag(rawFlags[base+s])
				cb.Phi0MM[s] = rawPhi[base+s]
			}
			active = append(active, cb)
		}
	}
	gpuDur := time.Since(gpuStart)
	asmStart := time.Now()
	grid := voxel.AssembleSparseGridWithBand(sc.origin, sc.pitchMM, sc.bandMM, sc.brickDims, active, sc.symmetry)
	asmDur := time.Since(asmStart)
	return grid, gpuDur, asmDur, nil
}

func (d *Device) ensureVoxelizePipeline() (PipelineHandle, error) {
	d.pipeMu.Lock()
	defer d.pipeMu.Unlock()
	if d.hasVoxPipe {
		return d.voxPipe, nil
	}
	pipe, err := d.CreatePipeline(9, 64, voxelizeBVHSpv)
	if err != nil {
		return -1, err
	}
	d.voxPipe = pipe
	d.hasVoxPipe = true
	return pipe, nil
}

type gpuPackedBVHs struct {
	nodeBounds    []float32
	nodeMeta      []int32
	triVerts      []float32
	roleRoots     []int32
	preserveStart int32
	preserveCount int32
	obstacleStart int32
	obstacleCount int32
	starterStart  int32
	starterCount  int32
}

func packRoleBVHsForGPU(meshes []*voxel.WeldedMesh) gpuPackedBVHs {
	built := make([]*voxel.BVH, len(meshes))
	var wg sync.WaitGroup
	for i, m := range meshes {
		if m == nil || len(m.Tris) == 0 {
			continue
		}
		wg.Add(1)
		go func(idx int, wm *voxel.WeldedMesh) {
			defer wg.Done()
			built[idx] = voxel.BuildBVH(wm)
		}(i, m)
	}
	wg.Wait()

	var out gpuPackedBVHs
	appendRole := func(role model.BodyRole) (int32, int32) {
		start := int32(len(out.roleRoots))
		var cnt int32
		for i, m := range meshes {
			if m != nil && m.Role == role && built[i] != nil {
				root := appendBVHToGPU(&out, built[i])
				if root >= 0 {
					out.roleRoots = append(out.roleRoots, root)
					cnt++
				}
			}
		}
		return start, cnt
	}
	out.preserveStart, out.preserveCount = appendRole(model.RolePreserve)
	out.obstacleStart, out.obstacleCount = appendRole(model.RoleObstacle)
	out.starterStart, out.starterCount = appendRole(model.RoleStartingShape)

	if len(out.nodeBounds) == 0 {
		out.nodeBounds = make([]float32, 8)
		out.nodeMeta = make([]int32, 4)
		out.triVerts = make([]float32, 12)
	}
	if len(out.roleRoots) == 0 {
		out.roleRoots = []int32{-1}
	}
	return out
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

func encodeVoxelizePush(sc *PreparedVoxelScene, hasStarter, keepObstacles bool, numBricks int) [64]byte {
	var pc [64]byte
	putF32 := func(off int, v float32) { binary.LittleEndian.PutUint32(pc[off:off+4], math.Float32bits(v)) }
	putU32 := func(off int, v uint32) { binary.LittleEndian.PutUint32(pc[off:off+4], v) }
	putI32 := func(off int, v int32) { binary.LittleEndian.PutUint32(pc[off:off+4], uint32(v)) }

	putF32(0, float32(sc.origin[0]))
	putF32(4, float32(sc.origin[1]))
	putF32(8, float32(sc.origin[2]))
	putF32(12, float32(sc.pitchMM))

	putF32(16, float32(sc.bandMM))
	if hasStarter {
		putU32(20, 1)
	}
	putU32(24, uint32(numBricks))
	if keepObstacles {
		putU32(28, 1)
	}

	putI32(32, sc.packed.preserveStart)
	putI32(36, sc.packed.obstacleStart)
	putI32(40, sc.packed.starterStart)
	putI32(44, 0)

	putI32(48, sc.packed.preserveCount)
	putI32(52, sc.packed.obstacleCount)
	putI32(56, sc.packed.starterCount)
	putI32(60, 0)
	return pc
}
