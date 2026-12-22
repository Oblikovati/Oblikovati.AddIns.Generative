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
	keep          func(pMM [3]float64) bool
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
		origin: origin, pitchMM: in.PitchMM, bandMM: band, brickDims: brickDims,
		exactEnvelope: in.ExactEnvelope, symmetry: in.SymmetryPlanes,
		packed: packRoleBVHsForGPU(in.Meshes), candidates: candidateBrickCoords(brickDims), keep: in.Keep,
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
	active, err := d.runVoxelizeChunks(pipe, sc)
	if err != nil {
		return nil, 0, 0, err
	}
	gpuDur := time.Since(gpuStart)
	asmStart := time.Now()
	voxel.KeepBand(sc.origin, sc.pitchMM, active, sc.keep)
	grid := voxel.AssembleSparseGridWithBand(sc.origin, sc.pitchMM, sc.bandMM, sc.brickDims, active, sc.symmetry)
	return grid, gpuDur, time.Since(asmStart), nil
}

type voxelizeGPUState struct {
	pipe          PipelineHandle
	bufs          []BufferHandle
	chunkCap      int
	rawFlags      []uint32
	rawPhi        []float32
	outCoordWords []int32
	coordWords    []int32
	keepObstacles bool
	hasStarters   bool
}

func (d *Device) runVoxelizeChunks(pipe PipelineHandle, sc *PreparedVoxelScene) ([]voxel.ClassifiedBrick, error) {
	st, err := d.initVoxelizeGPUState(pipe, sc)
	if err != nil {
		return nil, err
	}
	defer d.freeHandles(st.bufs)

	var active []voxel.ClassifiedBrick
	for start := 0; start < len(sc.candidates); start += st.chunkCap {
		end := min(start+st.chunkCap, len(sc.candidates))
		chunkActive, err := d.dispatchVoxelizeBatch(sc, st, sc.candidates[start:end])
		if err != nil {
			return nil, err
		}
		active = append(active, chunkActive...)
	}
	return active, nil
}

func (d *Device) initVoxelizeGPUState(pipe PipelineHandle, sc *PreparedVoxelScene) (*voxelizeGPUState, error) {
	capBricks := min(max(len(sc.candidates), 1), voxelizeBricksPerChunk)
	bufs, err := d.allocBatchSizes(voxelizeBufferSizes(sc.packed, capBricks))
	if err != nil {
		return nil, err
	}
	if err := d.uploadSceneBVHBuffers(bufs, sc.packed); err != nil {
		d.freeHandles(bufs)
		return nil, err
	}
	return &voxelizeGPUState{
		pipe: pipe, bufs: bufs, chunkCap: capBricks,
		rawFlags: make([]uint32, capBricks*voxel.BrickVoxels), rawPhi: make([]float32, capBricks*voxel.BrickVoxels),
		outCoordWords: make([]int32, capBricks*4), coordWords: make([]int32, capBricks*4),
		keepObstacles: len(sc.symmetry) > 0, hasStarters: sc.packed.starterCount > 0 || sc.exactEnvelope,
	}, nil
}

func voxelizeBufferSizes(p gpuPackedBVHs, capBricks int) []int {
	voxBytes := capBricks * voxel.BrickVoxels * 4
	return []int{
		len(p.nodeBounds) * 4, len(p.nodeMeta) * 4, len(p.triVerts) * 4, len(p.roleRoots) * 4,
		capBricks * 16, 16, capBricks * 16, voxBytes, voxBytes,
	}
}

func (d *Device) uploadSceneBVHBuffers(bufs []BufferHandle, p gpuPackedBVHs) error {
	if err := d.UploadFloat32(bufs[0], p.nodeBounds); err != nil {
		return err
	}
	if err := d.UploadInt32(bufs[1], p.nodeMeta); err != nil {
		return err
	}
	if err := d.UploadFloat32(bufs[2], p.triVerts); err != nil {
		return err
	}
	return d.UploadInt32(bufs[3], p.roleRoots)
}

func (d *Device) dispatchVoxelizeBatch(sc *PreparedVoxelScene, st *voxelizeGPUState, batch []voxel.BrickCoord) ([]voxel.ClassifiedBrick, error) {
	packBatchCoords(batch, st.coordWords)
	if err := d.UploadInt32(st.bufs[4], st.coordWords[:len(batch)*4]); err != nil {
		return nil, err
	}
	if err := d.ZeroBuffer(st.bufs[5], 4); err != nil {
		return nil, err
	}
	pc := encodeVoxelizePush(sc, st.hasStarters, st.keepObstacles, len(batch))
	op := DispatchOp{Pipeline: st.pipe, Buffers: st.bufs, PushConstants: pc[:], GroupX: uint32(len(batch)), GroupY: 1, GroupZ: 1}
	if err := d.SubmitBatch([]DispatchOp{op}, DefaultSliceDispatches); err != nil {
		return nil, err
	}
	return d.downloadCompactedBricks(st)
}

func packBatchCoords(batch []voxel.BrickCoord, dst []int32) {
	for i, c := range batch {
		dst[4*i+0], dst[4*i+1], dst[4*i+2], dst[4*i+3] = int32(c.BX), int32(c.BY), int32(c.BZ), 0
	}
}

func (d *Device) downloadCompactedBricks(st *voxelizeGPUState) ([]voxel.ClassifiedBrick, error) {
	var cntWord [1]uint32
	if err := d.DownloadUint32(st.bufs[5], cntWord[:]); err != nil || cntWord[0] == 0 {
		return nil, err
	}
	nActive := int(cntWord[0])
	nVoxels := nActive * voxel.BrickVoxels
	if err := d.DownloadInt32(st.bufs[6], st.outCoordWords[:nActive*4]); err != nil {
		return nil, err
	}
	if err := d.DownloadUint32(st.bufs[7], st.rawFlags[:nVoxels]); err != nil {
		return nil, err
	}
	if err := d.DownloadFloat32(st.bufs[8], st.rawPhi[:nVoxels]); err != nil {
		return nil, err
	}
	return decodeCompactedBricks(nActive, st.outCoordWords, st.rawFlags, st.rawPhi), nil
}

func decodeCompactedBricks(nActive int, coords []int32, flags []uint32, phi []float32) []voxel.ClassifiedBrick {
	out := make([]voxel.ClassifiedBrick, nActive)
	for bi := range nActive {
		out[bi] = decodeOneBrick(coords[4*bi:4*bi+3], flags[bi*voxel.BrickVoxels:], phi[bi*voxel.BrickVoxels:])
	}
	return out
}

func decodeOneBrick(coord []int32, flags []uint32, phi []float32) voxel.ClassifiedBrick {
	cb := voxel.ClassifiedBrick{Coord: voxel.BrickCoord{BX: int(coord[0]), BY: int(coord[1]), BZ: int(coord[2])}}
	for s := range voxel.BrickVoxels {
		cb.Flags[s] = voxel.VoxelFlag(flags[s])
		cb.Phi0MM[s] = phi[s]
	}
	return cb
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
	built := buildParallelBVHs(meshes)
	var out gpuPackedBVHs
	out.preserveStart, out.preserveCount = appendRoleBVHs(&out, meshes, built, model.RolePreserve)
	out.obstacleStart, out.obstacleCount = appendRoleBVHs(&out, meshes, built, model.RoleObstacle)
	out.starterStart, out.starterCount = appendRoleBVHs(&out, meshes, built, model.RoleStartingShape)
	ensureNonEmptyPackedBVHs(&out)
	return out
}

func buildParallelBVHs(meshes []*voxel.WeldedMesh) []*voxel.BVH {
	built := make([]*voxel.BVH, len(meshes))
	var wg sync.WaitGroup
	for i, m := range meshes {
		spawnMeshBVHBuild(&wg, built, i, m)
	}
	wg.Wait()
	return built
}

func spawnMeshBVHBuild(wg *sync.WaitGroup, built []*voxel.BVH, idx int, wm *voxel.WeldedMesh) {
	if wm == nil || len(wm.Tris) == 0 {
		return
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		built[idx] = voxel.BuildBVH(wm)
	}()
}

func appendRoleBVHs(dst *gpuPackedBVHs, meshes []*voxel.WeldedMesh, built []*voxel.BVH, role model.BodyRole) (int32, int32) {
	start := int32(len(dst.roleRoots))
	var cnt int32
	for i, m := range meshes {
		if m == nil || m.Role != role || built[i] == nil {
			continue
		}
		if root := appendBVHToGPU(dst, built[i]); root >= 0 {
			dst.roleRoots = append(dst.roleRoots, root)
			cnt++
		}
	}
	return start, cnt
}

func ensureNonEmptyPackedBVHs(out *gpuPackedBVHs) {
	if len(out.nodeBounds) == 0 {
		out.nodeBounds = make([]float32, 8)
		out.nodeMeta = make([]int32, 4)
		out.triVerts = make([]float32, 12)
	}
	if len(out.roleRoots) == 0 {
		out.roleRoots = []int32{-1}
	}
}

func appendBVHToGPU(dst *gpuPackedBVHs, bvh *voxel.BVH) int32 {
	if bvh == nil || len(bvh.Nodes) == 0 {
		return -1
	}
	nodeBase := int32(len(dst.nodeMeta) / 4)
	triBase := int32(len(dst.triVerts) / 12)
	nb, nm, tv := bvh.PackGPU()
	for i := 0; i < len(nm); i += 4 {
		offsetBVHNodeMeta(nm[i:i+4], nodeBase, triBase)
	}
	dst.nodeBounds = append(dst.nodeBounds, nb...)
	dst.nodeMeta = append(dst.nodeMeta, nm...)
	dst.triVerts = append(dst.triVerts, tv...)
	return nodeBase
}

func offsetBVHNodeMeta(meta []int32, nodeBase, triBase int32) {
	if meta[3] > 0 {
		meta[2] += triBase
	} else {
		meta[0] += nodeBase
		meta[1] += nodeBase
	}
}

func candidateBrickCoords(dims [3]int) []voxel.BrickCoord {
	nx, ny, total := dims[0], dims[1], dims[0]*dims[1]*dims[2]
	out := make([]voxel.BrickCoord, total)
	for idx := range total {
		out[idx] = voxel.BrickCoord{BX: idx % nx, BY: (idx / nx) % ny, BZ: idx / (nx * ny)}
	}
	return out
}

func encodeVoxelizePush(sc *PreparedVoxelScene, hasStarter, keepObstacles bool, numBricks int) [64]byte {
	var pc [64]byte
	binary.LittleEndian.PutUint32(pc[0:4], math.Float32bits(float32(sc.origin[0])))
	binary.LittleEndian.PutUint32(pc[4:8], math.Float32bits(float32(sc.origin[1])))
	binary.LittleEndian.PutUint32(pc[8:12], math.Float32bits(float32(sc.origin[2])))
	binary.LittleEndian.PutUint32(pc[12:16], math.Float32bits(float32(sc.pitchMM)))
	binary.LittleEndian.PutUint32(pc[16:20], math.Float32bits(float32(sc.bandMM)))
	binary.LittleEndian.PutUint32(pc[20:24], boolToU32(hasStarter))
	binary.LittleEndian.PutUint32(pc[24:28], uint32(numBricks))
	binary.LittleEndian.PutUint32(pc[28:32], boolToU32(keepObstacles))
	encodeVoxelizeRoleOffsets(&pc, sc.packed)
	return pc
}

func encodeVoxelizeRoleOffsets(pc *[64]byte, p gpuPackedBVHs) {
	binary.LittleEndian.PutUint32(pc[32:36], uint32(p.preserveStart))
	binary.LittleEndian.PutUint32(pc[36:40], uint32(p.obstacleStart))
	binary.LittleEndian.PutUint32(pc[40:44], uint32(p.starterStart))
	binary.LittleEndian.PutUint32(pc[48:52], uint32(p.preserveCount))
	binary.LittleEndian.PutUint32(pc[52:56], uint32(p.obstacleCount))
	binary.LittleEndian.PutUint32(pc[56:60], uint32(p.starterCount))
}

func boolToU32(v bool) uint32 {
	if v {
		return 1
	}
	return 0
}
