// SPDX-License-Identifier: Apache-2.0

package gpu

import (
	"math"

	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

// MaxStagingRingTotalBytes is the 32 MB maximum 4-slot x 8 MB staging ring footprint (#6, #10).
const MaxStagingRingTotalBytes = 4 * 8 * 1024 * 1024

// EstimateMGCGVramBytes computes the peak Vulkan memory footprint (device-local
// SSBOs across all 4 MG levels + 4-slot chunked staging ring) for an MGCG solve
// with numFineNodes active H8 nodes, numFineElems active elements, and
// numConstrained boundary-constrained nodes (#10 <900 MB at 12M DOFs target).
//
//	bytes := gpu.EstimateMGCGVramBytes(4_000_000, 3_800_000, 12_000)
func EstimateMGCGVramBytes(numFineNodes, numFineElems, numConstrained int) int64 {
	nDOF := int64(numFineNodes) * 3
	elems := int64(numFineElems) * 8 * 4
	nodeInc := int64(numFineNodes) * 8 * 4
	moduli := int64(numFineElems) * 4
	proj := (int64(numFineNodes) + int64(numConstrained)*9) * 4
	invDiag := nDOF * 4
	// 5 outer CG fine vectors (U, R, Z, P, Ap); fine V-cycle aliases Rhs=R, X=Z, Ax=Ap
	// and computes fine residual in-place inside Ax with zero extra fine vector!
	fineVecs := 5 * nDOF * 4
	nnz01 := int64(math.Ceil(float64(numFineNodes) * 3.375))
	c1Nodes := max(int64(numFineNodes)/7, 1)
	rest01 := (c1Nodes+1)*4 + nnz01*4 + ((nnz01+3)/4)*4
	prol01 := (int64(numFineNodes)+1)*4 + nnz01*4 + ((nnz01+3)/4)*4
	coarseScale := 1.0/7.0 + 1.0/49.0 + 1.0/343.0
	coarseTotal := int64(float64(elems+nodeInc+moduli+invDiag+3*nDOF*4+rest01+prol01) * coarseScale)
	coupled := int64(numConstrained) * 32 // compact metadata + nodes + basis + savedX
	return elems + nodeInc + moduli + proj + invDiag + fineVecs + rest01 + prol01 + coarseTotal + coupled + MaxStagingRingTotalBytes
}

// EstimateSIMPGPUVramBytes computes the peak live Vulkan memory footprint across
// the entire multi-load-case RunSIMPGPU loop (non-overlapping Filter/Heaviside/OC
// and MGCG+Sensitivity phases separated by TrimIdleBuffers; #10 <900 MB target).
//
//	peak := gpu.EstimateSIMPGPUVramBytes(4_000_000, 3_800_000, 12_000, 15_000, 48_000)
func EstimateSIMPGPUVramBytes(numFineNodes, numFineElems, numConstrained, numActiveBricks, numPageEntries int) int64 {
	mgcgPeak := EstimateMGCGVramBytes(numFineNodes, numFineElems, numConstrained)
	pageBytes := int64(numPageEntries) * 4
	brickElemBytes := int64(numActiveBricks) * voxel.BrickVoxels * 4
	elemVoxelBytes := int64(numFineElems) * 16 // full 32-bit ivec4 voxel coords
	rowSumBytes := int64(numFineElems) * 4
	simpVecBytes := 7 * int64(numFineElems) * 4
	filterPeak := pageBytes + brickElemBytes + elemVoxelBytes + rowSumBytes + simpVecBytes + MaxStagingRingTotalBytes
	return max(mgcgPeak, filterPeak)
}

func (d *Device) ensureSolverPipelines() (solverPipelines, error) {
	d.pipeMu.Lock()
	defer d.pipeMu.Unlock()
	if d.pipes.ready {
		return d.pipes, nil
	}
	p, err := d.compileAllSolverPipelines()
	if err != nil {
		return solverPipelines{}, err
	}
	p.ready = true
	d.pipes = p
	return p, nil
}

type pipelineSpec struct {
	dst      *PipelineHandle
	bindings int
	pushSize int
	spv      []byte
}

func (d *Device) compileAllSolverPipelines() (solverPipelines, error) {
	var p solverPipelines
	specs := []pipelineSpec{
		{&p.matvec, 7, 4, matvecH8Spv},
		{&p.smooth, 5, 12, mgSmoothSpv},
		{&p.restrict, 6, 4, mgRestrictSpv},
		{&p.prolong, 6, 4, mgProlongSpv},
		{&p.cgAxpyDot, 3, 12, cgAxpyDotSpv},
		{&p.sensitivity, 5, 16, sensitivitySimpSpv},
		{&p.filter3D, 6, 32, filter3DSpv},
		{&p.heaviside, 6, 24, heavisideSpv},
		{&p.remoteCouple, 5, 8, remoteCoupleSpv},
	}
	for _, s := range specs {
		h, err := d.CreatePipeline(s.bindings, s.pushSize, s.spv)
		if err != nil {
			return p, err
		}
		*s.dst = h
	}
	return p, nil
}

type gpuLevelBuffers struct {
	numNodes int
	numElems int
	cpuOp    *cpu.LevelOperator

	bufK0      BufferHandle
	bufElems   BufferHandle
	bufModuli  BufferHandle
	bufNodeInc BufferHandle
	bufProj    BufferHandle
	bufInvDiag BufferHandle

	bufRestRowPtr BufferHandle
	bufRestIds    BufferHandle
	bufRestWts    BufferHandle
	bufProlRowPtr BufferHandle
	bufProlIds    BufferHandle
	bufProlWts    BufferHandle

	bufRhs BufferHandle
	bufX   BufferHandle
	bufAx  BufferHandle

	numCoupled     int
	bufCoupledMeta BufferHandle
	bufCoupledNode BufferHandle
	bufCoupledBase BufferHandle
	bufCoupledSave BufferHandle

	allocated []BufferHandle
}

func (d *Device) allocLevelBuf(lb *gpuLevelBuffers, byteSize int) (BufferHandle, error) {
	h, err := d.AllocBuffer(max(byteSize, 16))
	if err == nil {
		lb.allocated = append(lb.allocated, h)
	}
	return h, err
}

func (d *Device) allocLevelSet(lb *gpuLevelBuffers, targets []*BufferHandle, sizes []int) error {
	for i, dst := range targets {
		h, err := d.allocLevelBuf(lb, sizes[i])
		if err != nil {
			return err
		}
		*dst = h
	}
	return nil
}

func (d *Device) freeLevelBuffers(levels []*gpuLevelBuffers) {
	for _, l := range levels {
		if l != nil {
			d.freeHandles(l.allocated)
		}
	}
}

func (d *Device) uploadHierarchy(ops []*cpu.LevelOperator) ([]*gpuLevelBuffers, error) {
	levels := make([]*gpuLevelBuffers, len(ops))
	for idx, op := range ops {
		lb := &gpuLevelBuffers{numNodes: len(op.Level.NodeCoords), numElems: len(op.Level.ElemNodes), cpuOp: op}
		levels[idx] = lb
		if err := d.populateLevelOperatorBuffers(lb, op, idx > 0); err != nil {
			d.freeLevelBuffers(levels)
			return nil, err
		}
	}
	return levels, nil
}

func (d *Device) populateLevelOperatorBuffers(lb *gpuLevelBuffers, op *cpu.LevelOperator, isCoarse bool) error {
	nDOF := lb.numNodes * 3
	projWords := packSparseProjectorTable(op.Projectors)
	targets := []*BufferHandle{&lb.bufK0, &lb.bufElems, &lb.bufModuli, &lb.bufNodeInc, &lb.bufProj, &lb.bufInvDiag}
	sizes := []int{576 * 4, lb.numElems * 8 * 4, lb.numElems * 4, lb.numNodes * 8 * 4, len(projWords) * 4, nDOF * 4}
	if isCoarse {
		targets = append(targets, &lb.bufRhs, &lb.bufX, &lb.bufAx)
		sizes = append(sizes, nDOF*4, nDOF*4, nDOF*4)
	}
	if err := d.allocLevelSet(lb, targets, sizes); err != nil {
		return err
	}
	if err := d.uploadCoreOperatorData(lb, op, projWords); err != nil {
		return err
	}
	return d.populateOptionalLevelBuffers(lb, op, isCoarse)
}

func (d *Device) uploadCoreOperatorData(lb *gpuLevelBuffers, op *cpu.LevelOperator, projWords []uint32) error {
	if err := d.UploadFloat32(lb.bufK0, f64SliceToF32(op.K0[:])); err != nil {
		return err
	}
	if err := d.UploadInt32(lb.bufElems, flattenElemNodes(op.Level.ElemNodes)); err != nil {
		return err
	}
	if err := d.UploadFloat32(lb.bufModuli, f64SliceToF32(op.ModuliMPa)); err != nil {
		return err
	}
	if err := d.UploadInt32(lb.bufNodeInc, buildNodeIncidenceTable(lb.numNodes, op.Level.ElemNodes)); err != nil {
		return err
	}
	if err := d.UploadUint32(lb.bufProj, projWords); err != nil {
		return err
	}
	return d.UploadFloat32(lb.bufInvDiag, f64SliceToF32(op.InvDiag))
}

func (d *Device) populateOptionalLevelBuffers(lb *gpuLevelBuffers, op *cpu.LevelOperator, isCoarse bool) error {
	if len(op.Coupled) > 0 {
		if err := d.populateCoupledBuffers(lb, op.Coupled); err != nil {
			return err
		}
	}
	if !isCoarse {
		return nil
	}
	return d.populateTransferBuffers(lb, op.Level)
}

func packSparseProjectorTable(projs []bc.Mat3) []uint32 {
	n := len(projs)
	words := make([]uint32, n, n+256)
	for i, p := range projs {
		if p == bc.IdentityMat3 {
			words[i] = ^uint32(0)
			continue
		}
		words[i] = uint32(len(words))
		words = appendMat3Words(words, p)
	}
	return words
}

func appendMat3Words(words []uint32, p bc.Mat3) []uint32 {
	for k := range 9 {
		words = append(words, math.Float32bits(float32(p[k])))
	}
	return words
}

func (d *Device) populateCoupledBuffers(lb *gpuLevelBuffers, groups []bc.CoupledGroup) error {
	meta, nodes, basis := flattenCoupledGroups(groups)
	lb.numCoupled = len(groups)
	targets := []*BufferHandle{&lb.bufCoupledMeta, &lb.bufCoupledNode, &lb.bufCoupledBase, &lb.bufCoupledSave}
	sizes := []int{len(meta) * 4, len(nodes) * 4, len(basis) * 4, len(nodes) * 16}
	if err := d.allocLevelSet(lb, targets, sizes); err != nil {
		return err
	}
	if err := d.UploadInt32(lb.bufCoupledMeta, meta); err != nil {
		return err
	}
	if err := d.UploadInt32(lb.bufCoupledNode, nodes); err != nil {
		return err
	}
	return d.UploadFloat32(lb.bufCoupledBase, basis)
}

func flattenCoupledGroups(groups []bc.CoupledGroup) ([]int32, []int32, []float32) {
	var meta, nodes []int32
	var basis []float32
	for _, g := range groups {
		meta = append(meta, int32(len(nodes)), int32(len(g.Nodes)), int32(len(g.Basis)), int32(len(basis)/4))
		nodes = append(nodes, g.Nodes...)
		basis = appendCoupledBasis(basis, g.Basis)
	}
	return meta, nodes, basis
}

func appendCoupledBasis(dst []float32, modes []bc.CoupledMode) []float32 {
	for _, mode := range modes {
		for _, v := range mode {
			dst = append(dst, float32(v[0]), float32(v[1]), float32(v[2]), 0)
		}
	}
	return dst
}

func (d *Device) populateTransferBuffers(lb *gpuLevelBuffers, lvl voxel.MGLevel) error {
	rRow, rIds, rWts := buildRestrictionCSRPacked(lb.numNodes, lvl.FineToCoarse, lvl.FineWeights)
	pRow, pIds, pWts := buildProlongationCSRPacked(lvl.FineToCoarse, lvl.FineWeights)
	targets := []*BufferHandle{&lb.bufRestRowPtr, &lb.bufRestIds, &lb.bufRestWts, &lb.bufProlRowPtr, &lb.bufProlIds, &lb.bufProlWts}
	sizes := []int{len(rRow) * 4, len(rIds) * 4, len(rWts) * 4, len(pRow) * 4, len(pIds) * 4, len(pWts) * 4}
	if err := d.allocLevelSet(lb, targets, sizes); err != nil {
		return err
	}
	return d.uploadTransferCSR(lb, rRow, rIds, rWts, pRow, pIds, pWts)
}

func (d *Device) uploadTransferCSR(lb *gpuLevelBuffers, rRow, rIds []int32, rWts []uint32, pRow, pIds []int32, pWts []uint32) error {
	if err := d.UploadInt32(lb.bufRestRowPtr, rRow); err != nil {
		return err
	}
	if err := d.UploadInt32(lb.bufRestIds, rIds); err != nil {
		return err
	}
	if err := d.UploadUint32(lb.bufRestWts, rWts); err != nil {
		return err
	}
	if err := d.UploadInt32(lb.bufProlRowPtr, pRow); err != nil {
		return err
	}
	if err := d.UploadInt32(lb.bufProlIds, pIds); err != nil {
		return err
	}
	return d.UploadUint32(lb.bufProlWts, pWts)
}

func packWeights240(wts []uint8) []uint32 {
	words := make([]uint32, (len(wts)+3)/4)
	for i, b := range wts {
		words[i>>2] |= uint32(b) << ((uint(i) & 3) * 8)
	}
	return words
}

func quantizeWeight240(w float64) uint8 {
	q := int(math.Round(w * 240.0))
	return uint8(min(max(q, 0), 240))
}

func buildRestrictionCSRPacked(numCoarse int, f2c [][8]int32, fw [][8]float64) ([]int32, []int32, []uint32) {
	rowPtr := countRestrictionRows(numCoarse, f2c, fw)
	total := rowPtr[numCoarse]
	ids := make([]int32, total)
	rawWts := make([]uint8, total)
	cursor := append([]int32(nil), rowPtr[:numCoarse]...)
	for fn, cids := range f2c {
		scatterFineToCoarseCSR(int32(fn), cids, fw[fn], cursor, ids, rawWts)
	}
	return rowPtr, ids, packWeights240(rawWts)
}

func countRestrictionRows(numCoarse int, f2c [][8]int32, fw [][8]float64) []int32 {
	counts := make([]int32, numCoarse)
	for fn, cids := range f2c {
		addFineRowCounts(counts, cids, fw[fn])
	}
	rowPtr := make([]int32, numCoarse+1)
	for i, cnt := range counts {
		rowPtr[i+1] = rowPtr[i] + cnt
	}
	return rowPtr
}

func addFineRowCounts(counts []int32, cids [8]int32, wts [8]float64) {
	for c, cid := range cids {
		if cid >= 0 && wts[c] > 0 {
			counts[cid]++
		}
	}
}

func scatterFineToCoarseCSR(fn int32, cids [8]int32, wts [8]float64, cursor, ids []int32, rawWts []uint8) {
	for c, cid := range cids {
		if cid >= 0 && wts[c] > 0 {
			pos := cursor[cid]
			ids[pos] = fn
			rawWts[pos] = quantizeWeight240(wts[c])
			cursor[cid]++
		}
	}
}

func buildProlongationCSRPacked(f2c [][8]int32, fw [][8]float64) ([]int32, []int32, []uint32) {
	nFine := len(f2c)
	rowPtr := make([]int32, nFine+1)
	ids := make([]int32, 0, nFine*4)
	rawWts := make([]uint8, 0, nFine*4)
	for fn, cids := range f2c {
		ids, rawWts = appendProlongRow(ids, rawWts, cids, fw[fn])
		rowPtr[fn+1] = int32(len(ids))
	}
	return rowPtr, ids, packWeights240(rawWts)
}

func appendProlongRow(ids []int32, rawWts []uint8, cids [8]int32, wts [8]float64) ([]int32, []uint8) {
	for c, cid := range cids {
		if cid >= 0 && wts[c] > 0 {
			ids = append(ids, cid)
			rawWts = append(rawWts, quantizeWeight240(wts[c]))
		}
	}
	return ids, rawWts
}

func buildNodeIncidenceTable(numNodes int, elems [][8]int32) []int32 {
	table := make([]int32, numNodes*8)
	for i := range table {
		table[i] = -1
	}
	counts := make([]int, numNodes)
	for eIdx, corners := range elems {
		recordElemIncidence(table, counts, eIdx, corners)
	}
	return table
}

func recordElemIncidence(table []int32, counts []int, eIdx int, corners [8]int32) {
	for c, nid := range corners {
		if slot := counts[nid]; slot < 8 {
			table[8*int(nid)+slot] = int32((eIdx << 3) | c)
			counts[nid] = slot + 1
		}
	}
}

func flattenElemNodes(elems [][8]int32) []int32 {
	out := make([]int32, len(elems)*8)
	for i, c := range elems {
		copy(out[8*i:8*(i+1)], c[:])
	}
	return out
}

func f64SliceToF32(src []float64) []float32 {
	out := make([]float32, len(src))
	for i, v := range src {
		out[i] = float32(v)
	}
	return out
}

func f32SliceToF64(src []float32) []float64 {
	out := make([]float64, len(src))
	for i, v := range src {
		out[i] = float64(v)
	}
	return out
}
