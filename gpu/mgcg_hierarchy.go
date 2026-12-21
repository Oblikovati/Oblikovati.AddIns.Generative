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

// EstimateMGCGVramBytes computes the total Vulkan memory footprint (device-local
// SSBOs across all 4 MG levels + 4-slot chunked staging ring) for a mesh with
// numFineNodes active H8 nodes, numFineElems active elements, and numConstrained
// boundary-constrained nodes (#10 <900 MB at 12M DOFs target).
//
//	bytes := gpu.EstimateMGCGVramBytes(4_000_000, 3_800_000, 12_000)
func EstimateMGCGVramBytes(numFineNodes, numFineElems, numConstrained int) int64 {
	nDOF := int64(numFineNodes) * 3
	elems := int64(numFineElems) * 8 * 4
	nodeInc := int64(numFineNodes) * 8 * 4
	moduli := int64(numFineElems) * 4
	proj := (int64(numFineNodes) + int64(numConstrained)*9) * 4
	invDiag := nDOF * 4
	// 6 fine-level vectors: outer CG (U, R, Z, P, Ap) + fine residual (Res);
	// fine V-cycle aliases Rhs=R, X=Z, Ax=Ap with zero duplicate fine buffers!
	fineVecs := 6 * nDOF * 4
	// Average non-zero trilinear entries per fine node on 2x aligned MG grid = 27/8 = 3.375.
	nnz01 := int64(math.Ceil(float64(numFineNodes) * 3.375))
	c1Nodes := max(int64(numFineNodes)/7, 1)
	rest01 := (c1Nodes+1)*4 + nnz01*4 + ((nnz01+3)/4)*4
	prol01 := (int64(numFineNodes)+1)*4 + nnz01*4 + ((nnz01+3)/4)*4
	// Coarse levels 1..3 (~1/7, 1/49, 1/343 of fine size, including Rhs/X/Ax/Res):
	coarseTotal := int64(float64(elems+nodeInc+moduli+invDiag+4*nDOF*4+rest01+prol01) * (1.0/7.0 + 1.0/49.0 + 1.0/343.0))
	return elems + nodeInc + moduli + proj + invDiag + fineVecs + rest01 + prol01 + coarseTotal + MaxStagingRingTotalBytes
}

func (d *Device) ensureSolverPipelines() (solverPipelines, error) {
	d.pipeMu.Lock()
	defer d.pipeMu.Unlock()
	if d.pipes.ready {
		return d.pipes, nil
	}
	var p solverPipelines
	var err error
	if p.matvec, err = d.CreatePipeline(7, 4, matvecH8Spv); err != nil {
		return p, err
	}
	if p.smooth, err = d.CreatePipeline(5, 12, mgSmoothSpv); err != nil {
		return p, err
	}
	if p.restrict, err = d.CreatePipeline(6, 4, mgRestrictSpv); err != nil {
		return p, err
	}
	if p.prolong, err = d.CreatePipeline(6, 4, mgProlongSpv); err != nil {
		return p, err
	}
	if p.cgAxpyDot, err = d.CreatePipeline(3, 12, cgAxpyDotSpv); err != nil {
		return p, err
	}
	if p.sensitivity, err = d.CreatePipeline(5, 16, sensitivitySimpSpv); err != nil {
		return p, err
	}
	if p.filter3D, err = d.CreatePipeline(6, 32, filter3DSpv); err != nil {
		return p, err
	}
	if p.heaviside, err = d.CreatePipeline(6, 24, heavisideSpv); err != nil {
		return p, err
	}
	if p.remoteCouple, err = d.CreatePipeline(5, 8, remoteCoupleSpv); err != nil {
		return p, err
	}
	p.ready = true
	d.pipes = p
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
	bufRes BufferHandle

	numCoupled     int
	bufCoupledMeta BufferHandle
	bufCoupledNode BufferHandle
	bufCoupledBase BufferHandle
	bufCoupledTmpX BufferHandle

	allocated []BufferHandle
}

func (d *Device) allocAndTrack(lvl *gpuLevelBuffers, byteSize int) (BufferHandle, error) {
	h, err := d.AllocBuffer(max(byteSize, 16))
	if err == nil {
		lvl.allocated = append(lvl.allocated, h)
	}
	return h, err
}

func (d *Device) freeLevelBuffers(levels []*gpuLevelBuffers) {
	for _, l := range levels {
		if l == nil {
			continue
		}
		for _, h := range l.allocated {
			_ = d.FreeBuffer(h)
		}
	}
}

func (d *Device) uploadHierarchy(ops []*cpu.LevelOperator) ([]*gpuLevelBuffers, error) {
	levels := make([]*gpuLevelBuffers, len(ops))
	for idx, op := range ops {
		lb := &gpuLevelBuffers{
			numNodes: len(op.Level.NodeCoords),
			numElems: len(op.Level.ElemNodes),
			cpuOp:    op,
		}
		levels[idx] = lb
		if err := d.populateLevelOperatorBuffers(lb, op, idx > 0); err != nil {
			d.freeLevelBuffers(levels)
			return nil, err
		}
	}
	return levels, nil
}

func (d *Device) populateLevelOperatorBuffers(lb *gpuLevelBuffers, op *cpu.LevelOperator, isCoarse bool) error {
	var err error
	nDOF := lb.numNodes * 3
	if lb.bufK0, err = d.allocAndTrack(lb, 576*4); err != nil {
		return err
	}
	if lb.bufElems, err = d.allocAndTrack(lb, lb.numElems*8*4); err != nil {
		return err
	}
	if lb.bufModuli, err = d.allocAndTrack(lb, lb.numElems*4); err != nil {
		return err
	}
	if lb.bufNodeInc, err = d.allocAndTrack(lb, lb.numNodes*8*4); err != nil {
		return err
	}
	projWords := packSparseProjectorTable(op.Projectors)
	if lb.bufProj, err = d.allocAndTrack(lb, len(projWords)*4); err != nil {
		return err
	}
	if lb.bufInvDiag, err = d.allocAndTrack(lb, nDOF*4); err != nil {
		return err
	}
	if lb.bufRes, err = d.allocAndTrack(lb, nDOF*4); err != nil {
		return err
	}
	if isCoarse {
		if lb.bufRhs, err = d.allocAndTrack(lb, nDOF*4); err != nil {
			return err
		}
		if lb.bufX, err = d.allocAndTrack(lb, nDOF*4); err != nil {
			return err
		}
		if lb.bufAx, err = d.allocAndTrack(lb, nDOF*4); err != nil {
			return err
		}
	}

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
	if err := d.UploadFloat32(lb.bufInvDiag, f64SliceToF32(op.InvDiag)); err != nil {
		return err
	}
	if len(op.Coupled) > 0 {
		if err := d.populateCoupledBuffers(lb, op.Coupled, nDOF); err != nil {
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
			words[i] = ^uint32(0) // -1 -> unconstrained fast path
			continue
		}
		words[i] = uint32(len(words))
		for k := range 9 {
			words = append(words, math.Float32bits(float32(p[k])))
		}
	}
	return words
}

func (d *Device) populateCoupledBuffers(lb *gpuLevelBuffers, groups []bc.CoupledGroup, nDOF int) error {
	var meta []int32
	var nodes []int32
	var basis []float32
	for _, g := range groups {
		nOff := int32(len(nodes))
		nCnt := int32(len(g.Nodes))
		nModes := int32(len(g.Basis))
		bOff := int32(len(basis) / 4)
		meta = append(meta, nOff, nCnt, nModes, bOff)
		nodes = append(nodes, g.Nodes...)
		for _, mode := range g.Basis {
			for _, v := range mode {
				basis = append(basis, float32(v[0]), float32(v[1]), float32(v[2]), 0)
			}
		}
	}
	var err error
	lb.numCoupled = len(groups)
	if lb.bufCoupledMeta, err = d.allocAndTrack(lb, len(meta)*4); err != nil {
		return err
	}
	if lb.bufCoupledNode, err = d.allocAndTrack(lb, max(len(nodes)*4, 16)); err != nil {
		return err
	}
	if lb.bufCoupledBase, err = d.allocAndTrack(lb, max(len(basis)*4, 16)); err != nil {
		return err
	}
	if lb.bufCoupledTmpX, err = d.allocAndTrack(lb, nDOF*4); err != nil {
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

func (d *Device) populateTransferBuffers(lb *gpuLevelBuffers, lvl voxel.MGLevel) error {
	rRowPtr, rFineIds, rPackedWts := buildRestrictionCSRPacked(lb.numNodes, lvl.FineToCoarse, lvl.FineWeights)
	pRowPtr, pCoarseIds, pPackedWts := buildProlongationCSRPacked(lvl.FineToCoarse, lvl.FineWeights)
	var err error
	if lb.bufRestRowPtr, err = d.allocAndTrack(lb, len(rRowPtr)*4); err != nil {
		return err
	}
	if lb.bufRestIds, err = d.allocAndTrack(lb, max(len(rFineIds)*4, 16)); err != nil {
		return err
	}
	if lb.bufRestWts, err = d.allocAndTrack(lb, max(len(rPackedWts)*4, 16)); err != nil {
		return err
	}
	if lb.bufProlRowPtr, err = d.allocAndTrack(lb, len(pRowPtr)*4); err != nil {
		return err
	}
	if lb.bufProlIds, err = d.allocAndTrack(lb, max(len(pCoarseIds)*4, 16)); err != nil {
		return err
	}
	if lb.bufProlWts, err = d.allocAndTrack(lb, max(len(pPackedWts)*4, 16)); err != nil {
		return err
	}
	if err := d.UploadInt32(lb.bufRestRowPtr, rRowPtr); err != nil {
		return err
	}
	if err := d.UploadInt32(lb.bufRestIds, rFineIds); err != nil {
		return err
	}
	if err := d.UploadUint32(lb.bufRestWts, rPackedWts); err != nil {
		return err
	}
	if err := d.UploadInt32(lb.bufProlRowPtr, pRowPtr); err != nil {
		return err
	}
	if err := d.UploadInt32(lb.bufProlIds, pCoarseIds); err != nil {
		return err
	}
	return d.UploadUint32(lb.bufProlWts, pPackedWts)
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
	counts := make([]int32, numCoarse)
	for fn, cids := range f2c {
		for c, cid := range cids {
			if cid >= 0 && fw[fn][c] > 0 {
				counts[cid]++
			}
		}
	}
	rowPtr := make([]int32, numCoarse+1)
	for i, cnt := range counts {
		rowPtr[i+1] = rowPtr[i] + cnt
	}
	total := rowPtr[numCoarse]
	ids := make([]int32, total)
	rawWts := make([]uint8, total)
	cursor := append([]int32(nil), rowPtr[:numCoarse]...)
	for fn, cids := range f2c {
		for c, cid := range cids {
			if cid >= 0 && fw[fn][c] > 0 {
				pos := cursor[cid]
				ids[pos] = int32(fn)
				rawWts[pos] = quantizeWeight240(fw[fn][c])
				cursor[cid]++
			}
		}
	}
	return rowPtr, ids, packWeights240(rawWts)
}

func buildProlongationCSRPacked(f2c [][8]int32, fw [][8]float64) ([]int32, []int32, []uint32) {
	nFine := len(f2c)
	rowPtr := make([]int32, nFine+1)
	ids := make([]int32, 0, nFine*4)
	rawWts := make([]uint8, 0, nFine*4)
	for fn, cids := range f2c {
		for c, cid := range cids {
			if cid >= 0 && fw[fn][c] > 0 {
				ids = append(ids, cid)
				rawWts = append(rawWts, quantizeWeight240(fw[fn][c]))
			}
		}
		rowPtr[fn+1] = int32(len(ids))
	}
	return rowPtr, ids, packWeights240(rawWts)
}

func buildNodeIncidenceTable(numNodes int, elems [][8]int32) []int32 {
	table := make([]int32, numNodes*8)
	for i := range table {
		table[i] = -1
	}
	counts := make([]int, numNodes)
	for eIdx, corners := range elems {
		for c, nid := range corners {
			slot := counts[nid]
			if slot < 8 {
				table[8*int(nid)+slot] = int32((eIdx << 3) | c)
				counts[nid] = slot + 1
			}
		}
	}
	return table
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
