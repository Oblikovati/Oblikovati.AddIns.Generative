// SPDX-License-Identifier: Apache-2.0

package gpu

import (
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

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
	if p.prolong, err = d.CreatePipeline(5, 4, mgProlongSpv); err != nil {
		return p, err
	}
	if p.cgAxpyDot, err = d.CreatePipeline(3, 12, cgAxpyDotSpv); err != nil {
		return p, err
	}
	if p.sensitivity, err = d.CreatePipeline(5, 16, sensitivitySimpSpv); err != nil {
		return p, err
	}
	if p.filter3D, err = d.CreatePipeline(6, 8, filter3DSpv); err != nil {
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
	bufProlF2C    BufferHandle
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
	if lb.bufProj, err = d.allocAndTrack(lb, lb.numNodes*9*4); err != nil {
		return err
	}
	if lb.bufInvDiag, err = d.allocAndTrack(lb, nDOF*4); err != nil {
		return err
	}
	if lb.bufRhs, err = d.allocAndTrack(lb, nDOF*4); err != nil {
		return err
	}
	if lb.bufX, err = d.allocAndTrack(lb, nDOF*4); err != nil {
		return err
	}
	if lb.bufAx, err = d.allocAndTrack(lb, nDOF*4); err != nil {
		return err
	}
	if lb.bufRes, err = d.allocAndTrack(lb, nDOF*4); err != nil {
		return err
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
	if err := d.UploadFloat32(lb.bufProj, flattenProjectors(op.Projectors)); err != nil {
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
	rowPtr, fineIds, fineWts := buildRestrictionCSR(lb.numNodes, lvl.FineToCoarse, lvl.FineWeights)
	var err error
	if lb.bufRestRowPtr, err = d.allocAndTrack(lb, len(rowPtr)*4); err != nil {
		return err
	}
	if lb.bufRestIds, err = d.allocAndTrack(lb, max(len(fineIds)*4, 16)); err != nil {
		return err
	}
	if lb.bufRestWts, err = d.allocAndTrack(lb, max(len(fineWts)*4, 16)); err != nil {
		return err
	}
	f2cFlat, fwFlat := flattenProlongation(lvl.FineToCoarse, lvl.FineWeights)
	if lb.bufProlF2C, err = d.allocAndTrack(lb, len(f2cFlat)*4); err != nil {
		return err
	}
	if lb.bufProlWts, err = d.allocAndTrack(lb, len(fwFlat)*4); err != nil {
		return err
	}
	if err := d.UploadInt32(lb.bufRestRowPtr, rowPtr); err != nil {
		return err
	}
	if err := d.UploadInt32(lb.bufRestIds, fineIds); err != nil {
		return err
	}
	if err := d.UploadFloat32(lb.bufRestWts, fineWts); err != nil {
		return err
	}
	if err := d.UploadInt32(lb.bufProlF2C, f2cFlat); err != nil {
		return err
	}
	return d.UploadFloat32(lb.bufProlWts, fwFlat)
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

func buildRestrictionCSR(numCoarse int, f2c [][8]int32, fw [][8]float64) ([]int32, []int32, []float32) {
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
	wts := make([]float32, total)
	cursor := append([]int32(nil), rowPtr[:numCoarse]...)
	for fn, cids := range f2c {
		for c, cid := range cids {
			if cid >= 0 && fw[fn][c] > 0 {
				pos := cursor[cid]
				ids[pos] = int32(fn)
				wts[pos] = float32(fw[fn][c])
				cursor[cid]++
			}
		}
	}
	return rowPtr, ids, wts
}

func flattenElemNodes(elems [][8]int32) []int32 {
	out := make([]int32, len(elems)*8)
	for i, c := range elems {
		copy(out[8*i:8*(i+1)], c[:])
	}
	return out
}

func flattenProjectors(projs []bc.Mat3) []float32 {
	out := make([]float32, len(projs)*9)
	for i, p := range projs {
		for k := range 9 {
			out[9*i+k] = float32(p[k])
		}
	}
	return out
}

func flattenProlongation(f2c [][8]int32, fw [][8]float64) ([]int32, []float32) {
	ids := make([]int32, len(f2c)*8)
	wts := make([]float32, len(fw)*8)
	for i := range f2c {
		copy(ids[8*i:8*(i+1)], f2c[i][:])
		for c := range 8 {
			wts[8*i+c] = float32(fw[i][c])
		}
	}
	return ids, wts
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
