// SPDX-License-Identifier: Apache-2.0

package cpu

import (
	"runtime"
	"sync"

	"oblikovati.org/generative/generative/bc"
)

func (op *LevelOperator) applyProjectionsInPlace(v []float64) {
	for nid, p := range op.Projectors {
		if p == bc.IdentityMat3 {
			continue
		}
		base := 3 * nid
		vx, vy, vz := v[base], v[base+1], v[base+2]
		v[base+0] = p[0]*vx + p[1]*vy + p[2]*vz
		v[base+1] = p[3]*vx + p[4]*vy + p[5]*vz
		v[base+2] = p[6]*vx + p[7]*vy + p[8]*vz
	}
	bc.ApplyCoupledGroupsInPlace(op.Coupled, v)
}

// ApplyProjections multiplies P_i * v_i in-place across all nodes on LevelOperator.
//
//	op.ApplyProjections(vec)
func (op *LevelOperator) ApplyProjections(v []float64) {
	op.applyProjectionsInPlace(v)
}

func (op *LevelOperator) matVec(src, dst []float64) {
	clearSlice(dst)
	px := append([]float64(nil), src...)
	op.applyProjectionsInPlace(px)
	op.scatterElementStiffness(px, dst)
	op.applyProjectionsInPlace(dst)
	addNullspaceComplement(src, px, dst)
}

func (op *LevelOperator) scatterElementStiffness(px, dst []float64) {
	forces := op.elementForces(px)
	for eIdx, corners := range op.Level.ElemNodes {
		ke := &forces[eIdx]
		for c, nid := range corners {
			b := 3 * int(nid)
			dst[b], dst[b+1], dst[b+2] = dst[b]+ke[3*c], dst[b+1]+ke[3*c+1], dst[b+2]+ke[3*c+2]
		}
	}
}

// elementForces evaluates every K_e u_e in parallel. The caller sums them in element
// order, so the result is bit-identical for any number of processors.
func (op *LevelOperator) elementForces(px []float64) [][24]float64 {
	forces := make([][24]float64, len(op.Level.ElemNodes))
	forEachChunk(len(forces), func(lo, hi int) {
		var ue [24]float64
		for eIdx := lo; eIdx < hi; eIdx++ {
			if op.ModuliMPa[eIdx] <= 0 {
				continue
			}
			for c, nid := range op.Level.ElemNodes[eIdx] {
				b := 3 * int(nid)
				ue[3*c], ue[3*c+1], ue[3*c+2] = px[b], px[b+1], px[b+2]
			}
			mulK0(&op.K0, &ue, &forces[eIdx], op.ModuliMPa[eIdx])
		}
	})
	return forces
}

// minParallelChunk is the smallest element range that repays starting a goroutine.
const minParallelChunk = 256

func forEachChunk(n int, work func(lo, hi int)) {
	workers := min(runtime.GOMAXPROCS(0), n/minParallelChunk)
	if workers < 2 {
		work(0, n)
		return
	}
	var wg sync.WaitGroup
	for w := range workers {
		wg.Go(func() { work(w*n/workers, (w+1)*n/workers) })
	}
	wg.Wait()
}

func mulK0(k0 *Stiffness24, ue, out *[24]float64, scale float64) {
	for i := range 24 {
		rowOff := 24 * i
		var s float64
		for j := range 24 {
			s += k0[rowOff+j] * ue[j]
		}
		out[i] = scale * s
	}
}

func addNullspaceComplement(src, projSrc, dst []float64) {
	for i := range dst {
		dst[i] += src[i] - projSrc[i]
	}
}

func computeProjectedInvDiag(op *LevelOperator) []float64 {
	raw := accumulateRawNodeBlocks(op)
	inv := make([]float64, len(raw)*3)
	projs := op.DiagProjectors
	if len(projs) != len(raw) {
		projs = op.Projectors
	}
	for nid, block := range raw {
		blk := project3x3Block(projs[nid], block)
		setNodeInvDiag(inv[3*nid:3*nid+3], blk)
	}
	return inv
}

func setNodeInvDiag(dst []float64, blk [9]float64) {
	for d := range 3 {
		if blk[3*d+d] > 1e-18 {
			dst[d] = 1.0 / blk[3*d+d]
		} else {
			dst[d] = 1.0
		}
	}
}

func accumulateRawNodeBlocks(op *LevelOperator) [][9]float64 {
	raw := make([][9]float64, len(op.Level.NodeCoords))
	for eIdx, corners := range op.Level.ElemNodes {
		addElemDiagBlocks(raw, &op.K0, corners, op.ModuliMPa[eIdx])
	}
	return raw
}

func addElemDiagBlocks(raw [][9]float64, k0 *Stiffness24, corners [8]int32, eMod float64) {
	for c, nid := range corners {
		b := 3 * c
		for rc := range 9 {
			r, col := rc/3, rc%3
			raw[nid][rc] += eMod * k0[24*(b+r)+(b+col)]
		}
	}
}

func project3x3Block(p bc.Mat3, k [9]float64) [9]float64 {
	pkp := bc.MulMat3(p, bc.MulMat3(bc.Mat3(k), p))
	for d := range 3 {
		pkp[3*d+d] += 1.0 - p[3*d+d]
	}
	return [9]float64(pkp)
}

func applyPreconditioner(ops []*LevelOperator, lvl int, r, z []float64, cfg SolveConfig) {
	op := ops[lvl]
	if len(ops) == 1 {
		for i, val := range r {
			z[i] = op.InvDiag[i] * val
		}
		op.applyProjectionsInPlace(z)
		return
	}
	vCycle(ops, lvl, r, z, cfg)
	op.applyProjectionsInPlace(z)
}

func vCycle(ops []*LevelOperator, lvl int, rhs, x []float64, cfg SolveConfig) {
	op := ops[lvl]
	if lvl == len(ops)-1 {
		solveCoarsest(op, rhs, x, cfg)
		return
	}
	omega := cfg.Omega
	if omega <= 0 {
		omega = 0.48
	}
	steps := max(cfg.SmoothIters, 2)
	chebyshevSmooth(op, rhs, x, omega, steps)
	resCoarse := restrictResidual(ops[lvl+1], computeResidual(op, rhs, x))
	errCoarse := make([]float64, len(resCoarse))
	vCycle(ops, lvl+1, resCoarse, errCoarse, cfg)
	prolongateAndAdd(ops[lvl+1], op, errCoarse, x)
	chebyshevSmooth(op, rhs, x, omega, steps)
}

func computeResidual(op *LevelOperator, rhs, x []float64) []float64 {
	ax := make([]float64, len(rhs))
	op.matVec(x, ax)
	res := make([]float64, len(rhs))
	for i := range rhs {
		res[i] = rhs[i] - ax[i]
	}
	op.applyProjectionsInPlace(res)
	return res
}

// ChebyshevOrderWeights returns symmetric polynomial smoothing step weights
// targeting [0.18*rho_max, 1.05*rho_max] (rho_max ~ 2.25 for 3D H8 elasticity)
// so pre- and post-smoothing form an exact SPD V-cycle preconditioner (#9, #10).
//
//	weights := cpu.ChebyshevOrderWeights(0.48, 3)
func ChebyshevOrderWeights(omega float64, steps int) []float64 {
	if steps == 3 {
		return []float64{0.44, 0.88, 0.44}
	}
	if steps == 2 {
		return []float64{0.48, 0.48}
	}
	out := make([]float64, steps)
	for i := range out {
		out[i] = omega
	}
	return out
}

func chebyshevSmooth(op *LevelOperator, rhs, x []float64, omega float64, steps int) {
	ax := make([]float64, len(rhs))
	for _, w := range ChebyshevOrderWeights(omega, steps) {
		op.matVec(x, ax)
		for i := range x {
			x[i] += w * op.InvDiag[i] * (rhs[i] - ax[i])
		}
		op.applyProjectionsInPlace(x)
	}
}

func restrictResidual(coarse *LevelOperator, resFine []float64) []float64 {
	rc := make([]float64, len(coarse.Level.NodeCoords)*3)
	for fn, cids := range coarse.Level.FineToCoarse {
		scatterFineResidualToCoarse(rc, cids, coarse.Level.FineWeights[fn], resFine[3*fn:3*fn+3])
	}
	coarse.applyProjectionsInPlace(rc)
	return rc
}

func scatterFineResidualToCoarse(rc []float64, cids [8]int32, wts [8]float64, fVec []float64) {
	for c, cid := range cids {
		if cid >= 0 {
			cb, w := 3*int(cid), wts[c]
			rc[cb], rc[cb+1], rc[cb+2] = rc[cb]+w*fVec[0], rc[cb+1]+w*fVec[1], rc[cb+2]+w*fVec[2]
		}
	}
}

func prolongateAndAdd(coarse, fine *LevelOperator, errCoarse, xFine []float64) {
	for fn, cids := range coarse.Level.FineToCoarse {
		gatherCoarseErrorToFine(xFine[3*fn:3*fn+3], cids, coarse.Level.FineWeights[fn], errCoarse)
	}
	fine.applyProjectionsInPlace(xFine)
}

func gatherCoarseErrorToFine(fDst []float64, cids [8]int32, wts [8]float64, errCoarse []float64) {
	for c, cid := range cids {
		if cid >= 0 {
			w, cb := wts[c], 3*int(cid)
			fDst[0], fDst[1], fDst[2] = fDst[0]+w*errCoarse[cb], fDst[1]+w*errCoarse[cb+1], fDst[2]+w*errCoarse[cb+2]
		}
	}
}

func dotF64(a, b []float64) float64 {
	var s float64
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func axpyF64(alpha float64, x, y []float64) {
	for i := range y {
		y[i] += alpha * x[i]
	}
}

func xpayF64(x []float64, beta float64, y []float64) {
	for i := range y {
		y[i] = x[i] + beta*y[i]
	}
}

func clearSlice(v []float64) {
	clear(v)
}
