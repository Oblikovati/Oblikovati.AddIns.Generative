// SPDX-License-Identifier: Apache-2.0

package cpu

import (
	"math"
	"sort"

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
	var ue, ke [24]float64
	for eIdx, corners := range op.Level.ElemNodes {
		eMod := op.ModuliMPa[eIdx]
		if eMod <= 0 {
			continue
		}
		for c, nid := range corners {
			b := 3 * int(nid)
			ue[3*c], ue[3*c+1], ue[3*c+2] = px[b], px[b+1], px[b+2]
		}
		mulK0(&op.K0, &ue, &ke, eMod)
		for c, nid := range corners {
			b := 3 * int(nid)
			dst[b], dst[b+1], dst[b+2] = dst[b]+ke[3*c], dst[b+1]+ke[3*c+1], dst[b+2]+ke[3*c+2]
		}
	}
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
		for d := range 3 {
			if blk[3*d+d] > 1e-18 {
				inv[3*nid+d] = 1.0 / blk[3*d+d]
			} else {
				inv[3*nid+d] = 1.0
			}
		}
	}
	return inv
}

func accumulateRawNodeBlocks(op *LevelOperator) [][9]float64 {
	raw := make([][9]float64, len(op.Level.NodeCoords))
	for eIdx, corners := range op.Level.ElemNodes {
		eMod := op.ModuliMPa[eIdx]
		for c, nid := range corners {
			b := 3 * c
			for r := range 3 {
				for col := range 3 {
					raw[nid][3*r+col] += eMod * op.K0[24*(b+r)+(b+col)]
				}
			}
		}
	}
	return raw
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
		// Symmetric 3-step Chebyshev roots for [0.4, 2.35]: [w0, w1, w0]!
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
	f2c := coarse.Level.FineToCoarse
	fw := coarse.Level.FineWeights
	for fn, cids := range f2c {
		fb := 3 * fn
		fx, fy, fz := resFine[fb], resFine[fb+1], resFine[fb+2]
		for c, cid := range cids {
			if cid < 0 {
				continue
			}
			w := fw[fn][c]
			cb := 3 * int(cid)
			rc[cb+0] += w * fx
			rc[cb+1] += w * fy
			rc[cb+2] += w * fz
		}
	}
	coarse.applyProjectionsInPlace(rc)
	return rc
}

func prolongateAndAdd(coarse, fine *LevelOperator, errCoarse, xFine []float64) {
	for fn, cids := range coarse.Level.FineToCoarse {
		fb := 3 * fn
		for c, cid := range cids {
			if cid >= 0 {
				w, cb := coarse.Level.FineWeights[fn][c], 3*int(cid)
				xFine[fb], xFine[fb+1], xFine[fb+2] = xFine[fb]+w*errCoarse[cb], xFine[fb+1]+w*errCoarse[cb+1], xFine[fb+2]+w*errCoarse[cb+2]
			}
		}
	}
	fine.applyProjectionsInPlace(xFine)
}

func solveCoarsest(op *LevelOperator, rhs, x []float64, cfg SolveConfig) {
	if op.cholesky != nil {
		op.cholesky.solve(rhs, x)
		op.applyProjectionsInPlace(x)
		return
	}
	chebyshevSmooth(op, rhs, x, 0.48, max(cfg.SmoothIters*8, 16))
}

const maxCoarseCholeskyFlopWeight = 2_000_000_000

func buildCoarseCholesky(op *LevelOperator) *denseCholesky {
	n := len(op.Level.NodeCoords) * 3
	if n == 0 {
		return nil
	}
	old2New := orderNodesAlongLongestAxis(op.Level.NodeCoords)
	bw := computeMatrixBandwidth(op, old2New)
	if int64(n)*int64(bw)*int64(bw) > maxCoarseCholeskyFlopWeight {
		return nil
	}
	ld := bw + 1
	band := assembleBandedProjectedMatrix(op, old2New, n, ld)
	regularizeBandedDiagonal(band, n, ld)
	if !bandedCholeskyInPlace(band, n, bw, ld) {
		return nil
	}
	return &denseCholesky{n: n, bw: bw, ld: ld, lMat: band, old2New: old2New}
}

func regularizeBandedDiagonal(band []float64, n, ld int) {
	diagMax := 0.0
	for i := range n {
		diagMax = max(diagMax, band[i*ld])
	}
	reg := max(diagMax*1e-10, 1e-12)
	for i := range n {
		band[i*ld] += reg
	}
}

func orderNodesAlongLongestAxis(coords [][3]float64) []int {
	a0, a1, a2 := sortedSpanAxes(coords)
	order := make([]int, len(coords))
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool {
		pi, pj := coords[order[i]], coords[order[j]]
		if pi[a0] != pj[a0] {
			return pi[a0] < pj[a0]
		}
		if pi[a1] != pj[a1] {
			return pi[a1] < pj[a1]
		}
		return pi[a2] < pj[a2]
	})
	old2New := make([]int, len(coords))
	for newIdx, oldIdx := range order {
		old2New[oldIdx] = newIdx
	}
	return old2New
}

func sortedSpanAxes(coords [][3]float64) (int, int, int) {
	lo, hi := coords[0], coords[0]
	for _, p := range coords[1:] {
		for a := range 3 {
			lo[a], hi[a] = min(lo[a], p[a]), max(hi[a], p[a])
		}
	}
	axes := [3]int{0, 1, 2}
	sort.Slice(axes[:], func(i, j int) bool { return (hi[axes[i]] - lo[axes[i]]) > (hi[axes[j]] - lo[axes[j]]) })
	return axes[0], axes[1], axes[2]
}

func computeMatrixBandwidth(op *LevelOperator, old2New []int) int {
	bw := 2
	for _, corners := range op.Level.ElemNodes {
		lo, hi := old2New[corners[0]], old2New[corners[0]]
		for _, c := range corners[1:] {
			nc := old2New[c]
			lo, hi = min(lo, nc), max(hi, nc)
		}
		bw = max(bw, (hi-lo)*3+2)
	}
	return bw
}

func assembleBandedProjectedMatrix(op *LevelOperator, old2New []int, n, ld int) []float64 {
	band := make([]float64, n*ld)
	for eIdx, corners := range op.Level.ElemNodes {
		if eMod := op.ModuliMPa[eIdx]; eMod > 0 {
			scatterElemToBand(band, ld, &op.K0, corners, old2New, op.Projectors, eMod)
		}
	}
	for oldNid, p := range op.Projectors {
		b := 3 * old2New[oldNid]
		for r := range 3 {
			for c := 0; c <= r; c++ {
				comp := -p[3*r+c]
				if r == c {
					comp += 1.0
				}
				band[(b+r)*ld+(r-c)] += comp
			}
		}
	}
	return band
}

func scatterElemToBand(band []float64, ld int, k0 *Stiffness24, corners [8]int32, old2New []int, projs []bc.Mat3, eMod float64) {
	for ci, ni := range corners {
		for cj, nj := range corners {
			pni, pnj := old2New[ni], old2New[nj]
			if pnj <= pni {
				scatterProjectedPairToBand(band, ld, k0, pni, pnj, ci, cj, projs[ni], projs[nj], eMod)
			}
		}
	}
}

func scatterProjectedPairToBand(band []float64, ld int, k0 *Stiffness24, ni, nj, ci, cj int, pi, pj bc.Mat3, eMod float64) {
	bi, bj, ki, kj := 3*ni, 3*nj, 3*ci, 3*cj
	blk := bc.Mat3{
		k0[24*(ki+0)+kj+0], k0[24*(ki+0)+kj+1], k0[24*(ki+0)+kj+2],
		k0[24*(ki+1)+kj+0], k0[24*(ki+1)+kj+1], k0[24*(ki+1)+kj+2],
		k0[24*(ki+2)+kj+0], k0[24*(ki+2)+kj+1], k0[24*(ki+2)+kj+2],
	}
	pkp := bc.MulMat3(pi, bc.MulMat3(blk, pj))
	for r := range 3 {
		for c := range 3 {
			if row, col := bi+r, bj+c; col <= row {
				band[row*ld+(row-col)] += eMod * pkp[3*r+c]
			}
		}
	}
}

func bandedCholeskyInPlace(band []float64, n, bw, ld int) bool {
	for j := range n {
		dj := band[j*ld]
		if dj <= 1e-18 || math.IsNaN(dj) {
			return false
		}
		diag := math.Sqrt(dj)
		band[j*ld] = diag
		updateBandedColumn(band, j, min(n, j+bw+1), ld, 1.0/diag)
	}
	return true
}

func updateBandedColumn(band []float64, j, iEnd, ld int, invDiag float64) {
	for i := j + 1; i < iEnd; i++ {
		band[i*ld+(i-j)] *= invDiag
	}
	for k := j + 1; k < iEnd; k++ {
		if lkj := band[k*ld+(k-j)]; lkj != 0 {
			for i := k; i < iEnd; i++ {
				band[i*ld+(i-k)] -= band[i*ld+(i-j)] * lkj
			}
		}
	}
}

func (c *denseCholesky) solve(b, x []float64) {
	pb := permuteDOFsForward(b, c.old2New)
	px := make([]float64, c.n)
	c.solvePermuted(pb, px)
	permuteDOFsBackward(px, x, c.old2New)
}

func (c *denseCholesky) solvePermuted(b, x []float64) {
	y := make([]float64, c.n)
	for i := range c.n {
		s, rowOff := b[i], i*c.ld
		for k := max(0, i-c.bw); k < i; k++ {
			s -= c.lMat[rowOff+(i-k)] * y[k]
		}
		y[i] = s / c.lMat[rowOff]
	}
	for i := c.n - 1; i >= 0; i-- {
		s, kEnd := y[i], min(c.n, i+c.bw+1)
		for k := i + 1; k < kEnd; k++ {
			s -= c.lMat[k*c.ld+(k-i)] * x[k]
		}
		x[i] = s / c.lMat[i*c.ld]
	}
}

func permuteDOFsForward(src []float64, old2New []int) []float64 {
	dst := make([]float64, len(src))
	for oldNid, newNid := range old2New {
		copy(dst[3*newNid:3*newNid+3], src[3*oldNid:3*oldNid+3])
	}
	return dst
}

func permuteDOFsBackward(src, dst []float64, old2New []int) {
	for oldNid, newNid := range old2New {
		copy(dst[3*oldNid:3*oldNid+3], src[3*newNid:3*newNid+3])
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
