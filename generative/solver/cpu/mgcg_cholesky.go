// SPDX-License-Identifier: Apache-2.0

package cpu

import (
	"math"
	"sort"

	"oblikovati.org/generative/generative/bc"
)

const maxCoarseCholeskyFlopWeight = 200_000_000

func solveCoarsest(op *LevelOperator, rhs, x []float64, cfg SolveConfig) {
	if op.cholesky != nil {
		op.cholesky.solve(rhs, x)
		op.applyProjectionsInPlace(x)
		return
	}
	if len(op.Coupled) == 0 && len(rhs) > 0 {
		solveCoarsePCG(op, rhs, x, 160, 1e-7)
		return
	}
	chebyshevSmooth(op, rhs, x, 0.48, max(cfg.SmoothIters*8, 16))
}

func solveCoarsePCG(op *LevelOperator, rhs, x []float64, maxIt int, tol float64) {
	clearSlice(x)
	r := append([]float64(nil), rhs...)
	op.applyProjectionsInPlace(r)
	bNorm := math.Sqrt(dotF64(r, r))
	if bNorm <= 1e-30 {
		return
	}
	z, ap := make([]float64, len(r)), make([]float64, len(r))
	applyDiagPrecond(op, r, z)
	p := append([]float64(nil), z...)
	rz := dotF64(r, z)
	runCoarsePCGIters(op, x, r, z, p, ap, rz, bNorm, maxIt, tol)
	op.applyProjectionsInPlace(x)
}

func runCoarsePCGIters(op *LevelOperator, x, r, z, p, ap []float64, rz, bNorm float64, maxIt int, tol float64) {
	for range maxIt {
		op.matVec(p, ap)
		pAp := dotF64(p, ap)
		if math.Abs(pAp) <= 1e-35 {
			return
		}
		alpha := rz / pAp
		axpyF64(alpha, p, x)
		axpyF64(-alpha, ap, r)
		if math.Sqrt(dotF64(r, r))/bNorm <= tol {
			return
		}
		applyDiagPrecond(op, r, z)
		rzNew := dotF64(r, z)
		xpayF64(z, rzNew/max(rz, 1e-35), p)
		rz = rzNew
	}
}

func applyDiagPrecond(op *LevelOperator, r, z []float64) {
	for i, v := range r {
		z[i] = op.InvDiag[i] * v
	}
	op.applyProjectionsInPlace(z)
}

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
		return compareCoordAxes(coords[order[i]], coords[order[j]], a0, a1, a2)
	})
	old2New := make([]int, len(coords))
	for newIdx, oldIdx := range order {
		old2New[oldIdx] = newIdx
	}
	return old2New
}

func compareCoordAxes(pi, pj [3]float64, a0, a1, a2 int) bool {
	if pi[a0] != pj[a0] {
		return pi[a0] < pj[a0]
	}
	if pi[a1] != pj[a1] {
		return pi[a1] < pj[a1]
	}
	return pi[a2] < pj[a2]
}

func sortedSpanAxes(coords [][3]float64) (int, int, int) {
	lo, hi := coords[0], coords[0]
	for _, pt := range coords[1:] {
		for a := range 3 {
			lo[a], hi[a] = min(lo[a], pt[a]), max(hi[a], pt[a])
		}
	}
	spans := [3]float64{hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]}
	axes := [3]int{0, 1, 2}
	sort.Slice(axes[:], func(i, j int) bool { return spans[axes[i]] > spans[axes[j]] })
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
		addComplementBlockToBand(band, 3*old2New[oldNid], ld, p)
	}
	return band
}

func addComplementBlockToBand(band []float64, base, ld int, p bc.Mat3) {
	for rc := range 9 {
		r, c := rc/3, rc%3
		if c > r {
			continue
		}
		comp := -p[rc]
		if r == c {
			comp += 1.0
		}
		band[(base+r)*ld+(r-c)] += comp
	}
}

func scatterElemToBand(band []float64, ld int, k0 *Stiffness24, corners [8]int32, old2New []int, projs []bc.Mat3, eMod float64) {
	for pair := range 64 {
		ci, cj := pair/8, pair%8
		ni, nj := corners[ci], corners[cj]
		pni, pnj := old2New[ni], old2New[nj]
		if pnj <= pni {
			scatterProjectedPairToBand(band, ld, k0, pni, pnj, ci, cj, projs[ni], projs[nj], eMod)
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
	for rc := range 9 {
		r, c := rc/3, rc%3
		if row, col := bi+r, bj+c; col <= row {
			band[row*ld+(row-col)] += eMod * pkp[rc]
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
			subtractBandedRank1(band, j, k, iEnd, ld, lkj)
		}
	}
}

func subtractBandedRank1(band []float64, j, k, iEnd, ld int, lkj float64) {
	for i := k; i < iEnd; i++ {
		band[i*ld+(i-k)] -= band[i*ld+(i-j)] * lkj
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
