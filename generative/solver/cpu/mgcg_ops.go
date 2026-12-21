// SPDX-License-Identifier: Apache-2.0

package cpu

import (
	"math"

	"oblikovati.org/generative/generative/bc"
)

func (op *levelOperator) applyProjectionsInPlace(v []float64) {
	for nid, p := range op.projectors {
		if p == bc.IdentityMat3 {
			continue
		}
		base := 3 * nid
		vx, vy, vz := v[base], v[base+1], v[base+2]
		v[base+0] = p[0]*vx + p[1]*vy + p[2]*vz
		v[base+1] = p[3]*vx + p[4]*vy + p[5]*vz
		v[base+2] = p[6]*vx + p[7]*vy + p[8]*vz
	}
}

// matVec computes dst = (P K(E) P + (I - P)) src matrix-free over all active H8 elements.
func (op *levelOperator) matVec(src, dst []float64) {
	clearSlice(dst)
	px := append([]float64(nil), src...)
	op.applyProjectionsInPlace(px)
	op.scatterElementStiffness(px, dst)
	op.applyProjectionsInPlace(dst)
	addNullspaceComplement(src, px, dst)
}

func (op *levelOperator) scatterElementStiffness(px, dst []float64) {
	var ue, ke [24]float64
	for eIdx, corners := range op.level.ElemNodes {
		eMod := op.moduliMPa[eIdx]
		if eMod <= 0 {
			continue
		}
		for c, nid := range corners {
			b := 3 * int(nid)
			ue[3*c], ue[3*c+1], ue[3*c+2] = px[b], px[b+1], px[b+2]
		}
		mulK0(&op.k0, &ue, &ke, eMod)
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

func computeProjectedInvDiag(op *levelOperator) []float64 {
	raw := accumulateRawNodeBlocks(op)
	inv := make([]float64, len(raw)*3)
	for nid, block := range raw {
		blk := project3x3Block(op.projectors[nid], block)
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

func accumulateRawNodeBlocks(op *levelOperator) [][9]float64 {
	raw := make([][9]float64, len(op.level.NodeCoords))
	for eIdx, corners := range op.level.ElemNodes {
		eMod := op.moduliMPa[eIdx]
		for c, nid := range corners {
			b := 3 * c
			for r := range 3 {
				for col := range 3 {
					raw[nid][3*r+col] += eMod * op.k0[24*(b+r)+(b+col)]
				}
			}
		}
	}
	return raw
}

func project3x3Block(p bc.Mat3, k [9]float64) [9]float64 {
	pkp := mul3(p, mul3(bc.Mat3(k), p))
	for d := range 3 {
		pkp[3*d+d] += 1.0 - p[3*d+d]
	}
	return [9]float64(pkp)
}

func applyPreconditioner(ops []*levelOperator, lvl int, r, z []float64, cfg SolveConfig) {
	op := ops[lvl]
	if len(ops) == 1 {
		for i, val := range r {
			z[i] = op.invDiag[i] * val
		}
		op.applyProjectionsInPlace(z)
		return
	}
	vCycle(ops, lvl, r, z, cfg)
}

func vCycle(ops []*levelOperator, lvl int, rhs, x []float64, cfg SolveConfig) {
	op := ops[lvl]
	if lvl == len(ops)-1 {
		solveCoarsest(op, rhs, x, cfg)
		return
	}
	omega := cfg.Omega
	if omega <= 0 {
		omega = 0.60
	}
	steps := max(cfg.SmoothIters, 2)
	dampedJacobiSmooth(op, rhs, x, omega, steps)
	resCoarse := restrictResidual(ops[lvl+1], computeResidual(op, rhs, x))
	errCoarse := make([]float64, len(resCoarse))
	vCycle(ops, lvl+1, resCoarse, errCoarse, cfg)
	prolongateAndAdd(ops[lvl+1], op, errCoarse, x)
	dampedJacobiSmooth(op, rhs, x, omega, steps)
}

func computeResidual(op *levelOperator, rhs, x []float64) []float64 {
	ax := make([]float64, len(rhs))
	op.matVec(x, ax)
	res := make([]float64, len(rhs))
	for i := range rhs {
		res[i] = rhs[i] - ax[i]
	}
	return res
}

func dampedJacobiSmooth(op *levelOperator, rhs, x []float64, omega float64, steps int) {
	ax := make([]float64, len(rhs))
	for range steps {
		op.matVec(x, ax)
		for i := range x {
			x[i] += omega * op.invDiag[i] * (rhs[i] - ax[i])
		}
		op.applyProjectionsInPlace(x)
	}
}

func restrictResidual(coarse *levelOperator, resFine []float64) []float64 {
	rc := make([]float64, len(coarse.level.NodeCoords)*3)
	f2c := coarse.level.FineToCoarse
	fw := coarse.level.FineWeights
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

func prolongateAndAdd(coarse, fine *levelOperator, errCoarse, xFine []float64) {
	for fn, cids := range coarse.level.FineToCoarse {
		fb := 3 * fn
		for c, cid := range cids {
			if cid >= 0 {
				w, cb := coarse.level.FineWeights[fn][c], 3*int(cid)
				xFine[fb], xFine[fb+1], xFine[fb+2] = xFine[fb]+w*errCoarse[cb], xFine[fb+1]+w*errCoarse[cb+1], xFine[fb+2]+w*errCoarse[cb+2]
			}
		}
	}
	fine.applyProjectionsInPlace(xFine)
}

func solveCoarsest(op *levelOperator, rhs, x []float64, cfg SolveConfig) {
	if op.cholesky != nil {
		op.cholesky.solve(rhs, x)
		op.applyProjectionsInPlace(x)
		return
	}
	dampedJacobiSmooth(op, rhs, x, 0.65, max(cfg.SmoothIters*8, 16))
}

func buildCoarseCholesky(op *levelOperator) *denseCholesky {
	n := len(op.level.NodeCoords) * 3
	if n == 0 {
		return nil
	}
	mat := assembleDenseProjectedMatrix(op, n)
	diagMax := 0.0
	for i := range n {
		diagMax = max(diagMax, mat[n*i+i])
	}
	// Light diagonal shift stabilizes floating sub-components on coarse restricted grids.
	reg := max(diagMax*1e-10, 1e-12)
	for i := range n {
		mat[n*i+i] += reg
	}
	if !choleskyInPlace(mat, n) {
		return nil
	}
	return &denseCholesky{n: n, lMat: mat}
}

func assembleDenseProjectedMatrix(op *levelOperator, n int) []float64 {
	mat := make([]float64, n*n)
	col := make([]float64, n)
	out := make([]float64, n)
	for j := range n {
		col[j] = 1.0
		op.matVec(col, out)
		col[j] = 0.0
		for i := range n {
			mat[n*i+j] = out[i]
		}
	}
	return mat
}

func choleskyInPlace(a []float64, n int) bool {
	for i := range n {
		for j := 0; j <= i; j++ {
			sum := a[n*i+j]
			for k := range j {
				sum -= a[n*i+k] * a[n*j+k]
			}
			if i == j {
				if sum <= 1e-18 || math.IsNaN(sum) {
					return false
				}
				a[n*i+i] = math.Sqrt(sum)
			} else {
				a[n*i+j] = sum / a[n*j+j]
			}
		}
	}
	return true
}

func (c *denseCholesky) solve(b, x []float64) {
	y := make([]float64, c.n)
	for i := range c.n {
		s := b[i]
		for k := range i {
			s -= c.lMat[c.n*i+k] * y[k]
		}
		y[i] = s / c.lMat[c.n*i+i]
	}
	for i := c.n - 1; i >= 0; i-- {
		s := y[i]
		for k := i + 1; k < c.n; k++ {
			s -= c.lMat[c.n*k+i] * x[k]
		}
		x[i] = s / c.lMat[c.n*i+i]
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
