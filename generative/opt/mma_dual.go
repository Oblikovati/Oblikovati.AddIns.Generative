// SPDX-License-Identifier: Apache-2.0

package opt

import (
	"math"

	"oblikovati.org/generative/generative/voxel"
)

func solveMMADualSubproblem(sub mmaSubproblem, cfg MMAConfig) ([]float64, []float64) {
	xOut := make([]float64, sub.nVar)
	if sub.nCon == 0 {
		evalPrimalFromDual(sub, nil, xOut)
		return xOut, nil
	}
	mu := initDualMultipliers(sub.nCon)
	grad, hess := make([]float64, sub.nCon), make([]float64, sub.nCon*sub.nCon)
	for range max(cfg.DualMaxIter, 200) {
		wVal := evalDualValueGradHess(sub, cfg, mu, xOut, grad, hess)
		if projectedGradNorm(mu, grad) <= cfg.DualTol {
			break
		}
		next, ascended := backtrackDualStep(sub, cfg, mu, computeProjectedNewtonStep(mu, grad, hess), wVal, grad, xOut)
		if !ascended {
			break // rounding hides any further ascent; more iterations repeat this step
		}
		mu = next
	}
	evalPrimalFromDual(sub, mu, xOut)
	return xOut, mu
}

func initDualMultipliers(nCon int) []float64 {
	mu := make([]float64, nCon)
	for i := range mu {
		mu[i] = 1.0
	}
	return mu
}

func evalPrimalFromDual(sub mmaSubproblem, mu, xOut []float64) {
	voxel.ForEachChunk(sub.nVar, func(lo, hi int) { evalPrimalRange(sub, mu, xOut, lo, hi) })
}

func evalPrimalRange(sub mmaSubproblem, mu, xOut []float64, lo, hi int) {
	n, m := sub.nVar, sub.nCon
	for j := lo; j < hi; j++ {
		if sub.beta[j]-sub.alpha[j] <= 1e-12 {
			xOut[j] = sub.alpha[j]
			continue
		}
		pj, qj := sub.p0[j], sub.q0[j]
		for i := range m {
			pj += mu[i] * sub.pij[i*n+j]
			qj += mu[i] * sub.qij[i*n+j]
		}
		sp, sq := math.Sqrt(max(pj, 1e-30)), math.Sqrt(max(qj, 1e-30))
		raw := (sp*sub.low[j] + sq*sub.upp[j]) / max(sp+sq, 1e-30)
		xOut[j] = min(max(raw, sub.alpha[j]), sub.beta[j])
	}
}

// evalDualValueGradHess evaluates the concave dual objective W(mu), its gradient
// grad[i] = dW/dmu_i, and the positive-definite negative Hessian negH = -d^2W/dmu^2.
func evalDualValueGradHess(sub mmaSubproblem, cfg MMAConfig, mu, xOut, grad, negH []float64) float64 {
	evalPrimalFromDual(sub, mu, xOut)
	m := sub.nCon
	clear(negH)
	wVal := evalPrimalLagrangianSum(sub, mu, xOut, grad)
	for i := range m {
		yi := max((mu[i]-cfg.PenaltyC)/cfg.PenaltyD, 0.0)
		wVal -= mu[i]*sub.b[i] + 0.5*cfg.PenaltyD*yi*yi
		grad[i] -= sub.b[i] + yi
		if mu[i] > cfg.PenaltyC {
			negH[i*m+i] += 1.0 / cfg.PenaltyD
		}
	}
	accumulateDualHessian(sub, mu, xOut, negH)
	return wVal
}

func evalPrimalLagrangianSum(sub mmaSubproblem, mu, x []float64, grad []float64) float64 {
	clear(grad)
	n, m := sub.nVar, sub.nCon
	var wSum float64
	for j := range n {
		ux, xl := max(sub.upp[j]-x[j], 1e-15), max(x[j]-sub.low[j], 1e-15)
		wSum += sub.p0[j]/ux + sub.q0[j]/xl
		for i := range m {
			term := sub.pij[i*n+j]/ux + sub.qij[i*n+j]/xl
			grad[i] += term
			wSum += mu[i] * term
		}
	}
	return wSum
}

func accumulateDualHessian(sub mmaSubproblem, mu, x, negH []float64) {
	n, m := sub.nVar, sub.nCon
	gCol := make([]float64, m)
	for j := range n {
		if x[j] <= sub.alpha[j]+1e-13 || x[j] >= sub.beta[j]-1e-13 {
			continue
		}
		dxInv := dualVarCurvature(sub, mu, j, x[j], gCol)
		addScaledOuterProduct(negH, gCol, dxInv, m)
	}
}

func dualVarCurvature(sub mmaSubproblem, mu []float64, j int, xj float64, gCol []float64) float64 {
	n, m := sub.nVar, sub.nCon
	ux, xl := max(sub.upp[j]-xj, 1e-15), max(xj-sub.low[j], 1e-15)
	pj, qj := sub.p0[j], sub.q0[j]
	invUx2, invXl2 := 1.0/(ux*ux), 1.0/(xl*xl)
	for i := range m {
		p, q := sub.pij[i*n+j], sub.qij[i*n+j]
		pj += mu[i] * p
		qj += mu[i] * q
		gCol[i] = p*invUx2 - q*invXl2
	}
	d2Ldx2 := 2.0*pj/(ux*ux*ux) + 2.0*qj/(xl*xl*xl)
	return 1.0 / max(d2Ldx2, 1e-30)
}

func addScaledOuterProduct(mat, vec []float64, scale float64, m int) {
	for rc := range m * m {
		r, c := rc/m, rc%m
		mat[rc] += scale * vec[r] * vec[c]
	}
}

func projectedGradNorm(mu, grad []float64) float64 {
	var maxAbs float64
	for i, g := range grad {
		pg := g
		if mu[i] <= 1e-14 && g < 0 {
			pg = 0
		}
		maxAbs = max(maxAbs, math.Abs(pg))
	}
	return maxAbs
}

func computeProjectedNewtonStep(mu, grad, negH []float64) []float64 {
	m := len(mu)
	locked := make([]bool, m)
	for i := range m {
		locked[i] = mu[i] <= 1e-12 && grad[i] <= 0
	}
	sys, rhs := buildReducedNewtonSystem(grad, negH, locked, m)
	dir := solveDenseLinearSystem(sys, rhs, m)
	var dot float64
	for i := range dir {
		if locked[i] {
			dir[i] = 0
		}
		dot += dir[i] * grad[i]
	}
	if dot <= 1e-20 {
		dir = fallbackProjectedGradient(grad, locked)
	}
	return limitDualStep(mu, dir)
}

// limitDualStep bounds the step by the size of the multipliers. When every variable is at
// a move limit the Hessian vanishes and the Newton step is so long that backtracking
// cannot recover it (#11).
func limitDualStep(mu, dir []float64) []float64 {
	radius, longest := 1.0, 0.0
	for i := range mu {
		radius = max(radius, mu[i])
		longest = max(longest, math.Abs(dir[i]))
	}
	if scale := 10 * radius / max(longest, 1e-300); scale < 1 {
		for i := range dir {
			dir[i] *= scale
		}
	}
	return dir
}

func buildReducedNewtonSystem(grad, negH []float64, locked []bool, m int) ([]float64, []float64) {
	sys := append([]float64(nil), negH...)
	rhs := append([]float64(nil), grad...)
	var diagMax float64
	for i := range m {
		diagMax = max(diagMax, sys[i*m+i])
	}
	reg := max(diagMax*1e-9, 1e-10)
	for i := range m {
		if !locked[i] {
			sys[i*m+i] += reg
			continue
		}
		zeroRowAndCol(sys, i, m)
		sys[i*m+i] = 1.0
		rhs[i] = 0.0
	}
	return sys, rhs
}

func zeroRowAndCol(sys []float64, idx, m int) {
	for k := range m {
		sys[idx*m+k] = 0
		sys[k*m+idx] = 0
	}
}

func fallbackProjectedGradient(grad []float64, locked []bool) []float64 {
	dir := make([]float64, len(grad))
	for i, g := range grad {
		if !locked[i] {
			dir[i] = g
		}
	}
	return dir
}

// dualRounding is the relative size below which a change of the dual value is noise.
const dualRounding = 1e-12

// backtrackDualStep returns the first step that improves the dual, or false when no step
// length does.
func backtrackDualStep(sub mmaSubproblem, cfg MMAConfig, mu, dir []float64, w0 float64, grad, xScratch []float64) ([]float64, bool) {
	cand := make([]float64, len(mu))
	gTmp := make([]float64, len(mu))
	hTmp := make([]float64, len(mu)*len(mu))
	step, norm0 := 1.0, projectedGradNorm(mu, grad)
	for range 28 {
		var slope float64
		for i := range mu {
			cand[i] = max(mu[i]+step*dir[i], 0.0)
			slope += grad[i] * (cand[i] - mu[i])
		}
		wCand := evalDualValueGradHess(sub, cfg, cand, xScratch, gTmp, hTmp)
		if dualStepImproves(w0, wCand, slope, norm0, projectedGradNorm(cand, gTmp)) {
			return cand, true
		}
		step *= 0.5
	}
	return mu, false
}

// dualStepImproves is the Armijo test. When the expected ascent is below the rounding
// error of the dual value, that test is random, so the gradient norm decides instead.
func dualStepImproves(w0, w1, slope, norm0, norm1 float64) bool {
	noise := dualRounding * max(math.Abs(w0), 1)
	if math.Abs(slope) <= 100*noise && math.Abs(w1-w0) <= 100*noise {
		return norm1 < 0.9*norm0
	}
	return w1 > w0 && w1 >= w0+1e-4*max(slope, 0)
}

func solveDenseLinearSystem(a []float64, b []float64, n int) []float64 {
	mat := append([]float64(nil), a...)
	rhs := append([]float64(nil), b...)
	for col := range n {
		piv := selectPivotRow(mat, col, n)
		swapLinearRows(mat, rhs, col, piv, n)
		if math.Abs(mat[col*n+col]) >= 1e-24 {
			eliminateColumnBelow(mat, rhs, col, n)
		}
	}
	return backSubstituteDense(mat, rhs, n)
}

func selectPivotRow(mat []float64, col, n int) int {
	piv := col
	for r := col + 1; r < n; r++ {
		if math.Abs(mat[r*n+col]) > math.Abs(mat[piv*n+col]) {
			piv = r
		}
	}
	return piv
}

func swapLinearRows(mat, rhs []float64, r1, r2, n int) {
	if r1 == r2 {
		return
	}
	for c := range n {
		mat[r1*n+c], mat[r2*n+c] = mat[r2*n+c], mat[r1*n+c]
	}
	rhs[r1], rhs[r2] = rhs[r2], rhs[r1]
}

func eliminateColumnBelow(mat, rhs []float64, col, n int) {
	invPiv := 1.0 / mat[col*n+col]
	for r := col + 1; r < n; r++ {
		factor := mat[r*n+col] * invPiv
		for c := col; c < n; c++ {
			mat[r*n+c] -= factor * mat[col*n+c]
		}
		rhs[r] -= factor * rhs[col]
	}
}

func backSubstituteDense(mat, rhs []float64, n int) []float64 {
	x := make([]float64, n)
	for r := n - 1; r >= 0; r-- {
		if math.Abs(mat[r*n+r]) < 1e-24 {
			continue
		}
		s := rhs[r]
		for c := r + 1; c < n; c++ {
			s -= mat[r*n+c] * x[c]
		}
		x[r] = s / mat[r*n+r]
	}
	return x
}
