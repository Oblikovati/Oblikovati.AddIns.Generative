// SPDX-License-Identifier: Apache-2.0

package opt

import "fmt"

type stepConstraintMetrics struct {
	maxStressMPa float64
	maxDispMM    float64
	extra        ExtraStepMetrics
}

func evaluateAllConstraints(st *mmaLoopState, step int) ([]float64, [][]float64, stepConstraintMetrics, int, error) {
	var fVals []float64
	var dfPhys [][]float64
	var met stepConstraintMetrics
	cgSum := 0
	if st.hasMassCon {
		fv, df := evalMassConstraint(st)
		fVals, dfPhys = append(fVals, fv), append(dfPhys, df)
	}
	fVals, dfPhys, met.maxStressMPa, cgSum = appendStressAndDispConstraints(st, step, fVals, dfPhys, &met.maxDispMM, cgSum)
	if cgSum < 0 {
		return nil, nil, met, 0, fmt.Errorf("opt: adjoint solve failed at step %d (expected convergent MGCG)", step)
	}
	return appendExtraConstraints(st, fVals, dfPhys, met, cgSum)
}

func evalMassConstraint(st *mmaLoopState) (float64, []float64) {
	domMass := domainSolidMassKg(st.grid, st.cfg.DensityKgM3)
	elemMass := domMass / float64(max(st.nElem, 1))
	invTarget := elemMass / max(st.cfg.TargetMassKg, 1e-12)
	var curMass float64
	df := make([]float64, st.nElem)
	for i, rp := range st.rhoPhys {
		curMass += rp * elemMass
		df[i] = invTarget
	}
	return curMass/max(st.cfg.TargetMassKg, 1e-12) - 1.0, df
}

func appendStressAndDispConstraints(st *mmaLoopState, step int, fVals []float64, dfPhys [][]float64, maxDispOut *float64, cgSum int) ([]float64, [][]float64, float64, int) {
	var peakStress, peakDisp float64
	for l := range st.cases {
		ms, md, cg, ok := evalCaseStressAndDisp(st, step, l, &fVals, &dfPhys)
		if !ok {
			return nil, nil, 0, -1
		}
		peakStress = max(peakStress, ms)
		peakDisp = max(peakDisp, md)
		cgSum += cg
	}
	*maxDispOut = peakDisp
	return fVals, dfPhys, peakStress, cgSum
}

func evalCaseStressAndDisp(st *mmaLoopState, step, l int, fVals *[]float64, dfPhys *[][]float64) (float64, float64, int, bool) {
	cg := 0
	maxSig, dPeak, err := measureAndAppendCaseStress(st, step, l, fVals, dfPhys, &cg)
	if err != nil {
		return 0, 0, 0, false
	}
	dCase, cgDisp, err := measureAndAppendCaseDisp(st, step, l, fVals, dfPhys)
	if err != nil {
		return 0, 0, 0, false
	}
	return maxSig, max(dPeak, dCase), cg + cgDisp, true
}

func measureAndAppendCaseStress(st *mmaLoopState, step, l int, fVals *[]float64, dfPhys *[][]float64, cgOut *int) (float64, float64, error) {
	u := st.disps[l]
	dEval := EvalPNormDisplacementCPU(u, st.cfg.DispTargetNodes, st.cfg.DispPNorm, 1e-9)
	if !st.hasStress {
		eps := max(st.cfg.YoungsMPa*1e-9, 1e-9)
		ev := EvalPNormStressCPU(st.grid.Levels[0].ElemNodes, len(u), st.s0, st.rhoPhys, u, st.cfg.StressPNorm, eps)
		st.elemStress[l] = ev.ElemStressMPa
		return ev.MaxStressMPa, dEval.MaxDispMM, nil
	}
	maxSig, pNorm, dSigDRho, cg, err := evaluateLoadCaseStressAdjoint(st, l)
	if err != nil {
		return 0, 0, err
	}
	*cgOut += cg
	appendNormalizedStressCon(st, step, l, maxSig, pNorm, dSigDRho, fVals, dfPhys)
	return maxSig, dEval.MaxDispMM, nil
}

func appendNormalizedStressCon(st *mmaLoopState, step, l int, maxSig, pNorm float64, dSigDRho []float64, fVals *[]float64, dfPhys *[][]float64) {
	st.stressNormC[l] = updateAdaptiveNormFactor(st.stressNormC[l], step <= st.cfg.FirstStep, maxSig, pNorm)
	scale := st.stressNormC[l] / max(st.cfg.YieldMPa/st.cfg.SafetyFactor, 1e-9)
	*fVals = append(*fVals, scale*pNorm-1.0)
	*dfPhys = append(*dfPhys, scaleSliceCopy(dSigDRho, scale))
}

func evaluateLoadCaseStressAdjoint(st *mmaLoopState, l int) (float64, float64, []float64, int, error) {
	alc := st.cases[l]
	u := st.disps[l]
	dfGrav := alc.ElementGravityDerivative()
	if st.cfg.StressEvaluator != nil {
		return st.cfg.StressEvaluator(st.grid, st.k0, st.s0, alc.Constraints, st.moduli, st.dEdPhys, st.rhoPhys, u, dfGrav, st.cfg.StressPNorm, st.cfg.Solve)
	}
	elems := st.grid.Levels[0].ElemNodes
	eps := max(st.cfg.YoungsMPa*1e-9, 1e-9)
	ev := EvalPNormStressCPU(elems, len(u), st.s0, st.rhoPhys, u, st.cfg.StressPNorm, eps)
	st.elemStress[l] = ev.ElemStressMPa
	lam, stats, err := st.cfg.ElasticSolver(st.grid, st.k0, st.moduli, alc.Constraints, ev.AdjointRHS, st.cfg.Solve)
	if err != nil {
		return 0, 0, nil, 0, err
	}
	sens := CompleteAdjointSensitivity(elems, st.k0, u, lam, st.dEdPhys, ev.PartialDRho, dfGrav)
	return ev.MaxStressMPa, ev.PNormMPa, sens, stats.Iterations, nil
}

func measureAndAppendCaseDisp(st *mmaLoopState, step, l int, fVals *[]float64, dfPhys *[][]float64) (float64, int, error) {
	u := st.disps[l]
	dEval := EvalPNormDisplacementCPU(u, st.cfg.DispTargetNodes, st.cfg.DispPNorm, 1e-9)
	if !st.hasDisp {
		return dEval.MaxDispMM, 0, nil
	}
	alc := st.cases[l]
	lam, stats, err := st.cfg.ElasticSolver(st.grid, st.k0, st.moduli, alc.Constraints, dEval.AdjointRHS, st.cfg.Solve)
	if err != nil {
		return 0, 0, err
	}
	st.dispNormC[l] = updateAdaptiveNormFactor(st.dispNormC[l], step <= st.cfg.FirstStep, dEval.MaxDispMM, dEval.PNormMM)
	scale := st.dispNormC[l] / max(st.cfg.MaxDisplacementMM, 1e-9)
	sens := CompleteAdjointSensitivity(st.grid.Levels[0].ElemNodes, st.k0, u, lam, st.dEdPhys, nil, alc.ElementGravityDerivative())
	*fVals = append(*fVals, scale*dEval.PNormMM-1.0)
	*dfPhys = append(*dfPhys, scaleSliceCopy(sens, scale))
	return dEval.MaxDispMM, stats.Iterations, nil
}

func updateAdaptiveNormFactor(prev float64, first bool, trueMax, pNorm float64) float64 {
	if pNorm <= 1e-30 || trueMax <= 1e-30 {
		return 1.0
	}
	ratio := min(max(trueMax/pNorm, 0.5), 8.0)
	if first {
		return ratio
	}
	return 0.5*prev + 0.5*ratio
}

func scaleSliceCopy(src []float64, factor float64) []float64 {
	out := make([]float64, len(src))
	for i, v := range src {
		out[i] = v * factor
	}
	return out
}

func appendExtraConstraints(st *mmaLoopState, fVals []float64, dfPhys [][]float64, met stepConstraintMetrics, cgSum int) ([]float64, [][]float64, stepConstraintMetrics, int, error) {
	state := ConstraintState{
		Grid: st.grid, K0: st.k0, S0: st.s0, RhoPhys: st.rhoPhys, ModuliMPa: st.moduli,
		DEDPhys: st.dEdPhys, Disps: st.disps, Cases: st.cases,
	}
	for _, src := range st.cfg.ExtraConstraints {
		batch, err := src.Evaluate(state)
		if err != nil {
			return nil, nil, met, cgSum, err
		}
		fVals = append(fVals, batch.Values...)
		dfPhys = append(dfPhys, batch.Gradients...)
		met.extra = met.extra.merge(batch.Metrics)
	}
	return fVals, dfPhys, met, cgSum, nil
}
