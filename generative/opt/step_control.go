// SPDX-License-Identifier: Apache-2.0

package opt

import (
	"math"

	"oblikovati.org/generative/generative/solver/cpu"
)

const (
	// stepViolationSlack is the relative constraint violation that one MMA step may
	// create. A larger jump means that the separable approximation is not valid there,
	// typically because a load path was cut; from such a design MMA does not recover.
	stepViolationSlack = 0.2
	// feasibleViolation is the relative violation that still counts as "limit met".
	feasibleViolation = 0.01
	// minMoveScale ends the retries: below it, the step is accepted as it is.
	minMoveScale = 1.0 / 32
	// moveRecovery lets the move limit grow again after accepted steps.
	moveRecovery = 1.25
)

// designEval is one evaluated design with everything needed to step from it.
type designEval struct {
	rho       []float64
	f0        float64
	df0X      []float64
	fVals     []float64
	dfX       [][]float64
	violation float64
	log       StepLog
}

// stepController accepts or rejects evaluated designs and remembers the best one at
// the current projection sharpness (#11).
type stepController struct {
	scale    float64
	accepted *designEval
	best     *designEval
}

// rebase forgets the comparison designs. Designs evaluated at another Heaviside
// sharpness have different physical densities, so their values are not comparable.
func (c *stepController) rebase() { c.accepted, c.best = nil, nil }

// admit returns false when the step to ev must be repeated with a smaller move limit.
func (c *stepController) admit(ev *designEval) bool {
	if c.accepted != nil && c.scale > minMoveScale && ev.violation > max(stepViolationSlack, c.accepted.violation) {
		c.scale *= 0.5
		return false
	}
	if c.accepted != nil {
		c.scale = min(c.scale*moveRecovery, 1)
	}
	c.accepted = ev
	if c.best == nil || ev.betterThan(c.best) {
		c.best = ev
	}
	return true
}

// betterThan prefers feasible designs, then the lower objective; between infeasible
// designs it prefers the smaller violation.
func (ev *designEval) betterThan(other *designEval) bool {
	okNew, okOld := ev.violation <= feasibleViolation, other.violation <= feasibleViolation
	if okNew != okOld {
		return okNew
	}
	if okNew {
		return ev.f0 < other.f0
	}
	return ev.violation < other.violation
}

func executeMMAOptimizationLoop(st *mmaLoopState) (*OptimizeResult, error) {
	beta := max(st.cfg.BetaStart, 1.0)
	betaMax, period := max(st.cfg.BetaMax, beta), max(st.cfg.BetaPeriod, 8)
	history := make([]StepLog, 0, st.cfg.MaxSteps)
	ctl := &stepController{scale: 1}
	for step := 1; step <= st.cfg.MaxSteps; step++ {
		if next := cpu.NextSIMPBeta(step, period, beta, betaMax); next != beta {
			beta = next
			ctl.rebase()
		}
		logEntry, err := runSingleMMAStep(st, ctl, step, beta)
		if err != nil {
			return nil, err
		}
		history = append(history, logEntry)
	}
	return finalizeMMAResult(st, ctl.best, beta, history)
}

func runSingleMMAStep(st *mmaLoopState, ctl *stepController, step int, beta float64) (StepLog, error) {
	ev, err := evaluateDesign(st, step, beta)
	if err != nil {
		return StepLog{}, err
	}
	if !ctl.admit(ev) {
		ev.log.Rejected = true
		st.mma.Retreat()
	}
	st.mma.SetMoveScale(ctl.scale)
	from := ctl.accepted
	next, err := st.mma.Step(from.rho, from.df0X, from.fVals, from.dfX)
	if err != nil {
		return StepLog{}, err
	}
	ev.log.MaxChange = largestChange(from.rho, next)
	st.rho = next
	return ev.log, nil
}

func largestChange(from, to []float64) float64 {
	var peak float64
	for i, v := range to {
		peak = max(peak, math.Abs(v-from[i]))
	}
	return peak
}

func evaluateDesign(st *mmaLoopState, step int, beta float64) (*designEval, error) {
	if err := forwardProjectAndModuli(st, beta); err != nil {
		return nil, err
	}
	comps, cgIters, err := solveForwardLoadCases(st)
	if err != nil {
		return nil, err
	}
	f0, df0Phys := evaluatePrimaryObjective(st, comps)
	fVals, dfPhys, metrics, extraCG, err := evaluateAllConstraints(st, step)
	if err != nil {
		return nil, err
	}
	ev := &designEval{
		rho: append([]float64(nil), st.rho...), f0: f0, fVals: fVals,
		violation: constraintViolation(st, fVals, metrics),
		log:       buildStepLogEntry(st, step, f0, cgIters+extraCG, metrics),
	}
	ev.log.Violation = ev.violation
	ev.df0X, ev.dfX, err = pullBackAllGradients(st.proj, beta, st.cfg.Eta, df0Phys, dfPhys)
	return ev, err
}

// constraintViolation is the largest relative excess over any limit. The smooth
// constraint values lag behind the true peaks while their scale factors adapt, so the
// measured peak stress and displacement are included.
func constraintViolation(st *mmaLoopState, fVals []float64, met stepConstraintMetrics) float64 {
	worst := 0.0
	for _, f := range fVals {
		worst = max(worst, f)
	}
	if st.hasStress {
		worst = max(worst, met.maxStressMPa*st.cfg.SafetyFactor/st.cfg.YieldMPa-1)
	}
	if st.hasDisp {
		worst = max(worst, met.maxDispMM/st.cfg.MaxDisplacementMM-1)
	}
	return worst
}

func finalizeMMAResult(st *mmaLoopState, best *designEval, beta float64, history []StepLog) (*OptimizeResult, error) {
	st.rho = best.rho
	if err := forwardProjectAndModuli(st, beta); err != nil {
		return nil, err
	}
	if _, _, err := solveForwardLoadCases(st); err != nil {
		return nil, err
	}
	populateFinalElemStress(st)
	return &OptimizeResult{
		DesignRho: st.rho, FilteredRho: st.rhoHat, PhysicalRho: st.rhoPhys,
		ElemStressMPa: st.elemStress, Displacements: st.disps, History: history,
		Final: best.log, LimitsMet: best.violation <= feasibleViolation, FrozenPreserve: st.frozen,
	}, nil
}
