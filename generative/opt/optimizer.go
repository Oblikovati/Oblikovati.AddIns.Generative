// SPDX-License-Identifier: Apache-2.0

package opt

import (
	"fmt"

	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

// Optimizer is a topology optimization that advances one MMA step per call. A scheduler
// can stop between two steps, keep the Optimizer, and continue later with the same result
// as an uninterrupted run (#16).
type Optimizer struct {
	st      *mmaLoopState
	ctl     *stepController
	beta    float64
	betaMax float64
	period  int
	next    int
	history []StepLog
}

// DesignSnapshot is the design that one MMA step evaluated. A later run can start from
// DesignRho through OptimizeConfig.InitDesign (#16).
type DesignSnapshot struct {
	Log         StepLog
	DesignRho   []float64
	PhysicalRho []float64
}

// NewOptimizer prepares an optimization without solving anything.
//
//	run, err := opt.NewOptimizer(grid, loadCases, cfg)
func NewOptimizer(grid *voxel.BrickGrid, cases []*bc.AssembledLoadCase, cfg OptimizeConfig) (*Optimizer, error) {
	if grid == nil || len(cases) == 0 {
		return nil, fmt.Errorf("opt: NewOptimizer got grid=%v cases=%d (expected non-nil BrickGrid and >= 1 load case)", grid != nil, len(cases))
	}
	cfg = normalizeOptimizeConfig(grid, cfg)
	if cfg.FirstStep > cfg.MaxSteps {
		return nil, fmt.Errorf("opt: FirstStep=%d is after MaxSteps=%d (expected FirstStep <= MaxSteps)", cfg.FirstStep, cfg.MaxSteps)
	}
	k0, s0, err := buildElasticAndStressKernels(cfg, grid.PitchMM)
	if err != nil {
		return nil, err
	}
	st, err := initMMALoopState(grid, cases, k0, s0, cfg)
	if err != nil {
		return nil, err
	}
	return newOptimizerAt(st), nil
}

// newOptimizerAt replays the projection continuation up to the first step, so a warm start
// evaluates its design at the sharpness that the original run had there.
func newOptimizerAt(st *mmaLoopState) *Optimizer {
	o := &Optimizer{st: st, ctl: &stepController{scale: 1}, next: st.cfg.FirstStep}
	o.beta = max(st.cfg.BetaStart, 1.0)
	o.betaMax, o.period = max(st.cfg.BetaMax, o.beta), max(st.cfg.BetaPeriod, 8)
	for step := 1; step < st.cfg.FirstStep; step++ {
		o.beta = cpu.NextSIMPBeta(step, o.period, o.beta, o.betaMax)
	}
	return o
}

// Done reports whether all steps are complete.
//
//	for !run.Done() { ... }
func (o *Optimizer) Done() bool { return o.next > o.st.cfg.MaxSteps }

// Step evaluates the current design and moves to the next one.
//
//	snap, err := run.Step()
func (o *Optimizer) Step() (DesignSnapshot, error) {
	if o.Done() {
		return DesignSnapshot{}, fmt.Errorf("opt: Step %d after the last step %d (expected Done() == false)", o.next, o.st.cfg.MaxSteps)
	}
	if next := cpu.NextSIMPBeta(o.next, o.period, o.beta, o.betaMax); next != o.beta {
		o.beta = next
		o.ctl.rebase()
	}
	snap, err := o.advance()
	if err != nil {
		return DesignSnapshot{}, err
	}
	o.history = append(o.history, snap.Log)
	o.next++
	return snap, nil
}

func (o *Optimizer) advance() (DesignSnapshot, error) {
	st, ctl := o.st, o.ctl
	ev, err := evaluateDesign(st, o.next, o.beta)
	if err != nil {
		return DesignSnapshot{}, err
	}
	if !ctl.admit(ev) {
		ev.log.Rejected = true
		st.mma.Retreat()
	}
	st.mma.SetMoveScale(ctl.scale)
	from := ctl.accepted
	next, err := st.mma.Step(from.rho, from.df0X, from.fVals, from.dfX)
	if err != nil {
		return DesignSnapshot{}, err
	}
	ev.log.MaxChange = largestChange(from.rho, next)
	st.rho = next
	return DesignSnapshot{Log: ev.log, DesignRho: ev.rho, PhysicalRho: st.rhoPhys}, nil
}

// LimitsMet reports whether a design at the current sharpness satisfies every limit.
//
//	if run.Done() && !run.LimitsMet() { run.Extend(10) }
func (o *Optimizer) LimitsMet() bool {
	return o.ctl.best != nil && o.ctl.best.violation <= feasibleViolation
}

// Extend adds steps to the run, for a design that still misses a limit at the end (#16).
//
//	run.Extend(10)
func (o *Optimizer) Extend(steps int) { o.st.cfg.MaxSteps += max(steps, 0) }

// Finish returns the best design at the final projection sharpness.
//
//	res, err := run.Finish()
func (o *Optimizer) Finish() (*OptimizeResult, error) {
	if o.ctl.best == nil {
		return nil, fmt.Errorf("opt: Finish after %d steps (expected >= 1 evaluated design)", len(o.history))
	}
	return finalizeMMAResult(o.st, o.ctl.best, o.beta, o.history)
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
