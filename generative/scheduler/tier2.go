// SPDX-License-Identifier: Apache-2.0

package scheduler

import (
	"cmp"
	"fmt"
	"slices"

	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/outcome"
)

// fineRun is the Tier-2 work of one outcome: a short optimization on the fine band, then
// the level-set boundary.
type fineRun struct {
	ws      *workspace
	job     *job
	task    *task
	domain  *domain
	cfg     opt.OptimizeConfig
	run     *opt.Optimizer
	limit   int // last optimization step
	density *opt.OptimizeResult
	refiner *opt.LevelSetRefiner
	steps   int
}

func newFineTask(ws *workspace, j *job) *task {
	r := &fineRun{ws: ws, job: j, task: &task{}}
	r.task.phases = []phase{
		once("Refining the grid", 2, r.prepare),
		{name: "Hi-res optimizing", weight: float64(ws.cfg.FineSteps), run: r.optimize},
		{name: "Smoothing the boundary", weight: float64(ws.cfg.PolishSteps + 1), run: r.polish},
		once("Evaluating", 2, r.finish),
	}
	return r.task
}

func (r *fineRun) prepare() error {
	d, field, err := r.ws.fineDomain(r.job.path.final)
	if err != nil {
		return err
	}
	mat := r.job.out.Material
	level, _, err := surfaceLevel(r.ws.coarse, mat, r.job.path.final)
	if err != nil {
		return err
	}
	r.domain, r.limit = d, r.ws.cfg.CoarseSteps+r.ws.cfg.FineSteps
	cfg := r.fineConfig()
	cfg.InitDesign = centerOnThreshold(field.Prolong(d.grid), level, cfg.Eta)
	if r.cfg, r.task.res, err = r.ws.configure(d, cfg, mat, r.job.out.Spec); err != nil {
		return err
	}
	return r.startOptimizer()
}

func (r *fineRun) fineConfig() opt.OptimizeConfig {
	cfg := r.ws.optimizeConfig(r.job.out.Material)
	cfg.BetaStart, cfg.BetaMax = fineSharpness, fineSharpness
	cfg.MMA.MoveLimit = fineMoveLimit
	cfg.FirstStep, cfg.MaxSteps = r.ws.cfg.CoarseSteps+1, r.limit
	return cfg
}

func (r *fineRun) startOptimizer() error {
	cases, err := r.domain.casesFor(r.job.out.Material)
	if err != nil {
		return err
	}
	r.run, err = opt.NewOptimizer(r.domain.grid, cases, r.guarded())
	return err
}

// centerOnThreshold moves the surface level of the coarse design to the threshold of the
// projection. Without this, the sharper projection of the fine tier removes all members with
// a density below the threshold, and the fine steps can only repair the design.
func centerOnThreshold(rho []float64, level, threshold float64) []float64 {
	for i, x := range rho {
		if x < level {
			rho[i] = threshold * x / level
		} else {
			rho[i] = threshold + (1-threshold)*(x-level)/(1-level)
		}
	}
	return rho
}

// fineMoveLimit is a fifth of the normal density change per step. The fine tier starts from a
// good design, where the normal change breaks members and most steps are undone.
const fineMoveLimit = 0.04

// guardFactor is how much softer than the coarse design a fine design can become. A thin
// member that breaks makes the part many times softer, but it can satisfy a stress limit.
const guardFactor = 1.5

// guarded adds the displacement of the coarse design as a limit of the optimizer. The final
// evaluation uses only the limits of the study.
func (r *fineRun) guarded() opt.OptimizeConfig {
	cfg, guard := r.cfg, guardFactor*r.job.out.Final().Metrics.MaxDisplacementMM
	if cfg.MaxDisplacementMM <= 0 || guard < cfg.MaxDisplacementMM {
		cfg.MaxDisplacementMM = guard
	}
	return cfg
}

func (r *fineRun) optimize() (float64, bool, error) {
	snap, err := r.run.Step()
	if err != nil {
		return 0, false, err
	}
	if !r.run.Done() {
		return r.optimized(snap.Log.Step), false, nil
	}
	if first := r.ws.cfg.CoarseSteps + r.ws.cfg.FineSteps; !r.run.LimitsMet() && r.limit == first {
		r.run.Extend(r.ws.cfg.FineSteps) // the same limited second chance as in Tier 1
		r.limit += r.ws.cfg.FineSteps
		return r.optimized(snap.Log.Step), false, nil
	}
	r.density, err = r.run.Finish()
	r.run = nil
	return 1, true, err
}

func (r *fineRun) optimized(step int) float64 {
	return float64(step-r.ws.cfg.CoarseSteps) / float64(r.limit-r.ws.cfg.CoarseSteps)
}

func (r *fineRun) polish() (float64, bool, error) {
	if r.refiner == nil {
		return 0, false, r.startPolish()
	}
	if _, err := r.refiner.Step(); err != nil {
		return 0, false, err
	}
	r.steps++
	return float64(r.steps) / float64(r.ws.cfg.PolishSteps+1), r.refiner.Done(), nil
}

func (r *fineRun) startPolish() error {
	cases, err := r.domain.casesFor(r.job.out.Material)
	if err != nil {
		return err
	}
	cfg := r.ws.backend.ConfigureLevelSet(opt.DefaultLevelSetConfig(r.guarded()))
	cfg.Steps = r.ws.cfg.PolishSteps
	if r.refiner, err = opt.NewLevelSetRefiner(r.domain.grid, cases, r.density.PhysicalRho, cfg); err != nil {
		return err
	}
	r.task.res.closers = append(r.task.res.closers, r.refiner)
	return nil
}

func (r *fineRun) finish() error {
	log := r.density.Final
	sharp := design{log: log, rho: r.density.PhysicalRho, tier: outcome.TierFine}
	smooth := design{log: log, rho: r.refiner.Result().VolumeFraction, tier: outcome.TierFine}
	raw, polished, err := r.evaluateBoth(sharp, smooth)
	if err != nil {
		return err
	}
	reason, err := r.rejectPolish(raw, polished, sharp.rho, smooth.rho)
	if err != nil {
		return err
	}
	if reason != "" {
		polished = raw
	}
	r.publish(polished, cmp.Or(limitRemark(polished), reason))
	return nil
}

func (r *fineRun) evaluateBoth(sharp, smooth design) (raw, polished outcome.Checkpoint, err error) {
	if raw, err = evaluateCheckpoint(r.domain, r.cfg, r.job.out.Spec, r.job.out.Material, sharp); err != nil {
		return raw, polished, err
	}
	cutCells := r.cfg
	cutCells.Penalty = 1 // a cut cell is partly full, not made of a weak material
	polished, err = evaluateCheckpoint(r.domain, cutCells, r.job.out.Spec, r.job.out.Material, smooth)
	return raw, polished, err
}

// publish replaces the last checkpoint; the heavier designs of Tier 1 stay selectable. A fine
// design that is less acceptable than the coarse one is not an improvement, so it is dropped.
func (r *fineRun) publish(final outcome.Checkpoint, message string) {
	coarse := slices.Clone(r.job.out.Checkpoints)
	last := &coarse[len(coarse)-1]
	if acceptance(final) < acceptance(*last) {
		r.job.message = "The hi-res tier found no acceptable design, so the coarse result is shown."
	} else {
		*last, r.job.message = final, message
	}
	r.job.result = coarse
}

func acceptance(cp outcome.Checkpoint) int {
	switch {
	case cp.Broken:
		return 0
	case !cp.LimitsMet:
		return 1
	default:
		return 2
	}
}

// rejectPolish explains why the smooth boundary cannot replace the density boundary, or
// returns "". The level set does not know the manufacturing method, so its result is
// audited and must not be worse than the filtered design.
func (r *fineRun) rejectPolish(raw, polished outcome.Checkpoint, sharp, smooth []float64) (string, error) {
	if acceptance(polished) < acceptance(raw) {
		return "The smoothed boundary misses a limit, so the unsmoothed hi-res boundary is shown.", nil
	}
	before, err := countViolations(r.domain.grid, sharp, r.job.out.Spec)
	if err != nil {
		return "", err
	}
	after, err := countViolations(r.domain.grid, smooth, r.job.out.Spec)
	if err != nil || after <= before {
		return "", err
	}
	return fmt.Sprintf("Smoothing adds %d cells that %s cannot make, so the unsmoothed hi-res boundary is shown.", after-before, r.job.out.Spec.Method.Label()), nil
}
