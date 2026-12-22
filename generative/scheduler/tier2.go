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
	r.domain = d
	mat := r.job.out.Material
	cfg := r.ws.optimizeConfig(mat)
	cfg.InitDesign = field.Prolong(d.grid)
	cfg.BetaStart, cfg.BetaMax = fineSharpness, fineSharpness
	cfg.FirstStep, cfg.MaxSteps = r.ws.cfg.CoarseSteps+1, r.ws.cfg.CoarseSteps+r.ws.cfg.FineSteps
	if r.cfg, r.task.res, err = r.ws.configure(d, cfg, mat, r.job.out.Spec); err != nil {
		return err
	}
	cases, err := d.casesFor(mat)
	if err != nil {
		return err
	}
	r.run, err = opt.NewOptimizer(d.grid, cases, r.cfg)
	return err
}

func (r *fineRun) optimize() (float64, bool, error) {
	snap, err := r.run.Step()
	if err != nil {
		return 0, false, err
	}
	if !r.run.Done() {
		return float64(snap.Log.Step-r.ws.cfg.CoarseSteps) / float64(r.ws.cfg.FineSteps), false, nil
	}
	r.density, err = r.run.Finish()
	r.run = nil
	return 1, true, err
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
	cfg := r.ws.backend.ConfigureLevelSet(opt.DefaultLevelSetConfig(r.cfg))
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

// publish replaces the last checkpoint; the heavier designs of Tier 1 stay selectable.
func (r *fineRun) publish(final outcome.Checkpoint, message string) {
	coarse := r.job.out.Checkpoints
	r.job.result, r.job.message = append(slices.Clone(coarse[:len(coarse)-1]), final), message
}

// rejectPolish explains why the smooth boundary cannot replace the density boundary, or
// returns "". The level set does not know the manufacturing method, so its result is
// audited and must not be worse than the filtered design.
func (r *fineRun) rejectPolish(raw, polished outcome.Checkpoint, sharp, smooth []float64) (string, error) {
	if raw.LimitsMet && !polished.LimitsMet {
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
