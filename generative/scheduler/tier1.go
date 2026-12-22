// SPDX-License-Identifier: Apache-2.0

package scheduler

import (
	"fmt"

	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/outcome"
)

// coarseRun is the Tier-1 work of one outcome.
type coarseRun struct {
	ws      *workspace
	job     *job
	task    *task
	cfg     opt.OptimizeConfig
	run     *opt.Optimizer // nil when the whole path was taken over
	steps   int            // current step limit
	path    *trajectory
	picks   []design
	results []outcome.Checkpoint
}

// newCoarseTask plans Tier 1. leader is a finished path that the outcome can take over, or
// nil.
func newCoarseTask(ws *workspace, j *job, leader *trajectory) *task {
	r := &coarseRun{ws: ws, job: j, task: &task{}, steps: ws.cfg.CoarseSteps}
	r.task.phases = []phase{
		once("Preparing", 1, func() error { return r.prepare(leader) }),
		{name: "Optimizing", weight: float64(ws.cfg.CoarseSteps), run: r.optimize},
		{name: "Evaluating", weight: outcome.CheckpointCount, run: r.evaluate},
	}
	return r.task
}

func (r *coarseRun) prepare(leader *trajectory) error {
	d, err := r.ws.coarseDomain()
	if err != nil {
		return err
	}
	mat := r.job.out.Material
	cfg := r.follow(leader, r.ws.optimizeConfig(mat))
	if r.cfg, r.task.res, err = r.ws.configure(d, cfg, mat, r.job.out.Spec); err != nil || r.path.final != nil {
		return err
	}
	cases, err := d.casesFor(mat)
	if err != nil {
		return err
	}
	r.run, err = opt.NewOptimizer(d.grid, cases, r.cfg)
	return err
}

// follow takes over the steps of the leader that are also valid for this outcome.
func (r *coarseRun) follow(leader *trajectory, cfg opt.OptimizeConfig) opt.OptimizeConfig {
	mat := r.job.out.Material
	if leader == nil {
		r.path = &trajectory{material: mat, method: r.job.out.Spec.Method}
		return cfg
	}
	shared := leader.branchPoint(mat, r.ws.problem.Study.Objective)
	r.path, r.job.sharedSteps = leader.prefix(shared, mat), shared
	if shared < len(leader.steps) {
		cfg.InitDesign, cfg.FirstStep = toFloat64(leader.steps[shared].design), shared+1
	}
	return cfg
}

func (r *coarseRun) optimize() (float64, bool, error) {
	if r.run == nil {
		return 1, true, nil
	}
	snap, err := r.run.Step()
	if err != nil {
		return 0, false, err
	}
	r.path.record(snap)
	if !r.run.Done() {
		return float64(snap.Log.Step) / float64(r.steps), false, nil
	}
	if extra := r.ws.cfg.CoarseSteps / 3; !r.run.LimitsMet() && r.steps == r.ws.cfg.CoarseSteps {
		r.run.Extend(extra) // a limited second chance; a study can also be impossible
		r.steps += extra
		return float64(snap.Log.Step) / float64(r.steps), false, nil
	}
	return 1, true, r.finishPath()
}

func (r *coarseRun) finishPath() error {
	res, err := r.run.Finish()
	if err != nil {
		return err
	}
	r.path.final, r.path.finalLog, r.run = res.PhysicalRho, res.Final, nil
	return nil
}

// evaluate computes one checkpoint per call.
func (r *coarseRun) evaluate() (float64, bool, error) {
	if r.picks == nil {
		r.pick()
	}
	k := len(r.results)
	cp, err := evaluateCheckpoint(r.ws.coarse, r.cfg, r.job.out.Spec, r.job.out.Material, r.picks[k])
	if err != nil {
		return 0, false, fmt.Errorf("checkpoint %d: %w", k+1, err)
	}
	r.results = append(r.results, cp)
	if len(r.results) < len(r.picks) {
		return float64(k+1) / float64(len(r.picks)), false, nil
	}
	r.job.result, r.job.message = r.results, limitRemark(cp)
	r.job.newPath = r.path
	return 1, true, nil
}

func (r *coarseRun) pick() {
	for _, i := range r.path.checkpointSteps(outcome.CheckpointCount - 1) {
		s := r.path.steps[i]
		r.picks = append(r.picks, design{log: s.log, rho: toFloat64(s.physical), tier: outcome.TierCoarse})
	}
	r.picks = append(r.picks, design{log: r.path.finalLog, rho: r.path.final, tier: outcome.TierCoarse})
}
