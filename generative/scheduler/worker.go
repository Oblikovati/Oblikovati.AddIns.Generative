// SPDX-License-Identifier: Apache-2.0

package scheduler

import (
	"slices"

	"oblikovati.org/generative/generative/outcome"
)

// work is the loop of one worker goroutine.
func (c *Cascade) work() {
	defer c.workers.Done()
	for {
		j := c.next()
		if j == nil {
			return
		}
		c.deps.Notify()
		for c.advance(j) {
			c.deps.Notify()
		}
		c.deps.Notify()
	}
}

// next blocks until a job can run and marks it as running. It returns nil after Close.
func (c *Cascade) next() *job {
	c.mu.Lock()
	defer c.mu.Unlock()
	for !c.closed {
		if j := c.pickLocked(); j != nil {
			c.beginLocked(j)
			return j
		}
		c.wake.Wait()
	}
	return nil
}

// pickLocked prefers the coarse sweep, because it fills the comparison views. One fine
// job runs at a time, because its grid uses most of the memory.
func (c *Cascade) pickLocked() *job {
	for _, j := range c.jobs {
		if j.out.Status == outcome.StatusQueued && j.goal == outcome.TierCoarse && !c.waitsForPathLocked(j) {
			return j
		}
	}
	if c.countLocked(outcome.TierCoarse, outcome.StatusQueued, outcome.StatusRunning) > 0 || c.countLocked(outcome.TierFine, outcome.StatusRunning) > 0 {
		return nil
	}
	for _, j := range c.jobs {
		if j.out.Status == outcome.StatusQueued && j.goal == outcome.TierFine {
			return j
		}
	}
	return nil
}

func (c *Cascade) countLocked(goal outcome.Tier, states ...outcome.Status) int {
	n := 0
	for _, j := range c.jobs {
		if j.goal == goal && slices.Contains(states, j.out.Status) {
			n++
		}
	}
	return n
}

// waitsForPathLocked delays a job while another worker computes a path that the job can
// take over. A paused job holds nobody back.
func (c *Cascade) waitsForPathLocked(j *job) bool {
	if j.task != nil || c.leaderLocked(j) != nil {
		return false
	}
	return slices.ContainsFunc(c.jobs, func(r *job) bool {
		return r.out.Status == outcome.StatusRunning && r.goal == outcome.TierCoarse && c.sharesLocked(r, j)
	})
}

func (c *Cascade) sharesLocked(a, b *job) bool {
	return a != b && a.out.Spec.Method == b.out.Spec.Method && shareable(a.out.Material, b.out.Material, c.ws.problem.Study.HasGravity())
}

// leaderLocked returns the finished path that j can follow for the most steps.
func (c *Cascade) leaderLocked(j *job) *trajectory {
	var best *trajectory
	longest := 0
	for _, r := range c.jobs {
		if r.path == nil || !c.sharesLocked(r, j) {
			continue
		}
		if n := r.path.branchPoint(j.out.Material, c.ws.problem.Study.Objective); best == nil || n > longest {
			best, longest = r.path, n
		}
	}
	return best
}

func (c *Cascade) beginLocked(j *job) {
	j.out.Status, j.request = outcome.StatusRunning, requestNone
	if j.task != nil {
		return
	}
	if j.goal == outcome.TierFine {
		j.task = newFineTask(c.ws, j)
	} else {
		j.task = newCoarseTask(c.ws, j, c.leaderLocked(j))
	}
	j.out.Phase = j.task.phaseName()
}

// advance runs one step outside the lock and reports whether the job continues.
func (c *Cascade) advance(j *job) bool {
	if c.stopRequested(j) {
		return false
	}
	progress, done, err := j.task.step()
	c.mu.Lock()
	defer c.mu.Unlock()
	switch {
	case err != nil:
		c.failLocked(j, err)
	case done:
		c.completeLocked(j)
	default:
		j.out.Progress, j.out.Phase = progress, j.task.phaseName()
		return true
	}
	c.autoPromoteLocked()
	c.wake.Broadcast()
	return false
}

func (c *Cascade) stopRequested(j *job) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	switch j.request {
	case requestPause:
		j.out.Status = outcome.StatusPaused
	case requestCancel:
		j.task.close()
		j.task = nil
		j.out.Status = j.stoppedStatus(outcome.StatusCancelled)
		c.autoPromoteLocked()
	default:
		return false
	}
	j.request = requestNone
	c.wake.Broadcast()
	return true
}

func (c *Cascade) failLocked(j *job, err error) {
	c.deps.Logger.Error("scheduler: outcome failed", "outcome", j.out.ID, "tier", int(j.goal), "err", err)
	j.task.close()
	j.task = nil
	j.out.Status, j.out.Message = j.stoppedStatus(outcome.StatusFailed), err.Error()
}

func (c *Cascade) completeLocked(j *job) {
	j.task.close()
	j.task = nil
	j.out.Checkpoints, j.out.Tier, j.out.Status = j.result, j.result[len(j.result)-1].Tier, outcome.StatusDone
	j.refined = j.goal == outcome.TierFine
	j.out.Progress, j.out.Phase, j.out.Message = 1, "", j.message
	if j.newPath != nil {
		j.path, j.newPath = j.newPath, nil
	}
	j.result, j.message = nil, ""
	c.deps.Logger.Info("scheduler: outcome complete", "outcome", j.out.ID, "tier", int(j.goal), "sharedSteps", j.sharedSteps)
}

// autoPromoteLocked sends the best compromises to the fine tier when the sweep is over.
func (c *Cascade) autoPromoteLocked() {
	if c.promoted || c.countLocked(outcome.TierCoarse, outcome.StatusQueued, outcome.StatusRunning, outcome.StatusPaused) > 0 {
		return
	}
	c.promoted = true
	all := make([]outcome.Outcome, len(c.jobs))
	for i, j := range c.jobs {
		all[i] = j.out
	}
	front := outcome.ParetoFront(all)
	for _, j := range c.jobs {
		if slices.Contains(front[:min(len(front), c.cfg.AutoPromote)], j.out.ID) && j.goal == outcome.TierCoarse {
			c.promoteLocked(j)
		}
	}
}
