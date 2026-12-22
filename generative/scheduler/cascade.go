// SPDX-License-Identifier: Apache-2.0

package scheduler

import (
	"fmt"
	"slices"
	"sync"

	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
)

// request is what the user wants a running job to do at its next step.
type request int

const (
	requestNone request = iota
	requestPause
	requestCancel
)

// job is one outcome in the queue. The mutex of the Cascade guards all fields except
// newPath, result, message, and sharedSteps, which belong to the worker while it runs.
type job struct {
	out     outcome.Outcome
	goal    outcome.Tier // tier that the current or next task computes
	request request
	refined bool  // the fine tier ended, also when it did not improve the design
	task    *task // kept while the job is paused

	path        *trajectory // published under the lock when the coarse tier is done
	newPath     *trajectory
	result      []outcome.Checkpoint
	message     string
	sharedSteps int
}

// Cascade is the background queue. All methods return immediately, except Close.
type Cascade struct {
	cfg  Config
	deps Deps

	mu       sync.Mutex
	wake     *sync.Cond
	ws       *workspace
	jobs     []*job
	promoted bool // the automatic promotion of this study is done
	closed   bool
	workers  sync.WaitGroup
}

// New starts the workers. The caller must call Close.
//
//	queue := scheduler.New(scheduler.DefaultConfig(), scheduler.Deps{Backend: backend, Notify: refresh})
func New(cfg Config, deps Deps) *Cascade {
	c := &Cascade{cfg: cfg, deps: deps.withDefaults()}
	c.wake = sync.NewCond(&c.mu)
	for range max(cfg.Workers, 1) {
		c.workers.Add(1)
		go c.work()
	}
	return c
}

// Start replaces the current study by the matrix of its materials and enabled methods.
//
//	err := queue.Start(scheduler.Problem{Study: study, Meshes: meshes})
func (c *Cascade) Start(p Problem) error {
	if err := p.Validate(); err != nil {
		return err
	}
	p.Study = p.Study.Snapshot()
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return fmt.Errorf("scheduler: Start(%q) after Close (expected an open queue)", p.Study.ID)
	}
	c.cancelAllLocked()
	c.ws = &workspace{problem: p, cfg: c.cfg, backend: c.deps.Backend}
	c.jobs, c.promoted = buildMatrix(p.Study), false
	c.wake.Broadcast()
	return nil
}

func buildMatrix(st *model.Study) []*job {
	var jobs []*job
	for _, spec := range st.EnabledMethods() {
		for _, mat := range st.Materials {
			n := len(jobs) + 1
			jobs = append(jobs, &job{goal: outcome.TierCoarse, out: outcome.Outcome{
				ID: fmt.Sprintf("OUT_%d", n), StudyID: st.ID, Number: n, Material: mat, Spec: spec,
				Tier: outcome.TierCoarse, Status: outcome.StatusQueued,
			}})
		}
	}
	return jobs
}

// Outcomes returns the current state in study order. The checkpoints share their meshes
// with the queue; do not change them.
//
//	for _, o := range queue.Outcomes() { ... }
func (c *Cascade) Outcomes() []outcome.Outcome {
	c.mu.Lock()
	out := make([]outcome.Outcome, len(c.jobs))
	for i, j := range c.jobs {
		out[i] = j.out
		out[i].Checkpoints = slices.Clone(j.out.Checkpoints)
	}
	c.mu.Unlock()
	outcome.IndexCosts(out)
	return out
}

// Pause stops an outcome at its next step and keeps the solver state.
//
//	err := queue.Pause("OUT_3")
func (c *Cascade) Pause(id string) error {
	return c.control(id, func(j *job) error {
		switch j.out.Status {
		case outcome.StatusQueued:
			j.out.Status = outcome.StatusPaused
		case outcome.StatusRunning:
			j.request = requestPause
		default:
			return fmt.Errorf("scheduler: cannot pause %s in state %s (expected queued or running)", id, j.out.Status)
		}
		return nil
	})
}

// Resume continues a paused outcome from the step where it stopped.
//
//	err := queue.Resume("OUT_3")
func (c *Cascade) Resume(id string) error {
	return c.control(id, func(j *job) error {
		if j.out.Status == outcome.StatusRunning && j.request == requestPause {
			j.request = requestNone
			return nil
		}
		if j.out.Status != outcome.StatusPaused {
			return fmt.Errorf("scheduler: cannot resume %s in state %s (expected paused)", id, j.out.Status)
		}
		j.out.Status = outcome.StatusQueued
		return nil
	})
}

// Cancel stops an outcome. A result of an earlier tier stays available.
//
//	err := queue.Cancel("OUT_3")
func (c *Cascade) Cancel(id string) error {
	return c.control(id, func(j *job) error {
		if !j.out.Status.Active() {
			return fmt.Errorf("scheduler: cannot cancel %s in state %s (expected queued, running, or paused)", id, j.out.Status)
		}
		c.cancelLocked(j)
		return nil
	})
}

// CancelAll stops all outcomes.
//
//	queue.CancelAll()
func (c *Cascade) CancelAll() {
	c.mu.Lock()
	c.cancelAllLocked()
	c.mu.Unlock()
	c.deps.Notify()
}

// Clear stops all outcomes and removes them.
//
//	queue.Clear()
func (c *Cascade) Clear() {
	c.mu.Lock()
	c.cancelAllLocked()
	c.jobs = nil
	c.mu.Unlock()
	c.deps.Notify()
}

// Promote queues the fine tier of an outcome with a coarse result. It does nothing when
// the fine tier is requested or complete.
//
//	err := queue.Promote("OUT_3")
func (c *Cascade) Promote(id string) error {
	return c.control(id, func(j *job) error {
		if j.refined || j.goal == outcome.TierFine && j.out.Status.Active() {
			return nil
		}
		if j.path == nil || j.out.Status.Active() {
			return fmt.Errorf("scheduler: cannot promote %s in state %s (expected a coarse result)", id, j.out.Status)
		}
		c.promoteLocked(j)
		return nil
	})
}

func (c *Cascade) promoteLocked(j *job) {
	j.goal, j.out.Status, j.out.Progress, j.out.Message = outcome.TierFine, outcome.StatusQueued, 0, ""
}

func (c *Cascade) control(id string, apply func(j *job) error) error {
	c.mu.Lock()
	i := slices.IndexFunc(c.jobs, func(j *job) bool { return j.out.ID == id })
	if i < 0 {
		c.mu.Unlock()
		return fmt.Errorf("scheduler: unknown outcome %q (expected OUT_1..OUT_%d)", id, len(c.jobs))
	}
	err := apply(c.jobs[i])
	c.autoPromoteLocked() // a cancelled outcome can be the last one of the sweep
	c.wake.Broadcast()
	c.mu.Unlock()
	c.deps.Notify()
	return err
}

func (c *Cascade) cancelAllLocked() {
	c.promoted = true // the user stopped the study, so nothing continues on its own
	for _, j := range c.jobs {
		if j.out.Status.Active() {
			c.cancelLocked(j)
		}
	}
}

func (c *Cascade) cancelLocked(j *job) {
	if j.out.Status == outcome.StatusRunning {
		j.request = requestCancel
		return
	}
	j.task.close()
	j.task = nil
	j.out.Status = j.stoppedStatus(outcome.StatusCancelled)
}

// stoppedStatus keeps an outcome usable when only its fine tier was stopped.
func (j *job) stoppedStatus(without outcome.Status) outcome.Status {
	if len(j.out.Checkpoints) > 0 {
		return outcome.StatusDone
	}
	return without
}

// Close cancels all outcomes and waits for the workers, at most for one solver step.
//
//	queue.Close()
func (c *Cascade) Close() {
	c.mu.Lock()
	c.closed = true
	c.cancelAllLocked()
	c.wake.Broadcast()
	c.mu.Unlock()
	c.workers.Wait()
}
