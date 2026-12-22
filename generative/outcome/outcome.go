// SPDX-License-Identifier: Apache-2.0

// Package outcome holds the results of a generative study: metrics, checkpoints, surface
// fields, filters, and the Pareto front (#16, #17, #18). It does not know the scheduler or
// the user interface.
package outcome

import (
	"fmt"

	"oblikovati.org/generative/generative/cost"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/preview"
	"oblikovati.org/generative/generative/voxel"
)

// CheckpointCount is the number of selectable designs per outcome.
const CheckpointCount = 4

// Status is the state of an outcome in the job queue.
type Status string

const (
	// StatusQueued waits for a worker.
	StatusQueued Status = "queued"
	// StatusRunning is on a worker.
	StatusRunning Status = "running"
	// StatusPaused keeps its solver state until it is resumed.
	StatusPaused Status = "paused"
	// StatusDone has a result for its tier.
	StatusDone Status = "done"
	// StatusFailed stopped with an error.
	StatusFailed Status = "failed"
	// StatusCancelled was stopped by the user.
	StatusCancelled Status = "cancelled"
)

// Active reports whether the outcome can still change without a new request.
//
//	if o.Status.Active() { ... }
func (s Status) Active() bool { return s == StatusQueued || s == StatusRunning || s == StatusPaused }

// Tier is the resolution level of a result.
type Tier int

const (
	// TierCoarse is the fast sweep over all outcomes.
	TierCoarse Tier = 1
	// TierFine is the refined grid with the level-set boundary.
	TierFine Tier = 2
)

// Label returns the convergence text of the outcome table.
//
//	text := outcome.TierFine.Label() // "Hi-Res Tier-2"
func (t Tier) Label() string {
	if t == TierFine {
		return "Hi-Res Tier-2"
	}
	return "Coarse Tier-1"
}

// Metrics are the engineering results of one design. ModalHz and BucklingFactor are zero
// when they were not evaluated.
type Metrics struct {
	MassKg            float64
	VolumeCM3         float64
	MinSafetyFactor   float64
	MaxStressMPa      float64
	MaxDisplacementMM float64
	ModalHz           float64
	BucklingFactor    float64
	Cost              cost.Estimate
	CostIndex         float64 // 100 = the cheapest result of the study
}

// Checkpoint is one selectable design of an outcome, from thick and stiff to light.
type Checkpoint struct {
	Step      int
	VolFrac   float64
	Metrics   Metrics
	LimitsMet bool
	Broken    bool // no solid material connects a load to a support; LimitsMet is false then
	Tier      Tier
	Surface   preview.Mesh // for display, with one vertex per cell
	Fields    SurfaceFields
	// Design and Level are the input of "Design from Outcome": the density of every cell, and
	// the density at the surface.
	Design *voxel.DesignSnapshot
	Level  float64
}

// Outcome is one material and manufacturing method of the study matrix.
type Outcome struct {
	ID          string
	StudyID     string
	Number      int
	Material    model.MaterialCandidate
	Spec        model.ManufacturingSpec
	Tier        Tier // tier of the current result, or of the first job
	Status      Status
	Phase       string  // what the worker does now
	Progress    float64 // 0..1 of the current tier
	Message     string  // error or remark for the user
	Checkpoints []Checkpoint
}

// Name returns the display name.
//
//	title := o.Name() // "Outcome 3: Aluminum 6061-T6, Milling"
func (o Outcome) Name() string {
	return fmt.Sprintf("Outcome %d: %s, %s", o.Number, o.Material.Name, o.Spec.Method.Label())
}

// Final returns the converged design, or nil before the first result.
//
//	if cp := o.Final(); cp != nil { ... }
func (o Outcome) Final() *Checkpoint {
	if len(o.Checkpoints) == 0 {
		return nil
	}
	return &o.Checkpoints[len(o.Checkpoints)-1]
}

// IndexCosts sets CostIndex of every checkpoint relative to the cheapest final design.
//
//	outcome.IndexCosts(outcomes)
func IndexCosts(all []Outcome) {
	cheapest := 0.0
	for _, o := range all {
		if cp := o.Final(); cp != nil && cp.Metrics.Cost.TotalUSD > 0 && (cheapest == 0 || cp.Metrics.Cost.TotalUSD < cheapest) {
			cheapest = cp.Metrics.Cost.TotalUSD
		}
	}
	if cheapest == 0 {
		return
	}
	for _, o := range all {
		for i := range o.Checkpoints {
			m := &o.Checkpoints[i].Metrics
			m.CostIndex = 100 * m.Cost.TotalUSD / cheapest
		}
	}
}
