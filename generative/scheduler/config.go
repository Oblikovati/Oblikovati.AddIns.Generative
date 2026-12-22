// SPDX-License-Identifier: Apache-2.0

// Package scheduler runs the study matrix of candidate materials and manufacturing methods
// on one local device: a coarse sweep over all outcomes, then a fine pass over the best
// ones and over the outcomes that the user selects (#16).
package scheduler

import (
	"io"
	"log/slog"

	"oblikovati.org/generative/generative/solver"
)

// Config sets the size of the two tiers.
type Config struct {
	CoarseAxisCells int // Tier-1 cells along the longest axis
	FineAxisCells   int // Tier-2 cells along the longest axis
	MaxFineElements int // limits the Tier-2 band; the pitch grows to respect it
	CoarseSteps     int
	FineSteps       int
	PolishSteps     int
	// Workers is the number of outcomes in progress at the same time. The device executes
	// one batch at a time, but each solve also prepares its multigrid levels on the host.
	Workers int
	// AutoPromote is the number of Pareto outcomes that continue to Tier 2 on their own.
	AutoPromote int
}

// DefaultConfig returns the 96-cell sweep with a 256-cell second tier.
//
//	cfg := scheduler.DefaultConfig()
func DefaultConfig() Config {
	return Config{
		CoarseAxisCells: 96, FineAxisCells: 256, MaxFineElements: 1_500_000,
		CoarseSteps: 30, FineSteps: 8, PolishSteps: 10, Workers: 4, AutoPromote: 2,
	}
}

// Deps are the services that the scheduler uses. Notify is called on a worker goroutine
// after each change; it must return quickly and must not call the scheduler.
type Deps struct {
	Backend solver.Backend
	Logger  *slog.Logger
	Notify  func()
}

func (d Deps) withDefaults() Deps {
	if d.Logger == nil {
		d.Logger = slog.New(slog.NewJSONHandler(io.Discard, nil))
	}
	if d.Notify == nil {
		d.Notify = func() {}
	}
	return d
}
