// SPDX-License-Identifier: Apache-2.0

package scheduler

import (
	"math"
	"slices"

	"oblikovati.org/generative/generative/cost"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/outcome"
	"oblikovati.org/generative/generative/preview"
)

const (
	// solidIso is the surface level of a design with clear boundaries.
	solidIso = 0.45
	// thinnestIso limits how much gray material the surface can include.
	thinnestIso = 0.15
)

// volumeMatchingIso returns the level at which the enclosed cells have the same volume as
// the material of the design. An early checkpoint has much intermediate density; at a
// fixed level it would look, and cost, much lighter than its mass.
func volumeMatchingIso(rho []float64) float64 {
	sorted, total := slices.Clone(rho), 0.0
	slices.Sort(sorted)
	for _, x := range rho {
		total += x
	}
	k := len(sorted) - int(math.Round(total))
	return min(max(sorted[min(max(k, 0), len(sorted)-1)], thinnestIso), solidIso)
}

// limitRemark tells the user that the displayed design is not acceptable.
func limitRemark(cp outcome.Checkpoint) string {
	if cp.LimitsMet {
		return ""
	}
	return "The design misses a limit of the study. Use a stronger material, a larger design space, or a lower load."
}

// design is a density field that becomes a checkpoint.
type design struct {
	log  opt.StepLog // step number and stability results of the run
	rho  []float64
	tier outcome.Tier
}

// evaluateCheckpoint solves the load cases with the material of the outcome, and derives
// the surface, the surface fields, the cost, and the metrics.
func evaluateCheckpoint(d *domain, cfg opt.OptimizeConfig, spec model.ManufacturingSpec, mat model.MaterialCandidate, from design) (outcome.Checkpoint, error) {
	res, err := analyze(d, cfg, mat, from.rho)
	if err != nil {
		return outcome.Checkpoint{}, err
	}
	cp := outcome.Checkpoint{Step: from.log.Step, VolFrac: res.Log.VolFrac, Tier: from.tier}
	surface := preview.SurfaceOfDensity(d.grid, from.rho, volumeMatchingIso(from.rho))
	cp.Surface = preview.WeldCells(surface, d.grid.OriginMM, d.grid.PitchMM)
	if cp.Fields, err = outcome.ProjectFields(d.grid, from.rho, res, cp.Surface); err != nil {
		return cp, err
	}
	obj := d.problem.Study.Objective
	cp.LimitsMet = res.LimitsMet && meetsLimit(from.log.MinModalHz, obj.MinModalHz) && meetsLimit(from.log.MinBucklingFactor, obj.MinBucklingFactor)
	cp.Metrics = metricsOf(res.Log, from.log, mat)
	cp.Metrics.Cost, err = cost.EstimatePart(surface, spec, mat, d.problem.Study.EffectiveCostRates())
	return cp, err
}

// analyze uses a tighter residual than the optimizer, because the user sees these numbers.
func analyze(d *domain, cfg opt.OptimizeConfig, mat model.MaterialCandidate, rho []float64) (*opt.DesignAnalysis, error) {
	cases, err := d.casesFor(mat)
	if err != nil {
		return nil, err
	}
	cfg.Solve.Tol = resultTol
	return opt.AnalyzeDesign(d.grid, cases, rho, cfg)
}

// meetsLimit accepts the same 1 percent excess as the optimizer.
func meetsLimit(value, limit float64) bool { return limit <= 0 || value >= 0.99*limit }

func metricsOf(res, run opt.StepLog, mat model.MaterialCandidate) outcome.Metrics {
	const cm3PerM3 = 1e6
	return outcome.Metrics{
		MassKg: res.MassKg, VolumeCM3: res.MassKg / mat.DensityKgM3 * cm3PerM3,
		MinSafetyFactor: res.MinSafetyFactor, MaxStressMPa: res.MaxStressMPa, MaxDisplacementMM: res.MaxDisplacementMM,
		ModalHz: finite(run.MinModalHz), BucklingFactor: finite(run.MinBucklingFactor),
	}
}

// finite maps "no mode can occur" to "not evaluated", because a plot has no place for it.
func finite(v float64) float64 {
	if math.IsInf(v, 0) || math.IsNaN(v) {
		return 0
	}
	return v
}
