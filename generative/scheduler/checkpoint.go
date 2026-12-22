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
	"oblikovati.org/generative/generative/voxel"
)

const (
	// solidIso is the surface level of a design with clear boundaries.
	solidIso = 0.45
	// thinnestIso limits how much gray material the surface can include.
	thinnestIso = 0.15
	// levelStep is the accuracy of the search for a level that connects the load path.
	levelStep = 0.03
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

// surfaceLevel returns the level of the visible surface, and whether the shape connects the
// loads to the supports. Tier 1 stops at a moderate sharpness, so a member that carries load
// can have a density below the normal level. The surface must not hide it.
func surfaceLevel(d *domain, mat model.MaterialCandidate, rho []float64) (level float64, holds bool, err error) {
	cases, err := d.casesFor(mat)
	if err != nil {
		return 0, false, err
	}
	normal := volumeMatchingIso(rho)
	for level = normal; level > thinnestIso; level -= levelStep {
		if holds, err = loadPathHolds(d.grid, cases, rho, level); holds || err != nil {
			return level, holds, err
		}
	}
	return normal, false, nil
}

// limitRemark tells the user that the displayed design is not acceptable.
func limitRemark(cp outcome.Checkpoint) string {
	if cp.LimitsMet {
		return ""
	}
	if cp.Broken {
		return "The material does not connect all loads to the supports. Use a larger minimum thickness or a larger design space."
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
	level, holds, err := surfaceLevel(d, mat, from.rho)
	if err != nil {
		return cp, err
	}
	surface := preview.SurfaceOfDensity(d.grid, from.rho, level)
	if err := keepShape(&cp, d, res, from.rho, level, surface); err != nil {
		return cp, err
	}
	cp.Broken, cp.LimitsMet = !holds, holds && res.LimitsMet && stable(from.log, d.problem.Study.Objective)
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

func stable(run opt.StepLog, limits model.Objective) bool {
	return meetsLimit(run.MinModalHz, limits.MinModalHz) && meetsLimit(run.MinBucklingFactor, limits.MinBucklingFactor)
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

// keepShape stores the surface for the view, and the density for the CAD promotion (#22).
func keepShape(cp *outcome.Checkpoint, d *domain, res *opt.DesignAnalysis, rho []float64, level float64, surface preview.Mesh) (err error) {
	cp.Level = level
	if cp.Design, err = voxel.NewDesignSnapshot(d.grid, rho); err != nil {
		return err
	}
	cp.Surface = preview.WeldCells(surface, d.grid.OriginMM, d.grid.PitchMM)
	cp.Fields, err = outcome.ProjectFields(d.grid, rho, res, cp.Surface)
	return err
}
