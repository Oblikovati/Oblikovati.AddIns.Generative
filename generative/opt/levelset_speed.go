// SPDX-License-Identifier: Apache-2.0

package opt

import (
	"math"

	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/solver/cpu"
)

const (
	// guardStart is the fraction of the allowable stress at which the surface starts to
	// grow outward, before the limit is reached.
	guardStart = 0.8
	// guardSpeed (cells per step) exceeds the largest retreat that curvature smoothing
	// causes in one step, so a highly stressed member cannot be smoothed away.
	guardSpeed = 0.5
)

// shapeDrive collects the element fields that move the surface.
type shapeDrive struct {
	energy      []float64 // strain-energy density relative to its mean, summed over cases
	utilization []float64 // largest stress / allowable stress over the cases
}

// evaluate solves all load cases on the cut-cell volume fractions and returns the shape
// speed in cells (positive adds material) with the log entry of the step.
func (r *levelSetRun) evaluate(phi []float64, step int) ([]float64, LevelSetStep, error) {
	frac := r.elementFractions(phi)
	entry := LevelSetStep{Step: step, Roughness: r.curv.Roughness(phi), VolFrac: sumValues(frac) / float64(len(frac))}
	drive := shapeDrive{energy: make([]float64, len(frac)), utilization: make([]float64, len(frac))}
	for _, alc := range r.cases {
		peak, err := r.accumulateCaseDrive(alc, frac, drive)
		if err != nil {
			return nil, entry, err
		}
		entry.MaxStressMPa = max(entry.MaxStressMPa, peak)
	}
	return r.speedFromDrive(phi, frac, drive), entry, nil
}

// accumulateCaseDrive adds the strain-energy density of one load case, which is the shape
// derivative of compliance, and records the stress utilization.
func (r *levelSetRun) accumulateCaseDrive(alc *bc.AssembledLoadCase, frac []float64, drive shapeDrive) (float64, error) {
	u, err := r.solveCutCells(alc, frac)
	if err != nil {
		return 0, err
	}
	phys, elems := r.cfg.Physics, r.grid.Levels[0].ElemNodes
	stress := EvalPNormStressCPU(elems, len(u), r.s0, frac, u, phys.StressPNorm, max(phys.YoungsMPa*1e-9, 1e-9))
	energy := make([]float64, len(frac))
	for e, corners := range elems {
		energy[e] = cpu.ElementStrainEnergy(&r.k0, corners, u)
	}
	mean, allowable := max(weightedMean(energy, frac), 1e-30), r.allowableStress()
	for e := range energy {
		drive.energy[e] += energy[e] / mean
		drive.utilization[e] = max(drive.utilization[e], stress.ElemStressMPa[e]/allowable)
	}
	return stress.MaxStressMPa, nil
}

func (r *levelSetRun) solveCutCells(alc *bc.AssembledLoadCase, frac []float64) ([]float64, error) {
	phys := r.cfg.Physics
	moduli := make([]float64, len(frac))
	for e, f := range frac {
		moduli[e], _ = cpu.ModifiedSIMPModulus(f, phys.YoungsMPa, phys.YoungsMPa*phys.EminRatio, 1)
	}
	u, _, err := phys.ElasticSolver(r.grid, r.k0, moduli, alc.Constraints, alc.TotalForces(r.grid, frac), phys.Solve)
	return u, err
}

// allowableStress returns +Inf when the study has no stress limit.
func (r *levelSetRun) allowableStress() float64 {
	if r.cfg.Physics.YieldMPa <= 0 || r.cfg.Physics.SafetyFactor <= 0 {
		return math.Inf(1)
	}
	return r.cfg.Physics.YieldMPa / r.cfg.Physics.SafetyFactor
}

func weightedMean(v, w []float64) float64 {
	var sum, total float64
	for i, x := range v {
		sum += w[i] * x
		total += w[i]
	}
	return sum / max(total, 1e-30)
}

// speedFromDrive combines the compliance speed, whose interface mean is zero, with the
// stress guard. Both act only near the surface.
func (r *levelSetRun) speedFromDrive(phi, frac []float64, drive shapeDrive) []float64 {
	logEnergy, near := r.extendedLogEnergy(phi, frac, drive.energy)
	guard := r.stressGuard(drive.utilization)
	mean := weightedMean(logEnergy, near)
	speed := make([]float64, len(phi))
	for i := range speed {
		speed[i] = (r.cfg.MaxSpeed*math.Tanh(logEnergy[i]-mean) + guardSpeed*guard[i]) * min(near[i]*interfaceWidth, 1)
	}
	return speed
}

// extendedLogEnergy averages the energy over the material near each cell, so it is smooth
// and extends into the void side. The logarithm limits the influence of load points.
func (r *levelSetRun) extendedLogEnergy(phi, frac, energy []float64) ([]float64, []float64) {
	moment, weight := r.lat.Scatter(energy, 0), r.lat.Scatter(frac, 0)
	for i := range moment {
		moment[i] *= weight[i]
	}
	for range r.cfg.MeanPasses {
		moment, weight = boxAverage(r.lat, moment), boxAverage(r.lat, weight)
	}
	out, near := make([]float64, len(phi)), make([]float64, len(phi))
	for i := range out {
		if weight[i] > 1e-9 {
			near[i] = max(1-math.Abs(phi[i])/interfaceWidth, 0)
			out[i] = math.Log(max(moment[i]/weight[i], 1e-3))
		}
	}
	return out, near
}

// stressGuard ramps from 0 at guardStart to 1 at the limit. The maximum over the adjacent
// cells reaches the surface from the stressed material, one averaging pass smooths it.
func (r *levelSetRun) stressGuard(utilization []float64) []float64 {
	guard := r.lat.Scatter(utilization, 0)
	for i, x := range guard {
		guard[i] = min(max((x-guardStart)/(1-guardStart), 0), 1)
	}
	for d := range 3 {
		wide := make([]float64, len(guard))
		for i := range guard {
			wide[i] = max(guard[i], guard[r.lat.Neighbor(i, d, -1)], guard[r.lat.Neighbor(i, d, 1)])
		}
		guard = wide
	}
	return boxAverage(r.lat, guard)
}
