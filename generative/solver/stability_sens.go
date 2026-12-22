// SPDX-License-Identifier: Apache-2.0

package solver

import (
	"math"

	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/solver/cpu"
)

// Count returns one constraint per load case and enabled limit.
//
//	n := limits.Count(len(cases))
func (s *StabilityConstraints) Count(nCases int) int {
	total := 0
	if s.cfg.MinModalHz > 0 {
		total += nCases
	}
	if s.cfg.MinBucklingFactor > 0 {
		total += nCases
	}
	return total
}

// Evaluate returns KS(limit * mu_i) - 1 <= 0 for every enabled limit and load case.
// The Kreisselmeier-Steinhauser function never underestimates the worst mode and is
// symmetric in the modes, so it stays differentiable when eigenvalues cross (#12).
//
//	batch, err := limits.Evaluate(state)
func (s *StabilityConstraints) Evaluate(st opt.ConstraintState) (opt.ConstraintBatch, error) {
	var batch opt.ConstraintBatch
	for l := range st.Cases {
		if err := s.appendModal(&batch, st, l); err != nil {
			return batch, err
		}
		if err := s.appendBuckling(&batch, st, l); err != nil {
			return batch, err
		}
	}
	return batch, nil
}

func (s *StabilityConstraints) appendModal(batch *opt.ConstraintBatch, st opt.ConstraintState, l int) error {
	if s.cfg.MinModalHz <= 0 {
		return nil
	}
	modes, err := s.solveModal(st, l)
	if err != nil {
		return err
	}
	omega := 2 * math.Pi * s.cfg.MinModalHz
	limit := omega * omega
	value, weights := kreisselmeierSteinhauser(modes.mu, limit, s.cfg.KSExponent)
	batch.Values = append(batch.Values, value-1)
	batch.Gradients = append(batch.Gradients, s.modalGradient(st, modes, scaledCopy(weights, limit)))
	batch.Metrics.MinModalHz = smallestMetric(batch.Metrics.MinModalHz, frequencyHz(modes.mu[0]))
	return nil
}

func (s *StabilityConstraints) appendBuckling(batch *opt.ConstraintBatch, st opt.ConstraintState, l int) error {
	if s.cfg.MinBucklingFactor <= 0 {
		return nil
	}
	modes, err := s.solveBuckling(st, l)
	if err != nil {
		return err
	}
	limit := s.cfg.MinBucklingFactor
	value, weights := kreisselmeierSteinhauser(modes.mu, limit, s.cfg.KSExponent)
	grad, err := s.bucklingGradient(st, l, modes, scaledCopy(weights, limit))
	if err != nil {
		return err
	}
	batch.Values = append(batch.Values, value-1)
	batch.Gradients = append(batch.Gradients, grad)
	batch.Metrics.MinBucklingFactor = smallestMetric(batch.Metrics.MinBucklingFactor, inversePositive(modes.mu[0]))
	return nil
}

func smallestMetric(prev, next float64) float64 {
	if prev == 0 {
		return next
	}
	return min(prev, next)
}

func kreisselmeierSteinhauser(mu []float64, limit, exponent float64) (float64, []float64) {
	peak := math.Inf(-1)
	for _, m := range mu {
		peak = max(peak, limit*m)
	}
	var sum float64
	weights := make([]float64, len(mu))
	for i, m := range mu {
		weights[i] = math.Exp(exponent * (limit*m - peak))
		sum += weights[i]
	}
	return peak + math.Log(sum)/exponent, scaledCopy(weights, 1/sum)
}

// modalGradient sums w_i dmu_i/drho_e with
// dmu/drho = (rho0 m'(rho) x^T M0 x - mu E'(rho) x^T K0 x) / eMax.
func (s *StabilityConstraints) modalGradient(st opt.ConstraintState, modes eigenModes, w []float64) []float64 {
	grad := stiffnessGradient(st, modes, w)
	density := s.cfg.DensityKgM3 * tonnePerMM3
	for e, corners := range st.Grid.Levels[0].ElemNodes {
		_, dm := massInterpolation(st.RhoPhys[e])
		for i, x := range modes.x {
			grad[e] += w[i] * density * dm * cpu.NodalQuadraticForm(&s.basis[cpu.BasisMass], corners, x) / modes.eMax
		}
	}
	return grad
}

func stiffnessGradient(st opt.ConstraintState, modes eigenModes, w []float64) []float64 {
	grad := make([]float64, len(st.RhoPhys))
	for e, corners := range st.Grid.Levels[0].ElemNodes {
		for i, x := range modes.x {
			grad[e] -= w[i] * modes.mu[i] * st.DEDPhys[e] * cpu.ElementStrainEnergy(&st.K0, corners, x) / modes.eMax
		}
	}
	return grad
}

// bucklingGradient adds two terms to the stiffness part: the explicit change of the
// element stress with density, and the change of the static stress field through u.
// One adjoint solve covers all modes, because the KS weights sum their loads.
func (s *StabilityConstraints) bucklingGradient(st opt.ConstraintState, l int, modes eigenModes, w []float64) ([]float64, error) {
	partial := stiffnessGradient(st, modes, w)
	if modes.x == nil {
		return partial, nil
	}
	rhs := make([]float64, len(st.Disps[l]))
	for e, corners := range st.Grid.Levels[0].ElemNodes {
		gamma := s.weightedModeCurvature(corners, modes, w)
		sig := opt.ElementVoigtStress(&st.S0, corners, st.Disps[l])
		g, dg := s.stressInterpolation(st.RhoPhys[e])
		for k := range gamma {
			partial[e] -= dg * sig[k] * gamma[k]
		}
		opt.ScatterStressTranspose(rhs, corners, &st.S0, gamma, g)
	}
	alc := st.Cases[l]
	lam, _, err := s.cfg.Elastic(st.Grid, st.K0, st.ModuliMPa, alc.Constraints, rhs, s.cfg.Solve)
	if err != nil {
		return nil, err
	}
	return opt.CompleteAdjointSensitivity(st.Grid.Levels[0].ElemNodes, st.K0, st.Disps[l], lam, st.DEDPhys, partial, alc.ElementGravityDerivative()), nil
}

// weightedModeCurvature returns sum_i w_i x_i^T H_k x_i / eMax for the six Voigt terms.
func (s *StabilityConstraints) weightedModeCurvature(corners [8]int32, modes eigenModes, w []float64) [6]float64 {
	var gamma [6]float64
	for k := range gamma {
		for i, x := range modes.x {
			gamma[k] += w[i] * cpu.NodalQuadraticForm(&s.basis[cpu.BasisStress+k], corners, x) / modes.eMax
		}
	}
	return gamma
}
