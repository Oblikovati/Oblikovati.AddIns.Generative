// SPDX-License-Identifier: Apache-2.0

package mfg

import (
	"fmt"
	"math"

	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/voxel"
)

const (
	// probeRatio is the probe-ball radius over the maximum wall thickness.
	probeRatio = 0.75
	// thicknessNorm aggregates the ball fractions of all elements.
	thicknessNorm = 24.0
)

// MaxThicknessLimit is a constraint for the MMA loop: thick sections of a casting cool
// slowly and become porous. In a ball of radius 0.75 t_max around any element, the
// designed material may not fill more than a wall of thickness t_max does (#15).
type MaxThicknessLimit struct {
	Lat     *voxel.DenseLattice
	Probe   [][3]int
	Allowed float64 // fraction of the probe ball
	// ProbeMean computes the ball mean; nil selects the CPU version.
	ProbeMean func(elem []float64) ([]float64, error)
}

var _ opt.ConstraintSource = (*MaxThicknessLimit)(nil)

// NewMaxThicknessLimit builds the limit for walls up to maxThicknessMM.
//
//	limit, err := mfg.NewMaxThicknessLimit(grid, 6)
//	cfg.ExtraConstraints = append(cfg.ExtraConstraints, limit)
func NewMaxThicknessLimit(grid *voxel.BrickGrid, maxThicknessMM float64) (*MaxThicknessLimit, error) {
	if grid == nil || maxThicknessMM < 2*grid.PitchMM {
		return nil, fmt.Errorf("mfg: NewMaxThicknessLimit got grid=%v, thickness=%g mm (expected a grid and >= 2 voxels)", grid != nil, maxThicknessMM)
	}
	lat, err := voxel.BuildDenseLattice(grid, 0)
	if err != nil {
		return nil, err
	}
	walls := int(math.Round(maxThicknessMM / grid.PitchMM))
	probe := ballStencil(int(math.Ceil(probeRatio * float64(walls))))
	inWall := probe.filter(func(o [3]int) bool { return o[2] >= -(walls/2) && o[2] < walls-walls/2 })
	return &MaxThicknessLimit{Lat: lat, Probe: probe, Allowed: float64(len(inWall)) / float64(len(probe))}, nil
}

// Count declares one constraint, independent of the number of load cases.
//
//	n := limit.Count(3) // 1
func (l *MaxThicknessLimit) Count(int) int { return 1 }

// Evaluate returns g = max(fraction)/allowed - 1 and its gradient.
//
//	batch, err := limit.Evaluate(state)
func (l *MaxThicknessLimit) Evaluate(st opt.ConstraintState) (opt.ConstraintBatch, error) {
	if len(st.RhoPhys) != len(l.Lat.CellOf) {
		return opt.ConstraintBatch{}, fmt.Errorf("mfg: MaxThicknessLimit got %d densities (expected %d elements)", len(st.RhoPhys), len(l.Lat.CellOf))
	}
	frac, err := l.Fractions(st.RhoPhys)
	if err != nil {
		return opt.ConstraintBatch{}, err
	}
	value, slope := l.aggregate(frac)
	grad, err := l.Fractions(slope) // the mean is symmetric, so it is its own adjoint
	return opt.ConstraintBatch{Values: []float64{value}, Gradients: [][]float64{grad}}, err
}

// aggregate uses a p-norm whose scale is corrected to the true maximum. The correction is
// held fixed in the gradient, as for the stress constraint (#11). It returns the value and
// the derivative with respect to each fraction.
func (l *MaxThicknessLimit) aggregate(frac []float64) (float64, []float64) {
	peak, sum := 1e-12, 0.0
	for _, f := range frac {
		peak = max(peak, f)
	}
	for _, f := range frac {
		sum += math.Pow(f/peak, thicknessNorm)
	}
	slope := make([]float64, len(frac))
	for e, f := range frac {
		slope[e] = math.Pow(f/peak, thicknessNorm-1) / sum / l.Allowed
	}
	return peak/l.Allowed - 1, slope
}

// Fractions returns, per element, the part of the probe ball that designed material fills.
//
//	frac, err := limit.Fractions(rho)
func (l *MaxThicknessLimit) Fractions(rho []float64) ([]float64, error) {
	if l.ProbeMean != nil {
		return l.ProbeMean(rho)
	}
	return l.probeMean(rho), nil
}

// probeMean is the CPU ball mean. Preserve elements neither count as
// material nor get a limit, because the user prescribed their thickness.
func (l *MaxThicknessLimit) probeMean(elem []float64) []float64 {
	cells := l.Lat.Scatter(elem, 0)
	pinPreserve(l.Lat, cells, 0)
	out := make([]float64, len(elem))
	for e, c := range l.Lat.CellOf {
		if l.Lat.Flags[c] == voxel.FlagPreserve {
			continue
		}
		at := l.Lat.Coord(int(c))
		for _, o := range l.Probe {
			out[e] += valueOrAir(cells, offsetCell(l.Lat, at, o))
		}
		out[e] /= float64(len(l.Probe))
	}
	return out
}
