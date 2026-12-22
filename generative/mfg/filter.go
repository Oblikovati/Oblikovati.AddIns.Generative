// SPDX-License-Identifier: Apache-2.0

// Package mfg holds the differentiable manufacturing filters (#14, #15). Each filter maps
// element densities to densities that the selected process can make, and pulls gradients
// back exactly. The float64 code here is the reference for the Vulkan shaders.
package mfg

import (
	"fmt"
	"math"
	"math/rand"
)

// Stage is one differentiable map between element density fields. Backward uses the
// linearization of the latest Forward call.
type Stage interface {
	Forward(in []float64, beta float64) ([]float64, error)
	Backward(grad []float64) ([]float64, error)
}

// Projector chains stages. It satisfies opt.DensityProjector, so the MMA loop optimizes
// the manufacturable density directly.
type Projector struct {
	Stages []Stage
	frozen []bool
}

// NewProjector applies stages in order; gradients of frozen Preserve elements are zero.
//
//	cfg.Projector = mfg.NewProjector(cpu.ActivePreserveFlags(grid), lengthScale, additive)
func NewProjector(frozen []bool, stages ...Stage) *Projector {
	return &Projector{Stages: stages, frozen: frozen}
}

// Forward returns the manufacturable density of a design. The threshold of each stage is
// part of the length-scale control, so eta is not used.
//
//	_, rho, err := projector.Forward(design, beta, 0.5)
func (p *Projector) Forward(design []float64, beta, _ float64) ([]float64, []float64, error) {
	if len(design) != len(p.frozen) {
		return nil, nil, fmt.Errorf("mfg: Projector.Forward got %d design values (expected %d elements)", len(design), len(p.frozen))
	}
	rho := design
	for i, s := range p.Stages {
		next, err := s.Forward(rho, beta)
		if err != nil {
			return nil, nil, fmt.Errorf("mfg: stage %d forward: %w", i, err)
		}
		rho = next
	}
	return rho, rho, nil
}

// Backward pulls dJ/d(density) back to the design variables.
//
//	dJdx, err := projector.Backward(dJdRho, beta, 0.5)
func (p *Projector) Backward(grad []float64, _, _ float64) ([]float64, error) {
	for i := len(p.Stages) - 1; i >= 0; i-- {
		next, err := p.Stages[i].Backward(grad)
		if err != nil {
			return nil, fmt.Errorf("mfg: stage %d backward: %w", i, err)
		}
		grad = next
	}
	out := append([]float64(nil), grad...)
	for i, f := range p.frozen {
		if f {
			out[i] = 0
		}
	}
	return out, nil
}

// CheckDerivative compares the adjoint of stage with central differences along random
// directions and returns the largest relative error. The objective is a random linear
// function of the output.
//
//	relErr, err := mfg.CheckDerivative(stage, density, 4, 8, rand.New(rand.NewSource(1)))
func CheckDerivative(stage Stage, in []float64, beta float64, directions int, rng *rand.Rand) (float64, error) {
	weights := randomSigned(len(in), rng)
	worst := 0.0
	for range directions {
		dir := randomSigned(len(in), rng)
		fd, err := directionalDifference(stage, in, dir, weights, beta)
		if err != nil {
			return 0, err
		}
		if _, err = stage.Forward(in, beta); err != nil {
			return 0, err
		}
		grad, err := stage.Backward(weights)
		if err != nil {
			return 0, err
		}
		exact := dot(grad, dir)
		worst = max(worst, math.Abs(fd-exact)/max(math.Abs(exact), 1e-12))
	}
	return worst, nil
}

// directionalDifference uses the fourth-order stencil: the soft minima and maxima have a
// large curvature, which makes a second-order difference inaccurate.
func directionalDifference(stage Stage, in, dir, weights []float64, beta float64) (float64, error) {
	const h = 1e-6
	var sum float64
	for _, s := range [4][2]float64{{-2, 1.0 / 12}, {-1, -8.0 / 12}, {1, 8.0 / 12}, {2, -1.0 / 12}} {
		moved := make([]float64, len(in))
		for i, v := range in {
			moved[i] = v + s[0]*h*dir[i]
		}
		out, err := stage.Forward(moved, beta)
		if err != nil {
			return 0, err
		}
		sum += s[1] * dot(out, weights)
	}
	return sum / h, nil
}

func randomSigned(n int, rng *rand.Rand) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = 2*rng.Float64() - 1
	}
	return out
}

func dot(a, b []float64) float64 {
	var sum float64
	for i, x := range a {
		sum += x * b[i]
	}
	return sum
}
