// SPDX-License-Identifier: Apache-2.0

package opt

import (
	"fmt"
	"math"

	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

// LevelSetConfig controls the Stage-B boundary refinement (#13). Physics supplies the
// material, the limits, and the elasticity solver.
type LevelSetConfig struct {
	Physics    OptimizeConfig
	Steps      int
	MaxSpeed   float64 // largest shape-driven boundary motion per step, in cells
	Smoothing  float64 // curvature coefficient per sub-step, <= 1/6
	SubSteps   int     // curvature sub-steps between two elasticity solves
	MeanPasses int
	Kernel     func(lat *voxel.DenseLattice, curv *SurfaceCurvature) (LevelSetKernel, error)
}

// DefaultLevelSetConfig returns 18 Hamilton-Jacobi steps with the physics of the
// Stage-A run (#13).
//
//	cfg := opt.DefaultLevelSetConfig(optimizeCfg)
func DefaultLevelSetConfig(physics OptimizeConfig) LevelSetConfig {
	return LevelSetConfig{Physics: physics, Steps: 18, MaxSpeed: 0.1, Smoothing: 0.15, SubSteps: 6, MeanPasses: 6, Kernel: NewCPULevelSetKernel}
}

// LevelSetStep records one refinement step.
type LevelSetStep struct {
	Step         int
	Roughness    float64
	VolFrac      float64
	MaxStressMPa float64
}

// LevelSetResult holds the refined boundary. PhiMM is the signed distance in mm on
// Lattice (negative in material); VolumeFraction is the solid fraction per element.
// LimitsMet is false when no step kept the stress within 2 percent of its limit.
type LevelSetResult struct {
	Lattice          *voxel.DenseLattice
	PhiMM            []float64
	VolumeFraction   []float64
	InitialRoughness float64
	Final            LevelSetStep
	History          []LevelSetStep
	LimitsMet        bool
}

// limitTolerance is the permitted loss of safety factor during refinement (#13).
const limitTolerance = 0.02

type levelSetRun struct {
	cfg    LevelSetConfig
	grid   *voxel.BrickGrid
	cases  []*bc.AssembledLoadCase
	lat    *voxel.DenseLattice
	curv   *SurfaceCurvature
	kernel LevelSetKernel
	k0     cpu.Stiffness24
	s0     StressMatrix144
	target float64 // element count equivalent of the Stage-A material volume
}

// LevelSetRefiner advances the refinement one step per call, so that a scheduler can pause
// or cancel it between two elasticity solves (#16).
type LevelSetRefiner struct {
	run  *levelSetRun
	phi  []float64
	res  *LevelSetResult
	next int
}

// NewLevelSetRefiner builds the initial signed distance of a density design. The caller
// must call Close.
//
//	refiner, err := opt.NewLevelSetRefiner(grid, cases, rho, opt.DefaultLevelSetConfig(cfg))
func NewLevelSetRefiner(grid *voxel.BrickGrid, cases []*bc.AssembledLoadCase, rhoPhys []float64, cfg LevelSetConfig) (*LevelSetRefiner, error) {
	run, err := newLevelSetRun(grid, cases, rhoPhys, cfg)
	if err != nil {
		return nil, err
	}
	phi, err := run.initialDistance(rhoPhys)
	if err != nil {
		_ = run.kernel.Close()
		return nil, err
	}
	res := &LevelSetResult{Lattice: run.lat, InitialRoughness: run.curv.Roughness(phi)}
	return &LevelSetRefiner{run: run, phi: run.preserveVolume(phi), res: res}, nil
}

// Done reports whether all steps are complete.
//
//	for !refiner.Done() { ... }
func (r *LevelSetRefiner) Done() bool { return r.next > r.run.cfg.Steps }

// Step evaluates the current boundary and moves it once.
//
//	entry, err := refiner.Step()
func (r *LevelSetRefiner) Step() (LevelSetStep, error) {
	if r.Done() {
		return LevelSetStep{}, fmt.Errorf("opt: level-set step %d after the last step %d (expected Done() == false)", r.next, r.run.cfg.Steps)
	}
	speed, entry, err := r.run.evaluate(r.phi, r.next)
	if err != nil {
		return LevelSetStep{}, err
	}
	r.res.History = append(r.res.History, entry)
	r.run.keepBest(r.res, r.phi, entry)
	r.next++
	if !r.Done() {
		r.phi, err = r.run.advance(r.phi, speed)
	}
	return entry, err
}

// Result returns the best boundary of the steps so far.
//
//	res := refiner.Result()
func (r *LevelSetRefiner) Result() *LevelSetResult { return r.res }

// Close releases the kernel buffers.
//
//	err := refiner.Close()
func (r *LevelSetRefiner) Close() error { return r.run.kernel.Close() }

// RefineLevelSet replaces the 0.5 density contour of a converged Stage-A design by a
// smooth signed-distance boundary with the same volume (#13).
//
//	res, err := opt.RefineLevelSet(grid, cases, stageA.PhysicalRho, opt.DefaultLevelSetConfig(cfg))
func RefineLevelSet(grid *voxel.BrickGrid, cases []*bc.AssembledLoadCase, rhoPhys []float64, cfg LevelSetConfig) (*LevelSetResult, error) {
	refiner, err := NewLevelSetRefiner(grid, cases, rhoPhys, cfg)
	if err != nil {
		return nil, err
	}
	defer func() { _ = refiner.Close() }()
	for !refiner.Done() {
		if _, err := refiner.Step(); err != nil {
			return nil, err
		}
	}
	return refiner.Result(), nil
}

func newLevelSetRun(grid *voxel.BrickGrid, cases []*bc.AssembledLoadCase, rhoPhys []float64, cfg LevelSetConfig) (*levelSetRun, error) {
	if grid == nil || len(cases) == 0 || len(rhoPhys) != grid.ActiveElementCount() || cfg.Kernel == nil {
		return nil, fmt.Errorf("opt: RefineLevelSet got grid=%v cases=%d densities=%d kernel=%v (expected one density per element)", grid != nil, len(cases), len(rhoPhys), cfg.Kernel != nil)
	}
	cfg.Physics = normalizeOptimizeConfig(grid, cfg.Physics)
	run := &levelSetRun{cfg: cfg, grid: grid, cases: cases}
	for _, r := range rhoPhys {
		run.target += r
	}
	var err error
	if run.k0, run.s0, err = buildElasticAndStressKernels(cfg.Physics, grid.PitchMM); err != nil {
		return nil, err
	}
	if run.lat, err = voxel.BuildDenseLattice(grid, int(LevelSetBandCells)+1); err != nil {
		return nil, err
	}
	run.curv = NewSurfaceCurvature(run.lat, cfg.MeanPasses)
	run.kernel, err = cfg.Kernel(run.lat, run.curv)
	return run, err
}

func (r *levelSetRun) initialDistance(rhoPhys []float64) ([]float64, error) {
	implicit := r.lat.Scatter(rhoPhys, 0)
	for i, rho := range implicit {
		implicit[i] = 0.5 - rho
	}
	return r.kernel.Redistance(implicit)
}

func (r *levelSetRun) advance(phi, speed []float64) ([]float64, error) {
	sub := max(r.cfg.SubSteps, 1)
	params := AdvectParams{Dt: 1 / float64(sub), Smoothing: r.cfg.Smoothing}
	var err error
	for range sub {
		if phi, err = r.kernel.Advect(phi, speed, params); err != nil {
			return nil, err
		}
	}
	if phi, err = r.kernel.Redistance(phi); err != nil {
		return nil, err
	}
	return r.preserveVolume(phi), nil
}

// keepBest stores the smoothest design that meets the stress limit. While no design meets
// it, the design with the lowest stress is kept.
func (r *levelSetRun) keepBest(res *LevelSetResult, phi []float64, entry LevelSetStep) {
	ok := entry.MaxStressMPa <= r.stressCap()
	better := res.PhiMM == nil || (ok && !res.LimitsMet) ||
		(ok == res.LimitsMet && ok && entry.Roughness < res.Final.Roughness) ||
		(!ok && !res.LimitsMet && entry.MaxStressMPa < res.Final.MaxStressMPa)
	if !better {
		return
	}
	res.LimitsMet, res.Final = ok, entry
	res.PhiMM = scaleSliceCopy(phi, r.lat.PitchMM)
	res.VolumeFraction = r.elementFractions(phi)
}

func (r *levelSetRun) stressCap() float64 { return r.allowableStress() / (1 - limitTolerance) }

// elementFractions converts phi to the solid fraction of each element. The transition
// width is the projection of the unit cell on the surface normal, so an axis-aligned face
// on a cell face gives exactly 0 or 1.
func (r *levelSetRun) elementFractions(phi []float64) []float64 {
	out := make([]float64, len(r.lat.CellOf))
	voxel.ForEachChunk(len(out), func(lo, hi int) {
		for e := lo; e < hi; e++ {
			c := int(r.lat.CellOf[e])
			out[e] = solidFraction(phi[c], cellReach(r.lat, phi, c))
		}
	})
	return out
}

func cellReach(lat *voxel.DenseLattice, phi []float64, i int) float64 {
	var sum, normSq float64
	for d := range 3 {
		g := phi[lat.Neighbor(i, d, 1)] - phi[lat.Neighbor(i, d, -1)]
		sum += math.Abs(g)
		normSq += g * g
	}
	if normSq < 1e-12 {
		return 0.5
	}
	return 0.5 * sum / math.Sqrt(normSq)
}

func solidFraction(phi, reach float64) float64 {
	t := min(max(phi/reach, -1), 1)
	return 0.5 - 0.75*t + 0.25*t*t*t
}

// preserveVolume shifts the surface uniformly until the solid volume equals the Stage-A
// volume. The shift is the discrete Lagrange multiplier of the volume constraint.
func (r *levelSetRun) preserveVolume(phi []float64) []float64 {
	lo, hi := -1.0, 1.0
	var shifted []float64
	for range 40 {
		mid := 0.5 * (lo + hi)
		shifted = make([]float64, len(phi))
		for i, v := range phi {
			shifted[i] = v + mid
		}
		ClampLevelSet(r.lat, shifted)
		if sumValues(r.elementFractions(shifted)) > r.target {
			lo = mid
		} else {
			hi = mid
		}
	}
	return shifted
}

func sumValues(v []float64) float64 {
	var sum float64
	for _, x := range v {
		sum += x
	}
	return sum
}
