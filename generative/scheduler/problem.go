// SPDX-License-Identifier: Apache-2.0

package scheduler

import (
	"fmt"
	"sync"

	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/preview"
	"oblikovati.org/generative/generative/solver"
	"oblikovati.org/generative/generative/voxel"
)

const (
	filterCells  = 2.5  // density filter radius in Tier-1 cells
	stepTol      = 1e-3 // tol: relative residual of an optimization step; its result only selects the next design
	resultTol    = 1e-5 // tol: relative residual of the numbers that the user sees
	bandDensity  = 0.05 // density that Tier 2 still treats as part of the design
	bandMargin   = 3    // Tier-1 cells around the design that Tier 2 keeps
	smallestCell = 0.05 // mm
	// The first tier stops at a moderate projection sharpness. A sharper projection breaks
	// limits that were met, and the run then needs about ten steps to recover. The second
	// tier starts from a good design and makes the last sharpening.
	coarseSharpness = 4
	fineSharpness   = 8
)

// Problem is a study with its geometry. The scheduler does not change it.
type Problem struct {
	Study   *model.Study
	Meshes  []*voxel.WeldedMesh
	Normals bc.NormalEvaluator
}

// Validate reports a problem that has nothing to solve.
//
//	err := problem.Validate()
func (p Problem) Validate() error {
	if p.Study == nil || len(p.Study.Materials) == 0 || len(p.Study.LoadCases) == 0 || len(p.Meshes) == 0 {
		return fmt.Errorf("scheduler: problem has study=%v meshes=%d (expected a study with >= 1 material and load case, and >= 1 mesh)", p.Study != nil, len(p.Meshes))
	}
	return nil
}

// domain is one voxel grid with its load cases. Several outcomes read it at the same time.
type domain struct {
	problem Problem
	grid    *voxel.BrickGrid
	mu      sync.Mutex
	cases   map[float64][]*bc.AssembledLoadCase
}

// casesFor assembles the load cases once. Only gravity makes them depend on the material.
func (d *domain) casesFor(mat model.MaterialCandidate) ([]*bc.AssembledLoadCase, error) {
	key := 0.0
	if d.problem.Study.HasGravity() {
		key = mat.DensityKgM3
	}
	d.mu.Lock()
	defer d.mu.Unlock()
	if cases, ok := d.cases[key]; ok {
		return cases, nil
	}
	cases, err := bc.AssembleAllLoadCases(d.grid, preview.IndexMeshesByKey(d.problem.Meshes), d.problem.Study, mat, d.problem.Normals)
	if err == nil {
		d.cases[key] = cases
	}
	return cases, err
}

// workspace holds what all outcomes of one study share.
type workspace struct {
	problem Problem
	cfg     Config
	backend solver.Backend

	coarseOnce sync.Once
	coarse     *domain
	coarseErr  error
}

func (w *workspace) pitchFor(axisCells int) (float64, error) {
	lo, hi, _, ok := voxel.UnionActiveEnvelope(w.problem.Meshes)
	if !ok {
		return 0, fmt.Errorf("scheduler: %d meshes have no Preserve or Starting Shape body (expected >= 1)", len(w.problem.Meshes))
	}
	span := max(hi[0]-lo[0], hi[1]-lo[1], hi[2]-lo[2])
	return max(span/float64(max(axisCells, 8)), smallestCell), nil
}

// coarseDomain voxelizes the Tier-1 grid on first use.
func (w *workspace) coarseDomain() (*domain, error) {
	w.coarseOnce.Do(func() {
		pitch, err := w.pitchFor(w.cfg.CoarseAxisCells)
		if err != nil {
			w.coarseErr = err
			return
		}
		w.coarse, w.coarseErr = w.voxelize(pitch, nil)
	})
	return w.coarse, w.coarseErr
}

func (w *workspace) voxelize(pitch float64, keep func([3]float64) bool) (*domain, error) {
	grid, err := w.backend.Voxelize(voxel.DomainInput{
		Meshes: w.problem.Meshes, PitchMM: pitch, SymmetryPlanes: w.problem.Study.DesignSpace.SymmetryPlanes, Keep: keep,
	})
	if err != nil {
		return nil, err
	}
	if grid.ActiveElementCount() == 0 {
		return nil, fmt.Errorf("scheduler: the design space has 0 elements at %g mm (expected >= 1)", pitch)
	}
	return &domain{problem: w.problem, grid: grid, cases: map[float64][]*bc.AssembledLoadCase{}}, nil
}

// fineDomain covers only the surroundings of a Tier-1 design. It uses the finest pitch
// whose estimated element count stays within the limit.
func (w *workspace) fineDomain(rho []float64) (*domain, *voxel.DensityField, error) {
	field, err := voxel.NewDensityField(w.coarse.grid, rho)
	if err != nil {
		return nil, nil, err
	}
	pitch, err := w.pitchFor(w.cfg.FineAxisCells)
	if err != nil {
		return nil, nil, err
	}
	keep, kept := field.Band(bandDensity, bandMargin), 0
	w.coarse.grid.ForEachSolidVoxel(func(_, x, y, z int, flag voxel.VoxelFlag) {
		if flag == voxel.FlagPreserve || keep(w.coarse.grid.VoxelCenterMM(x, y, z)) {
			kept++
		}
	})
	pitch = finePitch(w.coarse.grid.PitchMM, pitch, kept, w.cfg.MaxFineElements)
	fine, err := w.voxelize(pitch, keep)
	return fine, field, err
}

// optimizeConfig returns the physics of one outcome without a projector. The filter radius
// is a length, so it is the same on both tiers.
func (w *workspace) optimizeConfig(mat model.MaterialCandidate) opt.OptimizeConfig {
	cfg := opt.DefaultOptimizeConfig(mat, w.problem.Study.Objective)
	cfg.FilterRadiusMM = w.filterRadiusMM()
	cfg.MaxSteps, cfg.BetaMax, cfg.Solve.Tol = w.cfg.CoarseSteps, coarseSharpness, stepTol
	return cfg
}

func (w *workspace) filterRadiusMM() float64 { return filterCells * w.coarse.grid.PitchMM }

// configure adds the projector of the manufacturing method, the stability limits, and the
// kernels of the backend. The caller must close the returned resources.
func (w *workspace) configure(d *domain, cfg opt.OptimizeConfig, mat model.MaterialCandidate, spec model.ManufacturingSpec) (opt.OptimizeConfig, *resources, error) {
	projector, res, err := buildProjector(w.backend.Stages(), d.grid, spec, cfg.FilterRadiusMM)
	if err != nil {
		return cfg, nil, err
	}
	if projector != nil {
		cfg.Projector = projector
	}
	limits, err := w.stabilityLimits(d, mat)
	if err != nil {
		res.close()
		return cfg, nil, err
	}
	if limits != nil {
		cfg.ExtraConstraints = append(cfg.ExtraConstraints, limits)
	}
	cfg, err = w.backend.ConfigureOptimize(d.grid, cfg)
	if err != nil {
		res.close()
	}
	return cfg, res, err
}

func (w *workspace) stabilityLimits(d *domain, mat model.MaterialCandidate) (*solver.StabilityConstraints, error) {
	obj := w.problem.Study.Objective
	if obj.MinModalHz <= 0 && obj.MinBucklingFactor <= 0 {
		return nil, nil
	}
	cfg := w.backend.ConfigureStability(solver.DefaultStabilityConfig(mat.DensityKgM3, obj.MinModalHz, obj.MinBucklingFactor))
	return solver.NewStabilityConstraints(cfg, d.grid.PitchMM)
}
