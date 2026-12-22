// SPDX-License-Identifier: Apache-2.0

package scheduler

import (
	"fmt"
	"io"
	"math"

	"oblikovati.org/generative/generative/mfg"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

const (
	fiveAxisTiltDeg = 60
	fiveAxisRings   = 1
)

// resources are the device buffers that an outcome holds.
type resources struct{ closers []io.Closer }

func (r *resources) add(stage mfg.Stage) {
	if c, ok := stage.(io.Closer); ok {
		r.closers = append(r.closers, c)
	}
}

func (r *resources) close() {
	if r == nil {
		return
	}
	for _, c := range r.closers {
		_ = c.Close()
	}
	r.closers = nil
}

// buildProjector chains the length scale and the filter of the manufacturing method. It
// returns nil for an unrestricted part without a minimum thickness, which uses the default
// density filter of the backend.
func buildProjector(f mfg.StageFactory, grid *voxel.BrickGrid, spec model.ManufacturingSpec, radiusMM float64) (*mfg.Projector, *resources, error) {
	res := &resources{}
	if spec.Method == model.MethodUnrestricted && spec.MinThicknessMM <= 0 {
		return nil, res, nil
	}
	builders := []func() (mfg.Stage, error){func() (mfg.Stage, error) { return lengthScale(f, grid, spec.MinThicknessMM, radiusMM) }}
	if spec.Method != model.MethodUnrestricted {
		builders = append(builders, func() (mfg.Stage, error) { return methodStage(f, grid, spec) })
	}
	var stages []mfg.Stage
	for _, build := range builders {
		stage, err := build()
		if err != nil {
			res.close()
			return nil, nil, err
		}
		res.add(stage)
		stages = append(stages, stage)
	}
	return mfg.NewProjector(cpu.ActivePreserveFlags(grid), stages...), res, nil
}

// lengthScale uses one threshold for the default filter radius. A minimum thickness from
// the user needs the full open-close sequence to be guaranteed.
func lengthScale(f mfg.StageFactory, grid *voxel.BrickGrid, minMM, radiusMM float64) (mfg.Stage, error) {
	if minMM > 0 {
		return f.LengthScale(grid, max(minMM, 2*grid.PitchMM), mfg.OpenCloseEtas)
	}
	return f.LengthScale(grid, radiusMM/mfg.FilterRadiusForThickness(1), []float64{0.5})
}

func methodStage(f mfg.StageFactory, grid *voxel.BrickGrid, spec model.ManufacturingSpec) (mfg.Stage, error) {
	if spec.Method == model.MethodMilling {
		return f.Milling(grid, millingSetup(spec))
	}
	axis, sign, err := spec.PrincipalAxis()
	if err != nil {
		return nil, err
	}
	switch spec.Method {
	case model.MethodAdditive:
		return f.Additive(grid, mfg.AdditiveSetup{Axis: axis, Sign: sign, OverhangDeg: spec.OverhangDeg})
	case model.MethodTwoAxisCut:
		return f.ColumnTie(grid, axis)
	case model.MethodDieCasting:
		return f.Casting(grid, mfg.CastingSetup{Axis: axis, DraftDeg: spec.DraftAngleDeg})
	}
	return nil, fmt.Errorf("scheduler: no filter for manufacturing method %q (expected one of %v)", spec.Method, model.AllMethods())
}

func millingSetup(spec model.ManufacturingSpec) mfg.MillingSetup {
	setup := mfg.MillingSetup{ToolDiameterMM: spec.ToolDiameterMM}
	for _, d := range spec.SetupDirections {
		v := voxel.Normalize3([3]float64{d.X, d.Y, d.Z})
		if spec.MillingAxes == 5 {
			setup.Directions = append(setup.Directions, mfg.HemisphereDirections(v, fiveAxisTiltDeg, fiveAxisRings)...)
			continue
		}
		setup.Directions = append(setup.Directions, v)
	}
	return setup
}

// countViolations audits a density field without the filter code. It returns the number of
// cells that the method cannot make.
func countViolations(grid *voxel.BrickGrid, rho []float64, spec model.ManufacturingSpec) (int, error) {
	switch spec.Method {
	case model.MethodUnrestricted:
		return 0, nil
	case model.MethodMilling:
		return mfg.UnreachableVoids(grid, rho, millingSetup(spec).Directions)
	}
	axis, sign, err := spec.PrincipalAxis()
	if err != nil {
		return 0, err
	}
	switch spec.Method {
	case model.MethodAdditive:
		rep, err := mfg.AuditOverhang(grid, rho, mfg.AdditiveSetup{Axis: axis, Sign: sign, OverhangDeg: spec.OverhangDeg})
		return rep.Design, err
	case model.MethodDieCasting:
		return countDieLocks(grid, rho, mfg.CastingSetup{Axis: axis, DraftDeg: spec.DraftAngleDeg})
	default:
		return countUnevenColumns(grid, rho, axis)
	}
}

func countDieLocks(grid *voxel.BrickGrid, rho []float64, setup mfg.CastingSetup) (int, error) {
	lat, err := voxel.BuildDenseLattice(grid, 0)
	if err != nil {
		return 0, err
	}
	rep, err := mfg.AuditDieLock(grid, rho, setup, mfg.PartingLayers(lat, setup.Axis, lat.Scatter(rho, 0)))
	return rep.Trapped + rep.NegativeDraft, err
}

// countUnevenColumns counts, for each cutting column, the elements that must change so that
// the column is completely solid or completely empty.
func countUnevenColumns(grid *voxel.BrickGrid, rho []float64, axis int) (int, error) {
	columns, err := mfg.NewCutColumns(grid, axis)
	if err != nil {
		return 0, err
	}
	solid, n := make([]int, len(columns.Members)), 0
	for e, p := range columns.ColumnOf {
		if rho[e] >= 0.5 {
			solid[p]++
		}
	}
	for p, s := range solid {
		n += min(s, int(columns.Members[p])-s)
	}
	return n, nil
}

// finePitch grows the wanted pitch until a band of kept coarse cells gives at most
// maxElements fine cells.
func finePitch(coarseMM, wantedMM float64, kept, maxElements int) float64 {
	smallest := coarseMM * math.Cbrt(float64(kept)/float64(max(maxElements, 1)))
	return min(max(wantedMM, smallest), coarseMM)
}
