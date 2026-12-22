// SPDX-License-Identifier: Apache-2.0

package scheduler

import (
	"testing"
	"time"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
	"oblikovati.org/generative/generative/solver"
	"oblikovati.org/generative/generative/voxel"
)

var (
	aluminum = model.MaterialCandidate{ID: "AL", Name: "Aluminum", YoungsMPa: 68900, Poisson: 0.33, DensityKgM3: 2700, YieldMPa: 276, CostPerKgUSD: 6.5}
	titanium = model.MaterialCandidate{ID: "TI", Name: "Titanium", YoungsMPa: 113800, Poisson: 0.342, DensityKgM3: 4430, YieldMPa: 880, CostPerKgUSD: 45}
	steel    = model.MaterialCandidate{ID: "ST", Name: "Steel", YoungsMPa: 205000, Poisson: 0.29, DensityKgM3: 7850, YieldMPa: 355, CostPerKgUSD: 2}
)

// cantileverProblem is a block that is fixed at one end and loaded at the other.
func cantileverProblem(methods ...model.ManufacturingMethod) Problem {
	root := voxel.BuildBoxMesh("ROOT", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{4, 16, 16})
	tip := voxel.BuildBoxMesh("TIP", model.RolePreserve, [3]float64{44, 0, 0}, [3]float64{48, 16, 8})
	seed := voxel.BuildBoxMesh("SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{48, 16, 16})
	st := model.NewStudy("STUDY_1", "Cantilever")
	st.Materials = []model.MaterialCandidate{aluminum}
	st.Manufacturing = nil
	for _, m := range methods {
		st.Manufacturing = append(st.Manufacturing, model.ManufacturingSpec{Method: m, Enabled: true})
	}
	st.LoadCases = []model.LoadCase{{
		ID: "LC_1", Name: "Tip load",
		Constraints: []model.StructuralConstraint{{ID: "C", Kind: model.ConstraintFixed, BodyID: "ROOT", FaceKey: "F_XMIN"}},
		Loads:       []model.StructuralLoad{{ID: "F", Kind: model.LoadForce, BodyID: "TIP", FaceKey: "F_XMAX", Magnitude: 400, Direction: types.Vector{Z: -1}}},
	}}
	return Problem{Study: st, Meshes: []*voxel.WeldedMesh{root, tip, seed}}
}

func smallConfig() Config {
	return Config{CoarseAxisCells: 16, FineAxisCells: 24, MaxFineElements: 20000, CoarseSteps: 8, FineSteps: 1, PolishSteps: 1, Workers: 2}
}

func openQueue(t *testing.T, cfg Config) *Cascade {
	t.Helper()
	q := New(cfg, Deps{Backend: solver.NewCPUBackend("test")})
	t.Cleanup(q.Close)
	return q
}

// waitFor polls until all outcomes satisfy accept.
func waitFor(t *testing.T, q *Cascade, what string, accept func(all []outcome.Outcome) bool) []outcome.Outcome {
	t.Helper()
	deadline := time.Now().Add(10 * time.Minute) // the race detector on a shared CI machine is slow
	for time.Now().Before(deadline) {
		if all := q.Outcomes(); accept(all) {
			return all
		}
		time.Sleep(2 * time.Millisecond)
	}
	for _, o := range q.Outcomes() {
		t.Logf("%s: %s %s %.2f %s", o.ID, o.Status, o.Phase, o.Progress, o.Message)
	}
	t.Fatalf("timeout: %s", what)
	return nil
}

func allIdle(all []outcome.Outcome) bool {
	for _, o := range all {
		if o.Status.Active() {
			return false
		}
	}
	return true
}
