// SPDX-License-Identifier: Apache-2.0

// Package outcometest gives the tests of the panels, the report, and the engine one common
// set of outcomes. No product code imports it.
package outcometest

import (
	"fmt"

	"oblikovati.org/generative/generative/cost"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
	"oblikovati.org/generative/generative/preview"
)

// Study returns two materials, two methods, and two load cases.
//
//	st := outcometest.Study()
func Study() *model.Study {
	st := model.NewStudy("STUDY_1", "Bracket")
	st.Materials = append(st.Materials, model.MaterialCandidate{ID: "STEEL", Name: "Steel S355", YoungsMPa: 210000, Poisson: 0.3, DensityKgM3: 7850, YieldMPa: 355})
	st.Manufacturing = append(st.Manufacturing, model.ManufacturingSpec{Method: model.MethodMilling, Enabled: true})
	st.LoadCases = append(st.LoadCases, model.LoadCase{ID: "LC_2", Name: "Side load"})
	_ = st.AssignBodyRole("B1", "Boss", model.RolePreserve)
	_ = st.AssignBodyRole("B2", "Bolt", model.RoleObstacle)
	return st
}

// Sweep returns the four outcomes of Study with complete coarse results. Outcome 1 is the
// lightest one, outcome 4 does not meet the limits.
//
//	all := outcometest.Sweep()
func Sweep() []outcome.Outcome {
	st := Study()
	var all []outcome.Outcome
	for _, spec := range st.EnabledMethods() {
		for _, mat := range st.Materials {
			n := len(all) + 1
			all = append(all, outcome.Outcome{
				ID: fmt.Sprintf("OUT_%d", n), StudyID: st.ID, Number: n, Material: mat, Spec: spec,
				Tier: outcome.TierCoarse, Status: outcome.StatusDone, Progress: 1, Checkpoints: checkpoints(n),
			})
		}
	}
	outcome.IndexCosts(all)
	return all
}

func checkpoints(n int) []outcome.Checkpoint {
	out := make([]outcome.Checkpoint, outcome.CheckpointCount)
	for i := range out {
		mass := float64(n) * (1 + 0.1*float64(len(out)-1-i))
		out[i] = outcome.Checkpoint{
			Step: 8 * (i + 1), VolFrac: 0.3, LimitsMet: n != 4, Tier: outcome.TierCoarse, Surface: Tetrahedron(float64(n)),
			Metrics: outcome.Metrics{
				MassKg: mass, VolumeCM3: 370 * mass, MinSafetyFactor: 2 + 0.1*float64(n), MaxStressMPa: 138, MaxDisplacementMM: 0.5 / mass,
				Cost: cost.Estimate{Items: []cost.Item{{Label: "Material", USD: 8}, {Label: "Machine", USD: 32 - 6*float64(n)}}, TotalUSD: 40 - 6*float64(n)},
			},
			Fields: outcome.SurfaceFields{
				StressMPa: [][]float32{{10, 20, 30, 138}, {5, 60, 15, 12}}, DisplacementMM: [][]float32{{0, 0.1, 0.2, 0.3}, {0, 0.4, 0.1, 0}}, Role: []float32{1, 0, 0, 0},
			},
		}
	}
	return out
}

// Tetrahedron returns a closed surface with outward triangles and the given edge length.
//
//	mesh := outcometest.Tetrahedron(2)
func Tetrahedron(sizeCM float64) preview.Mesh {
	return preview.Mesh{
		CoordsCM: []float64{0, 0, 0, sizeCM, 0, 0, 0, sizeCM, 0, 0, 0, sizeCM},
		Indices:  []int{0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3},
	}
}
