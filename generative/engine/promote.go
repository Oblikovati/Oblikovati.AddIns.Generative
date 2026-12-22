// SPDX-License-Identifier: Apache-2.0

package engine

import (
	"fmt"

	"oblikovati.org/generative/generative/brep"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/voxel"
)

// designSolid adds the selected outcome to the Part as a solid (#22).
func (e *Engine) designSolid(job *designJob) error {
	e.runDesign(job, "Design from "+job.outcome.Name()+": the solid is in preparation.", func() (commitFunc, error) {
		solid, report, err := brep.BuildSolid(job.design, job.density)
		if err != nil {
			return nil, err
		}
		e.logger.Info("generative: solid is ready", "outcome", job.outcome.ID, "patches", len(solid.Patches), "deviationMM", report.DeviationMM)
		return func() (string, error) { return e.commitSolid(job, solid, report) }, nil
	})
	return nil
}

func (e *Engine) commitSolid(job *designJob, solid *brep.PatchSolid, report brep.SolidReport) (string, error) {
	result, err := brep.PromoteSolid(e.modeling, brep.SolidRequest{
		OutcomeID: job.outcome.ID, Name: fmt.Sprintf("Outcome %d (%s)", job.outcome.Number, job.outcome.ID), Solid: solid,
		Preserves: bodyKeys(job.study, model.RolePreserve), Obstacles: e.nearObstacles(job, solid),
	})
	if err != nil {
		return "", err
	}
	e.leaveExplore() // the preview would hide the new body
	return solidStatus(job.outcome.Name(), result, report), nil
}

// manyFaces is where each display update of the host starts to take seconds. A complex part
// needs its faces, so this gives a warning and not a refusal.
const manyFaces = 10_000

func solidStatus(name string, result brep.SolidResult, report brep.SolidReport) string {
	text := fmt.Sprintf("%s is now the solid body %q with %d faces. The largest distance to the design is %.2f mm.", name, result.Feature, result.Stats.Faces, report.DeviationMM)
	if result.Stats.Faces > manyFaces {
		text += " A body with this many faces makes the display slow. The Coarse density gives fewer faces and less accuracy."
	}
	if n := report.Cleanup.RemovedIslands + report.Cleanup.RemovedDeadEnds; n > 0 {
		text += fmt.Sprintf(" %d small parts without a load path are not in the solid.", n)
	}
	if !result.Fused {
		text += " It is a separate body that overlaps the Preserves, because the host refused the joined solid: " + result.Reason
	}
	return text
}

func (e *Engine) nearObstacles(job *designJob, solid *brep.PatchSolid) []brep.ObstacleBody {
	var meshes []*voxel.WeldedMesh
	for _, m := range job.design.Meshes {
		if m.Role == model.RoleObstacle {
			meshes = append(meshes, m)
		}
	}
	var out []brep.ObstacleBody
	for _, key := range brep.NearObstacles(solid, meshes) {
		handle, _ := e.offsets.HandleFor(key)
		out = append(out, brep.ObstacleBody{Key: key, OffsetHandle: handle})
	}
	return out
}

// designPlate rebuilds an outcome of the 2-Axis Cutting method as native features (#22).
func (e *Engine) designPlate(job *designJob) error {
	spec := job.outcome.Spec
	if spec.Method != model.MethodTwoAxisCut {
		e.showStatus(fmt.Sprintf("Sketch and Extrude needs an outcome of the %s method. This outcome uses %s.", model.MethodTwoAxisCut.Label(), spec.Method.Label()))
		return nil
	}
	axis, _, err := spec.WithDefaults().PrincipalAxis()
	if err != nil {
		return err
	}
	e.runDesign(job, "Design from "+job.outcome.Name()+": the sketches are in preparation.", func() (commitFunc, error) {
		plate, err := job.design.ExtractPlate(axis)
		if err != nil {
			return nil, err
		}
		return func() (string, error) { return e.commitPlate(job, plate) }, nil
	})
	return nil
}

func (e *Engine) commitPlate(job *designJob, plate *brep.PlatePart) (string, error) {
	result, err := brep.PromotePlate(e.modeling, brep.PlateRequest{OutcomeID: job.outcome.ID, Plate: plate, Preserves: bodyKeys(job.study, model.RolePreserve)})
	if err != nil {
		return "", err
	}
	e.leaveExplore()
	text := fmt.Sprintf("%s is now %d native features with %d parameters. The largest distance to the design is %.2f mm.", job.outcome.Name(), len(result.Features), len(result.Parameters), plate.DeviationMM)
	if plate.DroppedLoops > 0 {
		text += fmt.Sprintf(" %d small openings or parts without a load path are not in the sketch.", plate.DroppedLoops)
	}
	return text, nil
}
