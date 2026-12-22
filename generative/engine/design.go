// SPDX-License-Identifier: Apache-2.0

package engine

import (
	"fmt"
	"slices"

	"oblikovati.org/generative/generative/brep"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
	"oblikovati.org/generative/generative/ui"
)

// designJob is the selected design at the click of the user. A later selection does not
// change it.
type designJob struct {
	outcome  outcome.Outcome
	design   brep.DesignSolid
	density  brep.PatchDensity
	document uint64
	study    *model.Study
}

func (e *Engine) executeDesignCommand(cmdID string) error {
	run, ok := map[string]func(*designJob) error{
		ui.CmdDesignSolid: e.designSolid,
		ui.CmdDesignPlate: e.designPlate,
		ui.CmdExportMesh:  e.askMeshPath,
	}[cmdID]
	if !ok {
		return fmt.Errorf("generative: unknown command %q (expected registered generative.* command)", cmdID)
	}
	job, obstacle := e.selectedDesign()
	if obstacle != "" {
		e.showStatus(obstacle)
		return nil
	}
	return run(job)
}

// selectedDesign returns the checkpoint in the viewport, or the reason why it has no design.
func (e *Engine) selectedDesign() (job *designJob, obstacle string) {
	view := &e.explore.view
	o := ui.FindOutcome(e.queue.Outcomes(), view.SelectedID)
	cp := view.Design(o)
	switch {
	case e.designing:
		return nil, "A design operation runs. Wait until it is complete."
	case cp == nil || cp.Design == nil:
		return nil, "There is no design. Select an outcome with a result first."
	case cp.Broken:
		return nil, "The material of this design does not connect the loads to the supports. Select another outcome or checkpoint."
	}
	return &designJob{
		outcome: *o, density: view.Density, document: e.document.id, study: e.explore.study,
		design: brep.DesignSolid{Snapshot: cp.Design, Level: cp.Level, Meshes: e.explore.meshes},
	}, ""
}

// commitFunc uses the host. It returns the message for the user.
type commitFunc func() (string, error)

// runDesign builds in the background, because the geometry needs seconds. The commit runs on
// the engine goroutine, in the document of the study.
func (e *Engine) runDesign(job *designJob, start string, build func() (commitFunc, error)) {
	e.designing = true
	e.showStatus(start)
	go func() {
		commit, err := build()
		e.box.post(func() {
			e.designing = false
			e.finishDesign(job, commit, err)
		})
	}()
}

func (e *Engine) finishDesign(job *designJob, commit commitFunc, err error) {
	if err == nil && e.document.id != job.document {
		err = fmt.Errorf("another document is active now (expected document %d)", job.document)
	}
	text := ""
	if err == nil {
		text, err = commit()
	}
	if err != nil {
		e.logIfErr("design from "+job.outcome.ID, err)
		text = job.outcome.Name() + " gave no design: " + err.Error()
	}
	e.showStatus(text)
}

// bodyKeys returns the live bodies with a role. A missing body stays in the list, so the
// promotion reports it.
func bodyKeys(st *model.Study, role model.BodyRole) []string {
	var keys []string
	for _, b := range st.DesignSpace.Bodies {
		if b.Role == role && !slices.Contains(keys, b.BodyID) {
			keys = append(keys, b.BodyID)
		}
	}
	return keys
}
