// SPDX-License-Identifier: Apache-2.0

package engine

import (
	"fmt"
	"strings"

	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
	"oblikovati.org/generative/generative/preview"
	"oblikovati.org/generative/generative/scheduler"
	"oblikovati.org/generative/generative/space"
	"oblikovati.org/generative/generative/study"
	"oblikovati.org/generative/generative/ui"
)

func (e *Engine) executeOutcomeCommand(cmdID string) error {
	switch cmdID {
	case ui.CmdGenerate:
		return e.generate()
	case ui.CmdPauseOutcome:
		return e.pauseOrResumeSelected()
	case ui.CmdCancelOutcome:
		return e.queue.Cancel(e.explore.view.SelectedID)
	case ui.CmdStopAll:
		e.queue.CancelAll()
		return nil
	case ui.CmdExplore:
		return e.toggleExplore()
	case ui.CmdReport:
		return e.askReportPath()
	default:
		return fmt.Errorf("generative: unknown command %q (expected registered generative.* command)", cmdID)
	}
}

// generate starts the study matrix. The queue works on a snapshot, so the user can continue
// to edit the study.
func (e *Engine) generate() error {
	st, ready := e.checkedSnapshot()
	if !ready {
		return e.reportBlockedStudy(st)
	}
	meshes, err := preview.FetchAssignedBodyMeshes(e.client, st)
	if err != nil {
		return err
	}
	problem := scheduler.Problem{Study: st, Meshes: meshes, Normals: bc.HostNormalEvaluator{Client: e.client, Logger: e.logger}}
	if err := e.queue.Start(problem); err != nil {
		return err
	}
	e.explore.begin(st)
	e.announceStart(st)
	e.logIfErr("sync workbench", e.syncWorkbench())
	return e.openExplore()
}

// checkedSnapshot copies the active study with the current material properties of the host.
func (e *Engine) checkedSnapshot() (st *model.Study, ready bool) {
	e.mu.Lock()
	st = e.studies.ActiveStudy().Snapshot()
	e.mu.Unlock()
	if unusable := study.RefreshCandidates(e.client, st); len(unusable) > 0 {
		e.logger.Warn("generative: the host changed candidate materials; the study uses the stored properties", "materials", unusable)
		e.showStatus("The study uses stored properties for " + strings.Join(unusable, ", "))
	}
	return st, e.preCheck(st).Ready
}

func (e *Engine) preCheck(st *model.Study) model.PreCheckReport {
	return model.EvaluatePreCheck(st, space.TransientBRepOverlapChecker{Client: e.client, Offsets: e.offsets})
}

func (e *Engine) reportBlockedStudy(st *model.Study) error {
	e.showStatus("Generate is not possible. Correct the errors in the Pre-Check table.")
	e.mu.Lock()
	e.monitorVisible = true
	e.mu.Unlock()
	return ui.ShowMonitorAndPreCheck(e.client, e.preCheck(st), nil, true)
}

func (e *Engine) announceStart(st *model.Study) {
	text := fmt.Sprintf("%s: %d materials × %d methods", st.Name, len(st.Materials), len(st.EnabledMethods()))
	if info := e.backend.Info(); info.FallbackReason != "" {
		text += ". No GPU is available, so the computation on the CPU takes much longer"
	}
	e.showStatus(text)
}

func (e *Engine) pauseOrResumeSelected() error {
	id := e.explore.view.SelectedID
	selected := ui.FindOutcome(e.queue.Outcomes(), id)
	if selected == nil {
		return fmt.Errorf("generative: pause or resume without a selection, got %q (expected an outcome ID)", id)
	}
	if selected.Status == outcome.StatusPaused {
		return e.queue.Resume(id)
	}
	return e.queue.Pause(id)
}
