// SPDX-License-Identifier: Apache-2.0

package engine

import (
	"fmt"
	"time"

	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
	"oblikovati.org/generative/generative/space"
	"oblikovati.org/generative/generative/ui"
	"oblikovati.org/generative/generative/voxel"
)

// exploreSession is the state of the Explore workspace for the last generated study (#17).
type exploreSession struct {
	open   bool
	view   ui.ExploreView
	study  *model.Study
	thumbs map[string]outcome.Thumbnail
	tiers  map[string]outcome.Tier   // tier of each thumbnail
	states map[string]outcome.Status // last state in the log
	drawn  string                    // identifies the designs in the viewport
	meshes []*voxel.WeldedMesh       // study bodies at the start of the computation
	export *designJob                // waits for the path from the file dialog
}

func (s *exploreSession) begin(st *model.Study) {
	s.view = ui.NewExploreView()
	s.study, s.drawn, s.meshes, s.export = st, "", nil, nil
	s.thumbs, s.tiers, s.states = map[string]outcome.Thumbnail{}, map[string]outcome.Tier{}, map[string]outcome.Status{}
}

func (e *Engine) toggleExplore() error {
	if e.explore.open {
		e.leaveExplore()
		return nil
	}
	return e.openExplore()
}

// openExplore shows the docks and replaces the input bodies by the selected outcome.
func (e *Engine) openExplore() error {
	e.explore.open = true
	e.setCommandActive(ui.CmdExplore, true)
	if e.isPreviewActive() {
		e.logIfErr("stop previewer", e.toggleLivePreviewer())
	}
	all := e.queue.Outcomes()
	e.selectFirstResult(all)
	e.renderThumbnails(all)
	if err := ui.ShowExploreDock(e.client, e.explore.view, all, e.explore.thumbs, true); err != nil {
		return err
	}
	if err := ui.ShowOutcomeDock(e.client, e.explore.view, all, e.explore.study, true); err != nil {
		return err
	}
	e.drawDesign(all)
	e.drawOverlays()
	return nil
}

// leaveExplore restores the viewport. The computation continues.
func (e *Engine) leaveExplore() {
	if !e.explore.open {
		return
	}
	e.explore.open = false
	e.setCommandActive(ui.CmdExplore, false)
	if e.explore.drawn != "" {
		e.logIfErr("hide outcome surfaces", ui.HideSurfaces(e.client))
		e.explore.drawn = ""
	}
	for _, id := range []string{ui.ExploreDockID, ui.OutcomeDockID} {
		_, err := e.client.DockableWindows().SetVisible(id, false)
		e.logIfErr("hide "+id, err)
	}
	e.logIfErr("restore input overlays", space.RefreshRoleOverlays(e.client, e.explore.study))
}

func (e *Engine) setCommandActive(id string, active bool) {
	_, err := e.client.Commands().SetState(wire.SetCommandStateArgs{ID: id, Active: active})
	e.logIfErr("set toggle state of "+id, err)
}

func (e *Engine) isPreviewActive() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.previewActive
}

// refreshOutcomes brings the panels to the state of the queue.
func (e *Engine) refreshOutcomes() {
	all := e.queue.Outcomes()
	if e.logStateChanges(all) {
		e.logIfErr("refresh outcome nodes", ui.RefreshStudyBrowser(e.client, e.currentStudies(), all))
	}
	if !e.explore.open {
		return
	}
	e.selectFirstResult(all)
	e.logIfErr("update explore dock", ui.PatchExploreDock(e.client, e.explore.view, all))
	e.logIfErr("update outcome dock", ui.PatchOutcomeDock(e.client, e.explore.view, all, e.explore.study))
	if fresh := e.renderThumbnails(all); len(fresh) > 0 {
		e.logIfErr("update thumbnails", ui.PatchThumbnails(e.client, fresh))
	}
	if designKey(&e.explore.view, all) != e.explore.drawn {
		e.drawDesign(all)
	}
}

func (e *Engine) currentStudies() *model.StudySet {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.studies
}

// selectFirstResult shows something as soon as possible, but it does not request the fine
// tier, because the user did not click.
func (e *Engine) selectFirstResult(all []outcome.Outcome) {
	if e.explore.view.SelectedID != "" {
		return
	}
	for _, o := range all {
		if len(o.Checkpoints) > 0 {
			e.explore.view.Select(o.ID, all)
			return
		}
	}
}

// renderThumbnails returns the pictures that are new since the last call.
func (e *Engine) renderThumbnails(all []outcome.Outcome) map[string]outcome.Thumbnail {
	fresh := map[string]outcome.Thumbnail{}
	for _, o := range all {
		cp := o.Final()
		if cp == nil || e.explore.tiers[o.ID] == o.Tier {
			continue
		}
		fresh[o.ID] = outcome.RenderThumbnail(cp.Surface, ui.ThumbnailWidth, ui.ThumbnailHeight)
		e.explore.thumbs[o.ID], e.explore.tiers[o.ID] = fresh[o.ID], o.Tier
	}
	return fresh
}

// logStateChanges writes one line per changed outcome to the monitor.
func (e *Engine) logStateChanges(all []outcome.Outcome) bool {
	var lines []wire.LogLineSpec
	for _, o := range all {
		if e.explore.states[o.ID] == o.Status {
			continue
		}
		e.explore.states[o.ID] = o.Status
		lines = append(lines, stateLine(o))
	}
	if len(lines) == 0 {
		return false
	}
	_, err := e.client.DockableWindows().AppendLog(wire.AppendDockableWindowLogArgs{WindowId: ui.MonitorDockID, ControlId: ui.MonitorLogControlID, Lines: lines})
	e.logIfErr("append solver log", err)
	return true
}

func stateLine(o outcome.Outcome) wire.LogLineSpec {
	line := wire.LogLineSpec{Text: fmt.Sprintf("%s: %s", o.Name(), o.Status), Timestamp: time.Now().Format(time.TimeOnly)}
	if o.Status == outcome.StatusDone {
		line.Text += " (" + o.Tier.Label() + ")"
	}
	if o.Message != "" {
		line.Text += ". " + o.Message
		line.Severity = types.SeverityWarning
	}
	if o.Status == outcome.StatusFailed {
		line.Severity = types.SeverityError
	}
	return line
}

func (e *Engine) handleExploreControl(ev wire.PanelValueChangedEvent) bool {
	all := e.queue.Outcomes()
	change, handled := e.explore.view.Apply(ev.ControlId, ev.Value, all, e.explore.study)
	e.applyViewChange(change, all)
	return handled
}

func (e *Engine) selectOutcome(id string) {
	all := e.queue.Outcomes()
	change := e.explore.view.Select(id, all)
	if change != 0 && !e.explore.open {
		e.logIfErr("open explore", e.openExplore())
	}
	e.applyViewChange(change, all)
}

// applyViewChange updates the panels before the viewport, because the numbers are the
// faster answer to a click.
func (e *Engine) applyViewChange(change ui.ViewChange, all []outcome.Outcome) {
	if change.Has(ui.ChangeDesign) {
		e.logIfErr("update outcome dock", ui.PatchOutcomeDock(e.client, e.explore.view, all, e.explore.study))
	}
	if change.Has(ui.ChangeList) {
		e.logIfErr("update explore dock", ui.PatchExploreDock(e.client, e.explore.view, all))
	}
	if change.Has(ui.ChangeDesign) || change.Has(ui.ChangeColors) {
		e.drawDesign(all)
	}
	if change.Has(ui.ChangeOverlays) {
		e.drawOverlays()
	}
	if change.Has(ui.ChangeSelection) {
		e.promoteSelected(all)
	}
}

// promoteSelected requests the fine tier for the outcome that the user clicked (#16).
func (e *Engine) promoteSelected(all []outcome.Outcome) {
	o := ui.FindOutcome(all, e.explore.view.SelectedID)
	if o == nil || len(o.Checkpoints) == 0 || o.Status.Active() || o.Tier == outcome.TierFine {
		return
	}
	e.logIfErr("refine "+o.ID, e.queue.Promote(o.ID))
}
