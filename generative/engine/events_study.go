// SPDX-License-Identifier: Apache-2.0

package engine

import (
	"encoding/json"

	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/preview"
	"oblikovati.org/generative/generative/space"
	"oblikovati.org/generative/generative/ui"
)

func (e *Engine) onBrowserNode(raw []byte) {
	var ev wire.BrowserNodeEvent
	if err := json.Unmarshal(raw, &ev); err != nil {
		e.logger.Warn("generative: decode browser node event failed", "err", err)
		return
	}
	if ref, ok := ui.ParseNodeRef(ev.Node); ok {
		e.applyBrowserNodeSelection(ref)
	}
}

func (e *Engine) applyBrowserNodeSelection(ref ui.NodeRef) {
	switch ref.Kind {
	case ui.NodeStudy:
		e.selectStudyAndCase(ref.StudyID, "")
		e.refreshBoundaryGlyphs()
	case ui.NodeLoadCase:
		e.selectStudyAndCase(ref.StudyID, ref.EntityID)
		e.refreshBoundaryGlyphs()
	case ui.NodeBody:
		if ref.EntityID != "" {
			e.logIfErr("highlight browser body", ui.HighlightDiagnosticEntity(e.client, ref.EntityID))
		}
	}
}

func (e *Engine) selectStudyAndCase(studyID, loadCaseID string) {
	e.mu.Lock()
	e.studies.ActiveStudyID = studyID
	e.activeLoadCaseID = loadCaseID
	e.mu.Unlock()
	e.logIfErr("sync workbench", e.syncWorkbench())
}

func (e *Engine) onThemeChanged(raw []byte) {
	var ev wire.ThemeChangedEvent
	if err := json.Unmarshal(raw, &ev); err != nil {
		e.logger.Warn("generative: decode theme event failed", "err", err)
		return
	}
	theme := types.ThemeKind(ev.Theme.Kind)
	e.mu.Lock()
	e.themeKind = theme
	prevActive, prevMesh := e.previewActive, e.lastPreviewMesh
	e.mu.Unlock()
	e.logIfErr("refresh role overlays on theme change", space.RefreshRoleOverlays(e.client, e.activeStudy()))
	if prevActive && len(prevMesh.Indices) > 0 {
		e.logIfErr("refresh preview mesh theme", preview.StreamPreviewMesh(e.client, prevMesh, theme))
	}
	e.refreshBoundaryGlyphs()
}

func (e *Engine) addStudyAndSync() error {
	e.mu.Lock()
	e.studies.AddStudy("")
	e.activeLoadCaseID = ""
	e.mu.Unlock()
	e.persistStudies()
	return e.syncWorkbench()
}

func (e *Engine) cloneActiveStudy() error {
	e.mu.Lock()
	_, err := e.studies.CloneActiveStudy()
	e.activeLoadCaseID = ""
	e.mu.Unlock()
	if err != nil {
		return err
	}
	e.persistStudies()
	return e.syncWorkbench()
}

func (e *Engine) runPreCheck() error {
	e.mu.Lock()
	e.monitorVisible = true
	e.mu.Unlock()
	rep := model.EvaluatePreCheck(e.activeStudy(), space.TransientBRepOverlapChecker{Client: e.client, Offsets: e.offsets})
	return ui.ShowMonitorAndPreCheck(e.client, rep, nil, true)
}

func (e *Engine) toggleLivePreviewer() error {
	e.mu.Lock()
	e.previewActive = !e.previewActive
	active := e.previewActive
	if !active {
		e.lastPreviewMesh = preview.Mesh{}
	}
	e.mu.Unlock()
	_, stateErr := e.client.Commands().SetState(wire.SetCommandStateArgs{ID: ui.CmdPreviewer, Active: active})
	e.logIfErr("set previewer toggle state", stateErr)
	if !active {
		return e.client.Graphics().Delete(preview.PreviewGraphicsID)
	}
	return e.refreshPreviewIfActive()
}

func (e *Engine) refreshPreviewIfActive() error {
	e.mu.Lock()
	active, theme, lcID, st := e.previewActive, e.themeKind, e.activeLoadCaseID, e.studies.ActiveStudy()
	e.mu.Unlock()
	if !active || st == nil {
		return nil
	}
	cfg := preview.DefaultConfig()
	cfg.Theme, cfg.ActiveLoadCaseID, cfg.Backend, cfg.Logger = theme, lcID, e.backend, e.logger
	res, err := preview.RunAndStreamToHost(e.client, st, cfg)
	if err != nil {
		e.logger.Warn("generative: live previewer skipped", "err", err)
		return err
	}
	e.mu.Lock()
	e.lastPreviewMesh = res.Surface
	e.mu.Unlock()
	e.logger.Info("generative: live 3D previewer updated", "tris", len(res.Surface.Indices)/3, "elapsedMs", res.Elapsed.Milliseconds(), "gpu", res.UsedGPU)
	return nil
}
