// SPDX-License-Identifier: Apache-2.0

package engine

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"

	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/preview"
	"oblikovati.org/generative/generative/space"
	"oblikovati.org/generative/generative/ui"
)

type eventEnvelope struct {
	Type string `json:"type"`
}

func (e *Engine) dispatchEvent(raw []byte) {
	var hdr eventEnvelope
	if err := json.Unmarshal(raw, &hdr); err != nil || hdr.Type == "" {
		e.logger.Warn("generative: ignored malformed host event", "err", err)
		return
	}
	if e.dispatchInteractiveEvent(hdr.Type, raw) {
		return
	}
	e.dispatchWorkbenchEvent(hdr.Type, raw)
}

func (e *Engine) dispatchWorkbenchEvent(evType string, raw []byte) {
	switch evType {
	case wire.EventEnvironmentChanged:
		e.onEnvironmentChanged(raw)
	case wire.EventDockableWindowChanged:
		e.onDockableWindowChanged(raw)
	case wire.EventCommandStarted:
		e.onCommandStarted(raw)
	case wire.EventBrowserNode:
		e.onBrowserNode(raw)
	case wire.EventThemeChanged:
		e.onThemeChanged(raw)
	}
}

func (e *Engine) dispatchInteractiveEvent(evType string, raw []byte) bool {
	switch evType {
	case wire.EventPanelValueChanged:
		e.onPanelValueChanged(raw)
	case wire.EventPanelReferencesChanged:
		e.onPanelReferencesChanged(raw)
	case wire.EventViewportPicked:
		e.onViewportPicked(raw)
	case wire.EventTaskPanelClosed:
		e.onTaskPanelClosed(raw)
	default:
		return false
	}
	return true
}

func (e *Engine) onEnvironmentChanged(raw []byte) {
	var ev wire.EnvironmentChangedEvent
	if err := json.Unmarshal(raw, &ev); err != nil {
		e.logger.Warn("generative: decode environment event failed", "err", err)
		return
	}
	if err := e.enterEnvironment(isGenerativeEnv(ev.ID)); err != nil {
		e.logger.Error("generative: environment transition failed", "envId", ev.ID, "err", err)
	}
}

func (e *Engine) onDockableWindowChanged(raw []byte) {
	var ev wire.DockableWindowChangedEvent
	if err := json.Unmarshal(raw, &ev); err != nil {
		return
	}
	e.mu.Lock()
	if ev.ID == ui.InspectorDockID {
		e.inspectorVisible = ev.Visible
	}
	if ev.ID == ui.MonitorDockID {
		e.monitorVisible = ev.Visible
	}
	e.mu.Unlock()
}

func (e *Engine) onCommandStarted(raw []byte) {
	var ev wire.CommandStartedEvent
	if err := json.Unmarshal(raw, &ev); err != nil {
		e.logger.Warn("generative: decode command event failed", "err", err)
		return
	}
	if err := e.executeCommand(ev.Command); err != nil {
		e.logger.Error("generative: command failed", "command", ev.Command, "err", err)
	}
}

func (e *Engine) executeCommand(cmdID string) error {
	switch cmdID {
	case ui.CmdNewStudy:
		return e.addStudyAndSync()
	case ui.CmdCloneStudy:
		return e.cloneActiveStudy()
	case ui.CmdRunPreCheck:
		return e.runPreCheck()
	case ui.CmdPreviewer:
		return e.toggleLivePreviewer()
	case ui.CmdEditModel:
		return space.ShowSimplifyPanel(e.client, space.SimplifySpec{MaxFilletRadiusMM: 2, MaxHoleDiameterMM: 3})
	case ui.CmdObstacleOffset:
		return space.ShowObstacleOffsetPanel(e.client)
	default:
		return e.executeSpaceOrNavCommand(cmdID)
	}
}

func (e *Engine) executeSpaceOrNavCommand(cmdID string) error {
	switch cmdID {
	case ui.CmdAssignPreserve:
		return e.startRolePick(model.RolePreserve)
	case ui.CmdAssignObstacle:
		return e.startRolePick(model.RoleObstacle)
	case ui.CmdAssignStarting:
		return e.startRolePick(model.RoleStartingShape)
	case ui.CmdAddSymmetry:
		return space.ShowSymmetryPanel(e.client, e.activeStudy())
	default:
		return e.executeConditionsOrNavCommand(cmdID)
	}
}

func (e *Engine) executeConditionsOrNavCommand(cmdID string) error {
	switch cmdID {
	case ui.CmdAddConstraint:
		return bc.ShowConstraintPanel(e.client)
	case ui.CmdAddLoad:
		return bc.ShowLoadPanel(e.client)
	case ui.CmdCriteria, ui.CmdExplore:
		return e.syncWorkbench()
	case ui.CmdFinish:
		_, err := e.client.UI().ActivateParallelEnvironment("")
		return err
	default:
		return fmt.Errorf("generative: unknown command %q (expected registered generative.* command)", cmdID)
	}
}

func (e *Engine) startRolePick(role model.BodyRole) error {
	e.mu.Lock()
	e.drafts.target.role = role
	e.drafts.target.bodyKey = ""
	e.drafts.target.faceKeys = nil
	e.mu.Unlock()
	return space.BeginRolePick(e.client, role)
}

func (e *Engine) onViewportPicked(raw []byte) {
	var ev wire.ViewportPickedEvent
	if err := json.Unmarshal(raw, &ev); err != nil || ev.Cancelled || ev.BodyKey == "" {
		return
	}
	e.mu.Lock()
	e.drafts.target.bodyKey = ev.BodyKey
	if ev.FaceKey != "" {
		e.drafts.target.faceKeys = []string{ev.FaceKey}
	}
	e.mu.Unlock()
}

func (e *Engine) onPanelReferencesChanged(raw []byte) {
	var ev wire.PanelReferencesChangedEvent
	if err := json.Unmarshal(raw, &ev); err != nil || len(ev.Refs) == 0 {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if ev.ControlId == space.CtrlSymmetryRef {
		e.drafts.symmetry.ref = ev.Refs[0]
		return
	}
	bodyKey, faces := parseEntityReferences(ev.Refs)
	if bodyKey != "" {
		e.drafts.target.bodyKey = bodyKey
	}
	if len(faces) > 0 {
		e.drafts.target.faceKeys = faces
	}
}

func (e *Engine) onTaskPanelClosed(raw []byte) {
	var ev wire.TaskPanelClosedEvent
	if err := json.Unmarshal(raw, &ev); err != nil {
		return
	}
	if !ev.Accepted {
		_, _ = e.client.Interaction().CancelPick(space.PickRoleBodyID)
		return
	}
	e.applyAcceptedTaskPanel(ev.ID)
}

func (e *Engine) applyAcceptedTaskPanel(panelID string) {
	e.mu.Lock()
	drafts := e.drafts
	lcID := e.activeLoadCaseID
	st := e.studies.ActiveStudy()
	e.mu.Unlock()
	switch panelID {
	case space.TaskAssignRoleID:
		e.applyRoleDraft(st, drafts.target)
	case space.TaskObstacleOffsetID:
		e.applyOffsetDraft(st, drafts.target)
	case space.TaskSimplifyID:
		e.applySimplifyDraft(drafts.target)
	default:
		e.applySymmetryOrBCDraft(panelID, st, lcID, drafts)
	}
}

func (e *Engine) applySymmetryOrBCDraft(panelID string, st *model.Study, lcID string, drafts panelDrafts) {
	switch panelID {
	case space.TaskSymmetryID:
		e.applySymmetryDraft(st, drafts.symmetry)
	case bc.TaskConstraintID:
		e.applyConstraintDraft(st, lcID, drafts.target, drafts.constraint)
	case bc.TaskLoadID:
		e.applyLoadDraft(st, lcID, drafts.target, drafts.load)
	}
}

func (e *Engine) resolveBodyTarget(key string) (space.BodyTarget, []string, error) {
	list, err := e.client.Body().List()
	if err != nil {
		return space.BodyTarget{}, nil, err
	}
	for i, b := range list.Bodies {
		if b.Key == key {
			return space.BodyTarget{Key: b.Key, Name: b.Name, Index: i}, b.FaceKeys, nil
		}
	}
	return space.BodyTarget{}, nil, fmt.Errorf("generative: body key %q not found in host document (expected live BodyInfo.Key)", key)
}

func (e *Engine) applyRoleDraft(st *model.Study, draft targetDraft) {
	if draft.bodyKey == "" || draft.role == "" {
		return
	}
	target, _, err := e.resolveBodyTarget(draft.bodyKey)
	if err != nil {
		e.logger.Error("generative: resolve body for role failed", "bodyKey", draft.bodyKey, "err", err)
		return
	}
	if err := space.ApplyRoleOverlay(e.client, st, target, draft.role); err != nil {
		e.logger.Error("generative: apply role overlay failed", "bodyKey", target.Key, "err", err)
		return
	}
	e.persistStudies()
	_ = e.syncWorkbench()
	_ = e.refreshPreviewIfActive()
}

func (e *Engine) applyOffsetDraft(st *model.Study, draft targetDraft) {
	if draft.bodyKey == "" {
		return
	}
	target, allFaces, err := e.resolveBodyTarget(draft.bodyKey)
	if err != nil {
		e.logger.Error("generative: resolve body for offset failed", "bodyKey", draft.bodyKey, "err", err)
		return
	}
	faces := draft.faceKeys
	if len(faces) == 0 {
		faces = allFaces
	}
	if _, err := space.CreateObstacleOffset(e.client, e.offsets, st, target, faces, draft.offsetMM); err != nil {
		e.logger.Error("generative: apply obstacle offset failed", "bodyKey", target.Key, "err", err)
		return
	}
	e.persistStudies()
	_ = e.syncWorkbench()
	_ = e.refreshPreviewIfActive()
}

func (e *Engine) applySimplifyDraft(draft targetDraft) {
	if draft.bodyKey == "" {
		return
	}
	target, _, err := e.resolveBodyTarget(draft.bodyKey)
	if err != nil {
		e.logger.Error("generative: resolve body for simplify failed", "bodyKey", draft.bodyKey, "err", err)
		return
	}
	if h, err := space.DefeatureBody(e.client, target.Index, draft.faceKeys); err != nil {
		e.logger.Error("generative: defeature body failed", "bodyKey", target.Key, "err", err)
	} else {
		_ = e.client.TransientBRep().Delete(h)
	}
}

func (e *Engine) applySymmetryDraft(st *model.Study, draft symmetryDraft) {
	var err error
	if draft.kind == model.SymmetryCyclic {
		err = space.AddCyclicSymmetry(st, "CYC_AXIS", "Cyclic Axis", types.Vector{Z: 1}, draft.cyclicOrder)
	} else if draft.ref != "" {
		err = space.AddWorkPlaneSymmetry(e.client, st, draft.ref)
	}
	if err != nil {
		e.logger.Error("generative: apply symmetry failed", "kind", draft.kind, "err", err)
		return
	}
	e.persistStudies()
	_ = e.syncWorkbench()
	_ = e.refreshPreviewIfActive()
}

func (e *Engine) onPanelValueChanged(raw []byte) {
	var ev wire.PanelValueChangedEvent
	if err := json.Unmarshal(raw, &ev); err != nil {
		return
	}
	if e.handleStringPanelControl(ev) {
		return
	}
	val, err := strconv.ParseFloat(strings.TrimSpace(ev.Value), 64)
	if err != nil {
		e.logger.Warn("generative: non-numeric panel value", "controlId", ev.ControlId, "value", ev.Value)
		return
	}
	e.applyNumericPanelEdit(ev.ControlId, val)
}

func (e *Engine) handleStringPanelControl(ev wire.PanelValueChangedEvent) bool {
	switch ev.ControlId {
	case ui.CtrlPreCheckTable:
		if entity := ui.ParsePreCheckRowEntity(ev.Value); entity != "" {
			_ = ui.HighlightDiagnosticEntity(e.client, entity)
		}
	case ui.CtrlResolution:
		e.setStudyResolution(ev.Value)
	case space.CtrlSymmetryKind:
		e.mu.Lock()
		e.drafts.symmetry.kind = model.SymmetryKind(ev.Value)
		e.mu.Unlock()
	default:
		return e.handleBCPanelStringControl(ev)
	}
	return true
}

func (e *Engine) setStudyResolution(raw string) {
	e.mu.Lock()
	if st := e.studies.ActiveStudy(); st != nil {
		st.Resolution = model.SynthesisResolution(raw)
	}
	e.mu.Unlock()
	e.persistStudies()
	_ = e.syncWorkbench()
}

func (e *Engine) applyNumericPanelEdit(ctrlID string, val float64) {
	if e.applyDraftNumericEdit(ctrlID, val) {
		return
	}
	e.mu.Lock()
	st := e.studies.ActiveStudy()
	err := st.SetObjectiveField(model.ObjectiveField(ctrlID), val)
	e.mu.Unlock()
	if err != nil {
		e.logger.Warn("generative: rejected panel edit", "controlId", ctrlID, "err", err)
		return
	}
	e.persistStudies()
	_ = e.syncWorkbench()
}

func (e *Engine) applyDraftNumericEdit(ctrlID string, val float64) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	switch ctrlID {
	case space.CtrlOffsetMM:
		e.drafts.target.offsetMM = val
	case space.CtrlSymmetryOrder:
		e.drafts.symmetry.cyclicOrder = int(val)
	default:
		return e.applyBCDraftNumericEdit(ctrlID, val)
	}
	return true
}

func (e *Engine) onBrowserNode(raw []byte) {
	var ev wire.BrowserNodeEvent
	if err := json.Unmarshal(raw, &ev); err != nil {
		return
	}
	ref, ok := ui.ParseNodeRef(ev.Node)
	if !ok {
		return
	}
	switch ref.Kind {
	case ui.NodeStudy:
		e.selectStudyAndCase(ref.StudyID, "")
	case ui.NodeLoadCase:
		e.selectStudyAndCase(ref.StudyID, ref.EntityID)
		e.refreshBoundaryGlyphs()
	case ui.NodeBody:
		if ref.EntityID != "" {
			_ = ui.HighlightDiagnosticEntity(e.client, ref.EntityID)
		}
	}
}

func (e *Engine) selectStudyAndCase(studyID, loadCaseID string) {
	e.mu.Lock()
	e.studies.ActiveStudyID = studyID
	e.activeLoadCaseID = loadCaseID
	e.mu.Unlock()
	_ = e.syncWorkbench()
}

func (e *Engine) onThemeChanged(raw []byte) {
	var ev wire.ThemeChangedEvent
	if err := json.Unmarshal(raw, &ev); err != nil {
		return
	}
	e.mu.Lock()
	e.themeKind = types.ThemeKind(ev.Theme.Kind)
	e.mu.Unlock()
	if err := space.RefreshRoleOverlays(e.client, e.activeStudy()); err != nil {
		e.logger.Warn("generative: refresh overlays on theme change failed", "theme", ev.Theme.Name, "err", err)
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
	e.mu.Unlock()
	_, _ = e.client.Commands().SetState(wire.SetCommandStateArgs{ID: ui.CmdPreviewer, Active: active})
	if !active {
		return e.client.Graphics().Delete(preview.PreviewGraphicsID)
	}
	return e.refreshPreviewIfActive()
}

func (e *Engine) refreshPreviewIfActive() error {
	e.mu.Lock()
	active, theme, st := e.previewActive, e.themeKind, e.studies.ActiveStudy()
	e.mu.Unlock()
	if !active || st == nil {
		return nil
	}
	cfg := preview.DefaultConfig()
	cfg.Theme, cfg.Backend, cfg.Logger = theme, e.backend, e.logger
	res, err := preview.RunAndStreamToHost(e.client, st, cfg)
	if err != nil {
		e.logger.Warn("generative: live previewer skipped", "err", err)
		return err
	}
	e.logger.Info("generative: live 3D previewer updated", "tris", len(res.Surface.Indices)/3, "elapsedMs", res.Elapsed.Milliseconds(), "gpu", res.UsedGPU)
	return nil
}
