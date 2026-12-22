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
	case wire.EventDocumentActivated, wire.EventDocumentClosed:
		e.adoptDocument()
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
	case wire.EventFileDialogChosen:
		e.onReportPathChosen(raw)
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
		e.logger.Warn("generative: decode dockable window event failed", "err", err)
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
	default:
		return e.executeSpaceOrNavCommand(cmdID)
	}
}

func (e *Engine) executeSpaceOrNavCommand(cmdID string) error {
	switch cmdID {
	case ui.CmdEditModel:
		e.clearTargetSelection()
		return space.ShowSimplifyPanel(e.client, space.SimplifySpec{MaxFilletRadiusMM: 2, MaxHoleDiameterMM: 3})
	case ui.CmdObstacleOffset:
		e.clearTargetSelection()
		return space.ShowObstacleOffsetPanel(e.client)
	case ui.CmdAssignPreserve:
		return e.startRolePick(model.RolePreserve)
	case ui.CmdAssignObstacle:
		return e.startRolePick(model.RoleObstacle)
	case ui.CmdAssignStarting:
		return e.startRolePick(model.RoleStartingShape)
	default:
		return e.executeConditionsOrNavCommand(cmdID)
	}
}

func (e *Engine) executeConditionsOrNavCommand(cmdID string) error {
	switch cmdID {
	case ui.CmdAddSymmetry:
		return space.ShowSymmetryPanel(e.client, e.activeStudy())
	case ui.CmdAddConstraint:
		e.clearTargetSelection()
		return bc.ShowConstraintPanel(e.client)
	case ui.CmdAddLoad:
		e.clearTargetSelection()
		return bc.ShowLoadPanel(e.client)
	case ui.CmdCriteria:
		return e.syncWorkbench()
	case ui.CmdFinish:
		_, err := e.client.UI().ActivateParallelEnvironment("")
		return err
	default:
		return e.executeOutcomeCommand(cmdID)
	}
}

func (e *Engine) startRolePick(role model.BodyRole) error {
	e.clearTargetSelection()
	e.mu.Lock()
	e.drafts.target.role = role
	e.mu.Unlock()
	return space.BeginRolePick(e.client, role)
}

func (e *Engine) onViewportPicked(raw []byte) {
	var ev wire.ViewportPickedEvent
	if err := json.Unmarshal(raw, &ev); err != nil {
		e.logger.Warn("generative: decode viewport pick event failed", "err", err)
		return
	}
	if ev.Cancelled || ev.BodyKey == "" {
		return
	}
	e.recordViewportPickTarget(ev.BodyKey, ev.FaceKey)
}

func (e *Engine) recordViewportPickTarget(bodyKey, faceKey string) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.drafts.target.bodyKey = bodyKey
	if faceKey != "" {
		fk := strings.TrimPrefix(faceKey, bodyKey+":")
		e.drafts.target.faceKeys = []string{fk}
		e.drafts.target.faceRefs = []faceTargetRef{{bodyKey: bodyKey, faceKey: fk}}
	}
}

func (e *Engine) onPanelReferencesChanged(raw []byte) {
	var ev wire.PanelReferencesChangedEvent
	if err := json.Unmarshal(raw, &ev); err != nil {
		e.logger.Warn("generative: decode panel references event failed", "err", err)
		return
	}
	if len(ev.Refs) == 0 {
		return
	}
	e.recordPanelReferences(ev.ControlId, ev.Refs)
}

func (e *Engine) recordPanelReferences(ctrlID string, refs []string) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if ctrlID == space.CtrlSymmetryRef {
		e.drafts.symmetry.ref = refs[0]
		return
	}
	bodyKey, faces, pairs := parseEntityReferences(refs)
	if bodyKey != "" {
		e.drafts.target.bodyKey = bodyKey
	}
	if len(faces) > 0 {
		e.drafts.target.faceKeys = faces
		e.drafts.target.faceRefs = pairs
	}
}

func (e *Engine) onTaskPanelClosed(raw []byte) {
	var ev wire.TaskPanelClosedEvent
	if err := json.Unmarshal(raw, &ev); err != nil {
		e.logger.Warn("generative: decode task panel close event failed", "err", err)
		return
	}
	if !ev.Accepted {
		_, err := e.client.Interaction().CancelPick(space.PickRoleBodyID)
		e.logIfErr("cancel pick", err)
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
	e.persistAndRefresh()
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
	e.persistAndRefresh()
}

func (e *Engine) persistAndRefresh() {
	e.persistStudies()
	e.logIfErr("sync workbench", e.syncWorkbench())
	e.logIfErr("refresh preview", e.refreshPreviewIfActive())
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
		e.logIfErr("delete temporary defeature handle", e.client.TransientBRep().Delete(h))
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
	e.persistAndRefresh()
}

func (e *Engine) onPanelValueChanged(raw []byte) {
	var ev wire.PanelValueChangedEvent
	if err := json.Unmarshal(raw, &ev); err != nil {
		e.logger.Warn("generative: decode panel value event failed", "err", err)
		return
	}
	if e.handleExploreControl(ev) || e.handleSetupControl(ev) || e.handleStringPanelControl(ev) {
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
			e.logIfErr("highlight diagnostic entity", ui.HighlightDiagnosticEntity(e.client, entity))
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
	e.logIfErr("sync workbench", e.syncWorkbench())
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
	e.logIfErr("sync workbench", e.syncWorkbench())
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
