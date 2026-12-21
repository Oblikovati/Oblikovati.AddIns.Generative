// SPDX-License-Identifier: Apache-2.0

package engine

import (
	"encoding/json"
	"fmt"
	"strconv"
	"strings"

	"oblikovati.org/api/wire"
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
	case ui.CmdAddConstraint, ui.CmdAddLoad, ui.CmdCriteria, ui.CmdExplore:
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
	e.pendingRole = role
	e.pendingBodyKey = ""
	e.mu.Unlock()
	return space.BeginRolePick(e.client, role)
}

func (e *Engine) onViewportPicked(raw []byte) {
	var ev wire.ViewportPickedEvent
	if err := json.Unmarshal(raw, &ev); err != nil || ev.Cancelled || ev.BodyKey == "" {
		return
	}
	e.mu.Lock()
	e.pendingBodyKey = ev.BodyKey
	e.mu.Unlock()
}

func (e *Engine) onPanelReferencesChanged(raw []byte) {
	var ev wire.PanelReferencesChangedEvent
	if err := json.Unmarshal(raw, &ev); err != nil || len(ev.Refs) == 0 {
		return
	}
	e.mu.Lock()
	e.pendingBodyKey = ev.Refs[0]
	e.mu.Unlock()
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
	role, key, offset := e.pendingRole, e.pendingBodyKey, e.pendingOffsetMM
	st := e.studies.ActiveStudy()
	e.mu.Unlock()
	if panelID == space.TaskAssignRoleID && key != "" && role != "" {
		if err := space.ApplyRoleOverlay(e.client, st, space.BodyTarget{Key: key, Name: key, Index: 0}, role); err != nil {
			e.logger.Error("generative: apply role overlay failed", "bodyKey", key, "err", err)
			return
		}
		e.persistStudies()
		_ = e.syncWorkbench()
	}
	if panelID == space.TaskObstacleOffsetID && key != "" {
		if _, err := space.CreateObstacleOffset(e.client, e.offsets, st, space.BodyTarget{Key: key, Name: key, Index: 0}, nil, offset); err != nil {
			e.logger.Error("generative: apply obstacle offset failed", "bodyKey", key, "err", err)
			return
		}
		e.persistStudies()
	}
}

func (e *Engine) onPanelValueChanged(raw []byte) {
	var ev wire.PanelValueChangedEvent
	if err := json.Unmarshal(raw, &ev); err != nil {
		return
	}
	if ev.ControlId == "study:resolution" {
		e.setStudyResolution(ev.Value)
		return
	}
	val, err := strconv.ParseFloat(strings.TrimSpace(ev.Value), 64)
	if err != nil {
		e.logger.Warn("generative: non-numeric panel value", "controlId", ev.ControlId, "value", ev.Value)
		return
	}
	e.applyNumericPanelEdit(ev.ControlId, val)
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
	if ctrlID == "offset:mm" {
		e.mu.Lock()
		e.pendingOffsetMM = val
		e.mu.Unlock()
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

func (e *Engine) onBrowserNode(raw []byte) {
	var ev wire.BrowserNodeEvent
	if err := json.Unmarshal(raw, &ev); err != nil {
		return
	}
	ref, ok := ui.ParseNodeRef(ev.Node)
	if !ok {
		return
	}
	if ref.Kind == ui.NodeStudy {
		e.mu.Lock()
		e.studies.ActiveStudyID = ref.StudyID
		e.mu.Unlock()
		_ = e.syncWorkbench()
	}
	if ref.Kind == ui.NodeBody && ref.EntityID != "" {
		_ = ui.HighlightDiagnosticEntity(e.client, ref.EntityID)
	}
}

func (e *Engine) onThemeChanged(raw []byte) {
	var ev wire.ThemeChangedEvent
	if err := json.Unmarshal(raw, &ev); err != nil {
		return
	}
	if err := space.RefreshRoleOverlays(e.client, e.activeStudy()); err != nil {
		e.logger.Warn("generative: refresh overlays on theme change failed", "theme", ev.Theme.Name, "err", err)
	}
}

func (e *Engine) addStudyAndSync() error {
	e.mu.Lock()
	e.studies.AddStudy("")
	e.mu.Unlock()
	e.persistStudies()
	return e.syncWorkbench()
}

func (e *Engine) cloneActiveStudy() error {
	e.mu.Lock()
	_, err := e.studies.CloneActiveStudy()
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
