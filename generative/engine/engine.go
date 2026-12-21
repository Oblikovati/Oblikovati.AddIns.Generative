// SPDX-License-Identifier: Apache-2.0

// Package engine coordinates the Oblikovati Generative Design add-in lifecycle,
// FIFO off-thread host event/command processing, study state, and workbench UI.
package engine

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"strconv"
	"strings"
	"sync"

	"oblikovati.org/api/client"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/space"
	"oblikovati.org/generative/generative/ui"
)

const eventQueueDepth = 64

type eventEnvelope struct {
	Type string `json:"type"`
}

type automationHandler func([]byte) ([]byte, error)

// Engine owns the active Generative Design session, study set, host client,
// and a single FIFO worker goroutine that preserves event ordering.
type Engine struct {
	client     *client.Client
	mu         sync.Mutex
	closed     bool
	eventCh    chan []byte
	doneCh     chan struct{}
	studies    *model.StudySet
	themeKind  string
	automation map[string]automationHandler
}

// NewEngine constructs an Engine bound to the given host RPC caller and starts
// its FIFO event worker loop.
//
//	eng := engine.NewEngine(caller)
func NewEngine(caller client.Caller) *Engine {
	e := &Engine{
		client:    client.New(caller),
		eventCh:   make(chan []byte, eventQueueDepth),
		doneCh:    make(chan struct{}),
		studies:   model.NewDefaultStudySet(),
		themeKind: "dark",
	}
	go e.runEventLoop()
	return e
}

// Start registers the Generative Design workbench and initializes StartupWithEnvironment
// docks in hidden state (Visible=false) so cold startup stays clutter-free (#3).
//
//	err := eng.Start()
func (e *Engine) Start() error {
	if e.isClosed() {
		return nil
	}
	if err := ui.RegisterWorkbench(e.client); err != nil {
		return err
	}
	e.restoreFromDocument()
	return e.syncWorkbench(false)
}

// Shutdown closes the FIFO event queue and waits for all queued events to drain.
//
//	eng.Shutdown()
func (e *Engine) Shutdown() {
	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return
	}
	e.closed = true
	close(e.eventCh)
	e.mu.Unlock()
	<-e.doneCh
}

// Notify enqueues a host push-event payload onto the FIFO worker loop.
//
//	eng.Notify(rawEventJSON)
func (e *Engine) Notify(raw []byte) {
	if len(raw) == 0 {
		return
	}
	payload := append([]byte(nil), raw...)
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return
	}
	e.eventCh <- payload
}

// Automation dispatches registered cross-add-in RPC methods (populated in M6-F26 #26).
//
//	_, err := eng.Automation("generative.status", nil)
func (e *Engine) Automation(method string, req []byte) ([]byte, error) {
	if fn, ok := e.automation[method]; ok {
		return fn(req)
	}
	return nil, fmt.Errorf("generative: automation method %q is not available in v0.1 (tracked in M6-F26 #26; expected none)", method)
}

func (e *Engine) runEventLoop() {
	defer close(e.doneCh)
	for raw := range e.eventCh {
		e.dispatchEvent(raw)
	}
}

func (e *Engine) dispatchEvent(raw []byte) {
	var hdr eventEnvelope
	if err := json.Unmarshal(raw, &hdr); err != nil || hdr.Type == "" {
		slog.Warn("generative: ignored malformed host event", "err", err)
		return
	}
	switch hdr.Type {
	case wire.EventCommandStarted:
		e.onCommandStarted(raw)
	case wire.EventPanelValueChanged:
		e.onPanelValueChanged(raw)
	case wire.EventBrowserNode:
		e.onBrowserNode(raw)
	case wire.EventThemeChanged:
		e.onThemeChanged(raw)
	}
}

func (e *Engine) onCommandStarted(raw []byte) {
	var ev wire.CommandStartedEvent
	if err := json.Unmarshal(raw, &ev); err != nil {
		slog.Warn("generative: decode command event failed", "err", err)
		return
	}
	if err := e.executeCommand(ev.Command); err != nil {
		slog.Error("generative: command failed", "command", ev.Command, "err", err)
	}
}

func (e *Engine) executeCommand(cmdID string) error {
	switch cmdID {
	case ui.CmdNewStudy:
		e.mu.Lock()
		e.studies.AddStudy("")
		e.mu.Unlock()
		return e.syncWorkbench(true)
	case ui.CmdCloneStudy:
		return e.cloneActiveStudy()
	case ui.CmdSaveStudies:
		return e.saveStudies()
	case ui.CmdRunPreCheck:
		return e.runPreCheck()
	default:
		return e.executePrepOrNavCommand(cmdID)
	}
}

func (e *Engine) executePrepOrNavCommand(cmdID string) error {
	switch cmdID {
	case ui.CmdEditModel:
		return space.ShowSimplifyPanel(e.client, space.SimplifySpec{MaxFilletRadiusMM: 2, MaxHoleDiameterMM: 3})
	case ui.CmdAssignPreserve:
		return space.BeginRolePick(e.client, model.RolePreserve)
	case ui.CmdAssignObstacle:
		return space.BeginRolePick(e.client, model.RoleObstacle)
	case ui.CmdAssignStarting:
		return space.BeginRolePick(e.client, model.RoleStartingShape)
	default:
		return e.executeNavCommand(cmdID)
	}
}

func (e *Engine) executeNavCommand(cmdID string) error {
	switch cmdID {
	case ui.CmdAddSymmetry:
		return space.ShowSymmetryPanel(e.client, e.activeStudy())
	case ui.CmdCriteria, ui.CmdExplore:
		return e.syncWorkbench(true)
	case ui.CmdFinish:
		_, err := e.client.UI().ActivateParallelEnvironment("")
		return err
	default:
		return fmt.Errorf("generative: unhandled command %q", cmdID)
	}
}

func (e *Engine) onPanelValueChanged(raw []byte) {
	var ev wire.PanelValueChangedEvent
	if err := json.Unmarshal(raw, &ev); err != nil {
		slog.Warn("generative: decode panel value event failed", "err", err)
		return
	}
	val, err := strconv.ParseFloat(strings.TrimSpace(ev.Value), 64)
	if err != nil {
		slog.Warn("generative: non-numeric panel value", "controlId", ev.ControlId, "value", ev.Value)
		return
	}
	if err := e.applyPanelEdit(ev.ControlId, val); err != nil {
		slog.Warn("generative: rejected panel edit", "controlId", ev.ControlId, "err", err)
		return
	}
	if err := e.syncWorkbench(true); err != nil {
		slog.Error("generative: refresh after panel edit failed", "err", err)
	}
}

func (e *Engine) applyPanelEdit(ctrlID string, val float64) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	st := e.studies.ActiveStudy()
	if st == nil {
		return nil
	}
	return st.SetObjectiveField(model.ObjectiveField(ctrlID), val)
}

func (e *Engine) onBrowserNode(raw []byte) {
	var ev wire.BrowserNodeEvent
	if err := json.Unmarshal(raw, &ev); err != nil {
		slog.Warn("generative: decode browser event failed", "err", err)
		return
	}
	ref, ok := ui.ParseNodeRef(ev.Node)
	if !ok || ref.Kind != ui.NodeStudy {
		return
	}
	e.mu.Lock()
	e.studies.ActiveStudyID = ref.StudyID
	e.mu.Unlock()
	if err := e.syncWorkbench(true); err != nil {
		slog.Error("generative: refresh after browser select failed", "err", err)
	}
}

func (e *Engine) onThemeChanged(raw []byte) {
	var ev wire.ThemeChangedEvent
	if err := json.Unmarshal(raw, &ev); err != nil {
		slog.Warn("generative: decode theme event failed", "err", err)
		return
	}
	e.mu.Lock()
	e.themeKind = ev.Theme.Kind
	e.mu.Unlock()
	slog.Info("generative: synced host theme", "theme", ev.Theme.Name, "kind", ev.Theme.Kind)
}

func (e *Engine) cloneActiveStudy() error {
	e.mu.Lock()
	_, err := e.studies.CloneActiveStudy()
	e.mu.Unlock()
	if err != nil {
		return err
	}
	return e.syncWorkbench(true)
}

func (e *Engine) saveStudies() error {
	e.mu.Lock()
	set := e.studies
	e.mu.Unlock()
	return model.SaveStudySet(e.client, 0, set)
}

func (e *Engine) runPreCheck() error {
	rep := model.EvaluatePreCheck(e.activeStudy(), space.TransientBRepOverlapChecker{Client: e.client})
	return ui.ShowMonitorAndPreCheck(e.client, rep, nil, true)
}

func (e *Engine) restoreFromDocument() {
	loaded, err := model.LoadStudySet(e.client, 0)
	if err != nil {
		slog.Warn("generative: load document studies failed", "err", err)
		return
	}
	if loaded == nil {
		return
	}
	e.mu.Lock()
	e.studies = loaded
	e.mu.Unlock()
}

func (e *Engine) syncWorkbench(docksVisible bool) error {
	e.mu.Lock()
	set := e.studies
	active := set.ActiveStudy()
	e.mu.Unlock()
	if err := ui.RefreshStudyBrowser(e.client, set); err != nil {
		return err
	}
	if err := ui.RefreshStudyInspector(e.client, active, docksVisible); err != nil {
		return err
	}
	rep := model.EvaluatePreCheck(active, nil)
	return ui.ShowMonitorAndPreCheck(e.client, rep, nil, docksVisible)
}

func (e *Engine) activeStudy() *model.Study {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.studies.ActiveStudy()
}

func (e *Engine) isClosed() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.closed
}
