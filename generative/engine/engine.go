// SPDX-License-Identifier: Apache-2.0

// Package engine coordinates the Oblikovati Generative Design add-in lifecycle,
// off-thread host RPC dispatch, study state, workbench UI, and automation RPCs.
package engine

import (
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"sync"

	"oblikovati.org/api/client"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/ui"
)

type eventEnvelope struct {
	Type string `json:"type"`
}

// StatusResponse reports the add-in runtime state for automation callers.
type StatusResponse struct {
	AddInID       string `json:"addInId"`
	Version       string `json:"version"`
	Active        bool   `json:"active"`
	ActiveStudyID string `json:"activeStudyId"`
	StudyCount    int    `json:"studyCount"`
}

// Engine owns the active Generative Design session, study set, host client,
// and WaitGroup-tracked background workers.
type Engine struct {
	client  *client.Client
	mu      sync.Mutex
	eventMu sync.Mutex
	closed  bool
	wg      sync.WaitGroup
	studies *model.StudySet
}

// NewEngine constructs an Engine bound to the given host RPC caller.
//
//	eng := engine.NewEngine(caller)
func NewEngine(caller client.Caller) *Engine {
	return &Engine{
		client:  client.New(caller),
		studies: model.NewDefaultStudySet(),
	}
}

// Start registers the Generative Design workbench and refreshes all docks.
// Callers must invoke Start off the host session goroutine.
//
//	err := eng.Start()
func (e *Engine) Start() error {
	if !e.enterWorker() {
		return nil
	}
	defer e.wg.Done()
	if err := ui.RegisterWorkbench(e.client); err != nil {
		return err
	}
	e.restoreFromDocument()
	return e.refreshAllUI()
}

// Shutdown marks the engine closed and waits for active background workers.
//
//	eng.Shutdown()
func (e *Engine) Shutdown() {
	e.mu.Lock()
	e.closed = true
	e.mu.Unlock()
	e.wg.Wait()
}

// Notify parses a host event payload and dispatches handling off-thread.
//
//	eng.Notify(rawEventJSON)
func (e *Engine) Notify(raw []byte) {
	var hdr eventEnvelope
	if err := json.Unmarshal(raw, &hdr); err != nil || hdr.Type == "" {
		return
	}
	payload := append([]byte(nil), raw...)
	if !e.enterWorker() {
		return
	}
	go func() {
		defer e.wg.Done()
		e.handleEvent(hdr.Type, payload)
	}()
}

// Automation handles cross-add-in RPC requests dispatched via ObkAddInAutomation.
//
//	out, err := eng.Automation("generative.status", nil)
func (e *Engine) Automation(method string, _ []byte) ([]byte, error) {
	if method == "" {
		return nil, errors.New("generative: automation method must not be empty")
	}
	switch method {
	case "generative.status":
		return e.marshalStatus()
	case "generative.study.list":
		return e.marshalStudies()
	case "generative.precheck":
		return e.marshalPreCheck()
	default:
		return nil, fmt.Errorf("generative: unknown automation method %q", method)
	}
}

func (e *Engine) marshalStatus() ([]byte, error) {
	e.mu.Lock()
	resp := StatusResponse{
		AddInID:       "org.oblikovati.generative",
		Version:       "0.1.0",
		Active:        !e.closed,
		ActiveStudyID: e.studies.ActiveStudyID,
		StudyCount:    len(e.studies.Studies),
	}
	e.mu.Unlock()
	return json.Marshal(resp)
}

func (e *Engine) marshalStudies() ([]byte, error) {
	e.mu.Lock()
	set := e.studies
	e.mu.Unlock()
	return model.MarshalStudySet(set)
}

func (e *Engine) marshalPreCheck() ([]byte, error) {
	e.mu.Lock()
	rep := model.EvaluatePreCheck(e.studies.ActiveStudy())
	e.mu.Unlock()
	return json.Marshal(rep)
}

func (e *Engine) enterWorker() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return false
	}
	e.wg.Add(1)
	return true
}

func (e *Engine) restoreFromDocument() {
	loaded, err := model.LoadStudySet(e.client, 0)
	if err != nil || loaded == nil {
		return
	}
	e.mu.Lock()
	e.studies = loaded
	e.mu.Unlock()
}

func (e *Engine) refreshAllUI() error {
	e.mu.Lock()
	set := e.studies
	active := set.ActiveStudy()
	e.mu.Unlock()
	if err := ui.RefreshStudyBrowser(e.client, set); err != nil {
		return err
	}
	return ui.RefreshStudyInspector(e.client, active)
}

func (e *Engine) handleEvent(evType string, raw []byte) {
	e.eventMu.Lock()
	defer e.eventMu.Unlock()
	switch evType {
	case wire.EventCommandStarted:
		var ev wire.CommandStartedEvent
		if json.Unmarshal(raw, &ev) == nil {
			e.handleCommand(ev.Command)
		}
	case wire.EventPanelValueChanged:
		var ev wire.PanelValueChangedEvent
		if json.Unmarshal(raw, &ev) == nil {
			e.handlePanelValue(ev)
		}
	case wire.EventBrowserNode:
		var ev wire.BrowserNodeEvent
		if json.Unmarshal(raw, &ev) == nil {
			e.handleBrowserSelect(ev.Node)
		}
	}
}

func (e *Engine) handleCommand(cmdID string) {
	switch cmdID {
	case ui.CmdNewStudy:
		e.mu.Lock()
		e.studies.AddStudy("")
		e.mu.Unlock()
		_ = e.refreshAllUI()
	case ui.CmdCloneStudy:
		e.mu.Lock()
		_, _ = e.studies.CloneActiveStudy()
		e.mu.Unlock()
		_ = e.refreshAllUI()
	case ui.CmdSaveStudies:
		e.mu.Lock()
		set := e.studies
		e.mu.Unlock()
		_ = model.SaveStudySet(e.client, 0, set)
	case ui.CmdRunPreCheck:
		e.runPreCheckToUI()
	}
}

func (e *Engine) runPreCheckToUI() {
	e.mu.Lock()
	rep := model.EvaluatePreCheck(e.studies.ActiveStudy())
	e.mu.Unlock()
	_ = ui.ShowPreCheckDiagnostics(e.client, rep)
}

func (e *Engine) handlePanelValue(ev wire.PanelValueChangedEvent) {
	val, err := strconv.ParseFloat(strings.TrimSpace(ev.Value), 64)
	if err != nil {
		return
	}
	e.mu.Lock()
	st := e.studies.ActiveStudy()
	updated := applyObjectiveValue(st, ev.ControlId, val)
	e.mu.Unlock()
	if updated {
		_ = e.refreshAllUI()
	}
}

func applyObjectiveValue(st *model.Study, ctrlID string, val float64) bool {
	if st == nil {
		return false
	}
	switch ctrlID {
	case ui.CtrlSafetyFactor:
		st.Objective.SafetyFactor = val
	case ui.CtrlTargetMass:
		st.Objective.TargetMassKg = val
	case ui.CtrlMaxDisplacement:
		st.Objective.MaxDisplacementMM = val
	case ui.CtrlMinModalHz:
		st.Objective.MinModalHz = val
	case ui.CtrlMinBuckling:
		st.Objective.MinBucklingFactor = val
	default:
		return false
	}
	return true
}

func (e *Engine) handleBrowserSelect(nodeID string) {
	if !strings.HasPrefix(nodeID, "study:") {
		return
	}
	sid := strings.TrimPrefix(nodeID, "study:")
	e.mu.Lock()
	e.studies.ActiveStudyID = sid
	e.mu.Unlock()
	_ = e.refreshAllUI()
}
