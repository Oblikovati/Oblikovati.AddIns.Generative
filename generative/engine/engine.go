// SPDX-License-Identifier: Apache-2.0

// Package engine coordinates the Oblikovati Generative Design add-in lifecycle,
// FIFO off-thread host event/command processing, study state, and workbench UI.
package engine

import (
	"fmt"
	"io"
	"log/slog"
	"sync"

	"oblikovati.org/api/client"
	"oblikovati.org/generative/generative/meta"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/space"
	"oblikovati.org/generative/generative/ui"
)

const eventQueueDepth = 64

// prepDraft holds active TaskPanel draft inputs while a floating dialog is open.
type prepDraft struct {
	role           model.BodyRole
	bodyKey        string
	faceKeys       []string
	offsetMM       float64
	symKind        model.SymmetryKind
	symRef         string
	cyclicOrder    int
	constraintKind model.ConstraintKind
	pinRadial      bool
	pinAxial       bool
	pinTangent     bool
	loadKind       model.LoadKind
	loadMag        float64
	loadDir        [3]float64
}

// Engine owns the active Generative Design session, study set, host client,
// transient offset registry, and a single FIFO worker goroutine.
type Engine struct {
	client           *client.Client
	logger           *slog.Logger
	mu               sync.Mutex
	closed           bool
	inEnv            bool
	inspectorVisible bool
	monitorVisible   bool
	previewActive    bool
	draft            prepDraft
	eventCh          chan []byte
	doneCh           chan struct{}
	studies          *model.StudySet
	offsets          *space.OffsetRegistry
}

// NewEngine constructs an Engine with a silent JSON logger and starts its FIFO loop.
//
//	eng := engine.NewEngine(caller)
func NewEngine(caller client.Caller) *Engine {
	return NewEngineWithLogger(caller, slog.New(slog.NewJSONHandler(io.Discard, nil)))
}

func defaultPrepDraft() prepDraft {
	return prepDraft{
		offsetMM:       2.0,
		symKind:        model.SymmetryPlanar,
		cyclicOrder:    4,
		constraintKind: model.ConstraintFixed,
		pinRadial:      true,
		pinAxial:       true,
		loadKind:       model.LoadForce,
		loadMag:        1000.0,
		loadDir:        [3]float64{0, 0, -1},
	}
}

// NewEngineWithLogger constructs an Engine with an injected structured JSON logger.
//
//	eng := engine.NewEngineWithLogger(caller, slog.New(slog.NewJSONHandler(os.Stderr, nil)))
func NewEngineWithLogger(caller client.Caller, logger *slog.Logger) *Engine {
	if logger == nil {
		logger = slog.New(slog.NewJSONHandler(io.Discard, nil))
	}
	e := &Engine{
		client:  client.New(caller),
		logger:  logger,
		draft:   defaultPrepDraft(),
		eventCh: make(chan []byte, eventQueueDepth),
		doneCh:  make(chan struct{}),
		studies: model.NewDefaultStudySet(),
		offsets: space.NewOffsetRegistry(),
	}
	go e.runEventLoop()
	return e
}

// Start registers the Generative Design workbench without opening any docks or
// injecting the Study BrowserPane until the user enters the environment (#3).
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
	return nil
}

// Shutdown closes the FIFO event queue, drains queued events, and releases
// any tracked transient offset handles.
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
	e.offsets.ReleaseAll(e.client)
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

// Automation reports that public generative.* automation RPCs are deferred to M6-F26 (#26).
//
//	_, err := eng.Automation("generative.status", nil)
func (e *Engine) Automation(method string, _ []byte) ([]byte, error) {
	return nil, fmt.Errorf("generative: automation method %q is not available in v0.1 (tracked in M6-F26 #26; expected none)", method)
}

func (e *Engine) runEventLoop() {
	defer close(e.doneCh)
	for raw := range e.eventCh {
		e.dispatchEvent(raw)
	}
}

func (e *Engine) restoreFromDocument() {
	loaded, err := model.LoadStudySet(e.client, 0)
	if err != nil {
		e.logger.Warn("generative: load document studies failed", "err", err)
		return
	}
	if loaded == nil {
		return
	}
	if stale, err := model.RebindReferences(e.client, loaded); err != nil {
		e.logger.Warn("generative: rebind references failed", "err", err)
	} else if stale > 0 {
		e.logger.Info("generative: flagged stale study references", "staleCount", stale)
	}
	e.mu.Lock()
	e.studies = loaded
	e.mu.Unlock()
}

func (e *Engine) persistStudies() {
	e.mu.Lock()
	set := e.studies
	e.mu.Unlock()
	if err := model.SaveStudySet(e.client, 0, set); err != nil {
		e.logger.Warn("generative: auto-save studies failed", "err", err)
	}
}

func (e *Engine) syncWorkbench() error {
	e.mu.Lock()
	inEnv, showInsp, showMon := e.inEnv, e.inspectorVisible, e.monitorVisible
	set, active := e.studies, e.studies.ActiveStudy()
	e.mu.Unlock()
	if !inEnv {
		return nil
	}
	if err := ui.RefreshStudyBrowser(e.client, set); err != nil {
		return err
	}
	if err := ui.RefreshStudyInspector(e.client, active, showInsp); err != nil {
		return err
	}
	rep := model.EvaluatePreCheck(active, nil)
	return ui.ShowMonitorAndPreCheck(e.client, rep, nil, showMon)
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

func (e *Engine) enterEnvironment(entering bool) error {
	e.mu.Lock()
	e.inEnv = entering
	e.inspectorVisible = entering
	e.monitorVisible = false
	e.mu.Unlock()
	if entering {
		return e.syncWorkbench()
	}
	return nil
}

func isGenerativeEnv(id string) bool {
	return id == meta.EnvironmentID
}
