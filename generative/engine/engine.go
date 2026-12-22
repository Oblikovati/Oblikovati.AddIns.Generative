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
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/meta"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
	"oblikovati.org/generative/generative/preview"
	"oblikovati.org/generative/generative/scheduler"
	"oblikovati.org/generative/generative/solver"
	"oblikovati.org/generative/generative/space"
	"oblikovati.org/generative/generative/study"
	"oblikovati.org/generative/generative/ui"
)

type faceTargetRef struct {
	bodyKey string
	faceKey string
}

type targetDraft struct {
	role     model.BodyRole
	bodyKey  string
	faceKeys []string
	faceRefs []faceTargetRef
	offsetMM float64
}

type symmetryDraft struct {
	kind        model.SymmetryKind
	ref         string
	cyclicOrder int
}

type constraintDraft struct {
	kind          model.ConstraintKind
	pinRadial     bool
	pinAxial      bool
	pinTangent    bool
	lockRotations bool
	axisDir       [3]float64
	remoteMM      [3]float64
}

type loadDraft struct {
	kind      model.LoadKind
	magnitude float64
	dir       [3]float64
	remoteMM  [3]float64
}

type panelDrafts struct {
	target     targetDraft
	symmetry   symmetryDraft
	constraint constraintDraft
	load       loadDraft
}

// Engine owns the active Generative Design session, study set, host client,
// compute solver backend, transient offset registry, and FIFO worker goroutine.
type Engine struct {
	client           *client.Client
	logger           *slog.Logger
	backend          solver.Backend
	ownsBackend      bool
	mu               sync.Mutex
	closed           bool
	inEnv            bool
	inspectorVisible bool
	monitorVisible   bool
	previewActive    bool
	lastPreviewMesh  preview.Mesh
	themeKind        types.ThemeKind
	activeLoadCaseID string
	drafts           panelDrafts
	box              *mailbox
	doneCh           chan struct{}
	studies          *model.StudySet
	offsets          *space.OffsetRegistry

	queue   OutcomeQueue
	refresh *coalescer
	// The engine goroutine is the only user of the fields below, so they need no lock.
	catalog []study.CatalogEntry
	explore exploreSession
}

// OutcomeQueue computes the study matrix in the background.
type OutcomeQueue interface {
	Start(p scheduler.Problem) error
	Outcomes() []outcome.Outcome
	Pause(id string) error
	Resume(id string) error
	Cancel(id string) error
	CancelAll()
	Promote(id string) error
	Close()
}

// QueueBuilder creates the queue with the backend, logger, and change signal of the engine.
type QueueBuilder func(deps scheduler.Deps) OutcomeQueue

func defaultQueue(deps scheduler.Deps) OutcomeQueue {
	return scheduler.New(scheduler.DefaultConfig(), deps)
}

// NewEngine constructs an Engine with a silent JSON logger and default solver Backend.
//
//	eng := engine.NewEngine(caller)
func NewEngine(caller client.Caller) *Engine {
	return NewEngineWithLogger(caller, slog.New(slog.NewJSONHandler(io.Discard, nil)))
}

// NewEngineWithLogger constructs an Engine with an injected structured JSON logger.
//
//	eng := engine.NewEngineWithLogger(caller, slog.New(slog.NewJSONHandler(os.Stderr, nil)))
func NewEngineWithLogger(caller client.Caller, logger *slog.Logger) *Engine {
	return NewEngineWithDeps(caller, logger, nil)
}

// NewEngineWithDeps constructs an Engine with an injected logger and optional
// solver.Backend (selecting the default runtime Backend when backend is nil; #6).
//
//	eng := engine.NewEngineWithDeps(caller, logger, solver.NewCPUBackend("test"))
func NewEngineWithDeps(caller client.Caller, logger *slog.Logger, backend solver.Backend) *Engine {
	return NewEngineWithQueue(caller, logger, backend, defaultQueue)
}

// NewEngineWithQueue also injects the queue that computes the outcomes (#16).
//
//	eng := engine.NewEngineWithQueue(caller, logger, backend, func(scheduler.Deps) engine.OutcomeQueue { return fake })
func NewEngineWithQueue(caller client.Caller, logger *slog.Logger, backend solver.Backend, build QueueBuilder) *Engine {
	log, b, owns := resolveEngineDeps(logger, backend)
	e := &Engine{
		client: client.New(caller), logger: log, backend: b, ownsBackend: owns,
		themeKind: types.ThemeDark, drafts: defaultPanelDrafts(),
		box: newMailbox(), doneCh: make(chan struct{}),
		studies: model.NewDefaultStudySet(), offsets: space.NewOffsetRegistry(),
	}
	e.explore.begin(nil)
	e.refresh = &coalescer{interval: refreshInterval, box: e.box, run: e.refreshOutcomes}
	e.queue = build(scheduler.Deps{Backend: b, Logger: log, Notify: e.refresh.request})
	go e.runEventLoop()
	return e
}

func resolveEngineDeps(logger *slog.Logger, backend solver.Backend) (*slog.Logger, solver.Backend, bool) {
	if logger == nil {
		logger = slog.New(slog.NewJSONHandler(io.Discard, nil))
	}
	if backend != nil {
		return logger, backend, false
	}
	return logger, solver.SelectBackend(nil), true
}

func defaultPanelDrafts() panelDrafts {
	return panelDrafts{
		target:   targetDraft{offsetMM: 2.0},
		symmetry: symmetryDraft{kind: model.SymmetryPlanar, cyclicOrder: 4},
		constraint: constraintDraft{
			kind: model.ConstraintFixed, pinRadial: true, pinAxial: true, lockRotations: true,
		},
		load: loadDraft{kind: model.LoadForce, magnitude: 1000.0, dir: [3]float64{0, 0, -1}},
	}
}

// Start registers the Generative Design workbench without opening any docks or
// injecting the Study BrowserPane until the user enters the environment (#3).
//
//	err := eng.Start()
func (e *Engine) Start() error {
	if e.isClosed() {
		return nil
	}
	if info := e.backend.Info(); info.FallbackReason != "" {
		e.logger.Info("generative: solver backend initialized on CPU", "reason", info.FallbackReason)
	}
	if err := ui.RegisterWorkbench(e.client); err != nil {
		return err
	}
	e.restoreFromDocument()
	return nil
}

// Shutdown stops the computation, drains the queued events, restores the viewport, releases
// transient offset handles, and closes the owned compute solver backend.
//
//	eng.Shutdown()
func (e *Engine) Shutdown() {
	e.mu.Lock()
	if e.closed {
		e.mu.Unlock()
		return
	}
	e.closed = true
	e.mu.Unlock()
	e.queue.CancelAll()
	e.box.close()
	<-e.doneCh
	e.queue.Close()
	e.leaveExplore()
	e.offsets.ReleaseAll(e.client)
	if e.ownsBackend && e.backend != nil {
		_ = e.backend.Close()
	}
}

// Notify enqueues a host push-event payload onto the FIFO worker loop.
//
//	eng.Notify(rawEventJSON)
func (e *Engine) Notify(raw []byte) {
	if len(raw) == 0 {
		return
	}
	payload := append([]byte(nil), raw...)
	e.box.post(func() { e.dispatchEvent(payload) })
}

// Automation reports that public generative.* automation RPCs are deferred to M6-F26 (#26).
//
//	_, err := eng.Automation("generative.status", nil)
func (e *Engine) Automation(method string, _ []byte) ([]byte, error) {
	return nil, fmt.Errorf("generative: automation method %q is not available in v0.1 (tracked in M6-F26 #26; expected none)", method)
}

func (e *Engine) runEventLoop() {
	defer close(e.doneCh)
	for task := e.box.next(); task != nil; task = e.box.next() {
		task()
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
	if err := ui.RefreshStudyBrowser(e.client, set, e.queue.Outcomes()); err != nil {
		return err
	}
	if err := ui.RefreshStudyInspector(e.client, active, e.catalog, showInsp); err != nil {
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
	e.inEnv, e.inspectorVisible, e.monitorVisible = entering, entering, false
	wasPreview := e.previewActive
	if !entering {
		e.previewActive, e.lastPreviewMesh = false, preview.Mesh{}
	}
	e.mu.Unlock()
	if entering {
		e.loadCatalog()
		return e.syncWorkbench()
	}
	e.leaveExplore()
	e.clearViewportOverlaysOnExit(wasPreview)
	return nil
}

func (e *Engine) clearViewportOverlaysOnExit(wasPreview bool) {
	if wasPreview {
		_, err := e.client.Commands().SetState(wire.SetCommandStateArgs{ID: ui.CmdPreviewer, Active: false})
		e.logIfErr("reset previewer toggle on exit", err)
		e.logIfErr("delete preview mesh on exit", e.client.Graphics().Delete(preview.PreviewGraphicsID))
	}
	e.logIfErr("clear boundary glyphs on exit", bc.ClearBoundaryGlyphs(e.client))
}

func (e *Engine) logIfErr(action string, err error) {
	if err != nil {
		e.logger.Warn("generative: "+action, "err", err)
	}
}

func isGenerativeEnv(id string) bool {
	return id == meta.EnvironmentID
}
