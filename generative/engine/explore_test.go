// SPDX-License-Identifier: Apache-2.0

package engine_test

import (
	"encoding/json"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/brep/breptest"
	"oblikovati.org/generative/generative/engine"
	"oblikovati.org/generative/generative/meta"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
	"oblikovati.org/generative/generative/outcome/outcometest"
	"oblikovati.org/generative/generative/scheduler"
	"oblikovati.org/generative/generative/solver"
	"oblikovati.org/generative/generative/ui"
)

// fakeQueue records the requests of the engine and returns prepared outcomes.
type fakeQueue struct {
	mu       sync.Mutex
	notify   func()
	outcomes []outcome.Outcome
	problem  scheduler.Problem
	requests []string
	closed   bool
}

func (q *fakeQueue) record(name, id string) error {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.requests = append(q.requests, strings.TrimSpace(name+" "+id))
	return nil
}

func (q *fakeQueue) Start(p scheduler.Problem) error {
	q.mu.Lock()
	q.problem = p
	q.mu.Unlock()
	return q.record("start", "")
}

func (q *fakeQueue) Outcomes() []outcome.Outcome {
	q.mu.Lock()
	defer q.mu.Unlock()
	return slices.Clone(q.outcomes)
}

func (q *fakeQueue) Pause(id string) error   { return q.record("pause", id) }
func (q *fakeQueue) Resume(id string) error  { return q.record("resume", id) }
func (q *fakeQueue) Cancel(id string) error  { return q.record("cancel", id) }
func (q *fakeQueue) CancelAll()              { _ = q.record("cancelAll", "") }
func (q *fakeQueue) Clear()                  { _ = q.record("clear", "") }
func (q *fakeQueue) Promote(id string) error { return q.record("promote", id) }
func (q *fakeQueue) Close()                  { q.closed = true }

// publish changes the outcomes like a worker does.
func (q *fakeQueue) publish(all []outcome.Outcome) {
	q.mu.Lock()
	q.outcomes = all
	q.mu.Unlock()
	q.notify()
}

func (q *fakeQueue) has(request string) bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	return slices.Contains(q.requests, request)
}

// fakeDocumentHost has one document with a study, two bodies, and a material library.
type fakeDocumentHost struct {
	fakeHostCaller
	document uint64 // active document, 0 for none
	stored   map[uint64]string
	controls map[string]wire.PanelControlSpec
	docks    map[string]bool
	graphics map[string]int // nodes per group
	hidden   map[int]bool
	legend   string
	status   []string
	capture  bool // the host can write viewport pictures
	dialogs  int
	cad      *breptest.Host // answers the modelling calls, if set
}

func newFakeDocumentHost() *fakeDocumentHost {
	st := outcometest.Study()
	locked := model.StructuralConstraint{ID: "C1", Name: "Base", Kind: model.ConstraintFixed, BodyID: "B1", FaceKey: "F1"}
	pull := model.StructuralLoad{ID: "L1", Name: "Pull", Kind: model.LoadForce, BodyID: "B1", FaceKey: "F2", Magnitude: 100, Direction: types.Vector{Z: -1}}
	for i := range st.LoadCases {
		st.LoadCases[i].Constraints, st.LoadCases[i].Loads = []model.StructuralConstraint{locked}, []model.StructuralLoad{pull}
	}
	raw, err := model.MarshalStudySet(&model.StudySet{ActiveStudyID: st.ID, Studies: []*model.Study{st}, NextSeq: 1})
	if err != nil {
		panic(err)
	}
	return &fakeDocumentHost{
		document: 7, stored: map[uint64]string{7: string(raw)},
		controls: map[string]wire.PanelControlSpec{}, docks: map[string]bool{}, graphics: map[string]int{}, hidden: map[int]bool{},
	}
}

func (f *fakeDocumentHost) Call(method string, req []byte) ([]byte, error) {
	f.mu.Lock()
	if f.cad != nil && cadCall(method) {
		defer f.mu.Unlock()
		return f.cad.Call(method, req)
	}
	reply, handled := f.reply(method, req)
	f.mu.Unlock()
	if handled {
		return json.Marshal(reply)
	}
	return f.fakeHostCaller.Call(method, req)
}

func (f *fakeDocumentHost) reply(method string, req []byte) (any, bool) {
	switch method {
	case wire.MethodDocumentsList:
		return wire.ListDocumentsResult{Documents: []wire.DocumentInfo{{ID: 6}, {ID: f.document, Active: f.document != 0}}}, true
	case wire.MethodAttributesGet:
		raw, found := f.stored[parse[wire.GetAttributeArgs](req).Document]
		return wire.AttributeResult{Found: found, Attribute: wire.AttributeInfo{Value: types.StringVariant(raw)}}, true
	case wire.MethodAttributesSet:
		args := parse[wire.SetAttributeArgs](req)
		f.stored[args.Document], _ = args.Value.Str()
	case wire.MethodBodyList:
		return wire.BodyListResult{Bodies: []wire.BodyInfo{
			{Key: "B1", Name: "Boss", FaceKeys: []string{"F1", "F2"}, Visible: !f.hidden[0]}, {Key: "B2", Name: "Bolt", Visible: !f.hidden[1]},
		}}, true
	case wire.MethodMaterialsList:
		return wire.ListMaterialsResult{Materials: []wire.MaterialInfo{titanium()}}, true
	case wire.MethodStatusSetText:
		f.status = append(f.status, string(req))
	case wire.MethodDialogsShowFileDialog:
		f.dialogs++
	case wire.MethodViewportCapture:
		return f.captureView(req), true
	case wire.MethodBodyCalculateFacets:
		return boxFacets(req), true
	default:
		f.observe(method, req)
	}
	return nil, false
}

func titanium() wire.MaterialInfo {
	info := wire.MaterialInfo{ID: "TI", DisplayName: "Titanium", Density: 4.43}
	info.Mechanical.YoungsModulus, info.Mechanical.PoissonsRatio, info.Mechanical.YieldStrength = 114, 0.34, 880
	return info
}

func (f *fakeDocumentHost) observe(method string, req []byte) {
	switch method {
	case wire.MethodDockableWindowsSet:
		w := parse[wire.SetDockableWindowArgs](req).Window
		f.docks[w.ID] = w.Visible
		f.store(w.Controls)
	case wire.MethodDockableWindowsSetVisible:
		args := parse[wire.SetDockableWindowVisibleArgs](req)
		f.docks[args.ID] = args.Visible
	case wire.MethodDockableWindowsPatchControls:
		f.store(parse[wire.PatchDockableWindowControlsArgs](req).Controls)
	case wire.MethodClientGraphicsSet:
		args := parse[wire.SetClientGraphicsArgs](req)
		f.graphics[args.ClientId] = len(args.Nodes)
	case wire.MethodClientGraphicsDelete:
		delete(f.graphics, parse[wire.DeleteClientGraphicsArgs](req).ClientId)
	case wire.MethodClientGraphicsSetLegend:
		f.legend = parse[wire.SetViewportLegendArgs](req).Legend.Title
	}
}

func (f *fakeDocumentHost) store(controls []wire.PanelControlSpec) {
	for _, c := range controls {
		f.controls[c.ID] = c
		f.store(c.Children)
	}
}

func (f *fakeDocumentHost) captureView(req []byte) wire.CaptureViewportResult {
	args := parse[wire.CaptureViewportArgs](req)
	if f.capture {
		file, err := os.Create(args.Path)
		if err != nil {
			panic(err)
		}
		if err := png.Encode(file, image.NewNRGBA(image.Rect(0, 0, 960, 640))); err != nil {
			panic(err)
		}
		_ = file.Close()
	}
	return wire.CaptureViewportResult{Path: args.Path, Width: 960, Height: 640}
}

func parse[T any](raw []byte) T {
	var v T
	if err := json.Unmarshal(raw, &v); err != nil {
		panic(err)
	}
	return v
}

// session is an engine inside the environment with a restored study.
type session struct {
	t     *testing.T
	eng   *engine.Engine
	host  *fakeDocumentHost
	queue *fakeQueue
}

func newSession(t *testing.T) *session {
	t.Helper()
	s := &session{t: t, host: newFakeDocumentHost(), queue: &fakeQueue{}}
	s.eng = engine.NewEngineWithQueue(s.host, nil, solver.NewCPUBackend("test"), func(deps scheduler.Deps) engine.OutcomeQueue {
		s.queue.notify = deps.Notify
		return s.queue
	})
	if err := s.eng.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(s.eng.Shutdown)
	s.send(wire.EnvironmentChangedEvent{Type: wire.EventEnvironmentChanged, ID: meta.EnvironmentID})
	return s
}

func (s *session) send(event any) {
	raw, err := json.Marshal(event)
	if err != nil {
		s.t.Fatal(err)
	}
	s.eng.Notify(raw)
}

func (s *session) command(id string) {
	s.send(wire.CommandStartedEvent{Type: wire.EventCommandStarted, Command: id})
}

func (s *session) set(control, value string) {
	s.send(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: control, Value: value})
}

// waitFor polls the fake host under its lock until the engine goroutine did the work.
func (s *session) waitFor(what string, done func() bool) {
	s.t.Helper()
	for deadline := time.Now().Add(2 * time.Minute); time.Now().Before(deadline); time.Sleep(2 * time.Millisecond) {
		s.host.mu.Lock()
		ok := done()
		s.host.mu.Unlock()
		if ok {
			return
		}
	}
	s.t.Fatalf("timeout: %s", what)
}

func (s *session) generateWithResults() {
	s.t.Helper()
	s.command(ui.CmdGenerate)
	s.waitFor("the study starts", func() bool { return s.queue.has("start") })
	s.queue.publish(outcometest.Sweep())
	s.waitFor("the table shows the results", func() bool { return len(s.host.controls[ui.CtrlOutcomeTable].TableRows) == 4 })
}

func TestGenerateOpensExploreAndFillsIt(t *testing.T) {
	s := newSession(t)
	s.generateWithResults()
	if len(s.queue.problem.Meshes) != 2 || len(s.queue.problem.Study.Materials) != 2 {
		t.Errorf("problem with %d meshes (expected the two assigned bodies)", len(s.queue.problem.Meshes))
	}
	s.waitFor("the first result is in the viewport", func() bool {
		return s.host.graphics[ui.OutcomeGraphicsID] == 1 && s.host.docks[ui.ExploreDockID] && s.host.docks[ui.OutcomeDockID]
	})
	s.waitFor("all pictures are present", func() bool { return s.host.controls["thumb:OUT_4"].Canvas.Width == ui.ThumbnailWidth })
	if s.queue.has("promote OUT_1") {
		t.Error("the automatic selection requested the fine tier; only a click may do that")
	}
}

func TestClickSelectsPromotesAndControlsAnOutcome(t *testing.T) {
	s := newSession(t)
	s.generateWithResults()
	s.set(ui.CtrlOutcomeTable, "OUT_3")
	s.waitFor("a click requests the fine tier", func() bool { return s.queue.has("promote OUT_3") })
	s.command(ui.CmdPauseOutcome)
	s.command(ui.CmdCancelOutcome)
	s.command(ui.CmdStopAll)
	s.waitFor("the commands reach the queue", func() bool {
		return s.queue.has("pause OUT_3") && s.queue.has("cancel OUT_3") && s.queue.has("cancelAll")
	})
	all := outcometest.Sweep()
	all[2].Status = outcome.StatusPaused
	s.queue.publish(all)
	s.command(ui.CmdPauseOutcome)
	s.waitFor("pause on a paused outcome resumes it", func() bool { return s.queue.has("resume OUT_3") })
}

func TestDisplayCompareAndOverlayControls(t *testing.T) {
	s := newSession(t)
	s.generateWithResults()
	s.set(ui.CtrlDisplayMode, string(ui.DisplayDisplacement))
	s.waitFor("the legend changes", func() bool { return s.host.legend == "Displacement, Worst case" })
	s.set(ui.CtrlCompare, outcometest.Sweep()[1].Name())
	s.waitFor("two surfaces are visible", func() bool { return s.host.graphics[ui.OutcomeGraphicsID] == 2 })
	if s.host.graphics["generative.role.B1"] != 0 {
		t.Error("the preserve overlay is visible without a request")
	}
	s.set(ui.CtrlShowPreserve, "true")
	s.waitFor("the preserve overlay is visible", func() bool { return s.host.graphics["generative.role.B1"] == 1 })
	s.send(wire.ThemeChangedEvent{Type: wire.EventThemeChanged, Theme: wire.ThemeView{Name: "Light", Kind: "light"}})
	s.waitFor("a theme change keeps the obstacle overlay hidden", func() bool { return s.host.graphics["generative.role.B2"] == 0 })
}

func TestExploreToggleRestoresTheViewport(t *testing.T) {
	s := newSession(t)
	s.generateWithResults()
	s.waitFor("surface", func() bool { return s.host.graphics[ui.OutcomeGraphicsID] == 1 })
	s.command(ui.CmdExplore)
	s.waitFor("the input overlays return", func() bool {
		return s.host.graphics[ui.OutcomeGraphicsID] == 0 && s.host.graphics["generative.role.B2"] == 1 && !s.host.docks[ui.ExploreDockID]
	})
	s.send(wire.BrowserNodeEvent{Type: wire.EventBrowserNode, Node: ui.FormatNodeRef(ui.NodeOutcome, "STUDY_1", "OUT_2")})
	s.waitFor("a browser click opens Explore again", func() bool { return s.host.docks[ui.ExploreDockID] && s.queue.has("promote OUT_2") })
	s.command(ui.CmdFinish)
	s.send(wire.EnvironmentChangedEvent{Type: wire.EventEnvironmentChanged, ID: ""})
	s.waitFor("the exit closes Explore", func() bool { return !s.host.docks[ui.ExploreDockID] })
}

func TestGenerateIsBlockedByPreCheck(t *testing.T) {
	s := newSession(t)
	s.host.mu.Lock()
	s.host.status = nil
	s.host.mu.Unlock()
	s.command(ui.CmdNewStudy) // an empty study has no geometry
	s.command(ui.CmdGenerate)
	s.waitFor("the user sees the reason", func() bool {
		return s.host.docks[ui.MonitorDockID] && slices.ContainsFunc(s.host.status, func(text string) bool { return strings.Contains(text, "Pre-Check") })
	})
	if s.queue.has("start") {
		t.Error("a study with errors was started")
	}
}

func TestSetupControlsEditTheStudy(t *testing.T) {
	s := newSession(t)
	s.waitFor("the catalog is visible", func() bool { return len(s.host.controls[ui.CtrlMaterialTable].TableRows) == 3 })
	s.set(ui.CtrlMaterialTable, "TI")
	s.set(ui.MethodControlID(model.MethodAdditive, model.FieldEnabled), "true")
	s.set(ui.CtrlBatchQuantity, "500")
	s.waitFor("the edits are visible", func() bool {
		return s.host.controls[ui.CtrlMaterialTable].TableRows[2].Cells[0] == "✓" &&
			s.host.controls["mfg:additive:enabled"].Value == "true" && s.host.controls[ui.CtrlBatchQuantity].Value == "500"
	})
	s.set(ui.CtrlBatchQuantity, "many")
	s.set(ui.CtrlMaterialTable, "UNKNOWN")
	s.waitFor("rejected edits are explained", func() bool {
		return slices.ContainsFunc(s.host.status, func(text string) bool { return strings.Contains(text, "many") }) &&
			slices.ContainsFunc(s.host.status, func(text string) bool { return strings.Contains(text, "UNKNOWN") })
	})
}

func TestReportUsesViewportPictures(t *testing.T) {
	for _, capture := range []bool{true, false} {
		s := newSession(t)
		s.host.capture = capture
		s.command(ui.CmdReport) // no results yet
		s.waitFor("the user learns that there is no result", func() bool {
			return slices.ContainsFunc(s.host.status, func(text string) bool { return strings.Contains(text, "no outcome") })
		})
		s.generateWithResults()
		s.command(ui.CmdReport)
		s.waitFor("the host shows the dialog", func() bool { return s.host.dialogs == 1 })
		path := filepath.Join(t.TempDir(), "study.html")
		s.send(wire.FileDialogChosenEvent{Type: wire.EventFileDialogChosen, ID: "other", Paths: []string{path + ".wrong"}})
		s.send(wire.FileDialogChosenEvent{Type: wire.EventFileDialogChosen, ID: "generative.report.save", Paths: []string{path}})
		s.waitFor("the report is saved", func() bool {
			return slices.ContainsFunc(s.host.status, func(text string) bool { return strings.Contains(text, "Report saved") })
		})
		page, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if n := strings.Count(string(page), "data:image/png;base64,"); n != 4 {
			t.Errorf("capture=%v: %d pictures in the report (expected 4)", capture, n)
		}
		if _, err := os.Stat(strings.TrimSuffix(path, ".html") + ".md"); err != nil {
			t.Error(err)
		}
	}
}

func TestReportFailureIsVisible(t *testing.T) {
	s := newSession(t)
	s.generateWithResults()
	s.host.capture = true
	s.send(wire.FileDialogChosenEvent{Type: wire.EventFileDialogChosen, ID: "generative.report.save", Paths: []string{filepath.Join(t.TempDir(), "missing", "r.html")}})
	s.waitFor("the user sees the error", func() bool {
		return slices.ContainsFunc(s.host.status, func(text string) bool { return strings.Contains(text, "not saved") })
	})
}

func TestShutdownClosesTheQueue(t *testing.T) {
	s := newSession(t)
	s.generateWithResults()
	s.eng.Shutdown()
	if !s.queue.closed || !s.queue.has("cancelAll") {
		t.Error("the queue still runs after Shutdown")
	}
	s.queue.notify() // a late signal of a worker must not panic
}
