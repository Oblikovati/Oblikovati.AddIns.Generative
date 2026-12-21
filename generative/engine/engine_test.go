// SPDX-License-Identifier: Apache-2.0

package engine_test

import (
	"encoding/json"
	"sync"
	"testing"

	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/engine"
	"oblikovati.org/generative/generative/meta"
	"oblikovati.org/generative/generative/space"
	"oblikovati.org/generative/generative/ui"
)

type fakeHostCaller struct {
	mu      sync.Mutex
	methods []string
	docks   int
	panes   int
}

func (f *fakeHostCaller) Call(method string, _ []byte) ([]byte, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.methods = append(f.methods, method)
	switch method {
	case wire.MethodAttributesGet:
		return []byte(`{"found":false}`), nil
	case wire.MethodDockableWindowsSet:
		f.docks++
	case wire.MethodBrowserSetPane:
		f.panes++
	case wire.MethodBrepOffsetFaces:
		return json.Marshal(wire.BrepHandleResult{Handle: 9})
	case wire.MethodBodyList:
		return json.Marshal(wire.BodyListResult{Bodies: []wire.BodyInfo{{Key: "B1", Name: "Boss", FaceKeys: []string{"F1", "F2"}}}})
	case wire.MethodBodyCalculateFacets:
		return json.Marshal(wire.FacetSetResult{
			VertexCount:       8,
			FacetCount:        12,
			VertexCoordinates: []float64{0, 0, 0, 4, 0, 0, 4, 1, 0, 0, 1, 0, 0, 0, 1, 4, 0, 1, 4, 1, 1, 0, 1, 1},
			VertexIndices:     []int{0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5, 0, 1, 5, 0, 5, 4, 3, 7, 6, 3, 6, 2, 0, 3, 2, 0, 2, 1, 4, 5, 6, 4, 6, 7},
			IndexCountPerFace: []int{18, 18},
		})
	}
	return []byte(`{"ok":true}`), nil
}

func TestEngineColdStartupZeroDocksAndZeroBrowser(t *testing.T) {
	host := &fakeHostCaller{}
	eng := engine.NewEngine(host)
	if err := eng.Start(); err != nil {
		t.Fatalf("Start failed: %v", err)
	}
	if host.docks != 0 || host.panes != 0 {
		t.Fatalf("cold startup must not open docks (%d) or inject browser panes (%d)", host.docks, host.panes)
	}
	if _, err := eng.Automation("generative.status", nil); err == nil {
		t.Fatal("expected Automation to reject unrequested v0.1 RPC methods")
	}
	eng.Shutdown()
	eng.Shutdown()
	if err := eng.Start(); err != nil {
		t.Fatalf("Start after Shutdown should be no-op, got %v", err)
	}
}

func TestEngineInteractiveEnvironmentAndTaskPanels(t *testing.T) {
	host := &fakeHostCaller{}
	eng := engine.NewEngineWithLogger(host, nil)
	_ = eng.Start()

	send := func(raw []byte, err error) {
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		eng.Notify(raw)
	}
	send(json.Marshal(wire.EnvironmentChangedEvent{Type: wire.EventEnvironmentChanged, ID: meta.EnvironmentID}))
	send(json.Marshal(wire.DockableWindowChangedEvent{Type: wire.EventDockableWindowChanged, ID: ui.InspectorDockID, Visible: false}))
	send(json.Marshal(wire.DockableWindowChangedEvent{Type: wire.EventDockableWindowChanged, ID: ui.MonitorDockID, Visible: false}))
	for _, cmd := range []string{
		ui.CmdNewStudy, ui.CmdCloneStudy, ui.CmdEditModel, ui.CmdAssignPreserve,
		ui.CmdAssignObstacle, ui.CmdObstacleOffset, ui.CmdAssignStarting,
		ui.CmdAddSymmetry, ui.CmdAddConstraint, ui.CmdAddLoad,
		ui.CmdCriteria, ui.CmdRunPreCheck, ui.CmdPreviewer, ui.CmdExplore, ui.CmdFinish, "unknown.cmd",
	} {
		send(json.Marshal(wire.CommandStartedEvent{Type: wire.EventCommandStarted, Command: cmd}))
	}
	send(json.Marshal(wire.ViewportPickedEvent{Type: wire.EventViewportPicked, PickID: space.PickRoleBodyID, BodyKey: "B1", FaceKey: "B1:F1"}))
	send(json.Marshal(wire.TaskPanelClosedEvent{Type: wire.EventTaskPanelClosed, ID: space.TaskAssignRoleID, Accepted: true}))
	send(json.Marshal(wire.PanelReferencesChangedEvent{Type: wire.EventPanelReferencesChanged, ControlId: space.CtrlSimplifyRefs, Refs: []string{"B1"}}))
	send(json.Marshal(wire.TaskPanelClosedEvent{Type: wire.EventTaskPanelClosed, ID: space.TaskSimplifyID, Accepted: true}))
	send(json.Marshal(wire.PanelReferencesChangedEvent{Type: wire.EventPanelReferencesChanged, ControlId: "refs:obstacle", Refs: []string{"B1"}}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: space.CtrlOffsetMM, Value: "3.0"}))
	send(json.Marshal(wire.TaskPanelClosedEvent{Type: wire.EventTaskPanelClosed, ID: space.TaskObstacleOffsetID, Accepted: true}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: space.CtrlSymmetryKind, Value: "cyclic"}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: space.CtrlSymmetryOrder, Value: "6"}))
	send(json.Marshal(wire.TaskPanelClosedEvent{Type: wire.EventTaskPanelClosed, ID: space.TaskSymmetryID, Accepted: true}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: bc.CtrlConstraintKind, Value: "remote"}))
	send(json.Marshal(wire.PanelReferencesChangedEvent{Type: wire.EventPanelReferencesChanged, ControlId: bc.CtrlConstraintRefs, Refs: []string{"B1:F1"}}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: bc.CtrlPinRadial, Value: "true"}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: bc.CtrlPinAxial, Value: "true"}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: bc.CtrlPinTangent, Value: "false"}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: bc.CtrlLockRotations, Value: "true"}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: bc.CtrlAxisDirZ, Value: "1"}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: bc.CtrlRemoteX, Value: "-5"}))
	send(json.Marshal(wire.TaskPanelClosedEvent{Type: wire.EventTaskPanelClosed, ID: bc.TaskConstraintID, Accepted: true}))
	send(json.Marshal(wire.BrowserNodeEvent{Type: wire.EventBrowserNode, Node: ui.FormatNodeRef(ui.NodeLoadCase, "STUDY_1", "LC_1")}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: bc.CtrlLoadKind, Value: "bearing"}))
	send(json.Marshal(wire.PanelReferencesChangedEvent{Type: wire.EventPanelReferencesChanged, ControlId: bc.CtrlLoadRefs, Refs: []string{"face:B1:F2"}}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: bc.CtrlLoadMag, Value: "2500"}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: bc.CtrlLoadDirX, Value: "1"}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: bc.CtrlLoadDirY, Value: "0"}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: bc.CtrlLoadDirZ, Value: "-1"}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: bc.CtrlLoadRemoteX, Value: "10"}))
	send(json.Marshal(wire.TaskPanelClosedEvent{Type: wire.EventTaskPanelClosed, ID: bc.TaskLoadID, Accepted: true}))
	// Toggle Live 3D Previewer on and off once Preserve, Constraint, and Load are assigned!
	send(json.Marshal(wire.CommandStartedEvent{Type: wire.EventCommandStarted, Command: ui.CmdPreviewer}))
	send(json.Marshal(wire.CommandStartedEvent{Type: wire.EventCommandStarted, Command: ui.CmdPreviewer}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: ui.CtrlPreCheckTable, Value: "BC_NOT_ON_PRESERVE:0:B1"}))
	send(json.Marshal(wire.TaskPanelClosedEvent{Type: wire.EventTaskPanelClosed, ID: space.TaskAssignRoleID, Accepted: false}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: ui.CtrlResolution, Value: "fine"}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: ui.CtrlSafetyFactor, Value: "3.5"}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: ui.CtrlSafetyFactor, Value: "-1"}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: ui.CtrlSafetyFactor, Value: "nan"}))
	send(json.Marshal(wire.BrowserNodeEvent{Type: wire.EventBrowserNode, Node: ui.FormatNodeRef(ui.NodeStudy, "STUDY_1", "")}))
	send(json.Marshal(wire.BrowserNodeEvent{Type: wire.EventBrowserNode, Node: ui.FormatNodeRef(ui.NodeBody, "STUDY_1", "B1")}))
	send(json.Marshal(wire.ThemeChangedEvent{Type: wire.EventThemeChanged, Theme: wire.ThemeView{Name: "Light", Kind: "light"}}))
	send(json.Marshal(wire.EnvironmentChangedEvent{Type: wire.EventEnvironmentChanged, ID: ""}))
	eng.Notify([]byte(`not-json`))
	eng.Notify(nil)
	eng.Shutdown()
	eng.Notify([]byte(`{"type":"commandStarted"}`))
}
