// SPDX-License-Identifier: Apache-2.0

package engine_test

import (
	"encoding/json"
	"sync"
	"testing"

	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/engine"
	"oblikovati.org/generative/generative/ui"
)

type fakeHostCaller struct {
	mu      sync.Mutex
	methods []string
	visible []bool
}

func (f *fakeHostCaller) Call(method string, req []byte) ([]byte, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.methods = append(f.methods, method)
	if method == wire.MethodAttributesGet {
		return []byte(`{"found":false}`), nil
	}
	if method == wire.MethodDockableWindowsSet {
		var args wire.SetDockableWindowArgs
		_ = json.Unmarshal(req, &args)
		f.visible = append(f.visible, args.Window.Visible)
	}
	return []byte(`{"ok":true}`), nil
}

func TestEngineColdStartupKeepsDocksHidden(t *testing.T) {
	host := &fakeHostCaller{}
	eng := engine.NewEngine(host)
	if err := eng.Start(); err != nil {
		t.Fatalf("Start failed: %v", err)
	}
	for i, vis := range host.visible {
		if vis {
			t.Fatalf("cold startup dock %d opened Visible=true before environment entry", i)
		}
	}
	if _, err := eng.Automation("generative.status", nil); err == nil {
		t.Fatal("expected Automation to reject unrequested v0.1 RPC methods")
	}
	eng.Shutdown()
	eng.Shutdown() // idempotent
	if err := eng.Start(); err != nil {
		t.Fatalf("Start after Shutdown should be no-op, got %v", err)
	}
}

func TestEngineFIFOCommandsPanelBrowserAndTheme(t *testing.T) {
	host := &fakeHostCaller{}
	eng := engine.NewEngine(host)
	_ = eng.Start()

	send := func(raw []byte, err error) {
		if err != nil {
			t.Fatalf("marshal event: %v", err)
		}
		eng.Notify(raw)
	}
	for _, cmd := range []string{
		ui.CmdNewStudy, ui.CmdCloneStudy, ui.CmdSaveStudies, ui.CmdEditModel,
		ui.CmdAssignPreserve, ui.CmdAssignObstacle, ui.CmdAssignStarting,
		ui.CmdAddSymmetry, ui.CmdCriteria, ui.CmdRunPreCheck, ui.CmdExplore, ui.CmdFinish,
		"generative.unknownCmd",
	} {
		send(json.Marshal(wire.CommandStartedEvent{Type: wire.EventCommandStarted, Command: cmd}))
	}
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: ui.CtrlSafetyFactor, Value: "3.5"}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: ui.CtrlSafetyFactor, Value: "-1"}))
	send(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: ui.CtrlSafetyFactor, Value: "nan"}))
	send(json.Marshal(wire.BrowserNodeEvent{Type: wire.EventBrowserNode, Node: ui.FormatNodeRef(ui.NodeStudy, "STUDY_1", "")}))
	send(json.Marshal(wire.BrowserNodeEvent{Type: wire.EventBrowserNode, Node: "ds:STUDY_1"}))
	send(json.Marshal(wire.ThemeChangedEvent{Type: wire.EventThemeChanged, Theme: wire.ThemeView{Name: "Light", Kind: "light"}}))
	eng.Notify([]byte(`not-json`))
	eng.Notify(nil)
	eng.Shutdown()
	eng.Notify([]byte(`{"type":"commandStarted"}`))
}
