// SPDX-License-Identifier: Apache-2.0

package engine_test

import (
	"encoding/json"
	"sync"
	"testing"

	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/engine"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/ui"
)

type fakeHostCaller struct {
	mu      sync.Mutex
	methods []string
}

func (f *fakeHostCaller) Call(method string, _ []byte) ([]byte, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.methods = append(f.methods, method)
	if method == wire.MethodAttributesGet {
		return []byte(`{"found":false}`), nil
	}
	return []byte(`{"ok":true}`), nil
}

func TestEngineLifecycleAndAutomation(t *testing.T) {
	host := &fakeHostCaller{}
	eng := engine.NewEngine(host)
	if err := eng.Start(); err != nil {
		t.Fatalf("Start failed: %v", err)
	}

	raw, err := eng.Automation("generative.status", nil)
	if err != nil {
		t.Fatalf("Automation(generative.status) failed: %v", err)
	}
	var status engine.StatusResponse
	if err := json.Unmarshal(raw, &status); err != nil {
		t.Fatalf("unmarshal status: %v", err)
	}
	if status.AddInID != "org.oblikovati.generative" || !status.Active || status.StudyCount != 1 {
		t.Fatalf("unexpected status: %+v", status)
	}

	listRaw, err := eng.Automation("generative.study.list", nil)
	if err != nil {
		t.Fatalf("Automation(generative.study.list) failed: %v", err)
	}
	if set, err := model.UnmarshalStudySet(listRaw); err != nil || len(set.Studies) != 1 {
		t.Fatalf("invalid study list response: %v", err)
	}

	pcRaw, err := eng.Automation("generative.precheck", nil)
	if err != nil {
		t.Fatalf("Automation(generative.precheck) failed: %v", err)
	}
	var rep model.PreCheckReport
	if err := json.Unmarshal(pcRaw, &rep); err != nil || rep.Ready {
		t.Fatalf("expected non-ready default precheck report, got %+v err=%v", rep, err)
	}

	eng.Shutdown()
	if err := eng.Start(); err != nil {
		t.Fatalf("Start after Shutdown should be no-op, got %v", err)
	}
}

func TestEngineEventsCommandsAndPanelUpdates(t *testing.T) {
	host := &fakeHostCaller{}
	eng := engine.NewEngine(host)
	_ = eng.Start()

	sendEvent := func(raw []byte, err error) {
		if err != nil {
			t.Fatalf("marshal event: %v", err)
		}
		eng.Notify(raw)
	}
	sendEvent(json.Marshal(wire.CommandStartedEvent{Type: wire.EventCommandStarted, Command: ui.CmdNewStudy}))
	sendEvent(json.Marshal(wire.CommandStartedEvent{Type: wire.EventCommandStarted, Command: ui.CmdCloneStudy}))
	sendEvent(json.Marshal(wire.CommandStartedEvent{Type: wire.EventCommandStarted, Command: ui.CmdSaveStudies}))
	sendEvent(json.Marshal(wire.CommandStartedEvent{Type: wire.EventCommandStarted, Command: ui.CmdRunPreCheck}))
	sendEvent(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: ui.CtrlSafetyFactor, Value: "3.5"}))
	sendEvent(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: ui.CtrlTargetMass, Value: "1.25"}))
	sendEvent(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: ui.CtrlMaxDisplacement, Value: "0.5"}))
	sendEvent(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: ui.CtrlMinModalHz, Value: "250"}))
	sendEvent(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: ui.CtrlMinBuckling, Value: "4.0"}))
	sendEvent(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: "unknown", Value: "1"}))
	sendEvent(json.Marshal(wire.PanelValueChangedEvent{Type: wire.EventPanelValueChanged, ControlId: ui.CtrlSafetyFactor, Value: "nan-text"}))
	sendEvent(json.Marshal(wire.BrowserNodeEvent{Type: wire.EventBrowserNode, Node: "study:STUDY_1"}))
	sendEvent(json.Marshal(wire.BrowserNodeEvent{Type: wire.EventBrowserNode, Node: "ds:STUDY_1"}))
	eng.Notify([]byte(`not-json`))
	eng.Shutdown()
	eng.Notify([]byte(`{"type":"commandStarted"}`))

	raw, err := eng.Automation("generative.status", nil)
	if err != nil {
		t.Fatalf("status failed: %v", err)
	}
	var st engine.StatusResponse
	_ = json.Unmarshal(raw, &st)
	if st.StudyCount != 3 {
		t.Fatalf("expected 3 studies after New + Clone, got %d", st.StudyCount)
	}
}

func TestEngineAutomationErrors(t *testing.T) {
	eng := engine.NewEngine(&fakeHostCaller{})
	if _, err := eng.Automation("", nil); err == nil {
		t.Fatal("expected error for empty method")
	}
	if _, err := eng.Automation("generative.nope", nil); err == nil {
		t.Fatal("expected error for unknown method")
	}
}
