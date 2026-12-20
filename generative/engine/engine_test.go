// SPDX-License-Identifier: Apache-2.0

package engine_test

import (
	"encoding/json"
	"sync"
	"testing"

	"oblikovati.org/generative/generative/engine"
)

type fakeHostCaller struct {
	mu      sync.Mutex
	methods []string
}

func (f *fakeHostCaller) Call(method string, _ []byte) ([]byte, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.methods = append(f.methods, method)
	return []byte(`{"ok":true}`), nil
}

func TestEngineLifecycleAndStatus(t *testing.T) {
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
	if status.AddInID != "org.oblikovati.generative" || !status.Active {
		t.Fatalf("unexpected status: %+v", status)
	}

	eng.Notify([]byte(`{"type":"commandStarted"}`))
	eng.Notify([]byte(`not-json`))
	eng.Shutdown()

	if err := eng.Start(); err != nil {
		t.Fatalf("Start after Shutdown should be no-op, got %v", err)
	}
	eng.Notify([]byte(`{"type":"commandStarted"}`))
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
