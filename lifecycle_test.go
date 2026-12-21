// SPDX-License-Identifier: Apache-2.0

package main

import (
	"bytes"
	"errors"
	"sync"
	"testing"

	"oblikovati.org/api/wire"
)

type fakeRootCaller struct {
	mu      sync.Mutex
	failEnv bool
	methods []string
}

func (f *fakeRootCaller) Call(method string, _ []byte) ([]byte, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.methods = append(f.methods, method)
	if f.failEnv && method == wire.MethodUIRegisterParallelEnvironment {
		return nil, errors.New("simulated register failure")
	}
	return []byte(`{"ok":true}`), nil
}

func TestAddInSessionLifecycleAndJoin(t *testing.T) {
	var logs bytes.Buffer
	sess := newAddInSession(&logs)

	if _, err := sess.automation("generative.status", nil); err == nil {
		t.Fatal("expected inactive automation error")
	}
	sess.notify([]byte(`{"type":"commandStarted"}`))

	host := &fakeRootCaller{}
	sess.activate(host)
	sess.activate(host) // idempotent
	sess.notify([]byte(`{"type":"ui.environmentChanged","id":"com.oblikovati.generative.env"}`))

	if _, err := sess.automation("generative.status", nil); err == nil {
		t.Fatal("expected deferred v0.1 automation error")
	}
	sess.deactivate()
	sess.deactivate() // idempotent
}

func TestAddInSessionLogsStartupFailureAsJSON(t *testing.T) {
	var logs bytes.Buffer
	sess := newAddInSession(&logs)
	sess.activate(&fakeRootCaller{failEnv: true})
	sess.startWG.Wait()
	sess.deactivate()
	if !bytes.Contains(logs.Bytes(), []byte(`"msg":"generative add-in startup failed"`)) {
		t.Fatalf("expected JSON startup error log, got: %s", logs.String())
	}
	if s := newAddInSession(nil); s == nil {
		t.Fatal("expected non-nil default session")
	}
}
