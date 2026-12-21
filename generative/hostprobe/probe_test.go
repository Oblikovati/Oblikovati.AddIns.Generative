// SPDX-License-Identifier: Apache-2.0

package hostprobe_test

import (
	"encoding/json"
	"errors"
	"testing"

	"oblikovati.org/api/client"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/hostprobe"
)

type fakeProbeHost struct {
	failMethod string
	called     []string
}

func (f *fakeProbeHost) Call(method string, _ []byte) ([]byte, error) {
	f.called = append(f.called, method)
	if f.failMethod != "" && method == f.failMethod {
		return nil, errors.New("unsupported method")
	}
	if method == wire.MethodBrepCreatePrimitive {
		return json.Marshal(wire.BrepHandleResult{Handle: 42})
	}
	return []byte(`{"ok":true}`), nil
}

func TestCheckAPIVersion(t *testing.T) {
	if err := hostprobe.CheckAPIVersion(0, 171); err != nil {
		t.Fatalf("expected v0.171 to pass: %v", err)
	}
	if err := hostprobe.CheckAPIVersion(1, 0); err != nil {
		t.Fatalf("expected v1.0 to pass: %v", err)
	}
	if err := hostprobe.CheckAPIVersion(0, 170); err == nil {
		t.Fatal("expected v0.170 to fail minimum version check")
	}
}

func TestProbeAllSuccessAndFailure(t *testing.T) {
	if _, err := hostprobe.ProbeAll(nil); err == nil {
		t.Fatal("expected error for nil client")
	}

	host := &fakeProbeHost{}
	results, err := hostprobe.ProbeAll(client.New(host))
	if err != nil {
		t.Fatalf("ProbeAll failed: %v", err)
	}
	if len(results) != 19 {
		t.Fatalf("expected 19 probed endpoints, got %d", len(results))
	}

	failing := &fakeProbeHost{failMethod: wire.MethodBrepBoolean}
	resFail, err := hostprobe.ProbeAll(client.New(failing))
	if err == nil {
		t.Fatal("expected error when brep.boolean fails")
	}
	if len(resFail) != 19 {
		t.Fatalf("expected full probe list even on partial failure, got %d", len(resFail))
	}
}
