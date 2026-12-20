// SPDX-License-Identifier: Apache-2.0

package hostcompat_test

import (
	"errors"
	"testing"

	"oblikovati.org/api/client"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/hostcompat"
)

type fakeCompatCaller struct {
	fail bool
	seen []string
}

func (f *fakeCompatCaller) Call(method string, _ []byte) ([]byte, error) {
	f.seen = append(f.seen, method)
	if f.fail {
		return nil, errors.New("unknown method")
	}
	return []byte(`{"planes":[]}`), nil
}

func TestVerifyCompiledContractAndEndpoints(t *testing.T) {
	if err := hostcompat.VerifyCompiledContract(); err != nil {
		t.Fatalf("VerifyCompiledContract failed: %v", err)
	}
	endpoints := hostcompat.RequiredEndpoints()
	if len(endpoints) < 10 {
		t.Fatalf("expected at least 10 required endpoints, got %d", len(endpoints))
	}
	for _, ep := range endpoints {
		if ep.Method == "" || ep.Milestone == "" || ep.Purpose == "" {
			t.Fatalf("incomplete endpoint spec: %+v", ep)
		}
	}
}

func TestCheckAPIVersionBoundaries(t *testing.T) {
	if err := hostcompat.CheckAPIVersion(0, 171); err != nil {
		t.Fatalf("expected v0.171 to pass: %v", err)
	}
	if err := hostcompat.CheckAPIVersion(1, 0); err != nil {
		t.Fatalf("expected v1.0 to pass: %v", err)
	}
	if err := hostcompat.CheckAPIVersion(0, 170); err == nil {
		t.Fatal("expected v0.170 to fail minimum version check")
	}
}

func TestProbeClippingSupport(t *testing.T) {
	if _, err := hostcompat.ProbeClippingSupport(nil); err == nil {
		t.Fatal("expected error for nil client")
	}

	okHost := &fakeCompatCaller{}
	ok, err := hostcompat.ProbeClippingSupport(client.New(okHost))
	if err != nil || !ok {
		t.Fatalf("expected probe success, got ok=%v err=%v", ok, err)
	}
	if len(okHost.seen) != 1 || okHost.seen[0] != wire.MethodViewGetClippingPlanes {
		t.Fatalf("unexpected called methods: %v", okHost.seen)
	}

	failHost := &fakeCompatCaller{fail: true}
	if _, err := hostcompat.ProbeClippingSupport(client.New(failHost)); err == nil {
		t.Fatal("expected probe failure when host rejects clipping planes")
	}
}
