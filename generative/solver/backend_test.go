// SPDX-License-Identifier: Apache-2.0

package solver_test

import (
	"errors"
	"strings"
	"testing"

	"oblikovati.org/generative/generative/solver"
)

type fakeGPUBackend struct {
	closed bool
}

func (f *fakeGPUBackend) Info() solver.BackendInfo {
	return solver.BackendInfo{Kind: solver.KindVulkan13, DeviceName: "Fake Vulkan 1.3 GPU"}
}

func (f *fakeGPUBackend) Close() error {
	f.closed = true
	return nil
}

func TestSelectBackendPrefersVulkanAndFallsBackToCPU(t *testing.T) {
	fake := &fakeGPUBackend{}
	selected := solver.SelectBackend(func() (solver.Backend, error) {
		return fake, nil
	})
	if selected.Info().Kind != solver.KindVulkan13 {
		t.Fatalf("got kind %q, want %q", selected.Info().Kind, solver.KindVulkan13)
	}
	if err := selected.Close(); err != nil || !fake.closed {
		t.Fatalf("Close failed (err=%v closed=%v)", err, fake.closed)
	}

	fallback := solver.SelectBackend(func() (solver.Backend, error) {
		return nil, errors.New("no ICD")
	})
	info := fallback.Info()
	if info.Kind != solver.KindCPUFloat64 {
		t.Fatalf("fallback kind=%q, want %q", info.Kind, solver.KindCPUFloat64)
	}
	if !strings.Contains(info.FallbackReason, "no ICD") {
		t.Fatalf("expected fallback diagnostic mentioning cause, got %q", info.FallbackReason)
	}
	if err := fallback.Close(); err != nil {
		t.Fatalf("fallback Close: %v", err)
	}
}

func TestSelectBackendDefaultProviderWorksInAllBuildModes(t *testing.T) {
	b := solver.SelectBackend(nil)
	defer func() { _ = b.Close() }()
	info := b.Info()
	if info.Kind != solver.KindVulkan13 && info.Kind != solver.KindCPUFloat64 {
		t.Fatalf("unexpected backend kind %q", info.Kind)
	}
	if info.DeviceName == "" {
		t.Fatal("expected non-empty DeviceName")
	}
}
