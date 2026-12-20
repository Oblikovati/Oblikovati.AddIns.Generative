// SPDX-License-Identifier: Apache-2.0

package ui_test

import (
	"errors"
	"testing"

	"oblikovati.org/api/client"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/ui"
)

type fakeUIHost struct {
	failOn string
	calls  []string
}

func (f *fakeUIHost) Call(method string, _ []byte) ([]byte, error) {
	f.calls = append(f.calls, method)
	if f.failOn != "" && method == f.failOn {
		return nil, errors.New("simulated host failure")
	}
	return []byte(`{"ok":true}`), nil
}

func TestRegisterWorkbenchAndErrorPaths(t *testing.T) {
	if err := ui.RegisterWorkbench(nil); err == nil {
		t.Fatal("expected error for nil client")
	}
	host := &fakeUIHost{}
	if err := ui.RegisterWorkbench(client.New(host)); err != nil {
		t.Fatalf("RegisterWorkbench failed: %v", err)
	}
	if len(host.calls) < 13 || host.calls[0] != wire.MethodUIRegisterParallelEnvironment {
		t.Fatalf("unexpected registration call sequence: %v", host.calls)
	}

	failEnv := &fakeUIHost{failOn: wire.MethodUIRegisterParallelEnvironment}
	if err := ui.RegisterWorkbench(client.New(failEnv)); err == nil {
		t.Fatal("expected error when RegisterParallelEnvironment fails")
	}

	failCmd := &fakeUIHost{failOn: wire.MethodCommandsCreate}
	if err := ui.RegisterWorkbench(client.New(failCmd)); err == nil {
		t.Fatal("expected error when Commands.Create fails")
	}
}

func TestBrowserInspectorAndDiagnostics(t *testing.T) {
	host := &fakeUIHost{}
	cli := client.New(host)

	set := model.NewDefaultStudySet()
	st := set.ActiveStudy()
	_ = model.AssignBodyRole(st, "B1", "Boss", model.RolePreserve)
	_ = model.AddSymmetryPlane(st, model.SymmetryPlane{ID: "SX", Name: "YZ", Normal: model.Vec3{X: 1}})

	if err := ui.RefreshStudyBrowser(cli, set); err != nil {
		t.Fatalf("RefreshStudyBrowser failed: %v", err)
	}
	if err := ui.RefreshStudyBrowser(cli, nil); err != nil {
		t.Fatalf("RefreshStudyBrowser(nil set) should be no-op: %v", err)
	}
	if err := ui.RefreshStudyBrowser(nil, set); err == nil {
		t.Fatal("expected error for nil client in RefreshStudyBrowser")
	}

	if err := ui.RefreshStudyInspector(cli, st); err != nil {
		t.Fatalf("RefreshStudyInspector failed: %v", err)
	}
	if err := ui.RefreshStudyInspector(cli, nil); err != nil {
		t.Fatalf("RefreshStudyInspector(nil study) should be no-op: %v", err)
	}
	if err := ui.RefreshStudyInspector(nil, st); err == nil {
		t.Fatal("expected error for nil client in RefreshStudyInspector")
	}

	rep := model.EvaluatePreCheck(st)
	if err := ui.ShowPreCheckDiagnostics(cli, rep); err != nil {
		t.Fatalf("ShowPreCheckDiagnostics failed: %v", err)
	}
	if err := ui.ShowPreCheckDiagnostics(nil, rep); err == nil {
		t.Fatal("expected error for nil client in ShowPreCheckDiagnostics")
	}
}
