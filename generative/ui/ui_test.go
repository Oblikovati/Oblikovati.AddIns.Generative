// SPDX-License-Identifier: Apache-2.0

package ui_test

import (
	"encoding/json"
	"errors"
	"testing"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/ui"
)

type fakeUIHost struct {
	failOn     string
	calls      []string
	lastWindow wire.DockableWindowSpec
}

func (f *fakeUIHost) Call(method string, req []byte) ([]byte, error) {
	f.calls = append(f.calls, method)
	if f.failOn != "" && method == f.failOn {
		return nil, errors.New("simulated host failure")
	}
	if method == wire.MethodDockableWindowsSet {
		var args wire.SetDockableWindowArgs
		_ = json.Unmarshal(req, &args)
		f.lastWindow = args.Window
	}
	return []byte(`{"ok":true}`), nil
}

func TestRegisterWorkbenchContract(t *testing.T) {
	if err := ui.RegisterWorkbench(nil); err == nil {
		t.Fatal("expected error for nil client")
	}
	host := &fakeUIHost{}
	if err := ui.RegisterWorkbench(client.New(host)); err != nil {
		t.Fatalf("RegisterWorkbench failed: %v", err)
	}
	if len(host.calls) != 13 || host.calls[0] != wire.MethodUIRegisterParallelEnvironment {
		t.Fatalf("unexpected registration call sequence: %v", host.calls)
	}
	if err := ui.RegisterWorkbench(client.New(&fakeUIHost{failOn: wire.MethodUIRegisterParallelEnvironment})); err == nil {
		t.Fatal("expected error on env failure")
	}
	if err := ui.RegisterWorkbench(client.New(&fakeUIHost{failOn: wire.MethodCommandsCreate})); err == nil {
		t.Fatal("expected error on command failure")
	}
}

func TestNodeRefAndBrowserInspectorMonitor(t *testing.T) {
	id := ui.FormatNodeRef(ui.NodeBody, "STUDY_1", "B1")
	ref, ok := ui.ParseNodeRef(id)
	if !ok || ref.Kind != ui.NodeBody || ref.StudyID != "STUDY_1" || ref.EntityID != "B1" {
		t.Fatalf("unexpected parsed NodeRef: %+v ok=%v", ref, ok)
	}
	if _, ok := ui.ParseNodeRef("invalid"); ok {
		t.Fatal("expected invalid NodeRef to fail")
	}

	host := &fakeUIHost{}
	cli := client.New(host)
	set := model.NewDefaultStudySet()
	st := set.ActiveStudy()
	_ = model.AssignBodyRole(st, "B1", "Boss", model.RolePreserve)
	_ = model.AssignBodyRole(st, "B2", "Fluid", model.RoleFluidPath)
	_ = model.AddSymmetryPlane(st, model.SymmetryPlane{ID: "SX", Name: "YZ", Normal: model.Vec3{X: 1}})

	if err := ui.RefreshStudyBrowser(cli, set); err != nil {
		t.Fatalf("RefreshStudyBrowser failed: %v", err)
	}
	if err := ui.RefreshStudyBrowser(cli, nil); err != nil {
		t.Fatalf("RefreshStudyBrowser(nil) should be no-op: %v", err)
	}
	if err := ui.RefreshStudyBrowser(nil, set); err == nil {
		t.Fatal("expected error for nil client")
	}

	if err := ui.RefreshStudyInspector(cli, st, false); err != nil {
		t.Fatalf("RefreshStudyInspector failed: %v", err)
	}
	if host.lastWindow.Visible || host.lastWindow.Placement == nil || host.lastWindow.Placement.Startup != types.StartupWithEnvironment || host.lastWindow.Footer == nil {
		t.Fatalf("inspector must use StartupWithEnvironment, Visible=false on cold start, and Footer CTA: %+v", host.lastWindow)
	}
	if err := ui.RefreshStudyInspector(cli, nil, false); err != nil {
		t.Fatalf("RefreshStudyInspector(nil study) should be no-op: %v", err)
	}
	if err := ui.RefreshStudyInspector(nil, st, false); err == nil {
		t.Fatal("expected error for nil client")
	}

	rep := model.EvaluatePreCheck(st, nil)
	if err := ui.ShowMonitorAndPreCheck(cli, rep, nil, false); err != nil {
		t.Fatalf("ShowMonitorAndPreCheck failed: %v", err)
	}
	if host.lastWindow.Visible || host.lastWindow.Placement.Startup != types.StartupWithEnvironment {
		t.Fatalf("monitor dock must use StartupWithEnvironment and Visible=false at cold start: %+v", host.lastWindow)
	}
	if err := ui.ShowMonitorAndPreCheck(nil, rep, nil, false); err == nil {
		t.Fatal("expected error for nil client")
	}
}
