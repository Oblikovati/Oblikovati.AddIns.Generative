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
	if len(host.calls) != 21 || host.calls[0] != wire.MethodUIRegisterParallelEnvironment {
		t.Fatalf("expected 1 env + 20 commands, got %d calls: %v", len(host.calls), host.calls)
	}
	if err := ui.RegisterWorkbench(client.New(&fakeUIHost{failOn: wire.MethodUIRegisterParallelEnvironment})); err == nil {
		t.Fatal("expected error on env failure")
	}
	if err := ui.RegisterWorkbench(client.New(&fakeUIHost{failOn: wire.MethodCommandsCreate})); err == nil {
		t.Fatal("expected error on command failure")
	}
}

func TestNodeRefBrowserInspectorMonitorAndHighlight(t *testing.T) {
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
	_ = st.AssignBodyRole("B1", "Boss", model.RolePreserve)
	_ = st.AssignBodyRole("B2", "Fluid", model.RoleFluidPath)
	_ = st.AddSymmetryPlane(model.SymmetryPlane{ID: "SX", Name: "YZ"}, types.Vector{X: 1})

	if err := ui.RefreshStudyBrowser(cli, set, nil); err != nil {
		t.Fatalf("RefreshStudyBrowser failed: %v", err)
	}
	if err := ui.RefreshStudyBrowser(cli, nil, nil); err != nil {
		t.Fatalf("RefreshStudyBrowser(nil) should be no-op: %v", err)
	}
	if err := ui.RefreshStudyBrowser(nil, set, nil); err == nil {
		t.Fatal("expected error for nil client")
	}

	if err := ui.RefreshStudyInspector(cli, st, nil, false); err != nil {
		t.Fatalf("RefreshStudyInspector failed: %v", err)
	}
	if host.lastWindow.Visible || host.lastWindow.Placement == nil || host.lastWindow.Placement.Startup != types.StartupWithEnvironment || len(host.lastWindow.Breadcrumbs) == 0 {
		t.Fatalf("inspector contract mismatch: %+v", host.lastWindow)
	}
	if err := ui.RefreshStudyInspector(cli, nil, nil, false); err != nil {
		t.Fatalf("RefreshStudyInspector(nil study) should be no-op: %v", err)
	}
	if err := ui.RefreshStudyInspector(nil, st, nil, false); err == nil {
		t.Fatal("expected error for nil client")
	}

	rep := model.EvaluatePreCheck(st, nil)
	if err := ui.ShowMonitorAndPreCheck(cli, rep, nil, false); err != nil {
		t.Fatalf("ShowMonitorAndPreCheck failed: %v", err)
	}
	if host.lastWindow.Visible || host.lastWindow.Placement.Startup != types.StartupWithEnvironment {
		t.Fatalf("monitor dock contract mismatch: %+v", host.lastWindow)
	}
	if err := ui.ShowMonitorAndPreCheck(nil, rep, nil, false); err == nil {
		t.Fatal("expected error for nil client")
	}
	if err := ui.HighlightDiagnosticEntity(cli, "B1"); err != nil {
		t.Fatalf("HighlightDiagnosticEntity failed: %v", err)
	}
	if err := ui.HighlightDiagnosticEntity(nil, "B1"); err == nil {
		t.Fatal("expected error for nil client")
	}
	if got := ui.ParsePreCheckRowEntity("PRESERVE_OBSTACLE_OVERLAP:0:B1"); got != "B1" {
		t.Fatalf("ParsePreCheckRowEntity = %q, want B1", got)
	}
	if got := ui.ParsePreCheckRowEntity("bad"); got != "" {
		t.Fatalf("ParsePreCheckRowEntity(bad) = %q, want empty", got)
	}
}
