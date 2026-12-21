// SPDX-License-Identifier: Apache-2.0

package space_test

import (
	"encoding/json"
	"errors"
	"testing"

	"oblikovati.org/api/client"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/space"
)

type fakeSpaceHost struct {
	failOn    string
	faceCount int
	calls     []string
}

func (f *fakeSpaceHost) Call(method string, _ []byte) ([]byte, error) {
	f.calls = append(f.calls, method)
	if f.failOn != "" && method == f.failOn {
		return nil, errors.New("simulated host error")
	}
	switch method {
	case wire.MethodBrepCopy, wire.MethodBrepOffsetFaces, wire.MethodBrepBoolean:
		return json.Marshal(wire.BrepHandleResult{Handle: 7, Stats: wire.BrepBodyStats{Faces: f.faceCount}})
	case wire.MethodBodyList:
		return json.Marshal(wire.BodyListResult{Bodies: []wire.BodyInfo{{Key: "B1", Name: "Boss"}, {Key: "B2", Name: "Keepout"}}})
	case wire.MethodWorkPlanesList:
		return json.Marshal(wire.ListWorkPlanesResult{})
	default:
		return []byte(`{"ok":true}`), nil
	}
}

func TestBeginRolePickAndApplyOverlay(t *testing.T) {
	host := &fakeSpaceHost{}
	cli := client.New(host)
	st := model.NewStudy("S1", "Prep")

	if err := space.BeginRolePick(nil, model.RolePreserve); err == nil {
		t.Fatal("expected error for nil client")
	}
	if err := space.BeginRolePick(cli, model.RolePreserve); err != nil {
		t.Fatalf("BeginRolePick failed: %v", err)
	}
	if err := space.ApplyRoleOverlay(cli, st, "B1", "Mount", 0, model.RolePreserve); err != nil {
		t.Fatalf("ApplyRoleOverlay(preserve) failed: %v", err)
	}
	if err := space.ApplyRoleOverlay(cli, st, "B1", "Mount", 0, model.RoleUnassigned); err != nil {
		t.Fatalf("ApplyRoleOverlay(unassigned) failed: %v", err)
	}
	if err := space.ApplyRoleOverlay(nil, st, "B1", "Mount", 0, model.RolePreserve); err == nil {
		t.Fatal("expected error for nil client")
	}
}

func TestObstacleOffsetAndOverlapChecker(t *testing.T) {
	host := &fakeSpaceHost{faceCount: 6}
	cli := client.New(host)
	st := model.NewStudy("S1", "Offset")
	_ = model.AssignBodyRole(st, "B2", "Keepout", model.RoleObstacle)

	handle, err := space.CreateObstacleOffset(cli, st, "B2", 1, []string{"B2:F1"}, 3.0)
	if err != nil || handle != 7 {
		t.Fatalf("CreateObstacleOffset failed: handle=%d err=%v", handle, err)
	}
	if _, err := space.CreateObstacleOffset(nil, st, "B2", 1, nil, 1.0); err == nil {
		t.Fatal("expected error for nil client")
	}

	checker := space.TransientBRepOverlapChecker{Client: cli}
	hit, err := checker.BodiesOverlap("B1", "B2")
	if err != nil || !hit {
		t.Fatalf("expected overlap=true, got hit=%v err=%v", hit, err)
	}
	if _, err := (space.TransientBRepOverlapChecker{}).BodiesOverlap("B1", "B2"); err == nil {
		t.Fatal("expected error for nil client in overlap checker")
	}
}

func TestSimplifyAndSymmetryPanels(t *testing.T) {
	host := &fakeSpaceHost{}
	cli := client.New(host)
	st := model.NewStudy("S1", "Sym")

	if err := space.ShowSimplifyPanel(cli, space.SimplifySpec{MaxFilletRadiusMM: 2, MaxHoleDiameterMM: 3}); err != nil {
		t.Fatalf("ShowSimplifyPanel failed: %v", err)
	}
	if err := space.ShowSimplifyPanel(cli, space.SimplifySpec{MaxFilletRadiusMM: -1}); err == nil {
		t.Fatal("expected error for negative fillet threshold")
	}
	if err := space.ShowSymmetryPanel(cli, st); err != nil {
		t.Fatalf("ShowSymmetryPanel failed: %v", err)
	}
	if err := space.AddWorkPlaneSymmetry(cli, st, "WP_YZ", "YZ Plane", model.Vec3{X: 1}); err != nil {
		t.Fatalf("AddWorkPlaneSymmetry failed: %v", err)
	}
	if len(st.DesignSpace.SymmetryPlanes) != 1 {
		t.Fatalf("expected 1 symmetry plane, got %d", len(st.DesignSpace.SymmetryPlanes))
	}
}
