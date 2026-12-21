// SPDX-License-Identifier: Apache-2.0

package space_test

import (
	"encoding/json"
	"errors"
	"testing"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/space"
)

type fakeSpaceHost struct {
	failOn    string
	faceCount int
	calls     []string
	hiddenIdx []int
}

func (f *fakeSpaceHost) Call(method string, req []byte) ([]byte, error) {
	f.calls = append(f.calls, method)
	if f.failOn != "" && method == f.failOn {
		return nil, errors.New("simulated host error")
	}
	switch method {
	case wire.MethodBrepCopy, wire.MethodBrepOffsetFaces, wire.MethodBrepBoolean, wire.MethodBrepDeleteFaces, wire.MethodBrepCreatePrimitive:
		return json.Marshal(wire.BrepHandleResult{Handle: 7, Stats: wire.BrepBodyStats{Faces: f.faceCount}})
	case wire.MethodBodyList:
		return json.Marshal(wire.BodyListResult{Bodies: []wire.BodyInfo{{Key: "B1", Name: "Boss"}, {Key: "B2", Name: "Keepout"}}})
	case wire.MethodBodySetVisible:
		var args wire.BodySetVisibleArgs
		_ = json.Unmarshal(req, &args)
		if !args.Visible {
			f.hiddenIdx = append(f.hiddenIdx, args.BodyIndex)
		}
		return []byte(`{"ok":true}`), nil
	case wire.MethodWorkPlanesList:
		return json.Marshal(wire.ListWorkPlanesResult{Planes: []wire.WorkPlaneInfo{
			{Ref: "WP_YZ", Name: "YZ Plane", Origin: []float64{0, 0, 0}, Normal: []float64{1, 0, 0}},
			{Ref: "WP_XY", Name: "XY Plane", Origin: []float64{0, 0, 0}, Normal: []float64{0, 0, 1}},
		}})
	default:
		return []byte(`{"ok":true}`), nil
	}
}

func TestBeginRolePickOverlayAndThemeRefresh(t *testing.T) {
	host := &fakeSpaceHost{}
	cli := client.New(host)
	st := model.NewStudy("S1", "Prep")
	target := space.BodyTarget{Key: "B1", Name: "Mount", Index: 0}

	if err := space.BeginRolePick(nil, model.RolePreserve); err == nil {
		t.Fatal("expected error for nil client")
	}
	if err := space.BeginRolePick(cli, model.RolePreserve); err != nil {
		t.Fatalf("BeginRolePick failed: %v", err)
	}
	if err := space.ApplyRoleOverlay(cli, st, target, model.RolePreserve); err != nil {
		t.Fatalf("ApplyRoleOverlay(preserve) failed: %v", err)
	}
	if len(host.hiddenIdx) != 1 || host.hiddenIdx[0] != 0 {
		t.Fatalf("expected source body 0 hidden when overlay applied, got %v", host.hiddenIdx)
	}
	if err := space.RefreshRoleOverlays(cli, st); err != nil {
		t.Fatalf("RefreshRoleOverlays failed: %v", err)
	}
	if err := space.ApplyRoleOverlay(cli, st, target, model.RoleUnassigned); err != nil {
		t.Fatalf("ApplyRoleOverlay(unassigned) failed: %v", err)
	}
	if err := space.ApplyRoleOverlay(nil, st, target, model.RolePreserve); err == nil {
		t.Fatal("expected error for nil client")
	}
}

func TestObstacleOffsetRegistryAndOverlapChecker(t *testing.T) {
	host := &fakeSpaceHost{faceCount: 6}
	cli := client.New(host)
	reg := space.NewOffsetRegistry()
	st := model.NewStudy("S1", "Offset")
	_ = st.AssignBodyRole("B2", "Keepout", model.RoleObstacle)

	if err := space.ShowObstacleOffsetPanel(cli); err != nil {
		t.Fatalf("ShowObstacleOffsetPanel failed: %v", err)
	}
	if err := space.ShowObstacleOffsetPanel(nil); err == nil {
		t.Fatal("expected error for nil client")
	}

	target := space.BodyTarget{Key: "B2", Name: "Keepout", Index: 1}
	handle, err := space.CreateObstacleOffset(cli, reg, st, target, []string{"B2:F1"}, 3.0)
	if err != nil || handle != 7 {
		t.Fatalf("CreateObstacleOffset failed: handle=%d err=%v", handle, err)
	}
	if h, ok := reg.HandleFor("B2"); !ok || h != 7 {
		t.Fatalf("expected registered offset handle 7, got %d ok=%v", h, ok)
	}

	checker := space.TransientBRepOverlapChecker{Client: cli, Offsets: reg}
	hit, err := checker.BodiesOverlap("B1", "B2")
	if err != nil || !hit {
		t.Fatalf("expected overlap=true using offset handle, got hit=%v err=%v", hit, err)
	}
	reg.ReleaseAll(cli)
	if _, ok := reg.HandleFor("B2"); ok {
		t.Fatal("expected offset registry empty after ReleaseAll")
	}
}

func TestDefeatureAndWorkPlaneSymmetryGlyphs(t *testing.T) {
	host := &fakeSpaceHost{}
	cli := client.New(host)
	st := model.NewStudy("S1", "Sym")

	if err := space.ShowSimplifyPanel(cli, space.SimplifySpec{MaxFilletRadiusMM: 2, MaxHoleDiameterMM: 3}); err != nil {
		t.Fatalf("ShowSimplifyPanel failed: %v", err)
	}
	if err := space.ShowSimplifyPanel(cli, space.SimplifySpec{MaxFilletRadiusMM: -1}); err == nil {
		t.Fatal("expected error for negative fillet threshold")
	}
	if h, err := space.DefeatureBody(cli, 0, []string{"F1"}); err != nil || h != 7 {
		t.Fatalf("DefeatureBody failed: h=%d err=%v", h, err)
	}
	if _, err := space.DefeatureBody(cli, -1, nil); err == nil {
		t.Fatal("expected error for negative bodyIndex")
	}
	if err := space.ShowSymmetryPanel(cli, st); err != nil {
		t.Fatalf("ShowSymmetryPanel failed: %v", err)
	}
	if err := space.AddWorkPlaneSymmetry(cli, st, "WP_YZ"); err != nil {
		t.Fatalf("AddWorkPlaneSymmetry(WP_YZ) failed: %v", err)
	}
	if err := space.AddWorkPlaneSymmetry(cli, st, "WP_XY"); err != nil {
		t.Fatalf("AddWorkPlaneSymmetry(WP_XY) failed: %v", err)
	}
	if err := space.AddWorkPlaneSymmetry(cli, st, "WP_MISSING"); err == nil {
		t.Fatal("expected error for missing work plane")
	}
	if len(st.DesignSpace.SymmetryPlanes) != 2 {
		t.Fatalf("expected 2 symmetry planes, got %d", len(st.DesignSpace.SymmetryPlanes))
	}
}

func TestPlugHoleAndCyclicSymmetry(t *testing.T) {
	cli := client.New(&fakeSpaceHost{})
	if h, err := space.PlugHolePrimitive(cli, [3]float64{0, 0, 0}, [3]float64{10, 10, 5}); err != nil || h != 7 {
		t.Fatalf("PlugHolePrimitive failed: h=%d err=%v", h, err)
	}
	if _, err := space.PlugHolePrimitive(nil, [3]float64{}, [3]float64{}); err == nil {
		t.Fatal("expected error for nil client")
	}
	st := model.NewStudy("S1", "Cyc")
	if err := space.AddCyclicSymmetry(st, "CYC_Z", "Z Axis", types.Vector{Z: 1}, 6); err != nil {
		t.Fatalf("AddCyclicSymmetry failed: %v", err)
	}
	if err := space.AddCyclicSymmetry(nil, "CYC_Z", "Z Axis", types.Vector{Z: 1}, 6); err == nil {
		t.Fatal("expected error for nil study")
	}
}
