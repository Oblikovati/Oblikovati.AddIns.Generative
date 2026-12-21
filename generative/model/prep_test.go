// SPDX-License-Identifier: Apache-2.0

package model_test

import (
	"math"
	"testing"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/model"
)

func TestStyleForRoleThemeTokensAndTranslucentPreserve(t *testing.T) {
	preserve := model.StyleForRole(model.RolePreserve)
	if preserve.Token != types.TokenChromeAccent || preserve.Opacity >= 1.0 || preserve.Opacity <= 0 {
		t.Fatalf("Preserve must use theme token and translucent opacity, got %+v", preserve)
	}
	for _, r := range []model.BodyRole{model.RoleObstacle, model.RoleStartingShape, model.RoleFluidPath, model.RoleUnassigned} {
		st := model.StyleForRole(r)
		if st.Token == "" || len(st.RGBA) != 4 || st.Label == "" {
			t.Fatalf("incomplete role style for %s: %+v", r, st)
		}
	}
}

func TestAssignBodyRoleAndObstacleOffset(t *testing.T) {
	st := model.NewStudy("S1", "Prep")
	if err := model.AssignBodyRole(nil, "B1", "Boss", model.RolePreserve); err == nil {
		t.Fatal("expected error for nil study")
	}
	if err := model.AssignBodyRole(st, "", "Boss", model.RolePreserve); err == nil {
		t.Fatal("expected error for empty bodyID")
	}
	if err := model.AssignBodyRole(st, "B1", "Boss", model.BodyRole("bogus")); err == nil {
		t.Fatal("expected error for unknown role")
	}

	if err := model.AssignBodyRole(st, "B1", "Keepout", model.RoleObstacle); err != nil {
		t.Fatalf("assign obstacle failed: %v", err)
	}
	if err := model.SetObstacleOffset(st, "B1", 4.5); err != nil {
		t.Fatalf("SetObstacleOffset failed: %v", err)
	}
	if st.DesignSpace.Bodies[0].ObstacleOffset != 4.5 {
		t.Fatalf("expected offset 4.5, got %v", st.DesignSpace.Bodies[0].ObstacleOffset)
	}
	if err := model.AssignBodyRole(st, "B1", "Mount", model.RolePreserve); err != nil {
		t.Fatalf("reassign preserve failed: %v", err)
	}
	if st.DesignSpace.Bodies[0].ObstacleOffset != 0 {
		t.Fatalf("expected offset reset to 0, got %v", st.DesignSpace.Bodies[0].ObstacleOffset)
	}
	if err := model.SetObstacleOffset(st, "B1", 2.0); err == nil {
		t.Fatal("expected error setting offset on preserve")
	}
	if err := model.SetObstacleOffset(st, "MISSING", 2.0); err == nil {
		t.Fatal("expected error setting offset on missing body")
	}
	if err := model.SetObstacleOffset(st, "B1", -1.0); err == nil {
		t.Fatal("expected error for negative offset")
	}
	if err := model.SetObstacleOffset(nil, "B1", 1.0); err == nil {
		t.Fatal("expected error for nil study")
	}
	if err := model.AssignBodyRole(st, "B1", "Mount", model.RoleUnassigned); err != nil {
		t.Fatalf("unassign failed: %v", err)
	}
	if len(st.DesignSpace.Bodies) != 0 {
		t.Fatalf("expected 0 bodies after unassign, got %d", len(st.DesignSpace.Bodies))
	}
}

func TestPlanarAndCyclicSymmetry(t *testing.T) {
	st := model.NewStudy("S1", "Sym")
	if err := model.AddSymmetryPlane(nil, model.SymmetryPlane{ID: "X", Normal: model.Vec3{X: 1}}); err == nil {
		t.Fatal("expected error for nil study")
	}
	if err := model.AddSymmetryPlane(st, model.SymmetryPlane{ID: "ZERO", Normal: model.Vec3{}}); err == nil {
		t.Fatal("expected error for zero normal")
	}
	if err := model.AddSymmetryPlane(st, model.SymmetryPlane{ID: "SX", Normal: model.Vec3{X: 5}}); err != nil {
		t.Fatalf("add SX failed: %v", err)
	}
	if math.Abs(st.DesignSpace.SymmetryPlanes[0].Normal.X-1.0) > 1e-9 {
		t.Fatalf("expected unit normal X=1, got %+v", st.DesignSpace.SymmetryPlanes[0].Normal)
	}
	if err := model.AddSymmetryPlane(st, model.SymmetryPlane{ID: "BAD", Normal: model.Vec3{X: 1, Y: 1}}); err == nil {
		t.Fatal("expected non-orthogonal plane error")
	}
	_ = model.AddSymmetryPlane(st, model.SymmetryPlane{ID: "SY", Normal: model.Vec3{Y: 1}})
	_ = model.AddSymmetryPlane(st, model.SymmetryPlane{ID: "SZ", Normal: model.Vec3{Z: 1}})
	if err := model.AddSymmetryPlane(st, model.SymmetryPlane{ID: "S4", Normal: model.Vec3{X: 1}}); err == nil {
		t.Fatal("expected max 3 planar symmetry planes error")
	}
	if err := model.AddSymmetryPlane(st, model.SymmetryPlane{ID: "CYC_BAD", Kind: model.SymmetryCyclic, Normal: model.Vec3{Z: 1}, CyclicOrder: 1}); err == nil {
		t.Fatal("expected error for cyclic order < 2")
	}
	if err := model.AddSymmetryPlane(st, model.SymmetryPlane{ID: "CYC_6", Kind: model.SymmetryCyclic, Normal: model.Vec3{Z: 2}, CyclicOrder: 6}); err != nil {
		t.Fatalf("cyclic symmetry failed: %v", err)
	}
	if !model.RemoveSymmetryPlane(st, "SY") || model.RemoveSymmetryPlane(st, "NOPE") || model.RemoveSymmetryPlane(nil, "SX") {
		t.Fatal("unexpected RemoveSymmetryPlane result")
	}
}
