// SPDX-License-Identifier: Apache-2.0

package model_test

import (
	"math"
	"testing"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/model"
)

func TestStyleForRoleTranslucentPreserveAndSemanticColors(t *testing.T) {
	preserve := model.StyleForRole(model.RolePreserve)
	if preserve.Token != "" || preserve.Opacity >= 1.0 || preserve.Opacity <= 0 || len(preserve.RGBA) != 4 {
		t.Fatalf("Preserve must use translucent RGBA independent of UI chrome token, got %+v", preserve)
	}
	for _, r := range []model.BodyRole{model.RoleObstacle, model.RoleStartingShape, model.RoleFluidPath, model.RoleUnassigned} {
		st := model.StyleForRole(r)
		if len(st.RGBA) != 4 || st.Label == "" {
			t.Fatalf("incomplete role style for %s: %+v", r, st)
		}
	}
}

func TestAssignBodyRoleAndObstacleOffset(t *testing.T) {
	st := model.NewStudy("S1", "Prep")
	if err := st.AssignBodyRole("", "Boss", model.RolePreserve); err == nil {
		t.Fatal("expected error for empty bodyID")
	}
	if err := st.AssignBodyRole("B1", "Boss", model.BodyRole("bogus")); err == nil {
		t.Fatal("expected error for unknown role")
	}
	if err := st.AssignBodyRole("B1", "Keepout", model.RoleObstacle); err != nil {
		t.Fatalf("assign obstacle failed: %v", err)
	}
	if err := st.SetObstacleOffset("B1", 4.5); err != nil || st.DesignSpace.Bodies[0].ObstacleOffset != 4.5 {
		t.Fatalf("SetObstacleOffset failed: %v", err)
	}
	if err := st.AssignBodyRole("B1", "Mount", model.RolePreserve); err != nil || st.DesignSpace.Bodies[0].ObstacleOffset != 0 {
		t.Fatalf("reassign preserve failed: %v", err)
	}
	if err := st.SetObstacleOffset("B1", 2.0); err == nil {
		t.Fatal("expected error setting offset on preserve")
	}
	if err := st.SetObstacleOffset("MISSING", 2.0); err == nil {
		t.Fatal("expected error setting offset on missing body")
	}
	if err := st.SetObstacleOffset("B1", -1.0); err == nil {
		t.Fatal("expected error for negative offset")
	}
	if err := st.AssignBodyRole("B1", "Mount", model.RoleUnassigned); err != nil || len(st.DesignSpace.Bodies) != 0 {
		t.Fatalf("unassign failed: %v", err)
	}
}

func TestPlanarAndCyclicSymmetry(t *testing.T) {
	st := model.NewStudy("S1", "Sym")
	if err := st.AddSymmetryPlane(model.SymmetryPlane{ID: ""}, types.Vector{X: 1}); err == nil {
		t.Fatal("expected error for empty plane ID")
	}
	if err := st.AddSymmetryPlane(model.SymmetryPlane{ID: "ZERO"}, types.Vector{}); err == nil {
		t.Fatal("expected error for zero normal")
	}
	if err := st.AddSymmetryPlane(model.SymmetryPlane{ID: "SX"}, types.Vector{X: 5}); err != nil {
		t.Fatalf("add SX failed: %v", err)
	}
	if math.Abs(st.DesignSpace.SymmetryPlanes[0].Normal.X-1.0) > 1e-9 {
		t.Fatalf("expected unit normal X=1, got %+v", st.DesignSpace.SymmetryPlanes[0].Normal)
	}
	if err := st.AddSymmetryPlane(model.SymmetryPlane{ID: "BAD"}, types.Vector{X: 1, Y: 1}); err == nil {
		t.Fatal("expected non-orthogonal plane error")
	}
	_ = st.AddSymmetryPlane(model.SymmetryPlane{ID: "SY"}, types.Vector{Y: 1})
	_ = st.AddSymmetryPlane(model.SymmetryPlane{ID: "SZ"}, types.Vector{Z: 1})
	if err := st.AddSymmetryPlane(model.SymmetryPlane{ID: "S4"}, types.Vector{X: 1}); err == nil {
		t.Fatal("expected max 3 planar symmetry planes error")
	}
	if err := st.AddSymmetryPlane(model.SymmetryPlane{ID: "CYC_BAD", Kind: model.SymmetryCyclic, CyclicOrder: 1}, types.Vector{Z: 1}); err == nil {
		t.Fatal("expected error for cyclic order < 2")
	}
	if err := st.AddSymmetryPlane(model.SymmetryPlane{ID: "CYC_6", Kind: model.SymmetryCyclic, CyclicOrder: 6}, types.Vector{Z: 2}); err != nil {
		t.Fatalf("cyclic symmetry failed: %v", err)
	}
	if !st.RemoveSymmetryPlane("SY") || st.RemoveSymmetryPlane("NOPE") {
		t.Fatal("unexpected RemoveSymmetryPlane result")
	}
}
