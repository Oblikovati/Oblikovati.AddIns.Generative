// SPDX-License-Identifier: Apache-2.0

package model_test

import (
	"math"
	"testing"

	"oblikovati.org/generative/generative/model"
)

func TestStyleForRole(t *testing.T) {
	roles := []struct {
		role model.BodyRole
		hex  string
	}{
		{model.RolePreserve, "#22C55E"},
		{model.RoleObstacle, "#EF4444"},
		{model.RoleStartingShape, "#FACC15"},
		{model.RoleFluidPath, "#3B82F6"},
		{model.RoleUnassigned, "#94A3B8"},
	}
	for _, tc := range roles {
		st := model.StyleForRole(tc.role)
		if st.HexColor != tc.hex || st.Label == "" {
			t.Fatalf("role %s: got %+v, want hex %s", tc.role, st, tc.hex)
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

	// Reassigning obstacle to preserve resets obstacle offset.
	if err := model.AssignBodyRole(st, "B1", "Mount", model.RolePreserve); err != nil {
		t.Fatalf("reassign preserve failed: %v", err)
	}
	if st.DesignSpace.Bodies[0].ObstacleOffset != 0 {
		t.Fatalf("expected offset reset to 0, got %v", st.DesignSpace.Bodies[0].ObstacleOffset)
	}
	if err := model.SetObstacleOffset(st, "B1", 2.0); err == nil {
		t.Fatal("expected error setting offset on non-obstacle body")
	}
	if err := model.SetObstacleOffset(st, "MISSING", 2.0); err == nil {
		t.Fatal("expected error setting offset on missing body")
	}
	if err := model.SetObstacleOffset(st, "B1", -1.0); err == nil {
		t.Fatal("expected error for negative offset")
	}
	if err := model.SetObstacleOffset(nil, "B1", 1.0); err == nil {
		t.Fatal("expected error for nil study in SetObstacleOffset")
	}

	// Unassigning removes the body assignment cleanly.
	if err := model.AssignBodyRole(st, "B1", "Mount", model.RoleUnassigned); err != nil {
		t.Fatalf("unassign failed: %v", err)
	}
	if len(st.DesignSpace.Bodies) != 0 {
		t.Fatalf("expected 0 bodies after unassign, got %d", len(st.DesignSpace.Bodies))
	}
}

func TestSymmetryPlanesAndConnectorObstacles(t *testing.T) {
	st := model.NewStudy("S1", "Sym")
	if err := model.AddSymmetryPlane(nil, model.SymmetryPlane{ID: "X", Normal: model.Vec3{X: 1}}); err == nil {
		t.Fatal("expected error for nil study")
	}
	if err := model.AddSymmetryPlane(st, model.SymmetryPlane{Normal: model.Vec3{X: 1}}); err == nil {
		t.Fatal("expected error for empty plane ID")
	}
	if err := model.AddSymmetryPlane(st, model.SymmetryPlane{ID: "ZERO", Normal: model.Vec3{}}); err == nil {
		t.Fatal("expected error for zero normal")
	}

	if err := model.AddSymmetryPlane(st, model.SymmetryPlane{ID: "SX", Normal: model.Vec3{X: 5}}); err != nil {
		t.Fatalf("add SX failed: %v", err)
	}
	if math.Abs(st.DesignSpace.SymmetryPlanes[0].Normal.X-1.0) > 1e-9 {
		t.Fatalf("expected normalized normal X=1, got %+v", st.DesignSpace.SymmetryPlanes[0].Normal)
	}
	if err := model.AddSymmetryPlane(st, model.SymmetryPlane{ID: "BAD", Normal: model.Vec3{X: 1, Y: 1}}); err == nil {
		t.Fatal("expected non-orthogonal plane error")
	}
	if err := model.AddSymmetryPlane(st, model.SymmetryPlane{ID: "SY", Normal: model.Vec3{Y: 1}}); err != nil {
		t.Fatalf("add SY failed: %v", err)
	}
	if err := model.AddSymmetryPlane(st, model.SymmetryPlane{ID: "SZ", Normal: model.Vec3{Z: 1}}); err != nil {
		t.Fatalf("add SZ failed: %v", err)
	}
	if err := model.AddSymmetryPlane(st, model.SymmetryPlane{ID: "S4", Normal: model.Vec3{X: 1}}); err == nil {
		t.Fatal("expected max 3 symmetry planes error")
	}
	if !model.RemoveSymmetryPlane(st, "SY") || model.RemoveSymmetryPlane(st, "NOPE") || model.RemoveSymmetryPlane(nil, "SX") {
		t.Fatal("unexpected RemoveSymmetryPlane result")
	}

	if err := model.AddConnectorObstacle(nil, model.ConnectorObstacle{ID: "C1", PreserveKey: "F1", BoltDiameter: 8}); err == nil {
		t.Fatal("expected error for nil study")
	}
	if err := model.AddConnectorObstacle(st, model.ConnectorObstacle{ID: "", PreserveKey: "F1", BoltDiameter: 8}); err == nil {
		t.Fatal("expected error for empty ID")
	}
	if err := model.AddConnectorObstacle(st, model.ConnectorObstacle{ID: "C1", PreserveKey: "F1", BoltDiameter: 0}); err == nil {
		t.Fatal("expected error for non-positive bolt diameter")
	}
	if err := model.AddConnectorObstacle(st, model.ConnectorObstacle{
		ID: "BOLT_M8", Name: "M8 Socket Head", PreserveKey: "B1:F1", BoltDiameter: 8, HeadClearance: 14, ToolClearance: 25,
	}); err != nil {
		t.Fatalf("AddConnectorObstacle failed: %v", err)
	}
	if len(st.DesignSpace.ConnectorObstacles) != 1 {
		t.Fatalf("expected 1 connector obstacle, got %d", len(st.DesignSpace.ConnectorObstacles))
	}
}
