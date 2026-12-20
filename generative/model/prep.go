// SPDX-License-Identifier: Apache-2.0

package model

import (
	"fmt"
	"math"
	"slices"
)

const (
	// MaxSymmetryPlanes limits mirror symmetry to three mutually orthogonal planes.
	MaxSymmetryPlanes = 3
	// orthoDotTol is the maximum allowed |n1 . n2| for orthogonal symmetry planes.
	orthoDotTol = 1e-3
	// zeroNormTol rejects degenerate symmetry plane normals.
	zeroNormTol = 1e-9
)

// RoleStyle describes the Fusion-standard semantic viewport appearance for a BodyRole.
type RoleStyle struct {
	HexColor string
	Opacity  float32
	Label    string
}

// StyleForRole returns the semantic color and opacity for a generative BodyRole.
//
//	style := model.StyleForRole(model.RolePreserve)
func StyleForRole(role BodyRole) RoleStyle {
	switch role {
	case RolePreserve:
		return RoleStyle{HexColor: "#22C55E", Opacity: 1.0, Label: "Preserve Geometry"}
	case RoleObstacle:
		return RoleStyle{HexColor: "#EF4444", Opacity: 0.7, Label: "Obstacle Geometry"}
	case RoleStartingShape:
		return RoleStyle{HexColor: "#FACC15", Opacity: 0.6, Label: "Starting Shape"}
	case RoleFluidPath:
		return RoleStyle{HexColor: "#3B82F6", Opacity: 0.65, Label: "Fluid Path"}
	default:
		return RoleStyle{HexColor: "#94A3B8", Opacity: 0.4, Label: "Unassigned"}
	}
}

// AssignBodyRole assigns or updates a CAD body's role in a study without
// mutating host CAD geometry. Assigning RoleUnassigned removes the body.
//
//	err := model.AssignBodyRole(study, "BODY_1", "MountBoss", model.RolePreserve)
func AssignBodyRole(study *Study, bodyID, name string, role BodyRole) error {
	if study == nil {
		return fmt.Errorf("model: nil study (expected non-nil *Study)")
	}
	if bodyID == "" {
		return fmt.Errorf("model: empty bodyID (expected non-empty CAD body key)")
	}
	if !isValidRole(role) {
		return fmt.Errorf("model: unknown body role %q", role)
	}
	if role == RoleUnassigned {
		removeBodyAssignment(study, bodyID)
		return nil
	}
	upsertBodyAssignment(study, bodyID, name, role)
	return nil
}

// SetObstacleOffset updates the non-negative keep-out clearance (mm) on an
// assigned Obstacle body.
//
//	err := model.SetObstacleOffset(study, "BODY_2", 3.5)
func SetObstacleOffset(study *Study, bodyID string, offsetMM float64) error {
	if study == nil {
		return fmt.Errorf("model: nil study (expected non-nil *Study)")
	}
	if offsetMM < 0 || math.IsNaN(offsetMM) || math.IsInf(offsetMM, 0) {
		return fmt.Errorf("model: invalid obstacle offset %v mm (expected finite value >= 0)", offsetMM)
	}
	for i := range study.DesignSpace.Bodies {
		b := &study.DesignSpace.Bodies[i]
		if b.BodyID != bodyID {
			continue
		}
		if b.Role != RoleObstacle {
			return fmt.Errorf("model: body %q has role %s (expected obstacle)", bodyID, b.Role)
		}
		b.ObstacleOffset = offsetMM
		return nil
	}
	return fmt.Errorf("model: body %q is not assigned in study %q", bodyID, study.ID)
}

// AddSymmetryPlane registers a normalized planar symmetry constraint on the study.
// Up to three mutually orthogonal symmetry planes are permitted.
//
//	err := model.AddSymmetryPlane(study, model.SymmetryPlane{ID: "SYM_X", Name: "YZ Plane", Normal: model.Vec3{X: 1}})
func AddSymmetryPlane(study *Study, plane SymmetryPlane) error {
	if study == nil {
		return fmt.Errorf("model: nil study (expected non-nil *Study)")
	}
	if plane.ID == "" {
		return fmt.Errorf("model: symmetry plane ID must not be empty")
	}
	if len(study.DesignSpace.SymmetryPlanes) >= MaxSymmetryPlanes {
		return fmt.Errorf("model: study already has %d symmetry planes (max %d)", len(study.DesignSpace.SymmetryPlanes), MaxSymmetryPlanes)
	}
	unit, err := normalizeVec3(plane.Normal)
	if err != nil {
		return err
	}
	if err := checkOrthogonal(study.DesignSpace.SymmetryPlanes, unit); err != nil {
		return err
	}
	plane.Normal = unit
	study.DesignSpace.SymmetryPlanes = append(study.DesignSpace.SymmetryPlanes, plane)
	return nil
}

// RemoveSymmetryPlane removes a symmetry plane by ID, returning true if found.
//
//	removed := model.RemoveSymmetryPlane(study, "SYM_X")
func RemoveSymmetryPlane(study *Study, planeID string) bool {
	if study == nil {
		return false
	}
	for i, p := range study.DesignSpace.SymmetryPlanes {
		if p.ID == planeID {
			study.DesignSpace.SymmetryPlanes = slices.Delete(study.DesignSpace.SymmetryPlanes, i, i+1)
			return true
		}
	}
	return false
}

// AddConnectorObstacle records a procedural fastener clearance obstacle linked
// to a Preserve geometry face key.
//
//	err := model.AddConnectorObstacle(study, model.ConnectorObstacle{ID: "BOLT_1", PreserveKey: "B1:F1", BoltDiameter: 8})
func AddConnectorObstacle(study *Study, obs ConnectorObstacle) error {
	if study == nil {
		return fmt.Errorf("model: nil study (expected non-nil *Study)")
	}
	if obs.ID == "" || obs.PreserveKey == "" {
		return fmt.Errorf("model: connector obstacle requires non-empty ID and PreserveKey")
	}
	if obs.BoltDiameter <= 0 || obs.HeadClearance < 0 || obs.ToolClearance < 0 {
		return fmt.Errorf(
			"model: invalid connector dimensions (bolt=%v head=%v tool=%v; expected bolt>0, clearances>=0)",
			obs.BoltDiameter, obs.HeadClearance, obs.ToolClearance,
		)
	}
	study.DesignSpace.ConnectorObstacles = append(study.DesignSpace.ConnectorObstacles, obs)
	return nil
}

func isValidRole(r BodyRole) bool {
	switch r {
	case RoleUnassigned, RolePreserve, RoleObstacle, RoleStartingShape, RoleFluidPath:
		return true
	default:
		return false
	}
}

func removeBodyAssignment(study *Study, bodyID string) {
	for i, b := range study.DesignSpace.Bodies {
		if b.BodyID == bodyID {
			study.DesignSpace.Bodies = slices.Delete(study.DesignSpace.Bodies, i, i+1)
			return
		}
	}
}

func upsertBodyAssignment(study *Study, bodyID, name string, role BodyRole) {
	for i := range study.DesignSpace.Bodies {
		if study.DesignSpace.Bodies[i].BodyID == bodyID {
			study.DesignSpace.Bodies[i].Name = name
			study.DesignSpace.Bodies[i].Role = role
			if role != RoleObstacle {
				study.DesignSpace.Bodies[i].ObstacleOffset = 0
			}
			return
		}
	}
	study.DesignSpace.Bodies = append(study.DesignSpace.Bodies, BodyAssignment{
		BodyID: bodyID,
		Name:   name,
		Role:   role,
	})
}

func normalizeVec3(v Vec3) (Vec3, error) {
	norm := math.Sqrt(v.X*v.X + v.Y*v.Y + v.Z*v.Z)
	if norm <= zeroNormTol || math.IsNaN(norm) || math.IsInf(norm, 0) {
		return Vec3{}, fmt.Errorf("model: degenerate symmetry plane normal %+v (expected non-zero vector)", v)
	}
	return Vec3{X: v.X / norm, Y: v.Y / norm, Z: v.Z / norm}, nil
}

func checkOrthogonal(existing []SymmetryPlane, unit Vec3) error {
	for _, p := range existing {
		dot := math.Abs(p.Normal.X*unit.X + p.Normal.Y*unit.Y + p.Normal.Z*unit.Z)
		if dot > orthoDotTol {
			return fmt.Errorf("model: symmetry plane is not orthogonal to %q (|dot|=%.4f > %.4f)", p.ID, dot, orthoDotTol)
		}
	}
	return nil
}
