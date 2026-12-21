// SPDX-License-Identifier: Apache-2.0

package model

import (
	"fmt"
	"math"
	"slices"

	"oblikovati.org/api/types"
)

const (
	// MaxSymmetryPlanes limits mirror symmetry to three mutually orthogonal planes.
	MaxSymmetryPlanes = 3
	orthoDotTol       = 1e-3
	zeroNormTol       = 1e-9
)

// RoleStyle describes the theme-aware semantic viewport appearance for a BodyRole (#5).
type RoleStyle struct {
	Token   types.ThemeToken
	RGBA    []float32
	Opacity float32
	Label   string
}

// StyleForRole returns the theme token and translucent RGBA overlay for a BodyRole.
// Preserve Geometry uses translucent green (Opacity 0.45) so underlying CAD faces remain visible.
//
//	style := model.StyleForRole(model.RolePreserve)
func StyleForRole(role BodyRole) RoleStyle {
	switch role {
	case RolePreserve:
		return RoleStyle{Token: types.TokenChromeAccent, RGBA: []float32{0.13, 0.77, 0.37, 0.45}, Opacity: 0.45, Label: "Preserve Geometry"}
	case RoleObstacle:
		return RoleStyle{Token: types.TokenChromeDanger, RGBA: []float32{0.94, 0.27, 0.27, 0.50}, Opacity: 0.50, Label: "Obstacle Geometry"}
	case RoleStartingShape:
		return RoleStyle{Token: types.TokenDimensionSketch, RGBA: []float32{0.98, 0.80, 0.08, 0.40}, Opacity: 0.40, Label: "Starting Shape"}
	case RoleFluidPath:
		return RoleStyle{Token: types.TokenSketchSelected, RGBA: []float32{0.23, 0.51, 0.96, 0.45}, Opacity: 0.45, Label: "Fluid Path"}
	default:
		return RoleStyle{Token: types.TokenChromeTextDisabled, RGBA: []float32{0.58, 0.64, 0.72, 0.30}, Opacity: 0.30, Label: "Unassigned"}
	}
}

// AssignBodyRole assigns or updates a CAD body's role in a study without
// mutating host CAD geometry. Assigning RoleUnassigned removes the body.
//
//	err := model.AssignBodyRole(study, "BODY_1", "MountBoss", model.RolePreserve)
func AssignBodyRole(study *Study, bodyID, name string, role BodyRole) error {
	if study == nil || bodyID == "" {
		return fmt.Errorf("model: AssignBodyRole requires non-nil study and non-empty bodyID (got bodyID=%q)", bodyID)
	}
	if !isValidRole(role) {
		return fmt.Errorf("model: unknown body role %q (expected unassigned|preserve|obstacle|startingShape|fluidPath)", role)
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
	return applyObstacleOffset(study, bodyID, offsetMM)
}

func applyObstacleOffset(study *Study, bodyID string, offsetMM float64) error {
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

// AddSymmetryPlane registers a normalized planar mirror or cyclic symmetry
// constraint on the study. Up to three mutually orthogonal planar planes are allowed.
//
//	err := model.AddSymmetryPlane(study, model.SymmetryPlane{ID: "SYM_X", Name: "YZ", Normal: model.Vec3{X: 1}})
func AddSymmetryPlane(study *Study, plane SymmetryPlane) error {
	if study == nil || plane.ID == "" {
		return fmt.Errorf("model: AddSymmetryPlane requires non-nil study and non-empty plane ID")
	}
	if plane.Kind == SymmetryCyclic {
		return addCyclicSymmetry(study, plane)
	}
	return addPlanarSymmetry(study, plane)
}

func addPlanarSymmetry(study *Study, plane SymmetryPlane) error {
	if countPlanarPlanes(study.DesignSpace.SymmetryPlanes) >= MaxSymmetryPlanes {
		return fmt.Errorf("model: study already has %d planar symmetry planes (max %d)", MaxSymmetryPlanes, MaxSymmetryPlanes)
	}
	unit, err := normalizeVec3(plane.Normal)
	if err != nil {
		return err
	}
	if err := checkOrthogonal(study.DesignSpace.SymmetryPlanes, unit); err != nil {
		return err
	}
	plane.Kind = SymmetryPlanar
	plane.Normal = unit
	study.DesignSpace.SymmetryPlanes = append(study.DesignSpace.SymmetryPlanes, plane)
	return nil
}

func addCyclicSymmetry(study *Study, plane SymmetryPlane) error {
	if plane.CyclicOrder < 2 {
		return fmt.Errorf("model: cyclic symmetry order %d must be >= 2", plane.CyclicOrder)
	}
	unit, err := normalizeVec3(plane.Normal)
	if err != nil {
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

func countPlanarPlanes(planes []SymmetryPlane) int {
	n := 0
	for _, p := range planes {
		if p.Kind != SymmetryCyclic {
			n++
		}
	}
	return n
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
	study.DesignSpace.Bodies = append(study.DesignSpace.Bodies, BodyAssignment{BodyID: bodyID, Name: name, Role: role})
}

func normalizeVec3(v Vec3) (Vec3, error) {
	norm := math.Sqrt(v.X*v.X + v.Y*v.Y + v.Z*v.Z)
	if norm <= zeroNormTol || math.IsNaN(norm) || math.IsInf(norm, 0) {
		return Vec3{}, fmt.Errorf("model: degenerate symmetry axis/normal %+v (expected non-zero vector)", v)
	}
	return Vec3{X: v.X / norm, Y: v.Y / norm, Z: v.Z / norm}, nil
}

func checkOrthogonal(existing []SymmetryPlane, unit Vec3) error {
	for _, p := range existing {
		if p.Kind == SymmetryCyclic {
			continue
		}
		dot := math.Abs(p.Normal.X*unit.X + p.Normal.Y*unit.Y + p.Normal.Z*unit.Z)
		if dot > orthoDotTol {
			return fmt.Errorf("model: symmetry plane is not orthogonal to %q (|dot|=%.4f > %.4f)", p.ID, dot, orthoDotTol)
		}
	}
	return nil
}
