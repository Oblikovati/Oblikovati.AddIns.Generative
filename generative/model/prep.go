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

// AssignBodyRole assigns or updates a CAD body's role in the study without
// mutating host CAD geometry. Assigning RoleUnassigned removes the body.
//
//	err := study.AssignBodyRole("BODY_1", "MountBoss", model.RolePreserve)
func (st *Study) AssignBodyRole(bodyID, name string, role BodyRole) error {
	if bodyID == "" {
		return fmt.Errorf("model: AssignBodyRole got empty bodyID (expected non-empty CAD body key)")
	}
	if !isValidRole(role) {
		return fmt.Errorf("model: unknown body role %q (expected unassigned|preserve|obstacle|startingShape|fluidPath)", role)
	}
	if role == RoleUnassigned {
		st.DesignSpace.removeBody(bodyID)
		return nil
	}
	st.DesignSpace.upsertBody(bodyID, name, role)
	return nil
}

// SetObstacleOffset updates the non-negative keep-out clearance (mm) on an
// assigned Obstacle body.
//
//	err := study.SetObstacleOffset("BODY_2", 3.5)
func (st *Study) SetObstacleOffset(bodyID string, offsetMM float64) error {
	if offsetMM < 0 || math.IsNaN(offsetMM) || math.IsInf(offsetMM, 0) {
		return fmt.Errorf("model: invalid obstacle offset %v mm (expected finite value >= 0)", offsetMM)
	}
	for i := range st.DesignSpace.Bodies {
		b := &st.DesignSpace.Bodies[i]
		if b.BodyID != bodyID {
			continue
		}
		if b.Role != RoleObstacle {
			return fmt.Errorf("model: body %q has role %s (expected obstacle)", bodyID, b.Role)
		}
		b.ObstacleOffset = offsetMM
		return nil
	}
	return fmt.Errorf("model: body %q is not assigned in study %q", bodyID, st.ID)
}

// AddSymmetryPlane registers a normalized planar mirror or cyclic symmetry
// constraint on the study. Up to three mutually orthogonal planar planes are allowed.
//
//	err := study.AddSymmetryPlane(model.SymmetryPlane{ID: "SYM_X", Name: "YZ"}, types.Vector{X: 1})
func (st *Study) AddSymmetryPlane(plane SymmetryPlane, rawNormal types.Vector) error {
	if plane.ID == "" {
		return fmt.Errorf("model: AddSymmetryPlane got empty ID in study %q (expected non-empty plane ID)", st.ID)
	}
	unit, err := types.NewUnitVector(rawNormal.X, rawNormal.Y, rawNormal.Z)
	if err != nil {
		return fmt.Errorf("model: invalid symmetry normal %+v: %w", rawNormal, err)
	}
	plane.Normal = unit
	if plane.Kind == SymmetryCyclic {
		return st.DesignSpace.addCyclicSymmetry(plane)
	}
	return st.DesignSpace.addPlanarSymmetry(plane)
}

// RemoveSymmetryPlane removes a symmetry plane by ID, returning true if found.
//
//	removed := study.RemoveSymmetryPlane("SYM_X")
func (st *Study) RemoveSymmetryPlane(planeID string) bool {
	for i, p := range st.DesignSpace.SymmetryPlanes {
		if p.ID == planeID {
			st.DesignSpace.SymmetryPlanes = slices.Delete(st.DesignSpace.SymmetryPlanes, i, i+1)
			return true
		}
	}
	return false
}

func (ds *DesignSpace) addPlanarSymmetry(plane SymmetryPlane) error {
	if countPlanarPlanes(ds.SymmetryPlanes) >= MaxSymmetryPlanes {
		return fmt.Errorf("model: study already has %d planar symmetry planes (max %d)", MaxSymmetryPlanes, MaxSymmetryPlanes)
	}
	if err := checkOrthogonal(ds.SymmetryPlanes, plane.Normal); err != nil {
		return err
	}
	plane.Kind = SymmetryPlanar
	ds.SymmetryPlanes = append(ds.SymmetryPlanes, plane)
	return nil
}

func (ds *DesignSpace) addCyclicSymmetry(plane SymmetryPlane) error {
	if plane.CyclicOrder < 2 {
		return fmt.Errorf("model: cyclic symmetry order %d must be >= 2", plane.CyclicOrder)
	}
	ds.SymmetryPlanes = append(ds.SymmetryPlanes, plane)
	return nil
}

func (ds *DesignSpace) removeBody(bodyID string) {
	for i, b := range ds.Bodies {
		if b.BodyID == bodyID {
			ds.Bodies = slices.Delete(ds.Bodies, i, i+1)
			return
		}
	}
}

func (ds *DesignSpace) upsertBody(bodyID, name string, role BodyRole) {
	for i := range ds.Bodies {
		if ds.Bodies[i].BodyID == bodyID {
			ds.Bodies[i].Name = name
			ds.Bodies[i].Role = role
			if role != RoleObstacle {
				ds.Bodies[i].ObstacleOffset = 0
			}
			return
		}
	}
	ds.Bodies = append(ds.Bodies, BodyAssignment{BodyID: bodyID, Name: name, Role: role})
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

func checkOrthogonal(existing []SymmetryPlane, unit types.UnitVector) error {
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
