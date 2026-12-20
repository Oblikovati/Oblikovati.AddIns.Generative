// SPDX-License-Identifier: Apache-2.0

// Package model defines the Generative Design multi-study domain model,
// non-destructive Study Model Prep assignments, Pre-Check diagnostics, and
// .opd document attribute persistence (Issues #4 and #5).
package model

import (
	"errors"
	"fmt"
)

// SchemaVersion is the persisted StudySet JSON schema version stored in .opd attributes.
const SchemaVersion = 1

// BodyRole classifies how a CAD body participates in a generative study.
type BodyRole string

const (
	// RoleUnassigned marks a body excluded from the generative domain.
	RoleUnassigned BodyRole = "unassigned"
	// RolePreserve marks a body that must remain solid in every outcome (green).
	RolePreserve BodyRole = "preserve"
	// RoleObstacle marks a keep-out void volume where material cannot grow (red).
	RoleObstacle BodyRole = "obstacle"
	// RoleStartingShape marks an optional initial material seed volume (yellow).
	RoleStartingShape BodyRole = "startingShape"
	// RoleFluidPath marks a fluid-domain body for coupled CFD studies (blue).
	RoleFluidPath BodyRole = "fluidPath"
)

// ObjectiveGoal selects the primary structural optimization objective.
type ObjectiveGoal string

const (
	// GoalMinimizeMass minimizes mass subject to stress, displacement, and stability limits.
	GoalMinimizeMass ObjectiveGoal = "minimizeMass"
	// GoalMaximizeStiffness minimizes compliance subject to a target mass budget.
	GoalMaximizeStiffness ObjectiveGoal = "maximizeStiffness"
)

// ConstraintKind enumerates the four structural support boundary conditions.
type ConstraintKind string

const (
	// ConstraintFixed locks all translational DOFs (u=v=w=0).
	ConstraintFixed ConstraintKind = "fixed"
	// ConstraintPin locks radial and axial DOFs on cylindrical faces.
	ConstraintPin ConstraintKind = "pin"
	// ConstraintFrictionless locks normal displacement (u . n = 0).
	ConstraintFrictionless ConstraintKind = "frictionless"
	// ConstraintRemote locks a remote point coupled via RBE2/RBE3.
	ConstraintRemote ConstraintKind = "remote"
)

// LoadKind enumerates the six structural load types.
type LoadKind string

const (
	// LoadForce applies a distributed nodal force vector (N).
	LoadForce LoadKind = "force"
	// LoadPressure applies a normal surface pressure (MPa).
	LoadPressure LoadKind = "pressure"
	// LoadMoment applies a torque vector about a face centroid (N*mm).
	LoadMoment LoadKind = "moment"
	// LoadBearing applies a cosine-distributed bearing force on a cylinder (N).
	LoadBearing LoadKind = "bearing"
	// LoadGravity applies a volumetric body acceleration (mm/s^2).
	LoadGravity LoadKind = "gravity"
	// LoadRemoteForce applies a force at an offset point coupled to a face (N).
	LoadRemoteForce LoadKind = "remoteForce"
)

// ManufacturingMethod enumerates supported local GPU manufacturing filters.
type ManufacturingMethod string

const (
	// MethodUnrestricted applies no directional manufacturing restriction.
	MethodUnrestricted ManufacturingMethod = "unrestricted"
	// MethodAdditive enforces overhang angle and minimum wall thickness limits.
	MethodAdditive ManufacturingMethod = "additive"
	// MethodMilling enforces 2.5-axis, 3-axis, or 5-axis tool accessibility.
	MethodMilling ManufacturingMethod = "milling"
	// MethodTwoAxisCut enforces constant-section through-extrusion along one axis.
	MethodTwoAxisCut ManufacturingMethod = "twoAxisCut"
	// MethodDieCasting enforces opposing parting-plane draft cones.
	MethodDieCasting ManufacturingMethod = "dieCasting"
)

// Vec3 represents a 3D Cartesian vector in model units (mm) or unit direction.
type Vec3 struct {
	X float64 `json:"x"`
	Y float64 `json:"y"`
	Z float64 `json:"z"`
}

// BodyAssignment binds a CAD body reference key to a generative role.
type BodyAssignment struct {
	BodyID         string   `json:"bodyId"`
	Name           string   `json:"name"`
	Role           BodyRole `json:"role"`
	ObstacleOffset float64  `json:"obstacleOffsetMm,omitempty"`
}

// SymmetryPlane defines one planar mirror symmetry constraint in the design space.
type SymmetryPlane struct {
	ID     string `json:"id"`
	Name   string `json:"name"`
	Origin Vec3   `json:"origin"`
	Normal Vec3   `json:"normal"`
}

// ConnectorObstacle records a procedural fastener clearance obstacle linked to a Preserve face.
type ConnectorObstacle struct {
	ID            string  `json:"id"`
	Name          string  `json:"name"`
	PreserveKey   string  `json:"preserveKey"`
	BoltDiameter  float64 `json:"boltDiameterMm"`
	HeadClearance float64 `json:"headClearanceMm"`
	ToolClearance float64 `json:"toolClearanceMm"`
}

// DesignSpace groups Preserve, Obstacle, Starting Shape, Fluid Path, and Symmetry inputs.
type DesignSpace struct {
	Bodies             []BodyAssignment    `json:"bodies"`
	SymmetryPlanes     []SymmetryPlane     `json:"symmetryPlanes,omitempty"`
	ConnectorObstacles []ConnectorObstacle `json:"connectorObstacles,omitempty"`
}

// StructuralConstraint binds a displacement boundary condition to a Preserve face key.
type StructuralConstraint struct {
	ID      string         `json:"id"`
	Name    string         `json:"name"`
	Kind    ConstraintKind `json:"kind"`
	FaceKey string         `json:"faceKey"`
}

// StructuralLoad binds a mechanical load to a Preserve face key or global body.
type StructuralLoad struct {
	ID        string   `json:"id"`
	Name      string   `json:"name"`
	Kind      LoadKind `json:"kind"`
	FaceKey   string   `json:"faceKey,omitempty"`
	Magnitude float64  `json:"magnitude"`
	Direction Vec3     `json:"direction"`
}

// LoadCase pairs structural constraints and loads evaluated together in FEA.
type LoadCase struct {
	ID          string                 `json:"id"`
	Name        string                 `json:"name"`
	Constraints []StructuralConstraint `json:"constraints"`
	Loads       []StructuralLoad       `json:"loads"`
}

// Objective defines the optimization target and active engineering limits.
type Objective struct {
	Goal              ObjectiveGoal `json:"goal"`
	SafetyFactor      float64       `json:"safetyFactor"`
	TargetMassKg      float64       `json:"targetMassKg,omitempty"`
	MaxDisplacementMM float64       `json:"maxDisplacementMm,omitempty"`
	MinModalHz        float64       `json:"minModalHz,omitempty"`
	MinBucklingFactor float64       `json:"minBucklingFactor,omitempty"`
}

// ManufacturingSpec configures one manufacturing method in the study matrix.
type ManufacturingSpec struct {
	Method          ManufacturingMethod `json:"method"`
	Enabled         bool                `json:"enabled"`
	OverhangDeg     float64             `json:"overhangDeg,omitempty"`
	MinThicknessMM  float64             `json:"minThicknessMm,omitempty"`
	ToolDiameterMM  float64             `json:"toolDiameterMm,omitempty"`
	DraftAngleDeg   float64             `json:"draftAngleDeg,omitempty"`
	SetupDirections []Vec3              `json:"setupDirections,omitempty"`
}

// MaterialCandidate describes one candidate engineering material for Pareto exploration.
type MaterialCandidate struct {
	ID           string  `json:"id"`
	Name         string  `json:"name"`
	YoungsMPa    float64 `json:"youngsMPa"`
	Poisson      float64 `json:"poisson"`
	DensityKgM3  float64 `json:"densityKgM3"`
	YieldMPa     float64 `json:"yieldMPa"`
	CostPerKgUSD float64 `json:"costPerKgUsd,omitempty"`
}

// Study represents one complete Generative Design study configuration.
type Study struct {
	ID            string              `json:"id"`
	Name          string              `json:"name"`
	DesignSpace   DesignSpace         `json:"designSpace"`
	LoadCases     []LoadCase          `json:"loadCases"`
	Objective     Objective           `json:"objective"`
	Manufacturing []ManufacturingSpec `json:"manufacturing"`
	Materials     []MaterialCandidate `json:"materials"`
}

// StudySet holds all Generative Design studies attached to one CAD document.
type StudySet struct {
	SchemaVersion int      `json:"schemaVersion"`
	ActiveStudyID string   `json:"activeStudyId"`
	Studies       []*Study `json:"studies"`
	NextSeq       int      `json:"nextSeq"`
}

// NewDefaultStudySet creates a StudySet initialized with one default structural study.
//
//	set := model.NewDefaultStudySet()
func NewDefaultStudySet() *StudySet {
	study := NewStudy("STUDY_1", "Study 1 — Structural")
	return &StudySet{
		SchemaVersion: SchemaVersion,
		ActiveStudyID: study.ID,
		Studies:       []*Study{study},
		NextSeq:       1,
	}
}

// NewStudy creates a Study seeded with sensible defaults (Safety Factor 2.0,
// Unrestricted manufacturing, and 6061-T6 Aluminum).
//
//	s := model.NewStudy("STUDY_2", "Lightweight Bracket")
func NewStudy(id, name string) *Study {
	return &Study{
		ID:   id,
		Name: name,
		LoadCases: []LoadCase{{
			ID:   "LC_1",
			Name: "Load Case 1",
		}},
		Objective: Objective{
			Goal:         GoalMinimizeMass,
			SafetyFactor: 2.0,
		},
		Manufacturing: []ManufacturingSpec{{
			Method:  MethodUnrestricted,
			Enabled: true,
		}},
		Materials: []MaterialCandidate{{
			ID:           "AL_6061_T6",
			Name:         "Aluminum 6061-T6",
			YoungsMPa:    68900,
			Poisson:      0.33,
			DensityKgM3:  2700,
			YieldMPa:     276,
			CostPerKgUSD: 6.5,
		}},
	}
}

// ActiveStudy returns the currently selected study, or nil if the set is empty.
func (s *StudySet) ActiveStudy() *Study {
	for _, st := range s.Studies {
		if st.ID == s.ActiveStudyID {
			return st
		}
	}
	if len(s.Studies) > 0 {
		return s.Studies[0]
	}
	return nil
}

// AddStudy appends a new default study to the set and marks it active.
func (s *StudySet) AddStudy(name string) *Study {
	s.NextSeq++
	id := fmt.Sprintf("STUDY_%d", s.NextSeq)
	if name == "" {
		name = fmt.Sprintf("Study %d — Structural", s.NextSeq)
	}
	st := NewStudy(id, name)
	s.Studies = append(s.Studies, st)
	s.ActiveStudyID = st.ID
	return st
}

// CloneActiveStudy deep-copies the active study under a new ID and makes it active.
func (s *StudySet) CloneActiveStudy() (*Study, error) {
	src := s.ActiveStudy()
	if src == nil {
		return nil, errors.New("model: cannot clone study from empty StudySet")
	}
	s.NextSeq++
	clone := cloneStudy(src, fmt.Sprintf("STUDY_%d", s.NextSeq), src.Name+" (Copy)")
	s.Studies = append(s.Studies, clone)
	s.ActiveStudyID = clone.ID
	return clone, nil
}

func cloneStudy(src *Study, newID, newName string) *Study {
	out := *src
	out.ID = newID
	out.Name = newName
	out.DesignSpace.Bodies = append([]BodyAssignment(nil), src.DesignSpace.Bodies...)
	out.DesignSpace.SymmetryPlanes = append([]SymmetryPlane(nil), src.DesignSpace.SymmetryPlanes...)
	out.DesignSpace.ConnectorObstacles = append([]ConnectorObstacle(nil), src.DesignSpace.ConnectorObstacles...)
	out.Manufacturing = append([]ManufacturingSpec(nil), src.Manufacturing...)
	out.Materials = append([]MaterialCandidate(nil), src.Materials...)
	out.LoadCases = cloneLoadCases(src.LoadCases)
	return &out
}

func cloneLoadCases(cases []LoadCase) []LoadCase {
	out := make([]LoadCase, len(cases))
	for i, lc := range cases {
		lc.Constraints = append([]StructuralConstraint(nil), lc.Constraints...)
		lc.Loads = append([]StructuralLoad(nil), lc.Loads...)
		out[i] = lc
	}
	return out
}
