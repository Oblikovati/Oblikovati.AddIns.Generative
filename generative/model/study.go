// SPDX-License-Identifier: Apache-2.0

// Package model defines the Generative Design multi-study domain model,
// non-destructive Study Model Prep assignments, Pre-Check diagnostics, and
// .opd document attribute persistence (Issues #4 and #5).
package model

import (
	"errors"
	"fmt"
	"math"
	"slices"

	"oblikovati.org/api/types"
)

// SchemaVersion is the persisted StudySet JSON schema version stored in .opd attributes.
const SchemaVersion = 1

// BodyRole classifies how a CAD body participates in a generative study.
type BodyRole string

const (
	// RoleUnassigned marks a body excluded from the generative domain.
	RoleUnassigned BodyRole = "unassigned"
	// RolePreserve marks a body that must remain solid in every outcome.
	RolePreserve BodyRole = "preserve"
	// RoleObstacle marks a keep-out void volume where material cannot grow.
	RoleObstacle BodyRole = "obstacle"
	// RoleStartingShape marks an optional initial material seed volume.
	RoleStartingShape BodyRole = "startingShape"
	// RoleFluidPath marks a fluid-domain body for coupled CFD studies.
	RoleFluidPath BodyRole = "fluidPath"
)

// SynthesisResolution selects the voxel discretization fidelity for a study.
type SynthesisResolution string

const (
	// ResolutionCoarse uses 4.0 mm nominal voxel pitch (fast exploration).
	ResolutionCoarse SynthesisResolution = "coarse"
	// ResolutionMedium uses 2.0 mm nominal voxel pitch (balanced default).
	ResolutionMedium SynthesisResolution = "medium"
	// ResolutionFine uses 1.0 mm nominal voxel pitch (high-detail production).
	ResolutionFine SynthesisResolution = "fine"
)

// VoxelPitchMM returns the nominal voxel pitch in millimeters for r.
//
//	dx := model.ResolutionMedium.VoxelPitchMM()
func (r SynthesisResolution) VoxelPitchMM() float64 {
	switch r {
	case ResolutionCoarse:
		return 4.0
	case ResolutionFine:
		return 1.0
	default:
		return 2.0
	}
}

// ObjectiveGoal selects the primary structural optimization objective.
type ObjectiveGoal string

const (
	// GoalMinimizeMass minimizes mass subject to stress, displacement, and stability limits.
	GoalMinimizeMass ObjectiveGoal = "minimizeMass"
	// GoalMaximizeStiffness minimizes compliance subject to a target mass budget.
	GoalMaximizeStiffness ObjectiveGoal = "maximizeStiffness"
)

// ObjectiveField identifies one editable scalar field on Objective.
type ObjectiveField string

const (
	// FieldSafetyFactor addresses Objective.SafetyFactor.
	FieldSafetyFactor ObjectiveField = "safetyFactor"
	// FieldTargetMass addresses Objective.TargetMassKg.
	FieldTargetMass ObjectiveField = "targetMassKg"
	// FieldMaxDisplacement addresses Objective.MaxDisplacementMM.
	FieldMaxDisplacement ObjectiveField = "maxDisplacementMm"
	// FieldMinModalHz addresses Objective.MinModalHz.
	FieldMinModalHz ObjectiveField = "minModalHz"
	// FieldMinBuckling addresses Objective.MinBucklingFactor.
	FieldMinBuckling ObjectiveField = "minBucklingFactor"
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

// SymmetryKind differentiates planar mirror symmetry from cyclic rotational symmetry.
type SymmetryKind string

const (
	// SymmetryPlanar mirrors geometry across an orthogonal work plane.
	SymmetryPlanar SymmetryKind = "planar"
	// SymmetryCyclic repeats geometry rotationally around a work axis.
	SymmetryCyclic SymmetryKind = "cyclic"
)

// BodyAssignment binds a CAD body reference key to a generative role.
type BodyAssignment struct {
	BodyID         string   `json:"bodyId"`
	Name           string   `json:"name"`
	Role           BodyRole `json:"role"`
	ObstacleOffset float64  `json:"obstacleOffsetMm,omitempty"`
	Stale          bool     `json:"stale,omitempty"`
}

// SymmetryPlane defines one planar mirror or cyclic rotational symmetry constraint.
type SymmetryPlane struct {
	ID          string           `json:"id"`
	Name        string           `json:"name"`
	Kind        SymmetryKind     `json:"kind,omitempty"`
	WorkPlaneID string           `json:"workPlaneId,omitempty"`
	Origin      types.Vector     `json:"origin"`
	Normal      types.UnitVector `json:"normal"`
	CyclicOrder int              `json:"cyclicOrder,omitempty"`
}

// DesignSpace groups Preserve, Obstacle, Starting Shape, Fluid Path, and Symmetry inputs.
type DesignSpace struct {
	Bodies         []BodyAssignment `json:"bodies"`
	SymmetryPlanes []SymmetryPlane  `json:"symmetryPlanes,omitempty"`
}

// StructuralConstraint binds a displacement boundary condition to a Preserve face key.
type StructuralConstraint struct {
	ID            string         `json:"id"`
	Name          string         `json:"name"`
	Kind          ConstraintKind `json:"kind"`
	BodyID        string         `json:"bodyId"`
	FaceKey       string         `json:"faceKey"`
	LockRadial    *bool          `json:"lockRadial,omitempty"`
	LockAxial     *bool          `json:"lockAxial,omitempty"`
	LockTangent   *bool          `json:"lockTangent,omitempty"`
	AxisOriginMM  types.Vector   `json:"axisOriginMm,omitempty"`
	AxisDir       types.Vector   `json:"axisDir,omitempty"`
	RemotePointMM types.Vector   `json:"remotePointMm,omitempty"`
	LockRotations *bool          `json:"lockRotations,omitempty"`
	Stale         bool           `json:"stale,omitempty"`
}

// PinLocks resolves the {Radial, Axial, Tangential} lock booleans on a Pin constraint,
// defaulting to Fusion's standard pin support (Radial=true, Axial=true, Tangential=false).
//
//	rad, ax, tan := c.PinLocks()
func (c StructuralConstraint) PinLocks() (radial, axial, tangential bool) {
	radial, axial = true, true
	if c.LockRadial != nil {
		radial = *c.LockRadial
	}
	if c.LockAxial != nil {
		axial = *c.LockAxial
	}
	if c.LockTangent != nil {
		tangential = *c.LockTangent
	}
	return radial, axial, tangential
}

// StructuralLoad binds a mechanical load to a Preserve face key or global body.
type StructuralLoad struct {
	ID            string       `json:"id"`
	Name          string       `json:"name"`
	Kind          LoadKind     `json:"kind"`
	BodyID        string       `json:"bodyId,omitempty"`
	FaceKey       string       `json:"faceKey,omitempty"`
	Magnitude     float64      `json:"magnitude"`
	Direction     types.Vector `json:"direction"`
	RemotePointMM types.Vector `json:"remotePointMm,omitempty"`
	Stale         bool         `json:"stale,omitempty"`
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
	SetupDirections []types.UnitVector  `json:"setupDirections,omitempty"`
	MillingAxes     int                 `json:"millingAxes,omitempty"` // 3 (default) or 5
}

// OrthotropicProps defines directional engineering constants (MPa) for AnisotropicElastic materials (#9).
type OrthotropicProps struct {
	ExMPa  float64 `json:"exMpa"`
	EyMPa  float64 `json:"eyMpa"`
	EzMPa  float64 `json:"ezMpa"`
	NuXY   float64 `json:"nuXy"`
	NuYZ   float64 `json:"nuYz"`
	NuXZ   float64 `json:"nuXz"`
	GxyMPa float64 `json:"gxyMpa"`
	GyzMPa float64 `json:"gyzMpa"`
	GxzMPa float64 `json:"gxzMpa"`
}

// MaterialCandidate describes one candidate engineering material for Pareto exploration.
type MaterialCandidate struct {
	ID           string            `json:"id"`
	Name         string            `json:"name"`
	YoungsMPa    float64           `json:"youngsMPa"`
	Poisson      float64           `json:"poisson"`
	DensityKgM3  float64           `json:"densityKgM3"`
	YieldMPa     float64           `json:"yieldMPa"`
	CostPerKgUSD float64           `json:"costPerKgUsd,omitempty"`
	Orthotropic  *OrthotropicProps `json:"orthotropic,omitempty"`
}

// Study represents one complete Generative Design study configuration.
type Study struct {
	ID            string              `json:"id"`
	Name          string              `json:"name"`
	Resolution    SynthesisResolution `json:"resolution,omitempty"`
	DesignSpace   DesignSpace         `json:"designSpace"`
	LoadCases     []LoadCase          `json:"loadCases"`
	Objective     Objective           `json:"objective"`
	Manufacturing []ManufacturingSpec `json:"manufacturing"`
	Materials     []MaterialCandidate `json:"materials"`
	CostRates     *CostRates          `json:"costRates,omitempty"` // nil = DefaultCostRates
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
// Medium synthesis resolution, Unrestricted manufacturing, and 6061-T6 Aluminum).
//
//	s := model.NewStudy("STUDY_2", "Lightweight Bracket")
func NewStudy(id, name string) *Study {
	return &Study{
		ID:            id,
		Name:          name,
		Resolution:    ResolutionMedium,
		LoadCases:     []LoadCase{{ID: "LC_1", Name: "Load Case 1"}},
		Objective:     Objective{Goal: GoalMinimizeMass, SafetyFactor: 2.0},
		Manufacturing: []ManufacturingSpec{{Method: MethodUnrestricted, Enabled: true}},
		Materials:     []MaterialCandidate{defaultAluminum6061()},
	}
}

func defaultAluminum6061() MaterialCandidate {
	return MaterialCandidate{
		ID: "AL_6061_T6", Name: "Aluminum 6061-T6",
		YoungsMPa: 68900, Poisson: 0.33, DensityKgM3: 2700, YieldMPa: 276, CostPerKgUSD: 6.5,
	}
}

// SetObjectiveField validates bounds and updates one scalar field on Study.Objective.
//
//	err := study.SetObjectiveField(model.FieldSafetyFactor, 2.5)
func (st *Study) SetObjectiveField(field ObjectiveField, val float64) error {
	if math.IsNaN(val) || math.IsInf(val, 0) {
		return fmt.Errorf("model: %s=%v is not finite (expected finite float64)", field, val)
	}
	if field == FieldSafetyFactor && val <= 0 {
		return fmt.Errorf("model: safetyFactor=%v must be > 0", val)
	}
	if val < 0 {
		return fmt.Errorf("model: %s=%v must be >= 0", field, val)
	}
	return assignObjectiveField(&st.Objective, field, val)
}

func assignObjectiveField(obj *Objective, field ObjectiveField, val float64) error {
	switch field {
	case FieldSafetyFactor:
		obj.SafetyFactor = val
	case FieldTargetMass:
		obj.TargetMassKg = val
	case FieldMaxDisplacement:
		obj.MaxDisplacementMM = val
	case FieldMinModalHz:
		obj.MinModalHz = val
	case FieldMinBuckling:
		obj.MinBucklingFactor = val
	default:
		return fmt.Errorf("model: unknown objective field %q (expected safetyFactor|targetMassKg|maxDisplacementMm|minModalHz|minBucklingFactor)", field)
	}
	return nil
}

// ActiveStudy returns the currently selected study, or nil if the set is empty.
//
//	active := set.ActiveStudy()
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
//
//	st := set.AddStudy("Bracket Rev 2")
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

// RenameStudy changes the display name of the study identified by id.
//
//	err := set.RenameStudy("STUDY_1", "Main Bracket")
func (s *StudySet) RenameStudy(id, newName string) error {
	if newName == "" {
		return fmt.Errorf("model: study name must not be empty (got %q)", newName)
	}
	for _, st := range s.Studies {
		if st.ID == id {
			st.Name = newName
			return nil
		}
	}
	return fmt.Errorf("model: study %q not found in StudySet (expected existing study ID)", id)
}

// DeleteStudy removes the study identified by id and selects another active study.
//
//	err := set.DeleteStudy("STUDY_2")
func (s *StudySet) DeleteStudy(id string) error {
	for i, st := range s.Studies {
		if st.ID != id {
			continue
		}
		s.Studies = slices.Delete(s.Studies, i, i+1)
		if s.ActiveStudyID == id {
			s.ActiveStudyID = firstStudyID(s.Studies)
		}
		return nil
	}
	return fmt.Errorf("model: study %q not found in StudySet (expected existing study ID)", id)
}

func firstStudyID(studies []*Study) string {
	if len(studies) == 0 {
		return ""
	}
	return studies[0].ID
}

// CloneActiveStudy deep-copies the active study under a new ID and makes it active.
//
//	copyStudy, err := set.CloneActiveStudy()
func (s *StudySet) CloneActiveStudy() (*Study, error) {
	src := s.ActiveStudy()
	if src == nil {
		return nil, errors.New("model: cannot clone study from empty StudySet (expected >= 1 study)")
	}
	s.NextSeq++
	clone := cloneStudy(src, fmt.Sprintf("STUDY_%d", s.NextSeq), src.Name+" (Copy)")
	s.Studies = append(s.Studies, clone)
	s.ActiveStudyID = clone.ID
	return clone, nil
}

// CloneLoadCase deep-copies one load case within the active study.
//
//	cloned, err := study.CloneLoadCase("LC_1")
func (st *Study) CloneLoadCase(loadCaseID string) (*LoadCase, error) {
	for _, lc := range st.LoadCases {
		if lc.ID != loadCaseID {
			continue
		}
		dup := LoadCase{
			ID:          fmt.Sprintf("LC_%d", len(st.LoadCases)+1),
			Name:        lc.Name + " (Copy)",
			Constraints: append([]StructuralConstraint(nil), lc.Constraints...),
			Loads:       append([]StructuralLoad(nil), lc.Loads...),
		}
		st.LoadCases = append(st.LoadCases, dup)
		return &st.LoadCases[len(st.LoadCases)-1], nil
	}
	return nil, fmt.Errorf("model: load case %q not found in study %q (expected existing load case ID)", loadCaseID, st.ID)
}

func cloneStudy(src *Study, newID, newName string) *Study {
	out := *src
	out.ID = newID
	out.Name = newName
	out.DesignSpace.Bodies = append([]BodyAssignment(nil), src.DesignSpace.Bodies...)
	out.DesignSpace.SymmetryPlanes = append([]SymmetryPlane(nil), src.DesignSpace.SymmetryPlanes...)
	out.Manufacturing = append([]ManufacturingSpec(nil), src.Manufacturing...)
	out.Materials = append([]MaterialCandidate(nil), src.Materials...)
	out.LoadCases = cloneLoadCases(src.LoadCases)
	if src.CostRates != nil {
		rates := *src.CostRates
		out.CostRates = &rates
	}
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
