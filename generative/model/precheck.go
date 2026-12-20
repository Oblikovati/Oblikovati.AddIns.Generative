// SPDX-License-Identifier: Apache-2.0

package model

import "fmt"

// Severity classifies a Pre-Check diagnostic finding.
type Severity string

const (
	// SeverityError blocks study generation until resolved.
	SeverityError Severity = "error"
	// SeverityWarning alerts the user to missing optional inputs or defaults.
	SeverityWarning Severity = "warning"
	// SeverityInfo reports non-blocking readiness notes.
	SeverityInfo Severity = "info"
)

// Diagnostic describes one actionable Pre-Check finding.
type Diagnostic struct {
	Severity    Severity `json:"severity"`
	Code        string   `json:"code"`
	EntityID    string   `json:"entityId,omitempty"`
	Message     string   `json:"message"`
	Remediation string   `json:"remediation"`
}

// PreCheckReport aggregates all diagnostics and overall readiness for a study.
type PreCheckReport struct {
	StudyID     string       `json:"studyId"`
	Ready       bool         `json:"ready"`
	ErrorCount  int          `json:"errorCount"`
	WarnCount   int          `json:"warnCount"`
	Diagnostics []Diagnostic `json:"diagnostics"`
}

// EvaluatePreCheck runs Fusion-class Pre-Check readiness validation on a Study.
// A study is Ready when ErrorCount == 0.
//
//	report := model.EvaluatePreCheck(study)
func EvaluatePreCheck(study *Study) PreCheckReport {
	if study == nil {
		return PreCheckReport{
			Ready:      false,
			ErrorCount: 1,
			Diagnostics: []Diagnostic{{
				Severity:    SeverityError,
				Code:        "STUDY_NIL",
				Message:     "No active Generative Design study is selected.",
				Remediation: "Create or select a study in the Study Browser.",
			}},
		}
	}
	var diags []Diagnostic
	diags = append(diags, checkDesignSpace(study.DesignSpace)...)
	diags = append(diags, checkLoadCases(study.LoadCases)...)
	diags = append(diags, checkObjective(study.Objective)...)
	diags = append(diags, checkMaterials(study.Materials)...)
	diags = append(diags, checkManufacturing(study.Manufacturing)...)
	return buildReport(study.ID, diags)
}

func buildReport(studyID string, diags []Diagnostic) PreCheckReport {
	rep := PreCheckReport{StudyID: studyID, Diagnostics: diags}
	for _, d := range diags {
		switch d.Severity {
		case SeverityError:
			rep.ErrorCount++
		case SeverityWarning:
			rep.WarnCount++
		}
	}
	rep.Ready = rep.ErrorCount == 0
	return rep
}

func checkDesignSpace(ds DesignSpace) []Diagnostic {
	var diags []Diagnostic
	preserves, obstacles, starts := countRoles(ds.Bodies, &diags)
	if preserves == 0 {
		diags = append(diags, Diagnostic{
			Severity:    SeverityError,
			Code:        "NO_PRESERVE_GEOMETRY",
			Message:     "Study has no Preserve Geometry assigned.",
			Remediation: "Assign at least one CAD body as Preserve Geometry.",
		})
	}
	if obstacles == 0 {
		diags = append(diags, Diagnostic{
			Severity:    SeverityWarning,
			Code:        "NO_OBSTACLE_GEOMETRY",
			Message:     "No Obstacle Geometry is assigned.",
			Remediation: "Assign keep-out Obstacle bodies if clearances are required.",
		})
	}
	if starts == 0 {
		diags = append(diags, Diagnostic{
			Severity:    SeverityInfo,
			Code:        "NO_STARTING_SHAPE",
			Message:     "No Starting Shape assigned; solver will use the bounding envelope.",
			Remediation: "Optionally assign a Starting Shape body to guide initial topology.",
		})
	}
	return diags
}

func countRoles(bodies []BodyAssignment, diags *[]Diagnostic) (preserves, obstacles, starts int) {
	seen := make(map[string]BodyRole, len(bodies))
	for _, b := range bodies {
		if prev, dup := seen[b.BodyID]; dup {
			*diags = append(*diags, Diagnostic{
				Severity:    SeverityError,
				Code:        "DUPLICATE_BODY_ROLE",
				EntityID:    b.BodyID,
				Message:     fmt.Sprintf("Body %q assigned to both %s and %s.", b.BodyID, prev, b.Role),
				Remediation: "Assign each CAD body to exactly one role.",
			})
		}
		seen[b.BodyID] = b.Role
		switch b.Role {
		case RolePreserve:
			preserves++
		case RoleObstacle:
			obstacles++
		case RoleStartingShape:
			starts++
		}
	}
	return preserves, obstacles, starts
}

func checkLoadCases(cases []LoadCase) []Diagnostic {
	if len(cases) == 0 {
		return []Diagnostic{{
			Severity:    SeverityError,
			Code:        "NO_LOAD_CASES",
			Message:     "Study has no structural Load Cases.",
			Remediation: "Add at least one Load Case with constraints and loads.",
		}}
	}
	var diags []Diagnostic
	for _, lc := range cases {
		if len(lc.Constraints) == 0 {
			diags = append(diags, Diagnostic{
				Severity:    SeverityError,
				Code:        "LOAD_CASE_UNCONSTRAINED",
				EntityID:    lc.ID,
				Message:     fmt.Sprintf("Load Case %q has no structural constraints (rigid-body modes).", lc.Name),
				Remediation: "Add a Fixed, Pin, Frictionless, or Remote constraint.",
			})
		}
		if len(lc.Loads) == 0 {
			diags = append(diags, Diagnostic{
				Severity:    SeverityError,
				Code:        "LOAD_CASE_NO_LOADS",
				EntityID:    lc.ID,
				Message:     fmt.Sprintf("Load Case %q has no applied loads.", lc.Name),
				Remediation: "Apply at least one Force, Pressure, Moment, Bearing, or Gravity load.",
			})
		}
	}
	return diags
}

func checkObjective(obj Objective) []Diagnostic {
	var diags []Diagnostic
	if obj.SafetyFactor <= 0 {
		diags = append(diags, Diagnostic{
			Severity:    SeverityError,
			Code:        "INVALID_SAFETY_FACTOR",
			Message:     fmt.Sprintf("Safety Factor must be > 0 (got %.3g).", obj.SafetyFactor),
			Remediation: "Set Safety Factor target to a positive value (recommended >= 1.5).",
		})
	}
	if obj.Goal == GoalMaximizeStiffness && obj.TargetMassKg <= 0 {
		diags = append(diags, Diagnostic{
			Severity:    SeverityError,
			Code:        "MISSING_TARGET_MASS",
			Message:     "Maximize Stiffness requires a positive target mass budget (kg).",
			Remediation: "Specify a target mass > 0 kg or switch objective to Minimize Mass.",
		})
	}
	if obj.MaxDisplacementMM < 0 || obj.MinModalHz < 0 || obj.MinBucklingFactor < 0 {
		diags = append(diags, Diagnostic{
			Severity:    SeverityError,
			Code:        "NEGATIVE_LIMIT",
			Message:     "Displacement, modal frequency, and buckling limits must be >= 0.",
			Remediation: "Enter non-negative values for all engineering limits.",
		})
	}
	return diags
}

func checkMaterials(mats []MaterialCandidate) []Diagnostic {
	if len(mats) == 0 {
		return []Diagnostic{{
			Severity:    SeverityError,
			Code:        "NO_MATERIALS",
			Message:     "Study has no candidate materials assigned.",
			Remediation: "Select at least one material from the material catalog.",
		}}
	}
	var diags []Diagnostic
	for _, m := range mats {
		if m.YoungsMPa <= 0 || m.DensityKgM3 <= 0 || m.YieldMPa <= 0 || m.Poisson <= 0 || m.Poisson >= 0.5 {
			diags = append(diags, Diagnostic{
				Severity:    SeverityError,
				Code:        "INVALID_MATERIAL_PROPS",
				EntityID:    m.ID,
				Message:     fmt.Sprintf("Material %q has invalid elastic or strength properties.", m.Name),
				Remediation: "Verify E > 0, density > 0, yield > 0, and 0 < nu < 0.5.",
			})
		}
	}
	return diags
}

func checkManufacturing(specs []ManufacturingSpec) []Diagnostic {
	for _, s := range specs {
		if s.Enabled {
			return nil
		}
	}
	return []Diagnostic{{
		Severity:    SeverityWarning,
		Code:        "NO_MANUFACTURING_ENABLED",
		Message:     "No manufacturing method is enabled; solver will default to Unrestricted.",
		Remediation: "Enable Unrestricted, Additive, Milling, 2-Axis Cutting, or Die Casting.",
	}}
}
