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

// PreCheckBadge summarizes overall study readiness for ribbon/toolbar badging (#4).
type PreCheckBadge string

const (
	// BadgeReady indicates zero errors and zero warnings.
	BadgeReady PreCheckBadge = "Ready"
	// BadgeWarnings indicates zero errors with one or more warnings.
	BadgeWarnings PreCheckBadge = "Warnings"
	// BadgeBlocked indicates one or more blocking errors.
	BadgeBlocked PreCheckBadge = "Blocked"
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
	StudyID     string        `json:"studyId"`
	Ready       bool          `json:"ready"`
	Badge       PreCheckBadge `json:"badge"`
	ErrorCount  int           `json:"errorCount"`
	WarnCount   int           `json:"warnCount"`
	Diagnostics []Diagnostic  `json:"diagnostics"`
}

// OverlapChecker reports whether two CAD bodies intersect geometrically.
type OverlapChecker interface {
	BodiesOverlap(bodyA, bodyB string) (bool, error)
}

// EvaluatePreCheck runs Fusion-class Pre-Check readiness validation on a Study.
// Pass a non-nil OverlapChecker to test Preserve/Obstacle boolean intersections.
//
//	report := model.EvaluatePreCheck(study, nil)
func EvaluatePreCheck(study *Study, overlap OverlapChecker) PreCheckReport {
	if study == nil {
		return buildReport("", []Diagnostic{diagErr("STUDY_NIL", "", "No active Generative Design study.", "Create or select a study.")})
	}
	var diags []Diagnostic
	diags = append(diags, checkDesignSpace(study.DesignSpace, overlap)...)
	diags = append(diags, checkLoadCases(study)...)
	diags = append(diags, checkObjective(study.Objective)...)
	diags = append(diags, checkMaterials(study.Materials)...)
	diags = append(diags, checkManufacturing(study)...)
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
	rep.Badge = badgeForCounts(rep.ErrorCount, rep.WarnCount)
	return rep
}

func badgeForCounts(errs, warns int) PreCheckBadge {
	if errs > 0 {
		return BadgeBlocked
	}
	if warns > 0 {
		return BadgeWarnings
	}
	return BadgeReady
}

func checkDesignSpace(ds DesignSpace, overlap OverlapChecker) []Diagnostic {
	preserves, obstacles, starts, diags := classifyRoles(ds.Bodies)
	if len(preserves) == 0 {
		diags = append(diags, diagErr("NO_PRESERVE_GEOMETRY", "", "Study has no Preserve Geometry.", "Assign at least one Preserve body."))
	}
	if len(obstacles) == 0 {
		diags = append(diags, diagWarn("NO_OBSTACLE_GEOMETRY", "", "No Obstacle Geometry assigned.", "Assign keep-out Obstacles if clearances are required."))
	}
	if starts == 0 {
		diags = append(diags, Diagnostic{Severity: SeverityInfo, Code: "NO_STARTING_SHAPE", Message: "No Starting Shape assigned.", Remediation: "Solver will use the bounding envelope."})
	}
	return append(diags, checkOverlaps(preserves, obstacles, overlap)...)
}

func classifyRoles(bodies []BodyAssignment) (preserves, obstacles []string, starts int, diags []Diagnostic) {
	seen := make(map[string]BodyRole, len(bodies))
	for _, b := range bodies {
		if prev, dup := seen[b.BodyID]; dup {
			diags = append(diags, diagErr("DUPLICATE_BODY_ROLE", b.BodyID, fmt.Sprintf("Body %q assigned to %s and %s.", b.BodyID, prev, b.Role), "Assign each body to one role."))
		}
		seen[b.BodyID] = b.Role
		switch b.Role {
		case RolePreserve:
			preserves = append(preserves, b.BodyID)
		case RoleObstacle:
			obstacles = append(obstacles, b.BodyID)
		case RoleStartingShape:
			starts++
		}
	}
	return preserves, obstacles, starts, diags
}

func checkOverlaps(preserves, obstacles []string, overlap OverlapChecker) []Diagnostic {
	if overlap == nil {
		return nil
	}
	var diags []Diagnostic
	for _, p := range preserves {
		diags = append(diags, checkPreserveOverlaps(p, obstacles, overlap)...)
	}
	return diags
}

func checkPreserveOverlaps(preserve string, obstacles []string, overlap OverlapChecker) []Diagnostic {
	var diags []Diagnostic
	for _, o := range obstacles {
		hit, err := overlap.BodiesOverlap(preserve, o)
		if err == nil && hit {
			diags = append(diags, diagErr("PRESERVE_OBSTACLE_OVERLAP", preserve, fmt.Sprintf("Preserve %q overlaps Obstacle %q.", preserve, o), "Separate or trim overlapping bodies."))
		}
	}
	return diags
}

func checkLoadCases(study *Study) []Diagnostic {
	if len(study.LoadCases) == 0 {
		return []Diagnostic{diagErr("NO_LOAD_CASES", "", "Study has no Load Cases.", "Add at least one Load Case.")}
	}
	preserves := preserveSet(study.DesignSpace.Bodies)
	var diags []Diagnostic
	for _, lc := range study.LoadCases {
		diags = append(diags, checkSingleLoadCase(lc, preserves)...)
	}
	return diags
}

func checkSingleLoadCase(lc LoadCase, preserves map[string]bool) []Diagnostic {
	var diags []Diagnostic
	if len(lc.Constraints) == 0 {
		diags = append(diags, diagErr("LOAD_CASE_UNCONSTRAINED", lc.ID, fmt.Sprintf("Load Case %q has no constraints.", lc.Name), "Add Fixed, Pin, Frictionless, or Remote support."))
	}
	if len(lc.Loads) == 0 {
		diags = append(diags, diagErr("LOAD_CASE_NO_LOADS", lc.ID, fmt.Sprintf("Load Case %q has no loads.", lc.Name), "Apply at least one structural load."))
	}
	diags = append(diags, checkBCAttachments(lc, preserves)...)
	return append(diags, checkZeroStrainEnergy(lc)...)
}

func checkBCAttachments(lc LoadCase, preserves map[string]bool) []Diagnostic {
	var diags []Diagnostic
	for _, c := range lc.Constraints {
		diags = appendIfNonPreserve(diags, "Constraint", c.ID, c.Name, c.BodyID, preserves)
	}
	for _, l := range lc.Loads {
		if l.Kind != LoadGravity {
			diags = appendIfNonPreserve(diags, "Load", l.ID, l.Name, l.BodyID, preserves)
		}
	}
	return diags
}

func appendIfNonPreserve(diags []Diagnostic, kind, entityID, name, bodyID string, preserves map[string]bool) []Diagnostic {
	if bodyID == "" || preserves[bodyID] {
		return diags
	}
	return append(diags, diagErr(
		"BC_NOT_ON_PRESERVE",
		entityID,
		fmt.Sprintf("%s %q targets non-Preserve body %q.", kind, name, bodyID),
		"Attach boundary conditions to Preserve faces.",
	))
}

func checkZeroStrainEnergy(lc LoadCase) []Diagnostic {
	if len(lc.Loads) == 0 || len(lc.Constraints) == 0 {
		return nil
	}
	fixedFaces := make(map[string]bool)
	for _, c := range lc.Constraints {
		if c.Kind == ConstraintFixed && c.FaceKey != "" {
			fixedFaces[c.FaceKey] = true
		}
	}
	for _, l := range lc.Loads {
		if l.Kind == LoadGravity || !fixedFaces[l.FaceKey] {
			return nil
		}
	}
	return []Diagnostic{diagErr("ZERO_STRAIN_ENERGY", lc.ID, fmt.Sprintf("Load Case %q applies all loads on Fixed faces.", lc.Name), "Move loads off Fixed faces so load path carries strain energy.")}
}

func checkObjective(obj Objective) []Diagnostic {
	var diags []Diagnostic
	if obj.SafetyFactor <= 0 {
		diags = append(diags, diagErr("INVALID_SAFETY_FACTOR", "", fmt.Sprintf("Safety Factor must be > 0 (got %.3g).", obj.SafetyFactor), "Set Safety Factor >= 1.5."))
	}
	if obj.Goal == GoalMaximizeStiffness && obj.TargetMassKg <= 0 {
		diags = append(diags, diagErr("MISSING_TARGET_MASS", "", "Maximize Stiffness requires targetMassKg > 0.", "Set a positive target mass budget."))
	}
	if obj.MaxDisplacementMM < 0 || obj.MinModalHz < 0 || obj.MinBucklingFactor < 0 {
		diags = append(diags, diagErr("NEGATIVE_LIMIT", "", "Displacement, modal, and buckling limits must be >= 0.", "Enter non-negative limits."))
	}
	return diags
}

func checkMaterials(mats []MaterialCandidate) []Diagnostic {
	if len(mats) == 0 {
		return []Diagnostic{diagErr("NO_MATERIALS", "", "Study has no candidate materials.", "Select at least one material.")}
	}
	var diags []Diagnostic
	for _, m := range mats {
		if m.YoungsMPa <= 0 || m.DensityKgM3 <= 0 || m.YieldMPa <= 0 || m.Poisson <= 0 || m.Poisson >= 0.5 {
			diags = append(diags, diagErr("INVALID_MATERIAL_PROPS", m.ID, fmt.Sprintf("Material %q has invalid elastic properties.", m.Name), "Ensure E>0, density>0, yield>0, 0<nu<0.5."))
		}
	}
	return diags
}

func checkManufacturing(study *Study) []Diagnostic {
	dx := study.Resolution.VoxelPitchMM()
	var diags []Diagnostic
	enabled := false
	for _, s := range study.Manufacturing {
		if !s.Enabled {
			continue
		}
		enabled = true
		diags = append(diags, checkMinFeaturePitch(s, dx)...)
	}
	if !enabled {
		diags = append(diags, diagWarn("NO_MANUFACTURING_ENABLED", "", "No manufacturing method enabled.", "Solver will default to Unrestricted."))
	}
	return diags
}

func checkMinFeaturePitch(s ManufacturingSpec, dx float64) []Diagnostic {
	var diags []Diagnostic
	if s.MinThicknessMM > 0 && s.MinThicknessMM < dx {
		diags = append(diags, diagWarn("FEATURE_BELOW_VOXEL_PITCH", string(s.Method), fmt.Sprintf("MinThickness %.2f mm < voxel pitch %.2f mm.", s.MinThicknessMM, dx), "Increase SynthesisResolution or min thickness."))
	}
	if s.ToolDiameterMM > 0 && s.ToolDiameterMM < dx {
		diags = append(diags, diagWarn("FEATURE_BELOW_VOXEL_PITCH", string(s.Method), fmt.Sprintf("ToolDiameter %.2f mm < voxel pitch %.2f mm.", s.ToolDiameterMM, dx), "Increase SynthesisResolution or tool diameter."))
	}
	return diags
}

func preserveSet(bodies []BodyAssignment) map[string]bool {
	out := make(map[string]bool, len(bodies))
	for _, b := range bodies {
		if b.Role == RolePreserve {
			out[b.BodyID] = true
		}
	}
	return out
}

func diagErr(code, entity, msg, rem string) Diagnostic {
	return Diagnostic{Severity: SeverityError, Code: code, EntityID: entity, Message: msg, Remediation: rem}
}

func diagWarn(code, entity, msg, rem string) Diagnostic {
	return Diagnostic{Severity: SeverityWarning, Code: code, EntityID: entity, Message: msg, Remediation: rem}
}
