// SPDX-License-Identifier: Apache-2.0

package scheduler

import (
	"math"

	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/opt"
)

const (
	// sharedPoissonGap is the largest difference in Poisson's ratio for which two materials
	// have practically the same dimensionless optimization path (#16).
	sharedPoissonGap = 0.02
	// activeUtilization is the use of a limit above which it influences the design.
	activeUtilization = 0.85
	// equalUtilization is the relative difference at which an active limit is the same.
	equalUtilization = 0.01
)

// trajectoryStep is one evaluated design. Single precision is enough for a start design
// and halves the memory.
type trajectoryStep struct {
	log      opt.StepLog
	design   []float32
	physical []float32
}

// trajectory is the path of one outcome, expressed for its material.
type trajectory struct {
	material model.MaterialCandidate
	method   model.ManufacturingMethod
	steps    []trajectoryStep
	final    []float64 // physical density of the best design
	finalLog opt.StepLog
}

// shareable reports whether a path computed for a can start an outcome with b. The
// stiffness of an isotropic material only scales the displacement, so the path depends on
// Poisson's ratio and on the limits. Self-weight makes the load depend on the density.
func shareable(a, b model.MaterialCandidate, gravity bool) bool {
	if a.Orthotropic != nil || b.Orthotropic != nil || (gravity && a.DensityKgM3 != b.DensityKgM3) {
		return false
	}
	return math.Abs(a.Poisson-b.Poisson) <= sharedPoissonGap
}

// rescale converts the results of a step from one isotropic material to another.
func rescale(log opt.StepLog, from, to model.MaterialCandidate) opt.StepLog {
	stiffness, density := to.YoungsMPa/from.YoungsMPa, to.DensityKgM3/from.DensityKgM3
	log.MassKg *= density
	log.MaxDisplacementMM /= stiffness
	log.MinModalHz *= math.Sqrt(stiffness / density)
	log.MinBucklingFactor *= stiffness
	log.MinSafetyFactor = 0
	if log.MaxStressMPa > 0 {
		log.MinSafetyFactor = to.YieldMPa / log.MaxStressMPa
	}
	return log
}

// utilizations returns the use of each limit of the study: 1 means that the limit is just
// met. Entries stay zero for limits that the study does not have.
func utilizations(log opt.StepLog, mat model.MaterialCandidate, obj model.Objective) [5]float64 {
	var u [5]float64
	if obj.SafetyFactor > 0 && mat.YieldMPa > 0 {
		u[0] = log.MaxStressMPa * obj.SafetyFactor / mat.YieldMPa
	}
	if obj.MaxDisplacementMM > 0 {
		u[1] = log.MaxDisplacementMM / obj.MaxDisplacementMM
	}
	if obj.MinModalHz > 0 && log.MinModalHz > 0 {
		u[2] = obj.MinModalHz / log.MinModalHz
	}
	if obj.MinBucklingFactor > 0 && log.MinBucklingFactor > 0 {
		u[3] = obj.MinBucklingFactor / log.MinBucklingFactor
	}
	if obj.Goal == model.GoalMaximizeStiffness && obj.TargetMassKg > 0 {
		u[4] = log.MassKg / obj.TargetMassKg
	}
	return u
}

func sameActiveLimits(a, b [5]float64) bool {
	for i := range a {
		if a[i] < activeUtilization && b[i] < activeUtilization {
			continue
		}
		if math.Abs(a[i]-b[i]) > equalUtilization*max(a[i], b[i]) {
			return false
		}
	}
	return true
}

// branchPoint returns the number of leading steps that mat can take over: up to the first
// step at which a limit becomes active for only one of the two materials.
func (t *trajectory) branchPoint(mat model.MaterialCandidate, obj model.Objective) int {
	for i, s := range t.steps {
		own := utilizations(s.log, t.material, obj)
		if !sameActiveLimits(own, utilizations(rescale(s.log, t.material, mat), mat, obj)) {
			return i
		}
	}
	return len(t.steps)
}

// prefix copies the first n steps for another material.
func (t *trajectory) prefix(n int, mat model.MaterialCandidate) *trajectory {
	out := &trajectory{material: mat, method: t.method, steps: make([]trajectoryStep, n)}
	for i, s := range t.steps[:n] {
		s.log = rescale(s.log, t.material, mat)
		out.steps[i] = s
	}
	if n == len(t.steps) {
		out.final, out.finalLog = t.final, rescale(t.finalLog, t.material, mat)
	}
	return out
}

func (t *trajectory) record(snap opt.DesignSnapshot) {
	t.steps = append(t.steps, trajectoryStep{log: snap.Log, design: toFloat32(snap.DesignRho), physical: toFloat32(snap.PhysicalRho)})
}

// checkpointSteps selects count steps whose volumes divide the way from the first design
// to the final volume evenly, in step order. Rejected steps are not designs of the path.
// The first steps do not count: they still show the uniform start density.
func (t *trajectory) checkpointSteps(count int) []int {
	used := make([]bool, len(t.steps))
	begin := max(min(len(t.steps)/6, len(t.steps)-count), 0)
	first, last := t.steps[begin].log.VolFrac, t.finalLog.VolFrac
	for k := range count {
		target := first + (last-first)*float64(k)/float64(count)
		if best := t.nearestVolume(target, begin, used); best >= 0 {
			used[best] = true
		}
	}
	var out []int
	for i, u := range used {
		if u {
			out = append(out, i)
		}
	}
	return out
}

func (t *trajectory) nearestVolume(target float64, begin int, used []bool) int {
	best := -1
	for i := begin; i < len(t.steps); i++ {
		s := t.steps[i]
		if used[i] || s.log.Rejected {
			continue
		}
		if best < 0 || math.Abs(s.log.VolFrac-target) < math.Abs(t.steps[best].log.VolFrac-target) {
			best = i
		}
	}
	return best
}

func toFloat32(v []float64) []float32 {
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = float32(x)
	}
	return out
}

func toFloat64(v []float32) []float64 {
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = float64(x)
	}
	return out
}
