// SPDX-License-Identifier: Apache-2.0

package bc

import (
	"fmt"

	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/voxel"
)

// GravityTerm stores the density-dependent body acceleration so the SIMP loop
// updates nodal body forces dynamically with rho_tilde_e and adds the exact
// self-weight adjoint derivative df/drho_tilde_e (#8).
type GravityTerm struct {
	AccelMMS2   [3]float64
	DensityKgM3 float64
	ElemMassKg  float64
	ForcePerRho [3]float64
}

// ArrowGlyph describes one rendered 3D load arrow in millimeters.
type ArrowGlyph struct {
	AnchorMM  [3]float64
	Dir       [3]float64
	Magnitude float64
	Kind      model.LoadKind
}

// AssembledLoadCase holds assembled static surface nodal forces (N), dynamic
// gravity parameters, expected net force/moment totals for equilibrium checks,
// and per-node projection constraints for one LoadCase (#8).
type AssembledLoadCase struct {
	LoadCaseID    string
	Constraints   *ConstraintSet
	StaticForcesN []float64
	Gravity       []GravityTerm
	AppliedForceN [3]float64
	AppliedMomNMM [3]float64
	MomentRefMM   [3]float64
	Arrows        []ArrowGlyph
}

// AssembleLoadCase assembles all constraints and loads for one LoadCase (#8).
//
//	assembled, err := bc.AssembleLoadCase(grid, meshes, lc, 2700.0, nil)
func AssembleLoadCase(grid *voxel.BrickGrid, meshes map[string]*voxel.WeldedMesh, lc model.LoadCase, densityKgM3 float64, eval NormalEvaluator) (*AssembledLoadCase, error) {
	cset, err := AssembleConstraints(grid, meshes, lc.Constraints, eval)
	if err != nil {
		return nil, err
	}
	out := &AssembledLoadCase{
		LoadCaseID:    lc.ID,
		Constraints:   cset,
		StaticForcesN: make([]float64, len(grid.NodeCoords)*3),
	}
	for _, ld := range lc.Loads {
		if err := applySingleLoad(out, grid, meshes[ld.BodyID], ld, densityKgM3, eval); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// AssembleAllLoadCases assembles every LoadCase in study for material mat (#8).
//
//	cases, err := bc.AssembleAllLoadCases(grid, meshes, study, study.Materials[0], nil)
func AssembleAllLoadCases(grid *voxel.BrickGrid, meshes map[string]*voxel.WeldedMesh, study *model.Study, mat model.MaterialCandidate, eval NormalEvaluator) ([]*AssembledLoadCase, error) {
	if study == nil || len(study.LoadCases) == 0 {
		nCases := 0
		if study != nil {
			nCases = len(study.LoadCases)
		}
		return nil, fmt.Errorf("bc: invalid study=%v loadCases=%d (expected non-nil *model.Study with >= 1 LoadCase)", study != nil, nCases)
	}
	out := make([]*AssembledLoadCase, len(study.LoadCases))
	for i, lc := range study.LoadCases {
		alc, err := AssembleLoadCase(grid, meshes, lc, mat.DensityKgM3, eval)
		if err != nil {
			return nil, err
		}
		out[i] = alc
	}
	return out, nil
}

// TotalForces build the complete nodal RHS vector f(rho_tilde) = f_static + f_gravity(rho_tilde)
// for len(elemDensities) == grid.ActiveElementCount() (#8).
//
//	rhs := alc.TotalForces(grid, elemDensities)
func (a *AssembledLoadCase) TotalForces(grid *voxel.BrickGrid, elemDensities []float64) []float64 {
	rhs := append([]float64(nil), a.StaticForcesN...)
	if len(a.Gravity) == 0 {
		return rhs
	}
	totalPerRho := a.ElementGravityDerivative()
	for eIdx, corners := range grid.Levels[0].ElemNodes {
		rho := 1.0
		if eIdx < len(elemDensities) {
			rho = elemDensities[eIdx]
		}
		addElementCornerForce(rhs, corners, voxel.Scale3(totalPerRho, rho*0.125))
	}
	return rhs
}

func addElementCornerForce(rhs []float64, corners [8]int32, fn [3]float64) {
	for _, nid := range corners {
		rhs[3*int(nid)+0] += fn[0]
		rhs[3*int(nid)+1] += fn[1]
		rhs[3*int(nid)+2] += fn[2]
	}
}

// ElementGravityDerivative returns df_e / d(rho_tilde_e) (total Newtons on one element,
// split 1/8 per corner node) for self-weight compliance sensitivity (#8, #9, #10).
//
//	df := alc.ElementGravityDerivative()
func (a *AssembledLoadCase) ElementGravityDerivative() [3]float64 {
	var sum [3]float64
	for _, g := range a.Gravity {
		sum = voxel.Add3(sum, g.ForcePerRho)
	}
	return sum
}

// CheckEquilibrium computes sum_i f_i and sum_i (x_i - refMM) x f_i for rhs (#8).
//
//	netF, netM := bc.CheckEquilibrium(grid, rhs, refMM)
func CheckEquilibrium(grid *voxel.BrickGrid, rhs []float64, refMM [3]float64) (netForceN, netMomentNMM [3]float64) {
	for i, pt := range grid.NodeCoords {
		fi := [3]float64{rhs[3*i], rhs[3*i+1], rhs[3*i+2]}
		netForceN = voxel.Add3(netForceN, fi)
		netMomentNMM = voxel.Add3(netMomentNMM, voxel.Cross3Vec(voxel.Sub3(pt, refMM), fi))
	}
	return netForceN, netMomentNMM
}

func applySingleLoad(dst *AssembledLoadCase, grid *voxel.BrickGrid, mesh *voxel.WeldedMesh, ld model.StructuralLoad, densityKgM3 float64, eval NormalEvaluator) error {
	if ld.Kind == model.LoadGravity {
		return appendGravityLoad(dst, grid, ld, densityKgM3)
	}
	targets, samples, err := findFaceTargetNodes(grid, mesh, ld.BodyID, ld.FaceKey)
	if err != nil {
		return err
	}
	return dispatchSurfaceLoad(dst, grid, targets, samples, ld, eval)
}

func dispatchSurfaceLoad(dst *AssembledLoadCase, grid *voxel.BrickGrid, targets []faceNodeMatch, samples []voxel.FaceSample, ld model.StructuralLoad, eval NormalEvaluator) error {
	switch ld.Kind {
	case model.LoadForce:
		applyForceLoad(dst, grid, targets, samples, ld)
	case model.LoadPressure:
		applyPressureLoad(dst, grid, targets, samples, ld, eval)
	case model.LoadMoment:
		applyMomentLoad(dst, grid, targets, ld)
	case model.LoadBearing:
		applyBearingLoad(dst, grid, targets, samples, ld, eval)
	case model.LoadRemoteForce:
		applyRemoteForceLoad(dst, grid, targets, ld)
	default:
		return fmt.Errorf("bc: unknown load kind %q on %q (expected force|pressure|moment|bearing|gravity|remoteForce)", ld.Kind, ld.ID)
	}
	return nil
}

func appendGravityLoad(dst *AssembledLoadCase, grid *voxel.BrickGrid, ld model.StructuralLoad, densityKgM3 float64) error {
	if densityKgM3 <= 0 {
		return fmt.Errorf("bc: Gravity load requires positive material density (got %v kg/m^3)", densityKgM3)
	}
	dir := rawLoadVector(ld.Direction, ld.Magnitude)
	pitchM := grid.PitchMM * 1e-3
	volM3 := pitchM * pitchM * pitchM
	massKg := densityKgM3 * volM3
	dst.Gravity = append(dst.Gravity, GravityTerm{
		AccelMMS2: dir, DensityKgM3: densityKgM3, ElemMassKg: massKg, ForcePerRho: voxel.Scale3(dir, massKg*1e-3),
	})
	return nil
}
