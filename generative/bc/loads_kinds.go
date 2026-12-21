// SPDX-License-Identifier: Apache-2.0

package bc

import (
	"math"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/voxel"
)

func rawLoadVector(dir types.Vector, mag float64) [3]float64 {
	v := [3]float64{dir.X, dir.Y, dir.Z}
	if mag == 0 {
		return v
	}
	if norm3(v) <= 1e-15 {
		return [3]float64{0, 0, -mag}
	}
	return scaleVec(normalize3(v), mag)
}

func targetCentroidAndArea(grid *voxel.BrickGrid, targets []faceNodeMatch) ([3]float64, float64) {
	var c [3]float64
	var area float64
	for _, t := range targets {
		c = addVec(c, scaleVec(grid.NodeCoords[t.nodeID], t.area))
		area += t.area
	}
	if area > 0 {
		c = scaleVec(c, 1.0/area)
	}
	return c, area
}

func addNodalForce(dst *AssembledLoadCase, nodeID int32, f [3]float64) {
	dst.StaticForcesN[3*int(nodeID)+0] += f[0]
	dst.StaticForcesN[3*int(nodeID)+1] += f[1]
	dst.StaticForcesN[3*int(nodeID)+2] += f[2]
}

func recordAnalyticExpected(dst *AssembledLoadCase, forceN, momentAboutOriginNMM [3]float64) {
	dst.AppliedForceN = addVec(dst.AppliedForceN, forceN)
	// Shift moment from origin to dst.MomentRefMM: M_ref = M_0 - MomentRefMM x F.
	shifted := subVec(momentAboutOriginNMM, crossVec(dst.MomentRefMM, forceN))
	dst.AppliedMomNMM = addVec(dst.AppliedMomNMM, shifted)
}

func surfaceSampleCentroid(samples []voxel.FaceSample) [3]float64 {
	var c [3]float64
	var area float64
	for _, s := range samples {
		c = addVec(c, scaleVec(s.CentroidMM, s.AreaMM2))
		area += s.AreaMM2
	}
	if area > 0 {
		return scaleVec(c, 1.0/area)
	}
	return [3]float64{}
}

func recordSampledArrows(dst *AssembledLoadCase, grid *voxel.BrickGrid, targets []faceNodeMatch, dir [3]float64, mag float64, kind model.LoadKind) {
	if norm3(dir) <= 1e-15 || len(targets) == 0 {
		return
	}
	u := normalize3(dir)
	step := max(1, len(targets)/12)
	for i := 0; i < len(targets); i += step {
		dst.Arrows = append(dst.Arrows, ArrowGlyph{AnchorMM: grid.NodeCoords[targets[i].nodeID], Dir: u, Magnitude: math.Abs(mag), Kind: kind})
	}
}

// applyForceLoad distributes total force F across target nodes weighted by tributary area
// plus an exact rigid-couple correction when discretized grid nodes sit slightly off
// curved/sub-pitch face centroids, guaranteeing sum f_i = F and sum x_i x f_i = x_surf x F (#8).
func applyForceLoad(dst *AssembledLoadCase, grid *voxel.BrickGrid, targets []faceNodeMatch, samples []voxel.FaceSample, ld model.StructuralLoad) {
	totalF := rawLoadVector(ld.Direction, ld.Magnitude)
	xcNode, totalArea := targetCentroidAndArea(grid, targets)
	if totalArea <= 0 {
		return
	}
	for _, t := range targets {
		addNodalForce(dst, t.nodeID, scaleVec(totalF, t.area/totalArea))
	}
	xcSurf := surfaceSampleCentroid(samples)
	if couple := crossVec(subVec(xcSurf, xcNode), totalF); norm3(couple) > 1e-13 {
		distributeExactTorqueCouple(dst, grid, targets, couple)
	}
	recordAnalyticExpected(dst, totalF, crossVec(xcSurf, totalF))
	recordSampledArrows(dst, grid, targets, totalF, ld.Magnitude, ld.Kind)
}

// applyPressureLoad distributes inward normal traction f_i = -p * A_i * n_i (MPa * mm^2 = N)
// and compares against the independent closed-form triangle surface integral (#8).
func applyPressureLoad(dst *AssembledLoadCase, grid *voxel.BrickGrid, targets []faceNodeMatch, samples []voxel.FaceSample, ld model.StructuralLoad, eval NormalEvaluator) {
	normals := resolveTargetNormals(grid, ld.BodyID, ld.FaceKey, targets, eval)
	pMPa := ld.Magnitude
	var avgDir [3]float64
	for i, t := range targets {
		fi := scaleVec(normals[i], -pMPa*t.area)
		addNodalForce(dst, t.nodeID, fi)
		avgDir = addVec(avgDir, fi)
	}
	analyticF, analyticM := integrateAnalyticSurfacePressure(ld.BodyID, ld.FaceKey, samples, pMPa, eval)
	recordAnalyticExpected(dst, analyticF, analyticM)
	recordSampledArrows(dst, grid, targets, avgDir, norm3(analyticF), ld.Kind)
}

func integrateAnalyticSurfacePressure(bodyID, faceKey string, samples []voxel.FaceSample, pMPa float64, eval NormalEvaluator) ([3]float64, [3]float64) {
	evalNorms := sampleEvaluatedNormals(bodyID, faceKey, samples, eval)
	var fSum, mSum [3]float64
	for i, s := range samples {
		n := s.Normal
		if i < len(evalNorms) && norm3(evalNorms[i]) > 0.5 {
			n = evalNorms[i]
		}
		df := scaleVec(n, -pMPa*s.AreaMM2)
		fSum = addVec(fSum, df)
		mSum = addVec(mSum, crossVec(s.CentroidMM, df))
	}
	return fSum, mSum
}

func sampleEvaluatedNormals(bodyID, faceKey string, samples []voxel.FaceSample, eval NormalEvaluator) [][3]float64 {
	if eval == nil {
		return nil
	}
	pts := make([][3]float64, len(samples))
	for i, s := range samples {
		pts[i] = s.CentroidMM
	}
	norms, _ := eval.ClosestNormals(bodyID, faceKey, pts)
	return norms
}

// applyMomentLoad distributes a zero-net-force rigid-arm couple f_i = A_i * (omega x r_i)
// where J * omega = M (J = sum A_i (||r_i||^2 I - r_i r_i^T)), guaranteeing
// sum f_i = 0 and sum r_i x f_i = M to machine precision (<1e-14) on arbitrary 3D node clouds (#8).
func applyMomentLoad(dst *AssembledLoadCase, grid *voxel.BrickGrid, targets []faceNodeMatch, ld model.StructuralLoad) {
	torqueNMM := rawLoadVector(ld.Direction, ld.Magnitude)
	distributeExactTorqueCouple(dst, grid, targets, torqueNMM)
	recordAnalyticExpected(dst, [3]float64{}, torqueNMM)
	recordSampledArrows(dst, grid, targets, torqueNMM, ld.Magnitude, ld.Kind)
}

func distributeExactTorqueCouple(dst *AssembledLoadCase, grid *voxel.BrickGrid, targets []faceNodeMatch, torqueNMM [3]float64) {
	xc, _ := targetCentroidAndArea(grid, targets)
	var inertia [3][3]float64
	for _, t := range targets {
		r := subVec(grid.NodeCoords[t.nodeID], xc)
		r2 := dotVec(r, r)
		for a := range 3 {
			inertia[a][a] += t.area * r2
			for b := range 3 {
				inertia[a][b] -= t.area * r[a] * r[b]
			}
		}
	}
	omega := solveSym3(inertia, torqueNMM)
	for _, t := range targets {
		r := subVec(grid.NodeCoords[t.nodeID], xc)
		fi := scaleVec(crossVec(omega, r), t.area)
		addNodalForce(dst, t.nodeID, fi)
	}
}

// applyBearingLoad applies a compressive sinusoidal pin distribution
// p(theta) = (4 F / (pi D L)) max(0, cos(theta)) over the loaded 180° half-cylinder,
// normalized discretely so sum f_i = F and moment passes through the exact bore axis midpoint (#8).
type bearingTraction struct {
	rawF       [][3]float64
	rawSum     [3]float64
	appliedF   [3]float64
	scale      float64
	activeArea float64
}

func applyBearingLoad(dst *AssembledLoadCase, grid *voxel.BrickGrid, targets []faceNodeMatch, samples []voxel.FaceSample, ld model.StructuralLoad, eval NormalEvaluator) {
	appliedF := rawLoadVector(ld.Direction, ld.Magnitude)
	fMag := norm3(appliedF)
	if fMag <= 1e-15 {
		return
	}
	fUnit := scaleVec(appliedF, 1.0/fMag)
	rawF, rawSum, activeArea := computeRawBearingTractions(targets, resolveTargetNormals(grid, ld.BodyID, ld.FaceKey, targets, eval), fUnit)
	proj := dotVec(rawSum, fUnit)
	if proj <= 1e-12 {
		applyForceLoad(dst, grid, targets, samples, ld)
		return
	}
	bt := bearingTraction{rawF: rawF, rawSum: rawSum, appliedF: appliedF, scale: fMag / proj, activeArea: activeArea}
	finishBearingAssembly(dst, grid, targets, samples, bt, ld)
}

func finishBearingAssembly(dst *AssembledLoadCase, grid *voxel.BrickGrid, targets []faceNodeMatch, samples []voxel.FaceSample, bt bearingTraction, ld model.StructuralLoad) {
	gotMom := distributeNormalizedBearing(dst, grid, targets, bt)
	wantMom := crossVec(surfaceSampleCentroid(samples), bt.appliedF)
	if couple := subVec(wantMom, gotMom); norm3(couple) > 1e-13 {
		distributeExactTorqueCouple(dst, grid, targets, couple)
	}
	recordAnalyticExpected(dst, bt.appliedF, wantMom)
	recordSampledArrows(dst, grid, targets, bt.appliedF, ld.Magnitude, ld.Kind)
}

func distributeNormalizedBearing(dst *AssembledLoadCase, grid *voxel.BrickGrid, targets []faceNodeMatch, bt bearingTraction) [3]float64 {
	drift := subVec(bt.appliedF, scaleVec(bt.rawSum, bt.scale))
	invArea := 1.0 / math.Max(bt.activeArea, 1e-12)
	var mom [3]float64
	for i, t := range targets {
		if norm3(bt.rawF[i]) > 0 {
			fi := addVec(scaleVec(bt.rawF[i], bt.scale), scaleVec(drift, t.area*invArea))
			addNodalForce(dst, t.nodeID, fi)
			mom = addVec(mom, crossVec(grid.NodeCoords[t.nodeID], fi))
		}
	}
	return mom
}

func computeRawBearingTractions(targets []faceNodeMatch, normals [][3]float64, fUnit [3]float64) ([][3]float64, [3]float64, float64) {
	rawF := make([][3]float64, len(targets))
	var sum [3]float64
	var activeArea float64
	for i, t := range targets {
		inward := scaleVec(normals[i], -1.0)
		if cosTheta := dotVec(inward, fUnit); cosTheta > 0 {
			rawF[i] = scaleVec(inward, t.area*cosTheta)
			sum = addVec(sum, rawF[i])
			activeArea += t.area
		}
	}
	return rawF, sum, activeArea
}

// applyRemoteForceLoad transfers remote force F at x_R onto target faces as exact
// equivalent force F + coupled rigid-arm moment M = (x_R - x_c) x F (#8).
func applyRemoteForceLoad(dst *AssembledLoadCase, grid *voxel.BrickGrid, targets []faceNodeMatch, ld model.StructuralLoad) {
	totalF := rawLoadVector(ld.Direction, ld.Magnitude)
	xc, totalArea := targetCentroidAndArea(grid, targets)
	if totalArea <= 0 {
		return
	}
	for _, t := range targets {
		addNodalForce(dst, t.nodeID, scaleVec(totalF, t.area/totalArea))
	}
	xr := [3]float64{ld.RemotePointMM.X, ld.RemotePointMM.Y, ld.RemotePointMM.Z}
	coupleNMM := crossVec(subVec(xr, xc), totalF)
	if norm3(coupleNMM) > 1e-12 {
		distributeExactTorqueCouple(dst, grid, targets, coupleNMM)
	}
	recordAnalyticExpected(dst, totalF, crossVec(xr, totalF))
	recordSampledArrows(dst, grid, targets, totalF, ld.Magnitude, ld.Kind)
}
