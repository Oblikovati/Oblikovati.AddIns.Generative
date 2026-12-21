// SPDX-License-Identifier: Apache-2.0

package bc

import (
	"fmt"
	"math"
	"slices"

	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/voxel"
)

type faceNodeMatch struct {
	nodeID int32
	area   float64
	normal [3]float64
}

func findFaceTargetNodes(grid *voxel.BrickGrid, mesh *voxel.WeldedMesh, bodyID, faceKey string) ([]faceNodeMatch, []voxel.FaceSample, error) {
	if mesh == nil {
		return nil, nil, fmt.Errorf("bc: Preserve body %q mesh missing (expected welded Preserve mesh)", bodyID)
	}
	samples := mesh.SamplesForFace(faceKey)
	if len(samples) == 0 {
		return nil, nil, fmt.Errorf("bc: face %q not found on Preserve body %q", faceKey, bodyID)
	}
	matches := matchFaceSamplesToGridNodes(grid, samples)
	if len(matches) == 0 {
		return nil, nil, fmt.Errorf("bc: face %q on %q matched 0 active hex8 nodes", faceKey, bodyID)
	}
	return matches, samples, nil
}

func matchFaceSamplesToGridNodes(grid *voxel.BrickGrid, samples []voxel.FaceSample) []faceNodeMatch {
	index := buildSpatialNodeLookup(grid)
	tol := 1.15 * math.Sqrt(3.0) * grid.PitchMM
	accArea := make(map[int32]float64)
	accNorm := make(map[int32][3]float64)
	for _, s := range samples {
		// Quadrature over centroid + 3 vertices distributes tributary area smoothly across hex8 face nodes.
		pts := [4][3]float64{s.CentroidMM, s.VertsMM[0], s.VertsMM[1], s.VertsMM[2]}
		w := [4]float64{0.40 * s.AreaMM2, 0.20 * s.AreaMM2, 0.20 * s.AreaMM2, 0.20 * s.AreaMM2}
		for q, pt := range pts {
			nid := index.nearestWithin(grid, pt, tol)
			if nid >= 0 {
				accArea[nid] += w[q]
				accNorm[nid] = addVec(accNorm[nid], scaleVec(s.Normal, w[q]))
			}
		}
	}
	return finalizeFaceMatches(accArea, accNorm)
}

func finalizeFaceMatches(accArea map[int32]float64, accNorm map[int32][3]float64) []faceNodeMatch {
	keys := make([]int32, 0, len(accArea))
	for k := range accArea {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	out := make([]faceNodeMatch, len(keys))
	for i, id := range keys {
		out[i] = faceNodeMatch{nodeID: id, area: accArea[id], normal: normalize3(accNorm[id])}
	}
	return out
}

type spatialNodeLookup struct {
	buckets map[[3]int][]int32
	cellMM  float64
}

func buildSpatialNodeLookup(grid *voxel.BrickGrid) spatialNodeLookup {
	cell := max(grid.PitchMM*2.0, 1e-3)
	b := make(map[[3]int][]int32, len(grid.NodeCoords)/4+1)
	for i, pt := range grid.NodeCoords {
		k := [3]int{int(math.Floor(pt[0] / cell)), int(math.Floor(pt[1] / cell)), int(math.Floor(pt[2] / cell))}
		b[k] = append(b[k], int32(i))
	}
	return spatialNodeLookup{buckets: b, cellMM: cell}
}

func (s spatialNodeLookup) nearestWithin(grid *voxel.BrickGrid, pt [3]float64, maxDist float64) int32 {
	cx, cy, cz := int(math.Floor(pt[0]/s.cellMM)), int(math.Floor(pt[1]/s.cellMM)), int(math.Floor(pt[2]/s.cellMM))
	bestID := int32(-1)
	bestSq := maxDist * maxDist
	for dz := -1; dz <= 1; dz++ {
		for dy := -1; dy <= 1; dy++ {
			for dx := -1; dx <= 1; dx++ {
				bestID, bestSq = searchBucket(grid, s.buckets[[3]int{cx + dx, cy + dy, cz + dz}], pt, bestID, bestSq)
			}
		}
	}
	return bestID
}

func searchBucket(grid *voxel.BrickGrid, ids []int32, pt [3]float64, bestID int32, bestSq float64) (int32, float64) {
	for _, id := range ids {
		d := subVec(grid.NodeCoords[id], pt)
		d2 := dotVec(d, d)
		if d2 < bestSq || (d2 == bestSq && (bestID < 0 || id < bestID)) {
			bestSq, bestID = d2, id
		}
	}
	return bestID, bestSq
}

func resolveTargetNormals(grid *voxel.BrickGrid, bodyID, faceKey string, targets []faceNodeMatch, eval NormalEvaluator) [][3]float64 {
	out := make([][3]float64, len(targets))
	pts := make([][3]float64, len(targets))
	for i, t := range targets {
		out[i] = t.normal
		pts[i] = grid.NodeCoords[t.nodeID]
	}
	if eval == nil {
		return out
	}
	evaluated, err := eval.ClosestNormals(bodyID, faceKey, pts)
	if err == nil && len(evaluated) == len(targets) {
		for i, n := range evaluated {
			if norm3(n) > 0.5 {
				out[i] = n
			}
		}
	}
	return out
}

func inferCylinderAxis(sc model.StructuralConstraint, samples []voxel.FaceSample) ([3]float64, [3]float64) {
	var orig [3]float64
	var totalArea float64
	for _, s := range samples {
		orig = addVec(orig, scaleVec(s.CentroidMM, s.AreaMM2))
		totalArea += s.AreaMM2
	}
	if totalArea > 0 {
		orig = scaleVec(orig, 1.0/totalArea)
	}
	if sc.AxisOriginMM.X != 0 || sc.AxisOriginMM.Y != 0 || sc.AxisOriginMM.Z != 0 {
		orig = [3]float64{sc.AxisOriginMM.X, sc.AxisOriginMM.Y, sc.AxisOriginMM.Z}
	}
	dir := [3]float64{sc.AxisDir.X, sc.AxisDir.Y, sc.AxisDir.Z}
	if norm3(dir) > 1e-9 {
		return orig, normalize3(dir)
	}
	return orig, smallestCovarianceEigenvector(samples)
}

// smallestCovarianceEigenvector recovers a cylindrical bore's axis direction as
// the unit vector orthogonal to all outward radial normals (smallest eigenvalue
// of sum_k A_k n_k n_k^T).
func smallestCovarianceEigenvector(samples []voxel.FaceSample) [3]float64 {
	var cov [3][3]float64
	for _, s := range samples {
		for r := range 3 {
			for c := range 3 {
				cov[r][c] += s.AreaMM2 * s.Normal[r] * s.Normal[c]
			}
		}
	}
	return minEigenSym3(cov)
}

func cylindricalFrame(pt, axisOrig, axisDir, fallbackNorm [3]float64) (er, et, ez [3]float64) {
	ez = normalize3(axisDir)
	rel := subVec(pt, axisOrig)
	rad := subVec(rel, scaleVec(ez, dotVec(rel, ez)))
	if norm3(rad) > 1e-9 {
		er = normalize3(rad)
	} else {
		er = normalize3(subVec(fallbackNorm, scaleVec(ez, dotVec(fallbackNorm, ez))))
		if norm3(er) < 1e-9 {
			er = anyPerp(ez)
		}
	}
	et = normalize3(crossVec(ez, er))
	return er, et, ez
}

func subtractRank1Projector(p Mat3, unitDir [3]float64) Mat3 {
	u := normalize3(unitDir)
	var out Mat3
	for r := range 3 {
		for c := range 3 {
			nn := u[r] * u[c]
			idMinus := -nn
			if r == c {
				idMinus += 1.0
			}
			for k := range 3 {
				out[3*r+c] += idMinus * p[3*k+c] * boolDelta(r, k)
			}
		}
	}
	return mulMat3(rank1Complement(u), p)
}

func boolDelta(a, b int) float64 {
	if a == b {
		return 1
	}
	return 0
}

func rank1Complement(u [3]float64) Mat3 {
	return Mat3{
		1 - u[0]*u[0], -u[0] * u[1], -u[0] * u[2],
		-u[1] * u[0], 1 - u[1]*u[1], -u[1] * u[2],
		-u[2] * u[0], -u[2] * u[1], 1 - u[2]*u[2],
	}
}

// composeOrthogonalProjectors computes the orthogonal projector onto Range(A) ∩ Range(B)
// so intersecting planar/pin constraints remain symmetric idempotent (P^T = P, P^2 = P).
func composeOrthogonalProjectors(a, b Mat3) Mat3 {
	prod := a
	for range 6 {
		prod = mulMat3(a, mulMat3(b, prod))
	}
	return symmetrizeMat3(prod)
}

func mulMat3(a, b Mat3) Mat3 {
	var out Mat3
	for r := range 3 {
		for c := range 3 {
			out[3*r+c] = a[3*r]*b[c] + a[3*r+1]*b[3+c] + a[3*r+2]*b[6+c]
		}
	}
	return out
}

func symmetrizeMat3(m Mat3) Mat3 {
	return Mat3{
		m[0], 0.5 * (m[1] + m[3]), 0.5 * (m[2] + m[6]),
		0.5 * (m[1] + m[3]), m[4], 0.5 * (m[5] + m[7]),
		0.5 * (m[2] + m[6]), 0.5 * (m[5] + m[7]), m[8],
	}
}

func mulMat3Vec(m Mat3, v [3]float64) [3]float64 {
	return [3]float64{
		m[0]*v[0] + m[1]*v[1] + m[2]*v[2],
		m[3]*v[0] + m[4]*v[1] + m[5]*v[2],
		m[6]*v[0] + m[7]*v[1] + m[8]*v[2],
	}
}
