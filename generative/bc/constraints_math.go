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
	if mesh.Role != model.RolePreserve {
		return nil, nil, fmt.Errorf("bc: body %q has role %q (expected role %q for boundary conditions)", bodyID, mesh.Role, model.RolePreserve)
	}
	samples := mesh.SamplesForFace(faceKey)
	if len(samples) == 0 {
		return nil, nil, fmt.Errorf("bc: face %q not found on Preserve body %q (expected face in mesh.FaceKeys %v)", faceKey, bodyID, mesh.FaceKeys)
	}
	matches := matchFaceSamplesToGridNodes(grid, samples)
	if len(matches) == 0 {
		return nil, nil, fmt.Errorf("bc: face %q on %q matched 0 active hex8 nodes (expected >= 1 active Preserve node)", faceKey, bodyID)
	}
	return matches, samples, nil
}

var triQuadratureBary = [6][3]float64{
	{0.445948490915965, 0.445948490915965, 0.108103018168070},
	{0.445948490915965, 0.108103018168070, 0.445948490915965},
	{0.108103018168070, 0.445948490915965, 0.445948490915965},
	{0.091576213509771, 0.091576213509771, 0.816847572980459},
	{0.091576213509771, 0.816847572980459, 0.091576213509771},
	{0.816847572980459, 0.091576213509771, 0.091576213509771},
}

var triQuadratureWeights = [6]float64{
	0.223381589678011, 0.223381589678011, 0.223381589678011,
	0.109951743655322, 0.109951743655322, 0.109951743655322,
}

func matchFaceSamplesToGridNodes(grid *voxel.BrickGrid, samples []voxel.FaceSample) []faceNodeMatch {
	index := buildSpatialNodeLookup(grid)
	accArea := make(map[int32]float64)
	accNorm := make(map[int32][3]float64)
	for _, s := range samples {
		nSub := max(1, int(math.Ceil(math.Sqrt(s.AreaMM2)/(0.75*grid.PitchMM))))
		subdivideAndProjectTriangle(grid, index, s, nSub, accArea, accNorm)
	}
	return finalizeFaceMatches(accArea, accNorm)
}

func subdivideAndProjectTriangle(grid *voxel.BrickGrid, index spatialNodeLookup, s voxel.FaceSample, n int, accArea map[int32]float64, accNorm map[int32][3]float64) {
	v0, v1, v2 := s.VertsMM[0], s.VertsMM[1], s.VertsMM[2]
	subArea := s.AreaMM2 / float64(n*n)
	invN := 1.0 / float64(n)
	for i := range n {
		for j := range n - i {
			a := baryPoint(v0, v1, v2, float64(i)*invN, float64(j)*invN)
			b := baryPoint(v0, v1, v2, float64(i+1)*invN, float64(j)*invN)
			c := baryPoint(v0, v1, v2, float64(i)*invN, float64(j+1)*invN)
			projectSubTriGauss(grid, index, a, b, c, subArea, s.Normal, accArea, accNorm)
			if i+j+1 < n {
				d := baryPoint(v0, v1, v2, float64(i+1)*invN, float64(j+1)*invN)
				projectSubTriGauss(grid, index, b, d, c, subArea, s.Normal, accArea, accNorm)
			}
		}
	}
}

func baryPoint(v0, v1, v2 [3]float64, u, v float64) [3]float64 {
	w := 1.0 - u - v
	return [3]float64{
		w*v0[0] + u*v1[0] + v*v2[0],
		w*v0[1] + u*v1[1] + v*v2[1],
		w*v0[2] + u*v1[2] + v*v2[2],
	}
}

func projectSubTriGauss(grid *voxel.BrickGrid, index spatialNodeLookup, a, b, c [3]float64, area float64, normal [3]float64, accArea map[int32]float64, accNorm map[int32][3]float64) {
	tol := 1.15 * math.Sqrt(3.0) * grid.PitchMM
	for q, l := range triQuadratureBary {
		pt := [3]float64{
			l[0]*a[0] + l[1]*b[0] + l[2]*c[0],
			l[0]*a[1] + l[1]*b[1] + l[2]*c[1],
			l[0]*a[2] + l[1]*b[2] + l[2]*c[2],
		}
		qw := area * triQuadratureWeights[q]
		if !distributeTrilinearToCell(grid, index, pt, qw, normal, accArea, accNorm) {
			if nid := index.nearestWithin(grid, pt, tol); nid >= 0 {
				accArea[nid] += qw
				accNorm[nid] = addVec(accNorm[nid], scaleVec(normal, qw))
			}
		}
	}
}

func distributeTrilinearToCell(grid *voxel.BrickGrid, index spatialNodeLookup, pt [3]float64, qw float64, normal [3]float64, accArea map[int32]float64, accNorm map[int32][3]float64) bool {
	ids, ws, wSum := evalCellTrilinearWeights(grid, index, pt)
	if wSum <= 1e-9 {
		return false
	}
	for c, nid := range ids {
		if nid >= 0 && ws[c] > 0 {
			a := qw * (ws[c] / wSum)
			accArea[nid] += a
			accNorm[nid] = addVec(accNorm[nid], scaleVec(normal, a))
		}
	}
	return true
}

func evalCellTrilinearWeights(grid *voxel.BrickGrid, index spatialNodeLookup, pt [3]float64) ([8]int32, [8]float64, float64) {
	ux := min(max((pt[0]-grid.OriginMM[0])/grid.PitchMM, 0), float64(grid.VoxelDims[0]))
	uy := min(max((pt[1]-grid.OriginMM[1])/grid.PitchMM, 0), float64(grid.VoxelDims[1]))
	uz := min(max((pt[2]-grid.OriginMM[2])/grid.PitchMM, 0), float64(grid.VoxelDims[2]))
	ix, iy, iz := min(int(math.Floor(ux)), grid.VoxelDims[0]-1), min(int(math.Floor(uy)), grid.VoxelDims[1]-1), min(int(math.Floor(uz)), grid.VoxelDims[2]-1)
	return evalCornerWeights(index, ix, iy, iz, ux-float64(ix), uy-float64(iy), uz-float64(iz))
}

func evalCornerWeights(index spatialNodeLookup, ix, iy, iz int, tx, ty, tz float64) ([8]int32, [8]float64, float64) {
	var ids [8]int32
	var ws [8]float64
	var sum float64
	for c := range 8 {
		ox, oy, oz := c&1, (c>>1)&1, (c>>2)&1
		w := ((1-float64(ox))*(1-tx) + float64(ox)*tx) * ((1-float64(oy))*(1-ty) + float64(oy)*ty) * ((1-float64(oz))*(1-tz) + float64(oz)*tz)
		ids[c] = index.exactGridNode(ix+ox, iy+oy, iz+oz)
		if ids[c] >= 0 && w > 1e-12 {
			ws[c], sum = w, sum+w
		}
	}
	return ids, ws, sum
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
	exact   map[[3]int]int32
	cellMM  float64
}

func buildSpatialNodeLookup(grid *voxel.BrickGrid) spatialNodeLookup {
	cell := max(grid.PitchMM*2.0, 1e-3)
	b := make(map[[3]int][]int32, len(grid.NodeCoords)/4+1)
	ex := make(map[[3]int]int32, len(grid.NodeCoords))
	for i, pt := range grid.NodeCoords {
		k := [3]int{int(math.Floor(pt[0] / cell)), int(math.Floor(pt[1] / cell)), int(math.Floor(pt[2] / cell))}
		b[k] = append(b[k], int32(i))
		gx := int(math.Round((pt[0] - grid.OriginMM[0]) / grid.PitchMM))
		gy := int(math.Round((pt[1] - grid.OriginMM[1]) / grid.PitchMM))
		gz := int(math.Round((pt[2] - grid.OriginMM[2]) / grid.PitchMM))
		ex[[3]int{gx, gy, gz}] = int32(i)
	}
	return spatialNodeLookup{buckets: b, exact: ex, cellMM: cell}
}

func (s spatialNodeLookup) exactGridNode(gx, gy, gz int) int32 {
	if id, ok := s.exact[[3]int{gx, gy, gz}]; ok {
		return id
	}
	return -1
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
	return MulMat3(rank1Complement(u), p)
}

func rank1Complement(u [3]float64) Mat3 {
	return Mat3{
		1 - u[0]*u[0], -u[0] * u[1], -u[0] * u[2],
		-u[1] * u[0], 1 - u[1]*u[1], -u[1] * u[2],
		-u[2] * u[0], -u[2] * u[1], 1 - u[2]*u[2],
	}
}

// ComposeOrthogonalProjectors computes the symmetric idempotent projector onto
// Range(a) ∩ Range(b) via alternating projections (#8, #9).
//
//	composed := bc.ComposeOrthogonalProjectors(projA, projB)
func ComposeOrthogonalProjectors(a, b Mat3) Mat3 {
	prod := a
	for range 6 {
		prod = MulMat3(a, MulMat3(b, prod))
	}
	return symmetrizeMat3(prod)
}

// MulMat3 multiplies two row-major 3x3 matrices a * b.
//
//	ab := bc.MulMat3(a, b)
func MulMat3(a, b Mat3) Mat3 {
	var out Mat3
	for r := range 3 {
		for c := range 3 {
			out[3*r+c] = a[3*r]*b[c] + a[3*r+1]*b[3+c] + a[3*r+2]*b[6+c]
		}
	}
	return out
}

func buildCompatibleRemoteGroup(cs *ConstraintSet, grid *voxel.BrickGrid, targets []faceNodeMatch, xr [3]float64, kind model.ConstraintKind, claimed map[int32]bool) ([]int32, []CoupledMode) {
	rotAxes := compatibleRemoteRotationAxes(cs, grid, targets, xr, claimed)
	nodes := claimRemoteGroupNodes(cs, grid, targets, xr, kind, len(rotAxes) > 0, claimed)
	if len(nodes) == 0 || len(rotAxes) == 0 {
		return nil, nil
	}
	raw := make([]CoupledMode, len(rotAxes))
	for k, axis := range rotAxes {
		raw[k] = make(CoupledMode, len(nodes))
		for i, nid := range nodes {
			raw[k][i] = crossVec(axis, subVec(grid.NodeCoords[nid], xr))
		}
	}
	return nodes, orthonormalizeCoupledModes(raw)
}

func claimRemoteGroupNodes(cs *ConstraintSet, grid *voxel.BrickGrid, targets []faceNodeMatch, xr [3]float64, kind model.ConstraintKind, hasRot bool, claimed map[int32]bool) []int32 {
	var nodes []int32
	for _, t := range targets {
		if claimed[t.nodeID] || !hasRot {
			setNodeProjector(cs, t.nodeID, kind, ZeroMat3)
			continue
		}
		claimed[t.nodeID] = true
		nodes = append(nodes, t.nodeID)
		recordRemoteNodeDiag(cs, t.nodeID, subVec(grid.NodeCoords[t.nodeID], xr), cs.Projectors[t.nodeID], kind)
	}
	return nodes
}

func compatibleRemoteRotationAxes(cs *ConstraintSet, grid *voxel.BrickGrid, targets []faceNodeMatch, xr [3]float64, claimed map[int32]bool) [][3]float64 {
	var hMat [3][3]float64
	var maxArmSq float64
	for _, t := range targets {
		arm := subVec(grid.NodeCoords[t.nodeID], xr)
		maxArmSq = max(maxArmSq, dotVec(arm, arm))
		p := cs.Projectors[t.nodeID]
		if claimed[t.nodeID] {
			p = ZeroMat3
		}
		if p == IdentityMat3 {
			continue
		}
		accumulateRotationPenalty(&hMat, p, arm)
	}
	return nullspaceAxesSym3(hMat, max(maxArmSq*1e-11, 1e-14))
}

func accumulateRotationPenalty(hMat *[3][3]float64, p Mat3, arm [3]float64) {
	// C_i * e_a = (I - P_i) (e_a x arm): penalize any rotation axis violating P_i u_i = u_i.
	var cols [3][3]float64
	for a, ea := range [3][3]float64{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}} {
		u := crossVec(ea, arm)
		cols[a] = subVec(u, mulMat3Vec(p, u))
	}
	for r := range 3 {
		for c := range 3 {
			hMat[r][c] += dotVec(cols[r], cols[c])
		}
	}
}

func recordRemoteNodeDiag(cs *ConstraintSet, nid int32, arm [3]float64, prior Mat3, kind model.ConstraintKind) {
	radProj := IdentityMat3
	if norm3(arm) > 1e-9 {
		radProj = subtractRank1Projector(IdentityMat3, normalize3(arm))
	}
	cs.DiagProjectors[nid] = ComposeOrthogonalProjectors(prior, radProj)
	cs.Projectors[nid] = IdentityMat3
	cs.ConstrainedNodes = append(cs.ConstrainedNodes, ConstraintNode{NodeID: nid, Kind: kind, Projector: cs.DiagProjectors[nid]})
}

func orthonormalizeCoupledModes(cols []CoupledMode) []CoupledMode {
	var basis []CoupledMode
	for _, col := range cols {
		v := append(CoupledMode(nil), col...)
		for _, q := range basis {
			proj := coupledDot(q, v)
			for i := range v {
				v[i] = subVec(v[i], scaleVec(q[i], proj))
			}
		}
		if nrm := math.Sqrt(coupledDot(v, v)); nrm > 1e-9 {
			for i := range v {
				v[i] = scaleVec(v[i], 1.0/nrm)
			}
			basis = append(basis, v)
		}
	}
	return basis
}

func coupledDot(a, b CoupledMode) float64 {
	var s float64
	for i := range a {
		s += dotVec(a[i], b[i])
	}
	return s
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
