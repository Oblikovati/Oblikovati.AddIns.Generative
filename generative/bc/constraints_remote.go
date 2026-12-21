// SPDX-License-Identifier: Apache-2.0

package bc

import (
	"math"
	"slices"

	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/voxel"
)

type unlockedRemoteSpec struct {
	xr      [3]float64
	targets []faceNodeMatch
	nodeSet map[int32]bool
}

func assembleUnlockedRemoteComponents(cs *ConstraintSet, grid *voxel.BrickGrid, specs []unlockedRemoteSpec) {
	if len(specs) == 0 {
		return
	}
	canonicalizeRemoteSpecs(specs)
	for _, comp := range connectedRemoteComponents(specs) {
		assembleOneRemoteComponent(cs, grid, comp)
	}
}

func canonicalizeRemoteSpecs(specs []unlockedRemoteSpec) {
	slices.SortFunc(specs, func(a, b unlockedRemoteSpec) int {
		for k := range 3 {
			if a.xr[k] != b.xr[k] {
				return cmpFloat(a.xr[k], b.xr[k])
			}
		}
		return int(firstTargetNode(a.targets) - firstTargetNode(b.targets))
	})
}

func cmpFloat(a, b float64) int {
	if a < b {
		return -1
	}
	return 1
}

func firstTargetNode(targets []faceNodeMatch) int32 {
	if len(targets) == 0 {
		return -1
	}
	return targets[0].nodeID
}

func connectedRemoteComponents(specs []unlockedRemoteSpec) [][]unlockedRemoteSpec {
	visited := make([]bool, len(specs))
	var comps [][]unlockedRemoteSpec
	for i := range specs {
		if !visited[i] {
			comps = append(comps, bfsRemoteComponent(specs, visited, i))
		}
	}
	return comps
}

func bfsRemoteComponent(specs []unlockedRemoteSpec, visited []bool, seed int) []unlockedRemoteSpec {
	visited[seed] = true
	queue := []int{seed}
	var idxs []int
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		idxs = append(idxs, cur)
		queue = enqueueOverlappingSpecs(specs, visited, cur, queue)
	}
	slices.Sort(idxs)
	out := make([]unlockedRemoteSpec, len(idxs))
	for i, idx := range idxs {
		out[i] = specs[idx]
	}
	return out
}

func enqueueOverlappingSpecs(specs []unlockedRemoteSpec, visited []bool, cur int, queue []int) []int {
	for j := range specs {
		if !visited[j] && remoteSpecsShareNode(specs[cur], specs[j]) {
			visited[j] = true
			queue = append(queue, j)
		}
	}
	return queue
}

func remoteSpecsShareNode(a, b unlockedRemoteSpec) bool {
	for _, t := range a.targets {
		if b.nodeSet[t.nodeID] {
			return true
		}
	}
	return false
}

func assembleOneRemoteComponent(cs *ConstraintSet, grid *voxel.BrickGrid, comp []unlockedRemoteSpec) {
	unionNodes, members := collectComponentNodes(comp)
	if len(unionNodes) == 0 {
		return
	}
	hMat, maxArmSq := buildComponentPenaltyMatrix(cs, grid, comp, unionNodes, members)
	nullVecs := jacobiNullspaceSymN(hMat, max(maxArmSq*1e-11, 1e-14))
	rawModes := evaluateComponentModes(grid, comp, unionNodes, members, nullVecs)
	basis := orthonormalizeCoupledModes(rawModes)
	commitRemoteComponent(cs, grid, comp, unionNodes, members, basis)
}

func collectComponentNodes(comp []unlockedRemoteSpec) ([]int32, map[int32][]int) {
	members := make(map[int32][]int)
	for mIdx, sp := range comp {
		for _, t := range sp.targets {
			members[t.nodeID] = append(members[t.nodeID], mIdx)
		}
	}
	unionNodes := make([]int32, 0, len(members))
	for nid := range members {
		unionNodes = append(unionNodes, nid)
	}
	slices.Sort(unionNodes)
	return unionNodes, members
}

func buildComponentPenaltyMatrix(cs *ConstraintSet, grid *voxel.BrickGrid, comp []unlockedRemoteSpec, unionNodes []int32, members map[int32][]int) ([][]float64, float64) {
	dim := 3 * len(comp)
	hMat := newSquareMatrix(dim)
	var maxArmSq float64
	for mIdx, sp := range comp {
		maxArmSq = max(maxArmSq, addPriorProjectorPenalties(hMat, cs, grid, sp, 3*mIdx))
	}
	for _, nid := range unionNodes {
		if ms := members[nid]; len(ms) >= 2 {
			addSharedNodeCompatibility(hMat, grid.NodeCoords[nid], comp, ms)
		}
	}
	return hMat, maxArmSq
}

func addPriorProjectorPenalties(hMat [][]float64, cs *ConstraintSet, grid *voxel.BrickGrid, sp unlockedRemoteSpec, off int) float64 {
	var maxArmSq float64
	for _, t := range sp.targets {
		arm := voxel.Sub3(grid.NodeCoords[t.nodeID], sp.xr)
		maxArmSq = max(maxArmSq, voxel.Dot3(arm, arm))
		if p := cs.Projectors[t.nodeID]; p != IdentityMat3 {
			addSingleBlockPenalty(hMat, off, p, arm)
		}
	}
	return maxArmSq
}

func addSingleBlockPenalty(hMat [][]float64, off int, p Mat3, arm [3]float64) {
	var cols [3][3]float64
	for a, ea := range [3][3]float64{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}} {
		u := voxel.Cross3Vec(ea, arm)
		cols[a] = voxel.Sub3(u, mulMat3Vec(p, u))
	}
	for rc := range 9 {
		r, c := rc/3, rc%3
		hMat[off+r][off+c] += voxel.Dot3(cols[r], cols[c])
	}
}

func addSharedNodeCompatibility(hMat [][]float64, pt [3]float64, comp []unlockedRemoteSpec, ms []int) {
	m0 := ms[0]
	arm0 := voxel.Sub3(pt, comp[m0].xr)
	for _, ma := range ms[1:] {
		armA := voxel.Sub3(pt, comp[ma].xr)
		addPairwiseArmEquality(hMat, 3*m0, arm0, 3*ma, armA)
	}
}

func addPairwiseArmEquality(hMat [][]float64, off0 int, arm0 [3]float64, offA int, armA [3]float64) {
	var c0, cA [3][3]float64
	for a, ea := range [3][3]float64{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}} {
		c0[a] = voxel.Scale3(voxel.Cross3Vec(ea, arm0), -1.0)
		cA[a] = voxel.Cross3Vec(ea, armA)
	}
	for rc := range 9 {
		r, c := rc/3, rc%3
		hMat[off0+r][off0+c] += voxel.Dot3(c0[r], c0[c])
		hMat[offA+r][offA+c] += voxel.Dot3(cA[r], cA[c])
		cross := voxel.Dot3(c0[r], cA[c])
		hMat[off0+r][offA+c] += cross
		hMat[offA+c][off0+r] += cross
	}
}

func evaluateComponentModes(grid *voxel.BrickGrid, comp []unlockedRemoteSpec, unionNodes []int32, members map[int32][]int, nullVecs [][]float64) []CoupledMode {
	raw := make([]CoupledMode, len(nullVecs))
	for k, vec := range nullVecs {
		mode := make(CoupledMode, len(unionNodes))
		for i, nid := range unionNodes {
			m0 := members[nid][0]
			omega := [3]float64{vec[3*m0], vec[3*m0+1], vec[3*m0+2]}
			mode[i] = voxel.Cross3Vec(omega, voxel.Sub3(grid.NodeCoords[nid], comp[m0].xr))
		}
		raw[k] = mode
	}
	return raw
}

func commitRemoteComponent(cs *ConstraintSet, grid *voxel.BrickGrid, comp []unlockedRemoteSpec, unionNodes []int32, members map[int32][]int, basis []CoupledMode) {
	if len(basis) == 0 {
		for _, nid := range unionNodes {
			setNodeProjector(cs, nid, model.ConstraintRemote, ZeroMat3)
		}
		return
	}
	activeIdx, activeNodes := filterMovingCoupledNodes(cs, grid, comp, unionNodes, members, basis)
	if len(activeNodes) == 0 {
		return
	}
	trimmed := trimCoupledModes(basis, activeIdx)
	cs.CoupledGroups = append(cs.CoupledGroups, CoupledGroup{Nodes: activeNodes, Basis: trimmed})
}

func filterMovingCoupledNodes(cs *ConstraintSet, grid *voxel.BrickGrid, comp []unlockedRemoteSpec, unionNodes []int32, members map[int32][]int, basis []CoupledMode) ([]int, []int32) {
	var activeIdx []int
	var activeNodes []int32
	for i, nid := range unionNodes {
		if nodeModeEnergy(basis, i) <= 1e-18 {
			setNodeProjector(cs, nid, model.ConstraintRemote, ZeroMat3)
			continue
		}
		activeIdx = append(activeIdx, i)
		activeNodes = append(activeNodes, nid)
		recordComponentNodeDiag(cs, nid, grid.NodeCoords[nid], comp, members[nid])
	}
	return activeIdx, activeNodes
}

func nodeModeEnergy(basis []CoupledMode, idx int) float64 {
	var sum float64
	for _, m := range basis {
		sum += voxel.Dot3(m[idx], m[idx])
	}
	return sum
}

func trimCoupledModes(basis []CoupledMode, activeIdx []int) []CoupledMode {
	out := make([]CoupledMode, len(basis))
	for k, m := range basis {
		cm := make(CoupledMode, len(activeIdx))
		for j, src := range activeIdx {
			cm[j] = m[src]
		}
		out[k] = cm
	}
	return out
}

func recordComponentNodeDiag(cs *ConstraintSet, nid int32, pt [3]float64, comp []unlockedRemoteSpec, ms []int) {
	diag := cs.Projectors[nid]
	for _, mIdx := range ms {
		arm := voxel.Sub3(pt, comp[mIdx].xr)
		if voxel.Norm3(arm) > 1e-9 {
			diag = ComposeOrthogonalProjectors(diag, subtractRank1Projector(IdentityMat3, normalize3(arm)))
		}
	}
	cs.DiagProjectors[nid] = diag
	cs.Projectors[nid] = IdentityMat3
	cs.ConstrainedNodes = append(cs.ConstrainedNodes, ConstraintNode{NodeID: nid, Kind: model.ConstraintRemote, Projector: diag})
}

func newSquareMatrix(n int) [][]float64 {
	m := make([][]float64, n)
	for i := range n {
		m[i] = make([]float64, n)
	}
	return m
}

func jacobiNullspaceSymN(a [][]float64, tol float64) [][]float64 {
	n := len(a)
	v := newIdentityMatrixN(n)
	for range 12 * n {
		p, q, best := largestOffDiagN(a)
		if best < 1e-14 {
			break
		}
		jacobiRotateN(a, v, p, q)
	}
	var nullVecs [][]float64
	for col := range n {
		if math.Abs(a[col][col]) <= tol {
			nullVecs = append(nullVecs, extractColumnN(v, col))
		}
	}
	return nullVecs
}

func newIdentityMatrixN(n int) [][]float64 {
	v := newSquareMatrix(n)
	for i := range n {
		v[i][i] = 1.0
	}
	return v
}

func largestOffDiagN(a [][]float64) (int, int, float64) {
	n := len(a)
	p, q, best := 0, 0, 0.0
	for r := range n {
		p, q, best = scanRowOffDiagN(a[r], r, p, q, best)
	}
	return p, q, best
}

func scanRowOffDiagN(row []float64, r, p, q int, best float64) (int, int, float64) {
	for c := r + 1; c < len(row); c++ {
		if val := math.Abs(row[c]); val > best {
			p, q, best = r, c, val
		}
	}
	return p, q, best
}

func jacobiRotateN(a, v [][]float64, p, q int) {
	c, s := jacobiCosSin((a[q][q] - a[p][p]) / (2.0 * a[p][q]))
	app, aqq, apq := a[p][p], a[q][q], a[p][q]
	a[p][p] = c*c*app - 2*s*c*apq + s*s*aqq
	a[q][q] = s*s*app + 2*s*c*apq + c*c*aqq
	a[p][q], a[q][p] = 0, 0
	for i := range len(a) {
		if i != p && i != q {
			aip, aiq := a[i][p], a[i][q]
			a[i][p], a[p][i] = c*aip-s*aiq, c*aip-s*aiq
			a[i][q], a[q][i] = s*aip+c*aiq, s*aip+c*aiq
		}
		vip, viq := v[i][p], v[i][q]
		v[i][p], v[i][q] = c*vip-s*viq, s*vip+c*viq
	}
}

func extractColumnN(v [][]float64, col int) []float64 {
	out := make([]float64, len(v))
	for i := range v {
		out[i] = v[i][col]
	}
	return out
}
