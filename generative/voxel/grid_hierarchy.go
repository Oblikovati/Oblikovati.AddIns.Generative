// SPDX-License-Identifier: Apache-2.0

package voxel

import (
	"math"

	"oblikovati.org/generative/generative/model"
)

type roleBVHSet struct {
	preserves []*BVH
	obstacles []*BVH
	starters  []*BVH
}

// UnionActiveEnvelope computes the combined bounding box (mm) across all
// Preserve and StartingShape meshes in meshes (#7, #10).
//
//	lo, hi, hasStarter, ok := voxel.UnionActiveEnvelope(meshes)
func UnionActiveEnvelope(meshes []*WeldedMesh) (lo, hi [3]float64, hasStarter, ok bool) {
	for _, m := range meshes {
		if m == nil || (m.Role != model.RolePreserve && m.Role != model.RoleStartingShape) {
			continue
		}
		if m.Role == model.RoleStartingShape {
			hasStarter = true
		}
		if !ok {
			lo, hi, ok = m.MinMM, m.MaxMM, true
			continue
		}
		lo, hi = unionBox(lo, hi, m.MinMM, m.MaxMM)
	}
	return lo, hi, hasStarter, ok
}

func buildRoleBVHs(meshes []*WeldedMesh) roleBVHSet {
	var set roleBVHSet
	for _, m := range meshes {
		if m == nil || len(m.Tris) == 0 {
			continue
		}
		tree := BuildBVH(m)
		switch m.Role {
		case model.RolePreserve:
			set.preserves = append(set.preserves, tree)
		case model.RoleObstacle:
			set.obstacles = append(set.obstacles, tree)
		case model.RoleStartingShape:
			set.starters = append(set.starters, tree)
		}
	}
	return set
}

func classifyAllCandidateBricksCPU(origin [3]float64, pitch, band float64, dims [3]int, set roleBVHSet, exactEnv, keepObstacle bool) []ClassifiedBrick {
	strictVoidOutside := len(set.starters) > 0 || exactEnv
	nx, ny, total := dims[0], dims[1], dims[0]*dims[1]*dims[2]
	var out []ClassifiedBrick
	for idx := range total {
		bc := BrickCoord{BX: idx % nx, BY: (idx / nx) % ny, BZ: idx / (nx * ny)}
		cb := classifySingleBrickCPU(origin, pitch, band, bc, set, strictVoidOutside)
		if brickHasActiveVoxels(cb.Flags) || (keepObstacle && brickHasNonVoidVoxels(cb.Flags)) {
			out = append(out, cb)
		}
	}
	return out
}

func classifySingleBrickCPU(origin [3]float64, pitch, band float64, bc BrickCoord, set roleBVHSet, hasStarters bool) ClassifiedBrick {
	cb := ClassifiedBrick{Coord: bc}
	for slot := range BrickVoxels {
		lx, ly, lz := slot%BrickEdge, (slot/BrickEdge)%BrickEdge, slot/(BrickEdge*BrickEdge)
		vx, vy, vz := bc.BX*BrickEdge+lx, bc.BY*BrickEdge+ly, bc.BZ*BrickEdge+lz
		pt := [3]float64{
			origin[0] + (float64(vx)+0.5)*pitch,
			origin[1] + (float64(vy)+0.5)*pitch,
			origin[2] + (float64(vz)+0.5)*pitch,
		}
		flag, phi := classifyPointCPU(pt, band, set, hasStarters)
		cb.Flags[slot] = flag
		cb.Phi0MM[slot] = float32(phi)
	}
	return cb
}

func classifyPointCPU(pt [3]float64, band float64, set roleBVHSet, hasStarters bool) (VoxelFlag, float64) {
	inObs, obsPhi := evalBVHUnion(pt, band, set.obstacles)
	if inObs {
		return FlagObstacle, -obsPhi
	}
	inPres, presPhi := evalBVHUnion(pt, band, set.preserves)
	if inPres {
		return FlagPreserve, max(presPhi, -obsPhi)
	}
	if hasStarters {
		inStart, startPhi := evalBVHUnion(pt, band, set.starters)
		solidPhi := max(min(presPhi, startPhi), -obsPhi)
		if inStart {
			return FlagStartingShape, solidPhi
		}
		return FlagVoid, solidPhi
	}
	return FlagDesign, -min(obsPhi, band)
}

func evalBVHUnion(pt [3]float64, band float64, trees []*BVH) (bool, float64) {
	if len(trees) == 0 {
		return false, band
	}
	bestPhi, insideAny := band, false
	for _, t := range trees {
		in, phi := t.ClassifyAndSDF(pt, band)
		if in {
			insideAny = true
		}
		bestPhi = min(bestPhi, phi)
	}
	return insideAny, bestPhi
}

func brickHasActiveVoxels(flags [BrickVoxels]VoxelFlag) bool {
	for _, f := range flags {
		if IsSolidElement(f) {
			return true
		}
	}
	return false
}

func brickHasNonVoidVoxels(flags [BrickVoxels]VoxelFlag) bool {
	for _, f := range flags {
		if f != FlagVoid {
			return true
		}
	}
	return false
}

func compareBrickCoord(a, b BrickCoord) bool {
	if a.BZ != b.BZ {
		return a.BZ < b.BZ
	}
	if a.BY != b.BY {
		return a.BY < b.BY
	}
	return a.BX < b.BX
}

func (g *BrickGrid) linkBrickHalos() {
	for i := range g.Bricks {
		c := g.Bricks[i].Coord
		for slot := range 27 {
			dx, dy, dz := slot%3-1, (slot/3)%3-1, slot/9-1
			g.Bricks[i].Neighbors[slot] = g.neighborBrickIndex(c.BX+dx, c.BY+dy, c.BZ+dz)
		}
	}
}

func (g *BrickGrid) neighborBrickIndex(bx, by, bz int) int32 {
	nb := g.BrickAt(BrickCoord{bx, by, bz})
	if nb == nil {
		return -1
	}
	return int32(nb.Index)
}

func (g *BrickGrid) enforceSymmetryPlanes(planes []model.SymmetryPlane) {
	for _, sp := range planes {
		if sp.Kind != model.SymmetryCyclic {
			g.applyPlanarSymmetry(sp)
		}
	}
}

type symmetrySnapshot struct {
	pageTable []int32
	bricks    []Brick
	dims      [3]int
	voxelDims [3]int
	originMM  [3]float64
	pitchMM   float64
	bandMM    float32
}

func (g *BrickGrid) snapshotBeforeSymmetry() symmetrySnapshot {
	band := g.NarrowBandMM
	if band <= 0 {
		band = 3.0 * g.PitchMM
	}
	return symmetrySnapshot{
		pageTable: append([]int32(nil), g.PageTable...),
		bricks:    append([]Brick(nil), g.Bricks...),
		dims:      g.BrickDims,
		voxelDims: g.VoxelDims,
		originMM:  g.OriginMM,
		pitchMM:   g.PitchMM,
		bandMM:    float32(band),
	}
}

func (s symmetrySnapshot) lookupReflected(pt [3]float64, orig, norm [3]float64) (VoxelFlag, float32) {
	d := (pt[0]-orig[0])*norm[0] + (pt[1]-orig[1])*norm[1] + (pt[2]-orig[2])*norm[2]
	rx := int(math.Floor((pt[0] - 2*d*norm[0] - s.originMM[0]) / s.pitchMM))
	ry := int(math.Floor((pt[1] - 2*d*norm[1] - s.originMM[1]) / s.pitchMM))
	rz := int(math.Floor((pt[2] - 2*d*norm[2] - s.originMM[2]) / s.pitchMM))
	if rx < 0 || ry < 0 || rz < 0 || rx >= s.voxelDims[0] || ry >= s.voxelDims[1] || rz >= s.voxelDims[2] {
		return FlagVoid, s.bandMM
	}
	bx, by, bz := rx/BrickEdge, ry/BrickEdge, rz/BrickEdge
	id := s.pageTable[(bz*s.dims[1]+by)*s.dims[0]+bx]
	if id < 0 {
		return FlagVoid, s.bandMM
	}
	slot := LocalVoxelOffset(rx%BrickEdge, ry%BrickEdge, rz%BrickEdge)
	return s.bricks[id].Flags[slot], s.bricks[id].Phi0MM[slot]
}

func (g *BrickGrid) applyPlanarSymmetry(sp model.SymmetryPlane) {
	nLen := math.Sqrt(sp.Normal.X*sp.Normal.X + sp.Normal.Y*sp.Normal.Y + sp.Normal.Z*sp.Normal.Z)
	if nLen <= 1e-12 {
		return
	}
	orig := [3]float64{sp.Origin.X * CMToMM, sp.Origin.Y * CMToMM, sp.Origin.Z * CMToMM}
	norm := [3]float64{sp.Normal.X / nLen, sp.Normal.Y / nLen, sp.Normal.Z / nLen}
	snap := g.snapshotBeforeSymmetry()
	promoted := g.sweepSymmetryBricks(snap, orig, norm)
	g.insertClassifiedBricks(promoted, true)
}

func (g *BrickGrid) sweepSymmetryBricks(snap symmetrySnapshot, orig, norm [3]float64) []ClassifiedBrick {
	nx, ny := g.BrickDims[0], g.BrickDims[1]
	total := nx * ny * g.BrickDims[2]
	var promoted []ClassifiedBrick
	for idx := range total {
		bc := BrickCoord{BX: idx % nx, BY: (idx / nx) % ny, BZ: idx / (nx * ny)}
		if b := g.BrickAt(bc); b != nil {
			g.symmetrizeExistingBrick(snap, b.Index, bc, orig, norm)
		} else if cb, ok := g.symmetrizePrunedBrick(snap, bc, orig, norm); ok {
			promoted = append(promoted, cb)
		}
	}
	return promoted
}

func (g *BrickGrid) symmetrizeExistingBrick(snap symmetrySnapshot, bi int, bc BrickCoord, orig, norm [3]float64) {
	for slot := range BrickVoxels {
		lx, ly, lz := slot%BrickEdge, (slot/BrickEdge)%BrickEdge, slot/(BrickEdge*BrickEdge)
		pt := g.VoxelCenterMM(bc.BX*BrickEdge+lx, bc.BY*BrickEdge+ly, bc.BZ*BrickEdge+lz)
		mf, mphi := snap.lookupReflected(pt, orig, norm)
		nf, nphi := mergeSymmetricVoxel(g.Bricks[bi].Flags[slot], g.Bricks[bi].Phi0MM[slot], mf, mphi)
		g.Bricks[bi].Flags[slot] = nf
		g.Bricks[bi].Phi0MM[slot] = nphi
	}
	g.Bricks[bi].HasActive = brickHasActiveVoxels(g.Bricks[bi].Flags)
}

func (g *BrickGrid) symmetrizePrunedBrick(snap symmetrySnapshot, bc BrickCoord, orig, norm [3]float64) (ClassifiedBrick, bool) {
	cb := ClassifiedBrick{Coord: bc}
	hasRelevant := false
	for slot := range BrickVoxels {
		lx, ly, lz := slot%BrickEdge, (slot/BrickEdge)%BrickEdge, slot/(BrickEdge*BrickEdge)
		pt := g.VoxelCenterMM(bc.BX*BrickEdge+lx, bc.BY*BrickEdge+ly, bc.BZ*BrickEdge+lz)
		mf, mphi := snap.lookupReflected(pt, orig, norm)
		nf, nphi := mergeSymmetricVoxel(FlagVoid, snap.bandMM, mf, mphi)
		cb.Flags[slot] = nf
		cb.Phi0MM[slot] = nphi
		if nf != FlagVoid {
			hasRelevant = true
		}
	}
	return cb, hasRelevant
}

func mergeSymmetricVoxel(curFlag VoxelFlag, curPhi float32, mirFlag VoxelFlag, mirPhi float32) (VoxelFlag, float32) {
	if curFlag == FlagObstacle || mirFlag == FlagObstacle {
		return FlagObstacle, pickRolePhi(curFlag, curPhi, mirFlag, mirPhi, FlagObstacle, true)
	}
	for _, role := range [3]VoxelFlag{FlagPreserve, FlagStartingShape, FlagDesign} {
		if curFlag == role || mirFlag == role {
			return role, pickRolePhi(curFlag, curPhi, mirFlag, mirPhi, role, false)
		}
	}
	return FlagVoid, min(curPhi, mirPhi)
}

func pickRolePhi(fA VoxelFlag, phiA float32, fB VoxelFlag, phiB float32, target VoxelFlag, preferMax bool) float32 {
	if fA == target && fB == target {
		if preferMax {
			return max(phiA, phiB)
		}
		return min(phiA, phiB)
	}
	if fA == target {
		return phiA
	}
	return phiB
}

func (g *BrickGrid) prunePureObstacleBricks() {
	kept := g.Bricks[:0]
	for i := range g.PageTable {
		g.PageTable[i] = -1
	}
	for _, b := range g.Bricks {
		if !brickHasActiveVoxels(b.Flags) {
			continue
		}
		b.Index = len(kept)
		g.PageTable[g.pageOffset(b.Coord)] = int32(b.Index)
		kept = append(kept, b)
	}
	g.Bricks = kept
}
