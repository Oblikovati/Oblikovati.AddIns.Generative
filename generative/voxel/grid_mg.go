// SPDX-License-Identifier: Apache-2.0

package voxel

import (
	"math"
	"slices"
)

// hexCornerOffsets enumerates standard H8 right-handed local node corners:
// 0:(0,0,0), 1:(1,0,0), 2:(1,1,0), 3:(0,1,0), 4:(0,0,1), 5:(1,0,1), 6:(1,1,1), 7:(0,1,1).
var hexCornerOffsets = [8][3]int{
	{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0},
	{0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1},
}

var inactiveCorners = [8]int32{-1, -1, -1, -1, -1, -1, -1, -1}

func (g *BrickGrid) numberActiveNodes() {
	nx, ny := g.VoxelDims[0]+1, g.VoxelDims[1]+1
	nodeMap := make(map[int]int32, len(g.Bricks)*BrickVoxels)
	var activeKeys []int
	for bi := range g.Bricks {
		activeKeys = g.collectBrickNodeKeys(bi, nx, ny, nodeMap, activeKeys)
	}
	g.populateSortedNodeCoords(activeKeys, nodeMap, nx, ny)
	g.populateFineElements(nodeMap, nx, ny)
}

func (g *BrickGrid) collectBrickNodeKeys(bi, nx, ny int, nodeMap map[int]int32, keys []int) []int {
	bc := g.Bricks[bi].Coord
	for slot, f := range g.Bricks[bi].Flags {
		if !IsSolidElement(f) {
			g.Bricks[bi].ElemNodes[slot] = inactiveCorners
			continue
		}
		vx := bc.BX*BrickEdge + slot%BrickEdge
		vy := bc.BY*BrickEdge + (slot/BrickEdge)%BrickEdge
		vz := bc.BZ*BrickEdge + slot/(BrickEdge*BrickEdge)
		keys = appendHexCornerKeys(vx, vy, vz, nx, ny, nodeMap, keys)
	}
	return keys
}

func appendHexCornerKeys(vx, vy, vz, nx, ny int, nodeMap map[int]int32, keys []int) []int {
	for _, off := range hexCornerOffsets {
		key := ((vz+off[2])*ny+(vy+off[1]))*nx + (vx + off[0])
		if _, exists := nodeMap[key]; !exists {
			nodeMap[key] = 0
			keys = append(keys, key)
		}
	}
	return keys
}

func (g *BrickGrid) populateSortedNodeCoords(activeKeys []int, nodeMap map[int]int32, nx, ny int) {
	slices.Sort(activeKeys)
	g.NodeCoords = make([][3]float64, len(activeKeys))
	for i, key := range activeKeys {
		nodeMap[key] = int32(i)
		ix, iy, iz := key%nx, (key/nx)%ny, key/(nx*ny)
		g.NodeCoords[i] = [3]float64{
			g.OriginMM[0] + float64(ix)*g.PitchMM,
			g.OriginMM[1] + float64(iy)*g.PitchMM,
			g.OriginMM[2] + float64(iz)*g.PitchMM,
		}
	}
}

func (g *BrickGrid) populateFineElements(nodeMap map[int]int32, nx, ny int) {
	var fineElems [][8]int32
	for bi := range g.Bricks {
		fineElems = g.populateBrickFineElements(bi, nodeMap, nx, ny, fineElems)
	}
	g.Levels[0] = MGLevel{Scale: 1, PitchMM: g.PitchMM, Dims: g.VoxelDims, NodeCoords: g.NodeCoords, ElemNodes: fineElems}
}

func (g *BrickGrid) populateBrickFineElements(bi int, nodeMap map[int]int32, nx, ny int, fineElems [][8]int32) [][8]int32 {
	bc := g.Bricks[bi].Coord
	for slot, f := range g.Bricks[bi].Flags {
		if !IsSolidElement(f) {
			continue
		}
		vx := bc.BX*BrickEdge + slot%BrickEdge
		vy := bc.BY*BrickEdge + (slot/BrickEdge)%BrickEdge
		vz := bc.BZ*BrickEdge + slot/(BrickEdge*BrickEdge)
		corners := resolveCornerIDs(vx, vy, vz, nx, ny, nodeMap)
		g.Bricks[bi].ElemNodes[slot] = corners
		fineElems = append(fineElems, corners)
	}
	return fineElems
}

func resolveCornerIDs(vx, vy, vz, nx, ny int, nodeMap map[int]int32) [8]int32 {
	var corners [8]int32
	for c, off := range hexCornerOffsets {
		corners[c] = nodeMap[((vz+off[2])*ny+(vy+off[1]))*nx+(vx+off[0])]
	}
	return corners
}

type coarseNodeGrid struct {
	origin  [3]float64
	pitch   float64
	dims    [3]int
	nx, ny  int
	nodeMap map[int]int32
}

func (g *BrickGrid) buildMultigridHierarchy() {
	for lvl := 1; lvl < MultigridLevels; lvl++ {
		g.Levels[lvl] = buildCoarseLevel(g.OriginMM, g.Levels[lvl-1])
	}
}

func buildCoarseLevel(origin [3]float64, fine MGLevel) MGLevel {
	dims := [3]int{max(1, (fine.Dims[0]+1)/2), max(1, (fine.Dims[1]+1)/2), max(1, (fine.Dims[2]+1)/2)}
	cg := coarseNodeGrid{origin: origin, pitch: fine.PitchMM * 2.0, dims: dims, nx: dims[0] + 1, ny: dims[1] + 1}
	elemKeys, elemMap := groupCoarseElements(origin, fine, cg.dims)
	var coords [][3]float64
	cg.nodeMap, coords = buildCoarseNodes(cg, elemKeys)
	cElems, sources := buildCoarseElementConnectivity(cg, elemKeys, elemMap)
	f2c, fw := buildTrilinearWeights(cg, fine.NodeCoords)
	return MGLevel{
		Scale: fine.Scale * 2, PitchMM: cg.pitch, Dims: cg.dims, NodeCoords: coords,
		ElemNodes: cElems, ElemFineSource: sources, FineToCoarse: f2c, FineWeights: fw,
	}
}

func groupCoarseElements(origin [3]float64, fine MGLevel, cDims [3]int) ([]int, map[int][]int32) {
	elemMap := make(map[int][]int32)
	var elemKeys []int
	for feIdx, corners := range fine.ElemNodes {
		n0 := fine.NodeCoords[corners[0]]
		fx := clampIdx(int(math.Round((n0[0]-origin[0])/fine.PitchMM)), fine.Dims[0]-1)
		fy := clampIdx(int(math.Round((n0[1]-origin[1])/fine.PitchMM)), fine.Dims[1]-1)
		fz := clampIdx(int(math.Round((n0[2]-origin[2])/fine.PitchMM)), fine.Dims[2]-1)
		cx, cy, cz := min(fx/2, cDims[0]-1), min(fy/2, cDims[1]-1), min(fz/2, cDims[2]-1)
		ek := (cz*cDims[1]+cy)*cDims[0] + cx
		if _, ok := elemMap[ek]; !ok {
			elemKeys = append(elemKeys, ek)
		}
		elemMap[ek] = append(elemMap[ek], int32(feIdx))
	}
	slices.Sort(elemKeys)
	return elemKeys, elemMap
}

func buildCoarseNodes(cg coarseNodeGrid, elemKeys []int) (map[int]int32, [][3]float64) {
	nodeMap := make(map[int]int32)
	var nodeKeys []int
	for _, ek := range elemKeys {
		cx, cy, cz := ek%cg.dims[0], (ek/cg.dims[0])%cg.dims[1], ek/(cg.dims[0]*cg.dims[1])
		nodeKeys = appendHexCornerKeys(cx, cy, cz, cg.nx, cg.ny, nodeMap, nodeKeys)
	}
	slices.Sort(nodeKeys)
	coords := make([][3]float64, len(nodeKeys))
	for i, nk := range nodeKeys {
		nodeMap[nk] = int32(i)
		ix, iy, iz := nk%cg.nx, (nk/cg.nx)%cg.ny, nk/(cg.nx*cg.ny)
		coords[i] = [3]float64{cg.origin[0] + float64(ix)*cg.pitch, cg.origin[1] + float64(iy)*cg.pitch, cg.origin[2] + float64(iz)*cg.pitch}
	}
	return nodeMap, coords
}

func buildCoarseElementConnectivity(cg coarseNodeGrid, elemKeys []int, elemMap map[int][]int32) ([][8]int32, [][]int32) {
	cElems := make([][8]int32, len(elemKeys))
	sources := make([][]int32, len(elemKeys))
	for i, ek := range elemKeys {
		cx, cy, cz := ek%cg.dims[0], (ek/cg.dims[0])%cg.dims[1], ek/(cg.dims[0]*cg.dims[1])
		cElems[i] = resolveCornerIDs(cx, cy, cz, cg.nx, cg.ny, cg.nodeMap)
		sources[i] = elemMap[ek]
	}
	return cElems, sources
}

func buildTrilinearWeights(cg coarseNodeGrid, fineNodes [][3]float64) ([][8]int32, [][8]float64) {
	f2c := make([][8]int32, len(fineNodes))
	fw := make([][8]float64, len(fineNodes))
	for fi, pt := range fineNodes {
		f2c[fi], fw[fi] = trilinearNodeInterp(cg, pt)
	}
	return f2c, fw
}

func trilinearNodeInterp(cg coarseNodeGrid, pt [3]float64) ([8]int32, [8]float64) {
	ux := math.Max(0, math.Min(float64(cg.dims[0]), (pt[0]-cg.origin[0])/cg.pitch))
	uy := math.Max(0, math.Min(float64(cg.dims[1]), (pt[1]-cg.origin[1])/cg.pitch))
	uz := math.Max(0, math.Min(float64(cg.dims[2]), (pt[2]-cg.origin[2])/cg.pitch))
	cx, cy, cz := min(int(math.Floor(ux)), cg.dims[0]-1), min(int(math.Floor(uy)), cg.dims[1]-1), min(int(math.Floor(uz)), cg.dims[2]-1)
	tx, ty, tz := ux-float64(cx), uy-float64(cy), uz-float64(cz)
	var ids [8]int32
	var weights [8]float64
	for c, off := range hexCornerOffsets {
		wx := (1-float64(off[0]))*(1-tx) + float64(off[0])*tx
		wy := (1-float64(off[1]))*(1-ty) + float64(off[1])*ty
		wz := (1-float64(off[2]))*(1-tz) + float64(off[2])*tz
		nk := ((cz+off[2])*cg.ny+(cy+off[1]))*cg.nx + (cx + off[0])
		if cid, ok := cg.nodeMap[nk]; ok {
			ids[c], weights[c] = cid, wx*wy*wz
		} else {
			ids[c] = -1
		}
	}
	return ids, weights
}

func clampIdx(v, hi int) int {
	return min(max(v, 0), hi)
}
