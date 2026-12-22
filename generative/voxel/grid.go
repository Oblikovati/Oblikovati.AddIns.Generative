// SPDX-License-Identifier: Apache-2.0

package voxel

import (
	"fmt"
	"math"
	"sort"

	"oblikovati.org/generative/generative/model"
)

const (
	// BrickEdge is the side length (8 voxels) of one sparse narrow-band brick (#7).
	BrickEdge = 8
	// BrickVoxels is the voxel count (512) inside one 8x8x8 sparse brick.
	BrickVoxels = BrickEdge * BrickEdge * BrickEdge
	// MultigridLevels is the largest hierarchy depth (h -> 2h -> 4h -> 8h -> 16h). A solver
	// uses the last level only when 8h is still too large for a direct solve (#16).
	MultigridLevels = 5
)

// VoxelFlag classifies every voxel center in the design space (#7).
type VoxelFlag uint8

const (
	// FlagVoid marks exterior empty space outside the active design envelope.
	FlagVoid VoxelFlag = 0
	// FlagDesign marks optimizable design-space material.
	FlagDesign VoxelFlag = 1
	// FlagPreserve marks frozen solid Preserve regions (rho = 1).
	FlagPreserve VoxelFlag = 2
	// FlagObstacle marks keep-out Obstacle void regions (zero active DOF storage).
	FlagObstacle VoxelFlag = 3
	// FlagStartingShape marks voxels inside an explicit Starting Shape seed body.
	FlagStartingShape VoxelFlag = 4
)

// BrickCoord addresses an 8x8x8 brick in coarse brick-grid coordinates.
type BrickCoord struct {
	BX, BY, BZ int
}

// Brick stores 512 voxel classifications, narrow-band signed distances phi0 (mm),
// 8 hex corner node IDs per voxel, and 26-neighbor halo brick indices (#7).
type Brick struct {
	Index     int
	Coord     BrickCoord
	HasActive bool
	Flags     [BrickVoxels]VoxelFlag
	Phi0MM    [BrickVoxels]float32
	ElemNodes [BrickVoxels][8]int32
	Neighbors [27]int32
}

// MGLevel stores one coarse geometric multigrid level (2h, 4h, 8h) restricted
// from the fine h sparse brick grid (#7, #9, #10).
type MGLevel struct {
	Scale          int
	PitchMM        float64
	Dims           [3]int
	NodeCoords     [][3]float64
	ElemNodes      [][8]int32
	ElemFineSource [][]int32
	FineToCoarse   [][8]int32
	FineWeights    [][8]float64
}

// BrickGrid is a two-level spatial page-table + active 8x8x8 sparse brick store
// allocating zero active DOF storage for pure-Obstacle or exterior void bricks (#7).
type BrickGrid struct {
	OriginMM     [3]float64
	PitchMM      float64
	NarrowBandMM float64
	BrickDims    [3]int
	VoxelDims    [3]int
	PageTable    []int32
	Bricks       []Brick
	NodeCoords   [][3]float64
	Levels       [MultigridLevels]MGLevel
}

// DomainInput bundles welded role meshes, voxel pitch, and symmetry planes for discretization.
// When ExactEnvelope is true (or StartingShape meshes are present), zero implicit
// bounding padding is added and voxels outside all Preserves/StartingShapes are FlagVoid.
type DomainInput struct {
	Meshes         []*WeldedMesh
	PitchMM        float64
	PaddingMM      float64
	ExactEnvelope  bool
	NarrowBandMM   float64
	SymmetryPlanes []model.SymmetryPlane
	// Keep limits the design voxels to a band around a known design; nil keeps all (#16).
	Keep func(pMM [3]float64) bool
}

// ClassifiedBrick carries pre-classified flags and SDFs (e.g. from Vulkan GPU) for one brick.
type ClassifiedBrick struct {
	Coord  BrickCoord
	Flags  [BrickVoxels]VoxelFlag
	Phi0MM [BrickVoxels]float32
}

// LocalVoxelOffset maps (lx, ly, lz) in [0, 8)^3 to a flat [0, 512) brick slot.
//
//	slot := voxel.LocalVoxelOffset(1, 2, 3)
func LocalVoxelOffset(lx, ly, lz int) int {
	return (lz*BrickEdge+ly)*BrickEdge + lx
}

// IsSolidElement reports whether flag participates as an active finite element.
//
//	active := voxel.IsSolidElement(voxel.FlagPreserve)
func IsSolidElement(flag VoxelFlag) bool {
	return flag == FlagDesign || flag == FlagPreserve || flag == FlagStartingShape
}

// ComputeDomainBounds computes the brick-aligned origin and brick dimensions
// covering the union of Preserves + Starting Shapes (padded when no Starting Shape exists).
//
//	origin, brickDims, err := voxel.ComputeDomainBounds(input)
func ComputeDomainBounds(in DomainInput) ([3]float64, [3]int, error) {
	if in.PitchMM <= 0 || math.IsNaN(in.PitchMM) {
		return [3]float64{}, [3]int{}, fmt.Errorf("voxel: invalid PitchMM=%v (expected > 0)", in.PitchMM)
	}
	lo, hi, hasSeed, ok := UnionActiveEnvelope(in.Meshes)
	if !ok {
		return [3]float64{}, [3]int{}, fmt.Errorf("voxel: DomainInput has %d meshes with 0 Preserve/StartingShape bodies (expected >= 1 Preserve or StartingShape mesh)", len(in.Meshes))
	}
	pad := effectivePadding(in.PaddingMM, in.PitchMM, hasSeed || in.ExactEnvelope)
	return padAndSizeBrickBounds(lo, hi, pad, in.PitchMM)
}

func effectivePadding(padMM, pitchMM float64, hasSeed bool) float64 {
	if !hasSeed && padMM <= 0 {
		return 2.0 * pitchMM
	}
	return padMM
}

func padAndSizeBrickBounds(lo, hi [3]float64, pad, pitchMM float64) ([3]float64, [3]int, error) {
	span := float64(BrickEdge) * pitchMM
	var dims [3]int
	for a := range 3 {
		lo[a] -= pad
		hi[a] += pad
		dims[a] = max(1, int(math.Ceil((hi[a]-lo[a])/span)))
	}
	return lo, dims, nil
}

// BuildBrickGridCPU discretizes DomainInput on the CPU using BVH 3-axis ray-parity
// voting + exact narrow-band SDF, prunes pure-Obstacle/Void bricks so they allocate
// zero active DOFs, enforces symmetry reflections, and builds the MG hierarchy (#7).
//
//	grid, err := voxel.BuildBrickGridCPU(input)
func BuildBrickGridCPU(in DomainInput) (*BrickGrid, error) {
	origin, brickDims, err := ComputeDomainBounds(in)
	if err != nil {
		return nil, err
	}
	band := in.NarrowBandMM
	if band <= 0 {
		band = 3.0 * in.PitchMM
	}
	roleBVHs := buildRoleBVHs(in.Meshes)
	keepObs := len(in.SymmetryPlanes) > 0
	candidates := classifyAllCandidateBricksCPU(origin, in.PitchMM, band, brickDims, roleBVHs, in.ExactEnvelope, keepObs)
	KeepBand(origin, in.PitchMM, candidates, in.Keep)
	return AssembleSparseGridWithBand(origin, in.PitchMM, band, brickDims, candidates, in.SymmetryPlanes), nil
}

// AssembleSparseGrid constructs the sparse page table, active bricks, 1-brick
// neighbor halo links, symmetry-reflected masks, active hex8 DOF numbering, and
// the multigrid restriction hierarchy from pre-classified bricks (#7).
//
//	grid := voxel.AssembleSparseGrid(origin, 2.0, dims, bricks, planes)
func AssembleSparseGrid(origin [3]float64, pitchMM float64, brickDims [3]int, classified []ClassifiedBrick, sym []model.SymmetryPlane) *BrickGrid {
	return AssembleSparseGridWithBand(origin, pitchMM, 3.0*pitchMM, brickDims, classified, sym)
}

// AssembleSparseGridWithBand constructs a BrickGrid preserving explicit narrowBandMM.
//
//	grid := voxel.AssembleSparseGridWithBand(origin, 2.0, 6.0, dims, bricks, planes)
func AssembleSparseGridWithBand(origin [3]float64, pitchMM, narrowBandMM float64, brickDims [3]int, classified []ClassifiedBrick, sym []model.SymmetryPlane) *BrickGrid {
	if narrowBandMM <= 0 {
		narrowBandMM = 3.0 * pitchMM
	}
	g := newEmptyBrickGrid(origin, pitchMM, narrowBandMM, brickDims)
	g.insertClassifiedBricks(classified, len(sym) > 0)
	g.enforceSymmetryPlanes(sym)
	g.prunePureObstacleBricks()
	g.linkBrickHalos()
	g.numberActiveNodes()
	g.buildMultigridHierarchy()
	return g
}

func newEmptyBrickGrid(origin [3]float64, pitchMM, narrowBandMM float64, brickDims [3]int) *BrickGrid {
	pt := make([]int32, brickDims[0]*brickDims[1]*brickDims[2])
	for i := range pt {
		pt[i] = -1
	}
	return &BrickGrid{
		OriginMM:     origin,
		PitchMM:      pitchMM,
		NarrowBandMM: narrowBandMM,
		BrickDims:    brickDims,
		VoxelDims:    [3]int{brickDims[0] * BrickEdge, brickDims[1] * BrickEdge, brickDims[2] * BrickEdge},
		PageTable:    pt,
	}
}

func (g *BrickGrid) insertClassifiedBricks(classified []ClassifiedBrick, keepObstacle bool) {
	ordered := append([]ClassifiedBrick(nil), classified...)
	sort.Slice(ordered, func(i, j int) bool { return compareBrickCoord(ordered[i].Coord, ordered[j].Coord) })
	for _, cb := range ordered {
		active := brickHasActiveVoxels(cb.Flags)
		if !active && (!keepObstacle || !brickHasNonVoidVoxels(cb.Flags)) {
			continue
		}
		if prev := g.BrickAt(cb.Coord); prev != nil {
			prev.Flags, prev.Phi0MM, prev.HasActive = cb.Flags, cb.Phi0MM, active
			continue
		}
		idx := len(g.Bricks)
		g.PageTable[g.pageOffset(cb.Coord)] = int32(idx)
		g.Bricks = append(g.Bricks, Brick{Index: idx, Coord: cb.Coord, HasActive: active, Flags: cb.Flags, Phi0MM: cb.Phi0MM})
	}
}

// BrickAt returns a pointer to the allocated active Brick at c, or nil if pruned/void.
//
//	b := grid.BrickAt(voxel.BrickCoord{BX: 0, BY: 0, BZ: 0})
func (g *BrickGrid) BrickAt(c BrickCoord) *Brick {
	if c.BX < 0 || c.BY < 0 || c.BZ < 0 || c.BX >= g.BrickDims[0] || c.BY >= g.BrickDims[1] || c.BZ >= g.BrickDims[2] {
		return nil
	}
	id := g.PageTable[g.pageOffset(c)]
	if id < 0 {
		return nil
	}
	return &g.Bricks[id]
}

// VoxelFlagAt queries the classification of global voxel (vx, vy, vz), returning FlagVoid for pruned bricks.
//
//	flag := grid.VoxelFlagAt(4, 4, 4)
func (g *BrickGrid) VoxelFlagAt(vx, vy, vz int) VoxelFlag {
	if vx < 0 || vy < 0 || vz < 0 || vx >= g.VoxelDims[0] || vy >= g.VoxelDims[1] || vz >= g.VoxelDims[2] {
		return FlagVoid
	}
	b := g.BrickAt(BrickCoord{vx / BrickEdge, vy / BrickEdge, vz / BrickEdge})
	if b == nil {
		return FlagVoid
	}
	return b.Flags[LocalVoxelOffset(vx%BrickEdge, vy%BrickEdge, vz%BrickEdge)]
}

// ActiveElementCount returns the total number of active H8 elements across all sparse bricks.
//
//	elems := grid.ActiveElementCount()
func (g *BrickGrid) ActiveElementCount() int {
	return len(g.Levels[0].ElemNodes)
}

// ActiveDOFCount returns 3 * len(NodeCoords), the total active displacement DOFs.
//
//	dofs := grid.ActiveDOFCount()
func (g *BrickGrid) ActiveDOFCount() int {
	return 3 * len(g.NodeCoords)
}

// VoxelCenterMM returns the world-space center (mm) of global voxel (vx, vy, vz).
//
//	pt := grid.VoxelCenterMM(0, 0, 0)
func (g *BrickGrid) VoxelCenterMM(vx, vy, vz int) [3]float64 {
	return [3]float64{
		g.OriginMM[0] + (float64(vx)+0.5)*g.PitchMM,
		g.OriginMM[1] + (float64(vy)+0.5)*g.PitchMM,
		g.OriginMM[2] + (float64(vz)+0.5)*g.PitchMM,
	}
}

// ForEachSolidVoxel visits every active solid H8 voxel in canonical element order,
// passing its 0-based active element index, global voxel coordinates (vx, vy, vz), and flag.
//
//	grid.ForEachSolidVoxel(func(elemIdx, vx, vy, vz int, flag voxel.VoxelFlag) {})
func (g *BrickGrid) ForEachSolidVoxel(visit func(elemIdx, vx, vy, vz int, flag VoxelFlag)) {
	elemIdx := 0
	for bi := range g.Bricks {
		elemIdx = visitBrickSolidVoxels(&g.Bricks[bi], elemIdx, visit)
	}
}

func visitBrickSolidVoxels(b *Brick, elemIdx int, visit func(elemIdx, vx, vy, vz int, flag VoxelFlag)) int {
	for slot, f := range b.Flags {
		if !IsSolidElement(f) {
			continue
		}
		vx, vy, vz := globalVoxelCoord(b.Coord, slot)
		visit(elemIdx, vx, vy, vz, f)
		elemIdx++
	}
	return elemIdx
}

func globalVoxelCoord(bc BrickCoord, slot int) (int, int, int) {
	return bc.BX*BrickEdge + slot%BrickEdge,
		bc.BY*BrickEdge + (slot/BrickEdge)%BrickEdge,
		bc.BZ*BrickEdge + slot/(BrickEdge*BrickEdge)
}

func (g *BrickGrid) pageOffset(c BrickCoord) int {
	return (c.BZ*g.BrickDims[1]+c.BY)*g.BrickDims[0] + c.BX
}
