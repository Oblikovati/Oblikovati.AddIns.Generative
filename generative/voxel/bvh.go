// SPDX-License-Identifier: Apache-2.0

package voxel

import (
	"math"
	"sort"
)

// BVHNode is a GPU-friendly AABB tree node for triangle queries.
type BVHNode struct {
	Min   [3]float64
	Max   [3]float64
	Left  int32
	Right int32
	First int32
	Count int32
}

// BVHTri stores pre-fetched world-space triangle vertices in millimeters.
type BVHTri struct {
	A, B, C [3]float64
	FaceTag int32
}

// BVH accelerates exact unsigned point-to-triangle distance and 3-axis ray
// parity classification on both CPU and Vulkan 1.3 GPU (#7).
type BVH struct {
	Nodes []BVHNode
	Tris  []BVHTri
}

type triBound struct {
	tri      BVHTri
	lo, hi   [3]float64
	centroid [3]float64
}

const maxBVHDepth = 28

// BuildBVH constructs a deterministic top-down Longest-Axis Binned SAH BVH over mesh.
//
//	bvh := voxel.BuildBVH(mesh)
func BuildBVH(mesh *WeldedMesh) *BVH {
	if mesh == nil || len(mesh.Tris) == 0 {
		return &BVH{}
	}
	items := buildTriBounds(mesh)
	bvh := &BVH{Nodes: make([]BVHNode, 0, 2*len(items)), Tris: make([]BVHTri, len(items))}
	buildBVHRec(bvh, items, 0, len(items), 0)
	for i, it := range items {
		bvh.Tris[i] = it.tri
	}
	return bvh
}

// ClassifyAndSDF evaluates 3-axis (+X, +Y, +Z) ray-parity majority voting for
// inside/outside containment and exact signed distance phi(p) in millimeters (#7).
//
//	inside, phi := bvh.ClassifyAndSDF([3]float64{0, 0, 0}, 6.0)
func (b *BVH) ClassifyAndSDF(p [3]float64, bandMM float64) (bool, float64) {
	if b == nil || len(b.Nodes) == 0 {
		return false, bandMM
	}
	inside := b.isInsideMajority(p)
	dist := b.unsignedDistance(p, bandMM)
	if inside {
		return true, -dist
	}
	return false, dist
}

// PackGPU serializes BVH nodes and triangles into flat float32/int32 arrays
// matching gpu/shaders/voxelize_bvh.comp std430 buffers.
//
//	nodeBounds, nodeMeta, triVerts := bvh.PackGPU()
func (b *BVH) PackGPU() (nodeBounds []float32, nodeMeta []int32, triVerts []float32) {
	nodeBounds = make([]float32, len(b.Nodes)*8)
	nodeMeta = make([]int32, len(b.Nodes)*4)
	for i, n := range b.Nodes {
		packBVHNode(nodeBounds[8*i:8*(i+1)], nodeMeta[4*i:4*(i+1)], n)
	}
	triVerts = make([]float32, len(b.Tris)*12)
	for i, t := range b.Tris {
		packTriVerts(triVerts[12*i:12*(i+1)], t)
	}
	return nodeBounds, nodeMeta, triVerts
}

func packBVHNode(bounds []float32, meta []int32, n BVHNode) {
	bounds[0], bounds[1], bounds[2] = float32(n.Min[0]), float32(n.Min[1]), float32(n.Min[2])
	bounds[4], bounds[5], bounds[6] = float32(n.Max[0]), float32(n.Max[1]), float32(n.Max[2])
	meta[0], meta[1], meta[2], meta[3] = n.Left, n.Right, n.First, n.Count
}

func packTriVerts(dst []float32, t BVHTri) {
	dst[0], dst[1], dst[2] = float32(t.A[0]), float32(t.A[1]), float32(t.A[2])
	dst[4], dst[5], dst[6] = float32(t.B[0]), float32(t.B[1]), float32(t.B[2])
	dst[8], dst[9], dst[10] = float32(t.C[0]), float32(t.C[1]), float32(t.C[2])
}

func (b *BVH) isInsideMajority(p [3]float64) bool {
	r0 := b.countRayHits(p, [3]float64{1.0, 1.37e-5, 2.19e-5})%2 == 1
	r1 := b.countRayHits(p, [3]float64{2.11e-5, 1.0, 1.53e-5})%2 == 1
	if r0 == r1 {
		return r0
	}
	return b.countRayHits(p, [3]float64{1.71e-5, 2.41e-5, 1.0})%2 == 1
}

func (b *BVH) countRayHits(orig, dir [3]float64) int {
	invDir := [3]float64{1.0 / dir[0], 1.0 / dir[1], 1.0 / dir[2]}
	stack := [64]int32{0}
	sp, hits := 1, 0
	for sp > 0 {
		sp--
		n := b.Nodes[stack[sp]]
		if !rayHitsAABB(orig, invDir, n.Min, n.Max) {
			continue
		}
		if n.Count > 0 {
			hits += b.countLeafRayHits(orig, dir, n.First, n.Count)
		} else {
			stack[sp], stack[sp+1] = n.Left, n.Right
			sp += 2
		}
	}
	return hits
}

func (b *BVH) countLeafRayHits(orig, dir [3]float64, first, count int32) int {
	hits := 0
	for i := first; i < first+count; i++ {
		if rayHitsTri(orig, dir, b.Tris[i]) {
			hits++
		}
	}
	return hits
}

func (b *BVH) unsignedDistance(p [3]float64, capMM float64) float64 {
	bestSq := capMM * capMM
	stack := [64]int32{0}
	sp := 1
	for sp > 0 {
		sp--
		n := b.Nodes[stack[sp]]
		if pointAABBDistSq(p, n.Min, n.Max) > bestSq {
			continue
		}
		if n.Count > 0 {
			bestSq = b.leafMinDistSq(p, n.First, n.Count, bestSq)
		} else {
			sp = b.pushOrderedChildren(&stack, sp, p, n.Left, n.Right)
		}
	}
	return math.Sqrt(bestSq)
}

func (b *BVH) pushOrderedChildren(stack *[64]int32, sp int, p [3]float64, left, right int32) int {
	dl := pointAABBDistSq(p, b.Nodes[left].Min, b.Nodes[left].Max)
	dr := pointAABBDistSq(p, b.Nodes[right].Min, b.Nodes[right].Max)
	if dl < dr {
		stack[sp], stack[sp+1] = right, left
	} else {
		stack[sp], stack[sp+1] = left, right
	}
	return sp + 2
}

func (b *BVH) leafMinDistSq(p [3]float64, first, count int32, bestSq float64) float64 {
	for i := first; i < first+count; i++ {
		d2 := pointTriDistSq(p, b.Tris[i])
		if d2 < bestSq {
			bestSq = d2
		}
	}
	return bestSq
}

func buildTriBounds(mesh *WeldedMesh) []triBound {
	items := make([]triBound, len(mesh.Tris))
	for i, t := range mesh.Tris {
		a, b, c := mesh.Vertices[t.V[0]], mesh.Vertices[t.V[1]], mesh.Vertices[t.V[2]]
		lo, hi := triAABB(a, b, c)
		cent := [3]float64{(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0}
		items[i] = triBound{tri: BVHTri{A: a, B: b, C: c, FaceTag: int32(t.FaceTag)}, lo: lo, hi: hi, centroid: cent}
	}
	return items
}

func buildBVHRec(bvh *BVH, items []triBound, start, end, depth int) int32 {
	idx := int32(len(bvh.Nodes))
	lo, hi := rangeAABB(items[start:end])
	if end-start <= 4 || depth >= maxBVHDepth {
		bvh.Nodes = append(bvh.Nodes, BVHNode{Min: lo, Max: hi, First: int32(start), Count: int32(end - start)})
		return idx
	}
	bvh.Nodes = append(bvh.Nodes, BVHNode{Min: lo, Max: hi})
	mid := binnedSAHPartition(items, start, end)
	bvh.Nodes[idx].Left = buildBVHRec(bvh, items, start, mid, depth+1)
	bvh.Nodes[idx].Right = buildBVHRec(bvh, items, mid, end, depth+1)
	return idx
}

const sahBins = 12

type sahBin struct {
	count  int
	lo, hi [3]float64
}

func binnedSAHPartition(items []triBound, start, end int) int {
	clo, chi := centroidBounds(items[start:end])
	axis := longestAxis(clo, chi)
	span := chi[axis] - clo[axis]
	if span <= 1e-9 {
		return start + (end-start)/2
	}
	bins := populateSAHBins(items[start:end], axis, clo[axis], span)
	mid := partitionByBin(items, start, end, axis, clo[axis], span, bestSAHBinSplit(bins))
	if mid <= start || mid >= end {
		sort.SliceStable(items[start:end], func(i, j int) bool {
			return items[start+i].centroid[axis] < items[start+j].centroid[axis]
		})
		return start + (end-start)/2
	}
	return mid
}

func centroidBounds(slice []triBound) ([3]float64, [3]float64) {
	lo, hi := slice[0].centroid, slice[0].centroid
	for _, it := range slice[1:] {
		lo, hi = unionBox(lo, hi, it.centroid, it.centroid)
	}
	return lo, hi
}

func longestAxis(lo, hi [3]float64) int {
	dx, dy, dz := hi[0]-lo[0], hi[1]-lo[1], hi[2]-lo[2]
	if dx >= dy && dx >= dz {
		return 0
	}
	if dy >= dz {
		return 1
	}
	return 2
}

func populateSAHBins(slice []triBound, axis int, minC, span float64) [sahBins]sahBin {
	var bins [sahBins]sahBin
	scale := float64(sahBins) / span
	for _, it := range slice {
		b := min(sahBins-1, max(0, int((it.centroid[axis]-minC)*scale)))
		bins[b] = mergeSAHBin(bins[b], sahBin{count: 1, lo: it.lo, hi: it.hi})
	}
	return bins
}

func mergeSAHBin(a, b sahBin) sahBin {
	if a.count == 0 {
		return b
	}
	if b.count == 0 {
		return a
	}
	lo, hi := unionBox(a.lo, a.hi, b.lo, b.hi)
	return sahBin{count: a.count + b.count, lo: lo, hi: hi}
}

func bestSAHBinSplit(bins [sahBins]sahBin) int {
	var right [sahBins]sahBin
	right[sahBins-1] = bins[sahBins-1]
	for i := sahBins - 2; i >= 1; i-- {
		right[i] = mergeSAHBin(bins[i], right[i+1])
	}
	bestCost, bestSplit := math.Inf(1), sahBins/2
	var left sahBin
	for i := range sahBins - 1 {
		left = mergeSAHBin(left, bins[i])
		if cost, ok := evalSAHSplitCost(left, right[i+1]); ok && cost < bestCost {
			bestCost, bestSplit = cost, i+1
		}
	}
	return bestSplit
}

func evalSAHSplitCost(left, right sahBin) (float64, bool) {
	if left.count == 0 || right.count == 0 {
		return 0, false
	}
	cost := float64(left.count)*boxHalfArea(left.lo, left.hi) + float64(right.count)*boxHalfArea(right.lo, right.hi)
	return cost, true
}

func partitionByBin(items []triBound, start, end, axis int, minC, span float64, splitBin int) int {
	scale := float64(sahBins) / span
	mid := start
	for i := start; i < end; i++ {
		if min(sahBins-1, max(0, int((items[i].centroid[axis]-minC)*scale))) < splitBin {
			items[mid], items[i] = items[i], items[mid]
			mid++
		}
	}
	return mid
}
