// SPDX-License-Identifier: Apache-2.0

package voxel

import "math"

// closestHit is the best surface point of a search.
type closestHit struct {
	at     [3]float64
	tri    int
	distSq float64
}

// Closest returns the surface point nearest to p, and the number of its triangle in Tris.
// The number is -1 for an empty tree.
//
//	q, tri := bvh.Closest([3]float64{0, 0, 12})
func (b *BVH) Closest(p [3]float64) (q [3]float64, tri int) {
	hit := closestHit{at: p, tri: -1, distSq: math.Inf(1)}
	if b == nil || len(b.Nodes) == 0 {
		return hit.at, hit.tri
	}
	stack := [64]int32{0}
	for sp := 1; sp > 0; {
		sp--
		n := &b.Nodes[stack[sp]]
		if pointAABBDistSq(p, n.Min, n.Max) >= hit.distSq {
			continue
		}
		if n.Count > 0 {
			b.closestInLeaf(p, n, &hit)
		} else {
			sp = b.pushOrderedChildren(&stack, sp, p, n.Left, n.Right)
		}
	}
	return hit.at, hit.tri
}

func (b *BVH) closestInLeaf(p [3]float64, n *BVHNode, hit *closestHit) {
	for i := n.First; i < n.First+n.Count; i++ {
		c := closestOnTri(p, b.Tris[i])
		if d := distSqTo(p, c); d < hit.distSq {
			*hit = closestHit{at: c, tri: int(i), distSq: d}
		}
	}
}
