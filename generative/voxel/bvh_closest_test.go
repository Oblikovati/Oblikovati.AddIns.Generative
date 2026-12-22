// SPDX-License-Identifier: Apache-2.0

package voxel

import (
	"math"
	"math/rand"
	"testing"

	"oblikovati.org/generative/generative/model"
)

func TestClosestMatchesTheSearchOverAllTriangles(t *testing.T) {
	bvh := BuildBVH(BuildSphereMesh("S", model.RolePreserve, [3]float64{1, 2, 3}, 5, 16, 24))
	rng := rand.New(rand.NewSource(3))
	for range 200 {
		p := [3]float64{rng.Float64()*20 - 9, rng.Float64()*20 - 8, rng.Float64()*20 - 7}
		want := math.Inf(1)
		for _, tri := range bvh.Tris {
			want = min(want, pointTriDistSq(p, tri))
		}
		q, tri := bvh.Closest(p)
		if got := distSqTo(p, q); math.Abs(got-want) > 1e-12 || math.Abs(pointTriDistSq(q, bvh.Tris[tri])) > 1e-18 {
			t.Fatalf("closest to %v is %g away on triangle %d (expected %g)", p, got, tri, want)
		}
	}
}

func TestWithinAgreesWithClosest(t *testing.T) {
	bvh := BuildBVH(BuildSphereMesh("S", model.RolePreserve, [3]float64{1, 2, 3}, 5, 16, 24))
	rng := rand.New(rand.NewSource(4))
	for range 200 {
		p := [3]float64{rng.Float64()*20 - 9, rng.Float64()*20 - 8, rng.Float64()*20 - 7}
		q, _ := bvh.Closest(p)
		d := math.Sqrt(distSqTo(p, q))
		if !bvh.Within(p, d*(1+1e-9)) || bvh.Within(p, d*(1-1e-9)) {
			t.Fatalf("point %v at distance %g (expected within only from this distance)", p, d)
		}
	}
	if (&BVH{}).Within([3]float64{}, 1) {
		t.Fatal("an empty tree has a point (expected none)")
	}
}

func TestClosestOfAnEmptyTree(t *testing.T) {
	if _, tri := (&BVH{}).Closest([3]float64{}); tri != -1 {
		t.Fatalf("triangle %d (expected -1)", tri)
	}
}
