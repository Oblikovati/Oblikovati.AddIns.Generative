// SPDX-License-Identifier: Apache-2.0

package voxel_test

import (
	"testing"

	"oblikovati.org/generative/generative/voxel"
)

func TestForEachChunkVisitsEveryIndexOnce(t *testing.T) {
	for _, n := range []int{0, 1, 255, 512, 100_003} {
		visits := make([]int, n)
		voxel.ForEachChunk(n, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				visits[i]++
			}
		})
		for i, v := range visits {
			if v != 1 {
				t.Fatalf("n=%d: index %d has %d visits (expected 1)", n, i, v)
			}
		}
	}
}
