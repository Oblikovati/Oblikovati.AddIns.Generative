// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"fmt"

	"oblikovati.org/generative/generative/voxel"
)

const (
	fitRepairRounds = 40
	// maxPatchError is the largest distance of a patch from the isosurface, in cells. The cage
	// uses 0.35 of it.
	maxPatchError = 0.5
)

// patchFit moves a control mesh between two states: the exact fit passes through the
// vertices of the cage, but overshoots where small quads are next to large ones. The cage
// itself as the control mesh never overshoots.
type patchFit struct {
	cage, exact *QuadMesh
	control     *QuadMesh
	share       []float64 // of the exact fit, for each vertex
	tree        *voxel.BVH
	limitMM     float64
}

// FitPatches converts a cage to patches that follow the isosurface. It uses the exact limit
// fit, and goes back toward the cage only at patches that are folded or too far away. It
// returns the largest measured distance of the patches from the isosurface.
//
//	solid, distanceMM, err := brep.FitPatches(cage, iso, 0.5)
func FitPatches(cage, iso *QuadMesh, cellMM float64) (*PatchSolid, float64, error) {
	exact, err := FitLimitSurface(cage)
	if err != nil {
		return nil, 0, err
	}
	f := &patchFit{cage: cage, exact: exact, control: exact.Clone(), share: make([]float64, len(cage.Vertices)), tree: voxel.BuildBVH(iso.TriangleMesh()), limitMM: maxPatchError * cellMM}
	for v := range f.share {
		f.share[v] = 1
	}
	var bad []int
	for range fitRepairRounds {
		solid, err := convert(f.control)
		if err != nil {
			return nil, 0, err
		}
		if bad = f.badPatches(solid); len(bad) == 0 {
			return solid, solid.distanceTo(f.tree), nil
		}
		f.repair(bad)
	}
	return nil, 0, fmt.Errorf("brep: %d patches are folded or more than %g mm from the design after %d repairs, first near %.2f mm (expected none)", len(bad), f.limitMM, fitRepairRounds, cage.Vertices[cage.Quads[bad[0]][0]])
}

func (f *patchFit) badPatches(s *PatchSolid) []int {
	return s.selectPatches(func(p *BezierPatch) bool {
		if s.isFolded(p) {
			return true
		}
		for _, at := range p.probes() {
			if !f.tree.Within(at, f.limitMM) {
				return true
			}
		}
		return false
	})
}

// probes are the points where the distance of a patch is measured.
func (p *BezierPatch) probes() (at [9][3]float64) {
	for k := range at {
		at[k], _, _ = p.Eval(float64(k%3)/2, float64(k/3)/2)
	}
	return at
}

func (s *PatchSolid) distanceTo(tree *voxel.BVH) float64 {
	far := make([]float64, len(s.Patches))
	voxel.ForEachChunk(len(far), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			for _, at := range s.Patches[i].probes() {
				far[i] = max(far[i], distanceTo(tree, at))
			}
		}
	})
	worst := 0.0
	for _, d := range far {
		worst = max(worst, d)
	}
	return worst
}

// repair halves the share of the exact fit at the bad patches. When nothing is left of it,
// the quad itself is almost degenerate, and its corners move to the center of their
// neighbors.
func (f *patchFit) repair(bad []int) {
	const smallest = 0.05
	next := f.control.Clone()
	middle := f.control.neighborMeans()
	done := make([]bool, len(f.share))
	for _, q := range bad {
		for _, v := range f.cage.Quads[q] {
			if done[v] {
				continue
			}
			done[v] = true
			if f.share[v] < smallest {
				next.Vertices[v] = voxel.Scale3(voxel.Add3(f.control.Vertices[v], middle[v]), 0.5)
				continue
			}
			f.share[v] /= 2
			fit := voxel.Sub3(f.exact.Vertices[v], f.cage.Vertices[v])
			next.Vertices[v] = voxel.Add3(f.cage.Vertices[v], voxel.Scale3(fit, f.share[v]))
		}
	}
	f.control = next
}

// neighborMeans returns the center of the edge neighbors of each vertex.
func (m *QuadMesh) neighborMeans() [][3]float64 {
	sum, count := make([][3]float64, len(m.Vertices)), make([]float64, len(m.Vertices))
	for _, q := range m.Quads {
		for k, v := range q {
			sum[v] = voxel.Add3(sum[v], voxel.Add3(m.Vertices[q[(k+1)%4]], m.Vertices[q[(k+3)%4]]))
			count[v] += 2
		}
	}
	for v := range sum {
		sum[v] = voxel.Scale3(sum[v], 1/count[v])
	}
	return sum
}
