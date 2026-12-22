// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"fmt"
	"slices"

	"oblikovati.org/generative/generative/voxel"
)

// SmoothOptions controls the volume-preserving smoothing (Taubin 1995).
type SmoothOptions struct {
	Rounds int
	Lambda float64 // shrinking step
	Mu     float64 // growing step, with |Mu| > Lambda
	// MaxShiftMM limits the distance of a vertex from its start, so thin members stay.
	MaxShiftMM float64
	// KeepOut returns the clearance that is missing at p, and the direction that restores it.
	// It keeps the surface out of the Obstacles; nil means no Obstacle.
	KeepOut func(p [3]float64) (missingMM float64, away [3]float64)
	// Fixed selects the vertices that stay at their start point; nil means none.
	Fixed func(p [3]float64) bool
}

// DefaultSmoothOptions removes the lattice steps but keeps members of two cells.
//
//	opts := brep.DefaultSmoothOptions(pitchMM)
func DefaultSmoothOptions(pitchMM float64) SmoothOptions {
	return SmoothOptions{Rounds: 12, Lambda: 0.5, Mu: -0.53, MaxShiftMM: 0.6 * pitchMM}
}

// Smooth applies the shrinking and growing steps, restores the volume, and repairs the quads
// that cross. It returns an error when a crossing remains.
//
//	smoothed, err := brep.Smooth(mesh, brep.DefaultSmoothOptions(0.5))
func Smooth(m *QuadMesh, opts SmoothOptions) (*QuadMesh, error) {
	if opts.Rounds < 0 || opts.Lambda <= 0 || opts.Mu > -opts.Lambda {
		return nil, fmt.Errorf("brep: smoothing with rounds %d, lambda %g, mu %g (expected rounds >= 0, lambda > 0, mu <= -lambda)", opts.Rounds, opts.Lambda, opts.Mu)
	}
	out, near := m.Clone(), m.edgeNeighbors()
	for range opts.Rounds {
		out.Vertices = laplaceStep(out.Vertices, near, opts.Lambda)
		out.Vertices = laplaceStep(out.Vertices, near, opts.Mu)
		out.limitShift(m, opts)
	}
	out.restoreVolume(m.VolumeMM3(), opts.MaxShiftMM)
	out.limitShift(m, opts)
	return out, out.untangle(near)
}

func (m *QuadMesh) edgeNeighbors() [][]int32 {
	near := make([][]int32, len(m.Vertices))
	for _, q := range m.Quads {
		for k, v := range q {
			near[v] = append(near[v], q[(k+1)%4])
		}
	}
	return near
}

func laplaceStep(at [][3]float64, near [][]int32, factor float64) [][3]float64 {
	out := make([][3]float64, len(at))
	voxel.ForEachChunk(len(at), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			out[i] = voxel.Add3(at[i], voxel.Scale3(voxel.Sub3(meanOf(at, near[i]), at[i]), factor))
		}
	})
	return out
}

func meanOf(at [][3]float64, index []int32) [3]float64 {
	var sum [3]float64
	for _, i := range index {
		sum = voxel.Add3(sum, at[i])
	}
	return voxel.Scale3(sum, 1/float64(len(index)))
}

func (m *QuadMesh) limitShift(start *QuadMesh, opts SmoothOptions) {
	for i := range m.Vertices {
		if opts.Fixed != nil && opts.Fixed(start.Vertices[i]) {
			m.Vertices[i] = start.Vertices[i]
			continue
		}
		shift := voxel.Sub3(m.Vertices[i], start.Vertices[i])
		if d := voxel.Norm3(shift); opts.MaxShiftMM > 0 && d > opts.MaxShiftMM {
			m.Vertices[i] = voxel.Add3(start.Vertices[i], voxel.Scale3(shift, opts.MaxShiftMM/d))
		}
		if opts.KeepOut == nil {
			continue
		}
		if missing, away := opts.KeepOut(m.Vertices[i]); missing > 0 {
			m.Vertices[i] = voxel.Add3(m.Vertices[i], voxel.Scale3(away, missing))
		}
	}
}

// restoreVolume moves all vertices along their normals by the same distance.
func (m *QuadMesh) restoreVolume(target, limitMM float64) {
	shift := (target - m.VolumeMM3()) / m.AreaMM2()
	if limitMM > 0 {
		shift = min(max(shift, -limitMM), limitMM)
	}
	for i, n := range m.VertexNormals() {
		m.Vertices[i] = voxel.Add3(m.Vertices[i], voxel.Scale3(n, shift))
	}
}

const untangleRounds = 40

// untangle relaxes only the vertices of crossing quads, because each move costs accuracy.
func (m *QuadMesh) untangle(near [][]int32) error {
	for range untangleRounds {
		hits := SelfIntersections(m)
		if len(hits) == 0 {
			return nil
		}
		for _, v := range m.verticesOf(hits) {
			m.Vertices[v] = voxel.Scale3(voxel.Add3(m.Vertices[v], meanOf(m.Vertices, near[v])), 0.5)
		}
	}
	if hits := SelfIntersections(m); len(hits) > 0 {
		return fmt.Errorf("brep: %d pairs of quads still intersect after %d repair rounds, first %v (expected 0)", len(hits), untangleRounds, hits[0])
	}
	return nil
}

func (m *QuadMesh) verticesOf(pairs []quadPair) []int32 {
	var out []int32
	for _, p := range pairs {
		a, b := m.Quads[p[0]], m.Quads[p[1]]
		out = append(append(out, a[:]...), b[:]...)
	}
	slices.Sort(out)
	return slices.Compact(out)
}
