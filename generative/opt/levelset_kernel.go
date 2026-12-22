// SPDX-License-Identifier: Apache-2.0

package opt

import (
	"math"
	"sort"

	"oblikovati.org/generative/generative/voxel"
)

// LevelSetBandCells is the half width of the band in which |grad phi| = 1 holds.
const LevelSetBandCells = 4.0

const (
	// frozenBound keeps Preserve inside and Obstacle outside by one full cell (#13).
	frozenBound = 1.0
	// exteriorBound puts the surface no farther out than the face of the last active
	// element, which is half a cell from the next cell centre.
	exteriorBound = 0.5
)

// AdvectParams controls one explicit Hamilton-Jacobi step in cell units.
type AdvectParams struct {
	Dt        float64 // pseudo time of the normal speed; stable for Dt*max|speed| <= 0.5
	Smoothing float64 // curvature coefficient times Dt; stable for <= 1/6
}

// LevelSetKernel evolves a signed distance field (cell units, negative in material) on a
// DenseLattice. The CPU and Vulkan kernels implement it (#13).
type LevelSetKernel interface {
	Redistance(implicit []float64) ([]float64, error)
	Advect(phi, speed []float64, p AdvectParams) ([]float64, error)
	Close() error
}

// CPULevelSetKernel is the float64 reference implementation.
type CPULevelSetKernel struct {
	lat  *voxel.DenseLattice
	curv *SurfaceCurvature
}

// NewCPULevelSetKernel returns the reference kernel for lat (#13).
//
//	kernel, err := opt.NewCPULevelSetKernel(lat, opt.NewSurfaceCurvature(lat, 6))
func NewCPULevelSetKernel(lat *voxel.DenseLattice, curv *SurfaceCurvature) (LevelSetKernel, error) {
	return &CPULevelSetKernel{lat: lat, curv: curv}, nil
}

// Close releases nothing on the CPU.
//
//	err := kernel.Close()
func (k *CPULevelSetKernel) Close() error { return nil }

// ClampLevelSet enforces phi <= -1 in Preserve, phi >= 1 in Obstacle and phi >= 1/2 in
// other cells without an element, in cell units.
//
//	opt.ClampLevelSet(lat, phi)
func ClampLevelSet(lat *voxel.DenseLattice, phi []float64) {
	for i := range phi {
		lo, hi := LevelSetBounds(lat, i)
		phi[i] = min(max(phi[i], lo), hi)
	}
}

// LevelSetBounds returns the admissible interval of phi in cell i.
//
//	lo, hi := opt.LevelSetBounds(lat, i)
func LevelSetBounds(lat *voxel.DenseLattice, i int) (float64, float64) {
	switch {
	case lat.Flags[i] == voxel.FlagPreserve:
		return -LevelSetBandCells, -frozenBound
	case lat.Flags[i] == voxel.FlagObstacle:
		return frozenBound, LevelSetBandCells
	case lat.ElemOf[i] < 0:
		return exteriorBound, LevelSetBandCells
	}
	return -LevelSetBandCells, LevelSetBandCells
}

// Redistance solves |grad phi| = 1 with the zero level of implicit held fixed. Cells next
// to the interface get implicit/|grad implicit|; Gauss-Seidel sweeps in all eight
// orderings carry the distance outward.
//
//	phi, err := kernel.Redistance(implicit)
func (k *CPULevelSetKernel) Redistance(implicit []float64) ([]float64, error) {
	dist, frozen := make([]float64, len(implicit)), make([]bool, len(implicit))
	for i := range implicit {
		dist[i], frozen[i] = interfaceDistance(k.lat, implicit, i)
	}
	for k.sweepAllOrderings(dist, frozen) > 1e-12 {
	}
	for i, s := range implicit {
		if s < 0 {
			dist[i] = -dist[i]
		}
	}
	ClampLevelSet(k.lat, dist)
	return dist, nil
}

// interfaceDistance uses, per axis, the larger of the central difference and the one-sided
// differences that cross zero. It is exact for a linear field and gives half a cell on
// both sides of a density step, where the central difference alone gives a full cell.
func interfaceDistance(lat *voxel.DenseLattice, s []float64, i int) (float64, bool) {
	crossing := false
	var normSq float64
	for d := range 3 {
		lo, hi := s[lat.Neighbor(i, d, -1)], s[lat.Neighbor(i, d, 1)]
		g := 0.5 * math.Abs(hi-lo)
		for _, n := range [2]float64{lo, hi} {
			if (n < 0) != (s[i] < 0) {
				crossing = true
				g = max(g, math.Abs(n-s[i]))
			}
		}
		normSq += g * g
	}
	if !crossing {
		return LevelSetBandCells, false
	}
	return min(math.Abs(s[i])/math.Sqrt(normSq), 1), true
}

func (k *CPULevelSetKernel) sweepAllOrderings(dist []float64, frozen []bool) float64 {
	var change float64
	n := k.lat.Dims
	for order := range 8 {
		for c := range k.lat.CellCount() {
			p := [3]int{c % n[0], (c / n[0]) % n[1], c / (n[0] * n[1])}
			for d := range 3 {
				if order>>d&1 == 1 {
					p[d] = n[d] - 1 - p[d]
				}
			}
			change = max(change, k.relax(dist, frozen, k.lat.Index(p[0], p[1], p[2])))
		}
	}
	return change
}

func (k *CPULevelSetKernel) relax(dist []float64, frozen []bool, i int) float64 {
	if frozen[i] {
		return 0
	}
	var axis [3]float64
	for d := range 3 {
		axis[d] = min(dist[k.lat.Neighbor(i, d, -1)], dist[k.lat.Neighbor(i, d, 1)])
	}
	next := min(dist[i], godunovDistance(axis))
	change := dist[i] - next
	dist[i] = next
	return change
}

// godunovDistance solves sum_d max(t - a_d, 0)^2 = 1 for the upwind distance t.
func godunovDistance(a [3]float64) float64 {
	sort.Float64s(a[:])
	t := a[0] + 1
	if t > a[1] {
		t = 0.5 * (a[0] + a[1] + math.Sqrt(max(2-(a[0]-a[1])*(a[0]-a[1]), 0)))
	}
	if t > a[2] {
		sum := a[0] + a[1] + a[2]
		sq := a[0]*a[0] + a[1]*a[1] + a[2]*a[2]
		t = (sum + math.Sqrt(max(sum*sum-3*(sq-1), 0))) / 3
	}
	return t
}

// Advect performs phi <- phi - Dt*speed*|grad phi| + Smoothing*(kappa - mean)*|grad phi|.
// Subtracting the neighbourhood mean removes the voxel staircase but, unlike plain
// mean-curvature flow, does not thin slender members.
//
//	phi, err := kernel.Advect(phi, speed, opt.AdvectParams{Dt: 1, Smoothing: 0.15})
func (k *CPULevelSetKernel) Advect(phi, speed []float64, p AdvectParams) ([]float64, error) {
	excess := k.curv.Excess(phi)
	next := make([]float64, len(phi))
	for i := range phi {
		up := upwindGradientNorm(k.lat, phi, i, speed[i])
		next[i] = phi[i] - p.Dt*speed[i]*up + p.Smoothing*excess[i]*centralGradientNorm(k.lat, phi, i)
	}
	ClampLevelSet(k.lat, next)
	return next, nil
}

func upwindGradientNorm(lat *voxel.DenseLattice, phi []float64, i int, speed float64) float64 {
	sign := 1.0
	if speed < 0 {
		sign = -1
	}
	var sum float64
	for d := range 3 {
		back := sign * (phi[i] - phi[lat.Neighbor(i, d, -1)])
		fwd := sign * (phi[lat.Neighbor(i, d, 1)] - phi[i])
		sum += max(back, 0)*max(back, 0) + min(fwd, 0)*min(fwd, 0)
	}
	return math.Sqrt(sum)
}

func centralGradientNorm(lat *voxel.DenseLattice, phi []float64, i int) float64 {
	var sum float64
	for d := range 3 {
		g := 0.5 * (phi[lat.Neighbor(i, d, 1)] - phi[lat.Neighbor(i, d, -1)])
		sum += g * g
	}
	return math.Sqrt(sum)
}
