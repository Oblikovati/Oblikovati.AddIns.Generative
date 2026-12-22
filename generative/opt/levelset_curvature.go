// SPDX-License-Identifier: Apache-2.0

package opt

import (
	"math"

	"oblikovati.org/generative/generative/voxel"
)

// interfaceWidth is the distance (cells) at which a cell stops representing the surface.
const interfaceWidth = 1.5

// maxCurvature is the largest curvature (1/cell) that the lattice can represent.
const maxCurvature = 1.0

// meanCurvature evaluates kappa = div(grad phi / |grad phi|) in 1/cell with central
// differences, limited to the resolvable range.
func meanCurvature(lat *voxel.DenseLattice, phi []float64, i int) float64 {
	var g, h [3]float64
	for d := range 3 {
		lo, hi := phi[lat.Neighbor(i, d, -1)], phi[lat.Neighbor(i, d, 1)]
		g[d], h[d] = 0.5*(hi-lo), hi-2*phi[i]+lo
	}
	normSq := g[0]*g[0] + g[1]*g[1] + g[2]*g[2]
	if normSq < 1e-4 {
		return 0
	}
	num := g[0]*g[0]*(h[1]+h[2]) + g[1]*g[1]*(h[0]+h[2]) + g[2]*g[2]*(h[0]+h[1])
	for d := range 3 {
		e := (d + 1) % 3
		num -= 2 * g[d] * g[e] * mixedDifference(lat, phi, i, d, e)
	}
	return min(max(num/(normSq*math.Sqrt(normSq)), -maxCurvature), maxCurvature)
}

func mixedDifference(lat *voxel.DenseLattice, phi []float64, i, d, e int) float64 {
	at := func(sd, se int) float64 { return phi[lat.Neighbor(lat.Neighbor(i, d, sd), e, se)] }
	return 0.25 * (at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1))
}

const (
	// smoothMargin excludes only cells that touch a prescribed cell.
	smoothMargin = 1
	// measureMargin is larger: a kink that starts at a prescribed edge decays over the
	// next cells, and the roughness of the designed surface must not count it.
	measureMargin = 3
)

// SurfaceCurvature measures how much the curvature of the designed surface departs from
// its neighbourhood mean. Cells close to a Preserve, Obstacle, or exterior bound do not
// take part: the sharp edges there are prescribed by the design space (#13).
type SurfaceCurvature struct {
	lat      *voxel.DenseLattice
	Free     []bool // cells whose surface the optimizer controls
	measured []bool // cells that count for Roughness
	passes   int
}

// NewSurfaceCurvature uses passes box averages for the neighbourhood mean, which gives a
// standard deviation of sqrt(2 passes / 3) cells.
//
//	curv := opt.NewSurfaceCurvature(lat, 6)
func NewSurfaceCurvature(lat *voxel.DenseLattice, passes int) *SurfaceCurvature {
	s := &SurfaceCurvature{lat: lat, Free: make([]bool, lat.CellCount()), measured: make([]bool, lat.CellCount()), passes: passes}
	for i := range s.Free {
		s.Free[i] = distantFromBounds(lat, i, smoothMargin)
		s.measured[i] = s.Free[i] && distantFromBounds(lat, i, measureMargin)
	}
	return s
}

// Passes returns the number of box averages of the neighbourhood mean.
//
//	n := curv.Passes()
func (s *SurfaceCurvature) Passes() int { return s.passes }

func (s *SurfaceCurvature) weight(phi []float64, i int) float64 {
	if !s.Free[i] {
		return 0
	}
	return max(1-math.Abs(phi[i])/interfaceWidth, 0)
}

// Excess returns kappa minus its neighbourhood mean, and zero away from the surface.
//
//	excess := curv.Excess(phi)
func (s *SurfaceCurvature) Excess(phi []float64) []float64 {
	kappa := s.nearSurface(phi, func(i int) float64 { return meanCurvature(s.lat, phi, i) })
	return s.subtractMean(phi, kappa)
}

// nearSurface evaluates value for the cells that represent the surface, in parallel.
func (s *SurfaceCurvature) nearSurface(phi []float64, value func(i int) float64) []float64 {
	out := make([]float64, len(phi))
	voxel.ForEachChunk(len(phi), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			if s.weight(phi, i) > 0 {
				out[i] = value(i)
			}
		}
	})
	return out
}

func (s *SurfaceCurvature) subtractMean(phi, kappa []float64) []float64 {
	moment, weight := make([]float64, len(phi)), make([]float64, len(phi))
	for i := range phi {
		weight[i] = s.weight(phi, i)
		moment[i] = weight[i] * kappa[i]
	}
	for range s.passes {
		moment, weight = boxAverage(s.lat, moment), boxAverage(s.lat, weight)
	}
	out := make([]float64, len(phi))
	for i := range out {
		if s.weight(phi, i) > 0 {
			out[i] = kappa[i] - moment[i]/weight[i]
		}
	}
	return out
}

// Roughness is the RMS of the curvature excess over the surface, in 1/cell. The curvature
// is taken at the closest surface point of each cell: level sets at a distance phi from
// a curved surface have another curvature, which is not roughness.
//
//	r := curv.Roughness(phi)
func (s *SurfaceCurvature) Roughness(phi []float64) float64 {
	kappa := s.nearSurface(phi, func(i int) float64 { return s.surfaceCurvature(phi, i) })
	var sum, total float64
	for i, x := range s.subtractMean(phi, kappa) {
		if s.measured[i] {
			w := s.weight(phi, i)
			sum += w * x * x
			total += w
		}
	}
	return math.Sqrt(sum / max(total, 1e-30))
}

// surfaceCurvature interpolates kappa trilinearly at x - phi n.
func (s *SurfaceCurvature) surfaceCurvature(phi []float64, i int) float64 {
	var base [3]int
	var frac [3]float64
	c, norm := s.lat.Coord(i), max(centralGradientNorm(s.lat, phi, i), 1e-6)
	for d := range 3 {
		n := 0.5 * (phi[s.lat.Neighbor(i, d, 1)] - phi[s.lat.Neighbor(i, d, -1)]) / norm
		x := min(max(float64(c[d])-phi[i]*n, 1), float64(s.lat.Dims[d]-3))
		base[d] = int(x)
		frac[d] = x - float64(base[d])
	}
	return s.interpolateCurvature(phi, base, frac)
}

func (s *SurfaceCurvature) interpolateCurvature(phi []float64, base [3]int, frac [3]float64) float64 {
	var sum float64
	for corner := range 8 {
		w, p := 1.0, base
		for d := range 3 {
			up := corner >> d & 1
			p[d] += up
			w *= 1 - frac[d] + float64(up)*(2*frac[d]-1)
		}
		sum += w * meanCurvature(s.lat, phi, s.lat.Index(p[0], p[1], p[2]))
	}
	return sum
}

// boxAverage applies the 1/3 (1, 1, 1) kernel along each axis.
func boxAverage(lat *voxel.DenseLattice, src []float64) []float64 {
	for d := range 3 {
		dst := make([]float64, len(src))
		from := src
		voxel.ForEachChunk(len(from), func(lo, hi int) {
			for i := lo; i < hi; i++ {
				dst[i] = (from[lat.Neighbor(i, d, -1)] + from[i] + from[lat.Neighbor(i, d, 1)]) / 3
			}
		})
		src = dst
	}
	return src
}

// distantFromBounds reports whether the cube of the given margin around cell i contains
// only optimizable elements.
func distantFromBounds(lat *voxel.DenseLattice, i, margin int) bool {
	c, edge := lat.Coord(i), 2*margin+1
	for n := range edge * edge * edge {
		p := [3]int{c[0] + n%edge - margin, c[1] + (n/edge)%edge - margin, c[2] + n/(edge*edge) - margin}
		for d := range 3 {
			if p[d] < 0 || p[d] >= lat.Dims[d] {
				return false
			}
		}
		j := lat.Index(p[0], p[1], p[2])
		if lat.ElemOf[j] < 0 || lat.Flags[j] == voxel.FlagPreserve {
			return false
		}
	}
	return true
}
