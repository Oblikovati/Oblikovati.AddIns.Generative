// SPDX-License-Identifier: Apache-2.0

package mfg

import (
	"math"

	"oblikovati.org/generative/generative/voxel"
)

const (
	// extremeSharpness is the exponent of the Boltzmann mean that replaces max and min.
	// The mean stays between the smallest and largest value, so repeated use does not
	// drift, unlike a p-norm.
	extremeSharpness = 20.0
	// shadowWidth rounds max(a, b) in the sweeps.
	shadowWidth = 1e-4
)

// softExtreme is a Boltzmann mean with the terms that its derivative needs.
type softExtreme struct{ value, ref, total float64 }

// boltzmann approximates the maximum (sharp > 0) or the minimum (sharp < 0) of n values.
func boltzmann(sharp float64, n int, at func(int) float64) softExtreme {
	s := softExtreme{ref: at(0)}
	for i := 1; i < n; i++ {
		if x := at(i); sharp*x > sharp*s.ref {
			s.ref = x
		}
	}
	var moment float64
	for i := range n {
		x := at(i)
		w := math.Exp(sharp * (x - s.ref))
		s.total += w
		moment += w * x
	}
	s.value = moment / s.total
	return s
}

// slope is d value / d x for one of the values.
func (s softExtreme) slope(sharp, x float64) float64 {
	return math.Exp(sharp*(x-s.ref)) / s.total * (1 + sharp*(x-s.value))
}

// softMax2 returns a smooth max(a, b), which is never less than a or b, so a shadow
// cannot fade along a sweep. It also returns the derivative with respect to a; the derivative
// with respect to b is one minus that value.
func softMax2(a, b float64) (float64, float64) {
	root := math.Sqrt((a-b)*(a-b) + shadowWidth*shadowWidth)
	return 0.5 * (a + b + root), 0.5 * (1 + (a-b)/root)
}

// pullBack maps the adjoint of an operator output to the adjoint of its input.
type pullBack func(adj []float64) []float64

// stencil lists cell offsets. Cells outside the lattice are air (density 0).
type stencil [][3]int

// discStencil is a disc of whole-cell radius normal to axis.
func discStencil(axis, radius int) stencil {
	return ballStencil(radius).filter(func(o [3]int) bool { return o[axis] == 0 })
}

func ballStencil(radius int) stencil {
	var out stencil
	edge := 2*radius + 1
	for n := range edge * edge * edge {
		o := [3]int{n%edge - radius, (n/edge)%edge - radius, n/(edge*edge) - radius}
		if o[0]*o[0]+o[1]*o[1]+o[2]*o[2] <= radius*radius {
			out = append(out, o)
		}
	}
	return out
}

func (s stencil) filter(keep func([3]int) bool) stencil {
	var out stencil
	for _, o := range s {
		if keep(o) {
			out = append(out, o)
		}
	}
	return out
}

func (s stencil) shifted(by [3]int) stencil {
	out := make(stencil, len(s))
	for i, o := range s {
		out[i] = [3]int{o[0] + by[0], o[1] + by[1], o[2] + by[2]}
	}
	return out
}

// offsetCell returns the lattice index of c + o, or -1 outside the lattice.
func offsetCell(lat *voxel.DenseLattice, c, o [3]int) int {
	for d := range 3 {
		if c[d] += o[d]; c[d] < 0 || c[d] >= lat.Dims[d] {
			return -1
		}
	}
	return lat.Index(c[0], c[1], c[2])
}

func valueOrAir(field []float64, cell int) float64 {
	if cell < 0 {
		return 0
	}
	return field[cell]
}

// extreme applies boltzmann over the stencil at every cell.
func (s stencil) extreme(lat *voxel.DenseLattice, in []float64, sharp float64) ([]float64, pullBack) {
	out, terms := make([]float64, len(in)), make([]softExtreme, len(in))
	for i := range in {
		c := lat.Coord(i)
		terms[i] = boltzmann(sharp, len(s), func(n int) float64 { return valueOrAir(in, offsetCell(lat, c, s[n])) })
		out[i] = terms[i].value
	}
	return out, func(adj []float64) []float64 {
		back := make([]float64, len(in))
		for i, a := range adj {
			if a != 0 {
				s.scatterSlope(lat, in, back, i, a, terms[i], sharp)
			}
		}
		return back
	}
}

func (s stencil) scatterSlope(lat *voxel.DenseLattice, in, back []float64, i int, a float64, term softExtreme, sharp float64) {
	c := lat.Coord(i)
	for _, o := range s {
		if j := offsetCell(lat, c, o); j >= 0 {
			back[j] += a * term.slope(sharp, in[j])
		}
	}
}
