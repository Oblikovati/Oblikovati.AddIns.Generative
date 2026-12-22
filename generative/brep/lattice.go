// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"fmt"
	"math"
	"slices"

	"oblikovati.org/generative/generative/voxel"
)

// ScalarLattice samples an implicit solid at regular nodes. The value is negative inside
// the solid. Its unit is mm, but only the zero level has to be exact.
type ScalarLattice struct {
	OriginMM [3]float64
	PitchMM  float64
	Dims     [3]int
	Phi      []float64
}

// NewScalarLattice allocates a lattice and samples phi at every node.
//
//	ball := brep.NewScalarLattice([3]float64{-6, -6, -6}, 0.5, [3]int{25, 25, 25}, func(p [3]float64) float64 { return voxel.Norm3(p) - 5 })
func NewScalarLattice(originMM [3]float64, pitchMM float64, dims [3]int, phi func(pMM [3]float64) float64) *ScalarLattice {
	l := &ScalarLattice{OriginMM: originMM, PitchMM: pitchMM, Dims: dims, Phi: make([]float64, dims[0]*dims[1]*dims[2])}
	voxel.ForEachChunk(len(l.Phi), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			l.Phi[i] = phi(l.PointMM(l.coord(i)))
		}
	})
	return l
}

// Validate refuses a lattice that cannot hold a closed surface.
//
//	err := lattice.Validate()
func (l *ScalarLattice) Validate() error {
	if l == nil || l.PitchMM <= 0 || min(l.Dims[0], l.Dims[1], l.Dims[2]) < 3 || len(l.Phi) != l.Dims[0]*l.Dims[1]*l.Dims[2] {
		return fmt.Errorf("brep: lattice %+v (expected pitch > 0, >= 3 nodes per axis, and one value per node)", l.shape())
	}
	if slices.Min(l.Phi) >= 0 {
		return fmt.Errorf("brep: lattice of %v nodes has no inside node (expected a solid of at least one node)", l.Dims)
	}
	return l.validateValues()
}

func (l *ScalarLattice) validateValues() error {
	for i, v := range l.Phi {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("brep: lattice node %v has value %g (expected a finite number)", l.coord(i), v)
		}
		if v < 0 && l.onBoundary(l.coord(i)) {
			return fmt.Errorf("brep: the solid touches the lattice boundary at node %v (expected an outer layer of outside nodes)", l.coord(i))
		}
	}
	return nil
}

func (l *ScalarLattice) shape() string {
	if l == nil {
		return "<nil>"
	}
	return fmt.Sprintf("{pitch %g, dims %v, %d values}", l.PitchMM, l.Dims, len(l.Phi))
}

func (l *ScalarLattice) onBoundary(c [3]int) bool {
	for d := range 3 {
		if c[d] == 0 || c[d] == l.Dims[d]-1 {
			return true
		}
	}
	return false
}

func (l *ScalarLattice) index(c [3]int) int { return (c[2]*l.Dims[1]+c[1])*l.Dims[0] + c[0] }

func (l *ScalarLattice) coord(i int) [3]int {
	return [3]int{i % l.Dims[0], (i / l.Dims[0]) % l.Dims[1], i / (l.Dims[0] * l.Dims[1])}
}

func (l *ScalarLattice) strides() [3]int { return [3]int{1, l.Dims[0], l.Dims[0] * l.Dims[1]} }

// PointMM returns the position of a node.
//
//	p := lattice.PointMM([3]int{0, 0, 0})
func (l *ScalarLattice) PointMM(c [3]int) [3]float64 {
	var p [3]float64
	for d := range 3 {
		p[d] = l.OriginMM[d] + float64(c[d])*l.PitchMM
	}
	return p
}

// cellAt returns the cell that contains p, moved into the lattice, and the position in it.
func (l *ScalarLattice) cellAt(p [3]float64) (base [3]int, frac [3]float64) {
	for d := range 3 {
		x := (p[d] - l.OriginMM[d]) / l.PitchMM
		base[d] = min(max(int(math.Floor(x)), 0), l.Dims[d]-2)
		frac[d] = min(max(x-float64(base[d]), 0), 1)
	}
	return base, frac
}

// At interpolates the value trilinearly.
//
//	phi := lattice.At([3]float64{1.2, 0, 3})
func (l *ScalarLattice) At(p [3]float64) float64 {
	base, frac := l.cellAt(p)
	sum := 0.0
	for c := range 8 {
		at, w := voxel.TrilinearCorner(c, base, frac)
		sum += w * l.Phi[l.index(at)]
	}
	return sum
}

// Gradient returns the central difference of At over half a pitch on each side.
//
//	outward := voxel.Normalize3(lattice.Gradient(p))
func (l *ScalarLattice) Gradient(p [3]float64) [3]float64 {
	var g [3]float64
	h := 0.5 * l.PitchMM
	for d := range 3 {
		a, b := p, p
		a[d], b[d] = p[d]-h, p[d]+h
		g[d] = (l.At(b) - l.At(a)) / (2 * h)
	}
	return g
}
