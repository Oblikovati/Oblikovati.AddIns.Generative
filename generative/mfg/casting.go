// SPDX-License-Identifier: Apache-2.0

package mfg

import (
	"fmt"
	"math"

	"oblikovati.org/generative/generative/voxel"
)

// CastingSetup selects the ejection axis and the draft angle of both die halves.
type CastingSetup struct {
	Axis     int // 0 = X, 1 = Y, 2 = Z
	DraftDeg float64
}

// Validate reports a setup outside the supported range.
//
//	err := setup.Validate()
func (c CastingSetup) Validate() error {
	if c.Axis < 0 || c.Axis > 2 || c.DraftDeg < 1 || c.DraftDeg > 10 {
		return fmt.Errorf("mfg: casting setup %+v (expected axis 0..2, draft 1..10 deg)", c)
	}
	return nil
}

// Spread is the lateral growth per layer toward the parting surface.
//
//	s := mfg.CastingSetup{Axis: 2, DraftDeg: 5}.Spread() // 0.0875
func (c CastingSetup) Spread() float64 { return math.Tan(c.DraftDeg * math.Pi / 180) }

// CastingStage fills undercuts so both die halves can open. From each end of the ejection
// axis, material grows inward by the draft angle up to the parting surface (#15).
type CastingStage struct {
	order   layerOrder // layer 0 at the negative end of the axis
	spread  float64
	parting []int // per column, the first layer that belongs to the positive die
	beta    float64
	pull    pullBack
}

// NewCastingStage prepares the two draft sweeps.
//
//	stage, err := mfg.NewCastingStage(grid, mfg.CastingSetup{Axis: 2, DraftDeg: 3})
func NewCastingStage(grid *voxel.BrickGrid, setup CastingSetup) (*CastingStage, error) {
	if err := setup.Validate(); err != nil {
		return nil, err
	}
	lat, err := voxel.BuildDenseLattice(grid, 0)
	if err != nil {
		return nil, err
	}
	return &CastingStage{order: newLayerOrder(lat, setup.Axis, 1), spread: setup.Spread()}, nil
}

// Forward returns the castable density. The parting surface follows the density centroid
// of the columns; it is evaluated again only when beta changes, because a moving parting
// surface is not differentiable.
//
//	cast, err := stage.Forward(rho, 8)
func (s *CastingStage) Forward(in []float64, beta float64) ([]float64, error) {
	lat := s.order.lat
	if len(in) != len(lat.CellOf) {
		return nil, fmt.Errorf("mfg: CastingStage.Forward got %d values (expected %d elements)", len(in), len(lat.CellOf))
	}
	cells := lat.Scatter(in, 0)
	if s.parting == nil || beta != s.beta {
		s.parting, s.beta = PartingLayers(lat, s.order.axis, cells), beta
	}
	out, pull := s.closeDies(cells)
	pinPreserve(lat, out, 1)
	s.pull = func(adj []float64) []float64 {
		pinPreserve(lat, adj, 0)
		return pull(adj)
	}
	return lat.Gather(out), nil
}

// closeDies sweeps from both ends and takes each cell from the die that forms it.
func (s *CastingStage) closeDies(cells []float64) ([]float64, pullBack) {
	lower, pullLower := draftSweep(s.order, cells, s.spread)
	upper, pullUpper := draftSweep(newLayerOrder(s.order.lat, s.order.axis, -1), cells, s.spread)
	inUpper := s.upperDie()
	return selectByDie(inUpper, lower, upper), func(adj []float64) []float64 {
		zero := make([]float64, len(adj))
		parts := [][]float64{selectByDie(inUpper, adj, zero), selectByDie(inUpper, zero, adj)}
		return sumOverPaths(parts, []pullBack{pullLower, pullUpper})
	}
}

// Backward applies the exact adjoint for the current parting surface.
//
//	dJdRho, err := stage.Backward(dJdCast)
func (s *CastingStage) Backward(grad []float64) ([]float64, error) {
	return pullElements(s.order.lat, s.pull, grad)
}

// Parting returns the first layer of the positive die for each column.
//
//	layers := stage.Parting()
func (s *CastingStage) Parting() []int { return append([]int(nil), s.parting...) }

func (s *CastingStage) upperDie() []bool {
	out := make([]bool, s.order.lat.CellCount())
	for k := range s.order.layers() {
		for p := range s.order.layerSize() {
			u, v := s.order.plane(p)
			out[s.order.cell(k, u, v)] = k >= s.parting[p]
		}
	}
	return out
}

func selectByDie(inUpper []bool, lower, upper []float64) []float64 {
	out := make([]float64, len(lower))
	for i, up := range inUpper {
		if out[i] = lower[i]; up {
			out[i] = upper[i]
		}
	}
	return out
}

// draftSweep fills inward from layer 0. The disc between two layers follows the draft
// angle in whole cells, as in the additive sweep.
func draftSweep(order layerOrder, cells []float64, spread float64) ([]float64, pullBack) {
	n := len(cells)
	fill, dIn, terms := append([]float64(nil), cells...), make([]float64, n), make([]softExtreme, n)
	for k := 1; k < order.layers(); k++ {
		for p := range order.layerSize() {
			u, v := order.plane(p)
			c := order.cell(k, u, v)
			outer := order.disc(k-1, u, v, LayerRadius(k, spread))
			terms[c] = boltzmann(extremeSharpness, len(outer), func(i int) float64 { return fill[outer[i]] })
			fill[c], dIn[c] = softMax2(cells[c], terms[c].value)
		}
	}
	return fill, func(adj []float64) []float64 {
		full := append([]float64(nil), adj...)
		for k := order.layers() - 1; k > 0; k-- {
			for p := range order.layerSize() {
				order.pullDraft(full, fill, dIn, terms, k, p, LayerRadius(k, spread))
			}
		}
		return full
	}
}

// pullDraft replaces full at one cell by its input adjoint and passes the rest outward.
func (o layerOrder) pullDraft(full, fill, dIn []float64, terms []softExtreme, k, p, radius int) {
	u, v := o.plane(p)
	c := o.cell(k, u, v)
	w := full[c] * (1 - dIn[c])
	o.forDisc(k-1, u, v, radius, func(j int) { full[j] += w * terms[c].slope(extremeSharpness, fill[j]) })
	full[c] *= dIn[c]
}

func (o layerOrder) disc(k, u, v, radius int) []int {
	var out []int
	o.forDisc(k, u, v, radius, func(j int) { out = append(out, j) })
	return out
}

// PartingLayers returns, for each column along axis, the layer of the smoothed density
// centroid. Columns with little material follow their neighbours.
//
//	parting := mfg.PartingLayers(lat, 2, cells)
func PartingLayers(lat *voxel.DenseLattice, axis int, cells []float64) []int {
	order := newLayerOrder(lat, axis, 1)
	mass, moment := make([]float64, order.layerSize()), make([]float64, order.layerSize())
	for k := range order.layers() {
		for p := range mass {
			u, v := order.plane(p)
			x := cells[order.cell(k, u, v)]
			mass[p] += x
			moment[p] += x * (float64(k) + 0.5)
		}
	}
	for range 4 {
		mass, moment = order.planeAverage(mass), order.planeAverage(moment)
	}
	middle := 0.5 * float64(order.layers())
	out := make([]int, len(mass))
	for p := range out {
		const prior = 1e-3 // decides empty columns
		out[p] = int(math.Round((moment[p] + prior*middle) / (mass[p] + prior)))
	}
	return out
}

// planeAverage applies a 3 x 3 box average to a field over one layer.
func (o layerOrder) planeAverage(field []float64) []float64 {
	nu, nv := o.lat.Dims[o.planeU], o.lat.Dims[o.planeV]
	out := make([]float64, len(field))
	for p := range out {
		u, v := o.plane(p)
		for n := range 9 {
			a, b := min(max(u+n%3-1, 0), nu-1), min(max(v+n/3-1, 0), nv-1)
			out[p] += field[b*nu+a] / 9
		}
	}
	return out
}
