// SPDX-License-Identifier: Apache-2.0

package mfg

import (
	"fmt"
	"math"

	"oblikovati.org/generative/generative/voxel"
)

const (
	// supportExponent P and the corrected root Q = P + ln(n)/ln(1/2) follow Langelaar
	// (2016): for n equal densities of 1/2 the smooth maximum is exactly 1/2.
	supportExponent = 40.0
	// softMinWidth rounds the corner of min(a, b); it leaves 5e-4 in fully void cells.
	softMinWidth = 1e-3
)

// AdditiveSetup selects the build direction and the smallest self-supporting angle
// between a surface and the build plate.
type AdditiveSetup struct {
	Axis        int // 0 = X, 1 = Y, 2 = Z
	Sign        int // +1 or -1
	OverhangDeg float64
}

// Validate reports a setup outside the supported range.
//
//	err := setup.Validate()
func (a AdditiveSetup) Validate() error {
	if a.Axis < 0 || a.Axis > 2 || (a.Sign != 1 && a.Sign != -1) || a.OverhangDeg < 25 || a.OverhangDeg > 75 {
		return fmt.Errorf("mfg: additive setup %+v (expected axis 0..2, sign +1 or -1, overhang 25..75 deg)", a)
	}
	return nil
}

// Spread returns the horizontal reach of the support cone per layer.
//
//	c := mfg.AdditiveSetup{Axis: 2, Sign: 1, OverhangDeg: 45}.Spread() // 1
func (a AdditiveSetup) Spread() float64 { return 1 / math.Tan(a.OverhangDeg*math.Pi/180) }

// AdditiveStage prints the density layer by layer: a cell gets at most the largest density
// below it within the overhang cone. The build plate is below the first layer (#14).
type AdditiveStage struct {
	order  layerOrder
	spread float64
	out    []float64 // printed density of the latest Forward
	dIn    []float64 // d out / d candidate
	dSup   []float64 // d out / d support
	sup    []discMaximum
}

// discMaximum is the smooth maximum of a disc and the terms its derivative needs. The
// densities are scaled by their maximum, so high powers do not underflow in float32.
type discMaximum struct{ value, peak, sum, ratio float64 }

// NewAdditiveStage prepares the layer sweep over the bounding box of grid.
//
//	stage, err := mfg.NewAdditiveStage(grid, mfg.AdditiveSetup{Axis: 2, Sign: 1, OverhangDeg: 45})
func NewAdditiveStage(grid *voxel.BrickGrid, setup AdditiveSetup) (*AdditiveStage, error) {
	if err := setup.Validate(); err != nil {
		return nil, err
	}
	lat, err := voxel.BuildDenseLattice(grid, 0)
	if err != nil {
		return nil, err
	}
	return &AdditiveStage{order: newLayerOrder(lat, setup.Axis, setup.Sign), spread: setup.Spread()}, nil
}

// Forward returns the printable density.
//
//	printed, err := stage.Forward(rho, 0)
func (s *AdditiveStage) Forward(in []float64, _ float64) ([]float64, error) {
	lat := s.order.lat
	if len(in) != len(lat.CellOf) {
		return nil, fmt.Errorf("mfg: AdditiveStage.Forward got %d values (expected %d elements)", len(in), len(lat.CellOf))
	}
	n := lat.CellCount()
	s.out, s.dIn, s.dSup, s.sup = make([]float64, n), make([]float64, n), make([]float64, n), make([]discMaximum, n)
	for k := range s.order.layers() {
		for p := range s.order.layerSize() {
			s.printCell(in, k, p)
		}
	}
	return lat.Gather(s.out), nil
}

func (s *AdditiveStage) printCell(in []float64, k, p int) {
	u, v := s.order.plane(p)
	c := s.order.cell(k, u, v)
	e := s.order.lat.ElemOf[c]
	switch {
	case e < 0:
		return
	case s.order.lat.Flags[c] == voxel.FlagPreserve:
		s.out[c] = 1
	case k == 0:
		s.out[c], s.dIn[c] = in[e], 1
	default:
		s.sup[c] = s.discMax(k-1, u, v, LayerRadius(k, s.spread))
		s.out[c], s.dIn[c], s.dSup[c] = softMin(in[e], s.sup[c].value)
	}
}

func (s *AdditiveStage) discMax(k, u, v, radius int) discMaximum {
	var d discMaximum
	s.order.forDisc(k, u, v, radius, func(j int) { d.peak = max(d.peak, s.out[j]) })
	if d.peak <= 0 {
		return discMaximum{}
	}
	s.order.forDisc(k, u, v, radius, func(j int) { d.sum += math.Pow(s.out[j]/d.peak, supportExponent) })
	d.ratio = SupportRatio(radius)
	d.value = math.Pow(d.peak, d.ratio) * math.Pow(d.sum, d.ratio/supportExponent)
	return d
}

// SupportRatio returns P/Q of the corrected p-norm for a disc radius.
//
//	ratio := mfg.SupportRatio(1) // 1.0616 for 5 cells
func SupportRatio(radius int) float64 {
	return supportExponent / (supportExponent - math.Log2(float64(discArea(radius))))
}

// slope is d value / d x for one density x of the disc.
func (d discMaximum) slope(x float64) float64 {
	return d.ratio * d.value * math.Pow(x/d.peak, supportExponent-1) / (d.peak * d.sum)
}

// softMin returns a smooth min(a, b) and its two derivatives.
func softMin(a, b float64) (float64, float64, float64) {
	root := math.Sqrt((a-b)*(a-b) + softMinWidth*softMinWidth)
	da := 0.5 * (1 - (a-b)/root)
	return 0.5 * (a + b - root + softMinWidth), da, 1 - da
}

// Backward sweeps the layers in reverse and passes the adjoint of each support down.
//
//	dJdRho, err := stage.Backward(dJdPrinted)
func (s *AdditiveStage) Backward(grad []float64) ([]float64, error) {
	lat := s.order.lat
	if s.out == nil || len(grad) != len(lat.CellOf) {
		return nil, fmt.Errorf("mfg: AdditiveStage.Backward got %d values, linearized=%v (expected %d after Forward)", len(grad), s.out != nil, len(lat.CellOf))
	}
	adj := lat.Scatter(grad, 0)
	for k := s.order.layers() - 1; k > 0; k-- {
		for p := range s.order.layerSize() {
			s.passAdjointDown(adj, k, p)
		}
	}
	for c := range adj {
		adj[c] *= s.dIn[c]
	}
	return lat.Gather(adj), nil
}

func (s *AdditiveStage) passAdjointDown(adj []float64, k, p int) {
	u, v := s.order.plane(p)
	c := s.order.cell(k, u, v)
	w := adj[c] * s.dSup[c]
	if w == 0 || s.sup[c].peak <= 0 {
		return
	}
	s.order.forDisc(k-1, u, v, LayerRadius(k, s.spread), func(j int) {
		adj[j] += w * s.sup[c].slope(s.out[j])
	})
}
