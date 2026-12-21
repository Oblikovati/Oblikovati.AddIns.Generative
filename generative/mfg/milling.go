// SPDX-License-Identifier: Apache-2.0

package mfg

import (
	"fmt"
	"math"

	"oblikovati.org/generative/generative/voxel"
)

// MillingSetup describes the spindle directions and the cutter. A direction points from
// the part to the spindle. TerraceMM > 0 selects 2.5-axis pockets with flat floors at
// multiples of TerraceMM.
type MillingSetup struct {
	Directions     [][3]float64
	ToolDiameterMM float64
	ShoulderMM     float64 // reach of the cutter below the head; 0 = unlimited
	HeadDiameterMM float64
	TerraceMM      float64
}

// Validate reports a setup that the filter cannot represent.
//
//	err := setup.Validate()
func (m MillingSetup) Validate() error {
	if len(m.Directions) == 0 || m.ToolDiameterMM <= 0 || m.ShoulderMM < 0 || m.HeadDiameterMM < 0 || m.TerraceMM < 0 {
		return fmt.Errorf("mfg: milling setup %+v (expected >= 1 direction, tool diameter > 0, other lengths >= 0)", m)
	}
	for _, d := range m.Directions {
		if n := voxel.Norm3(d); math.Abs(n-1) > 1e-6 {
			return fmt.Errorf("mfg: milling direction %v has length %g (expected a unit vector)", d, n)
		}
		if _, aligned := alignedAxis(d); m.TerraceMM > 0 && !aligned {
			return fmt.Errorf("mfg: 2.5-axis milling direction %v (expected a principal axis)", d)
		}
	}
	return nil
}

// HemisphereDirections samples a cone around axis for 5-axis milling: the axis and, per
// ring, 6 more directions than on the ring before it.
//
//	dirs := mfg.HemisphereDirections([3]float64{0, 0, 1}, 60, 2) // 19 directions
func HemisphereDirections(axis [3]float64, maxTiltDeg float64, rings int) [][3]float64 {
	dirs := [][3]float64{axis}
	helper := [3]float64{1, 0, 0}
	if math.Abs(axis[0]) > 0.9 {
		helper = [3]float64{0, 1, 0}
	}
	u := voxel.Normalize3(voxel.Cross3Vec(axis, helper))
	v := voxel.Cross3Vec(axis, u)
	for ring := 1; ring <= rings; ring++ {
		tilt := maxTiltDeg * math.Pi / 180 * float64(ring) / float64(rings)
		for n := range 6 * ring {
			az := 2 * math.Pi * float64(n) / float64(6*ring)
			side := voxel.Add3(voxel.Scale3(u, math.Cos(az)), voxel.Scale3(v, math.Sin(az)))
			dirs = append(dirs, voxel.Add3(voxel.Scale3(axis, math.Cos(tilt)), voxel.Scale3(side, math.Sin(tilt))))
		}
	}
	return dirs
}

// alignedAxis returns the dominant axis of d and whether d is parallel to it.
func alignedAxis(d [3]float64) (int, bool) {
	axis := 0
	for a := 1; a < 3; a++ {
		if math.Abs(d[a]) > math.Abs(d[axis])+1e-9 {
			axis = a
		}
	}
	return axis, math.Abs(d[axis]) > 1-1e-9
}

// CutterPath is one spindle direction in lattice terms. The Vulkan stage uses the same
// values.
type CutterPath struct {
	Axis         int        // dominant axis, along which the layers follow each other
	Sign         int        // sweep sign: layer 0 is next to the spindle
	Drift        [2]float64 // lateral shift (cells) toward the spindle per layer
	Tool         [][3]int   // cutter cells around the tool centre
	Head         [][3]int   // head cells, which are one shoulder length nearer the spindle
	TerraceCells int
}

// Paths converts the setup to cells of the given pitch.
//
//	paths := setup.Paths(grid.PitchMM)
func (m MillingSetup) Paths(pitchMM float64) []CutterPath {
	out := make([]CutterPath, len(m.Directions))
	for i, d := range m.Directions {
		axis, aligned := alignedAxis(d)
		p := CutterPath{Axis: axis, Sign: 1, TerraceCells: int(math.Round(m.TerraceMM / pitchMM))}
		if d[axis] > 0 {
			p.Sign = -1
		}
		p.Drift = [2]float64{d[(axis+1)%3] / math.Abs(d[axis]), d[(axis+2)%3] / math.Abs(d[axis])}
		p.Tool = cutterStencil(axis, aligned, cutterRadius(m.ToolDiameterMM, pitchMM))
		if m.ShoulderMM > 0 && m.HeadDiameterMM > m.ToolDiameterMM {
			reach := voxel.Scale3(d, m.ShoulderMM/pitchMM)
			head := cutterStencil(axis, aligned, cutterRadius(m.HeadDiameterMM, pitchMM))
			p.Head = head.shifted([3]int{int(math.Round(reach[0])), int(math.Round(reach[1])), int(math.Round(reach[2]))})
		}
		out[i] = p
	}
	return out
}

// PaddingCells is the margin that the tool centre needs around the part.
//
//	lat, err := voxel.BuildDenseLattice(grid, setup.PaddingCells(grid.PitchMM))
func (m MillingSetup) PaddingCells(pitchMM float64) int {
	return cutterRadius(m.ToolDiameterMM, pitchMM) + 1
}

// cutterStencil is a flat end mill for a principal axis and a ball end mill otherwise.
func cutterStencil(axis int, aligned bool, radius int) stencil {
	if aligned {
		return discStencil(axis, radius)
	}
	return ballStencil(radius)
}

// cutterRadius rounds up, so a channel of 2r+1 cells is never narrower than the cutter.
func cutterRadius(diameterMM, pitchMM float64) int {
	return max(int(math.Ceil((diameterMM/pitchMM-1)/2-1e-9)), 0)
}

// MillingStage keeps only voids that the cutter can reach from at least one direction. For
// each direction, a cell in the shadow of material is filled, tool centres that collide
// with the cutter or the head are blocked, and a cell stays void when some free tool
// centre covers it (#15).
type MillingStage struct {
	lat   *voxel.DenseLattice
	paths []CutterPath
	pad   int
	pull  pullBack
}

// NewMillingStage prepares the filter on a lattice with room for the tool.
//
//	stage, err := mfg.NewMillingStage(grid, mfg.MillingSetup{Directions: [][3]float64{{0, 0, 1}}, ToolDiameterMM: 4})
func NewMillingStage(grid *voxel.BrickGrid, setup MillingSetup) (*MillingStage, error) {
	if err := setup.Validate(); err != nil {
		return nil, err
	}
	if grid == nil {
		return nil, fmt.Errorf("mfg: NewMillingStage got grid=nil (expected a voxel grid)")
	}
	pad := setup.PaddingCells(grid.PitchMM)
	lat, err := voxel.BuildDenseLattice(grid, pad)
	if err != nil {
		return nil, err
	}
	return &MillingStage{lat: lat, paths: setup.Paths(grid.PitchMM), pad: pad}, nil
}

// Forward returns the density that the setups can mill.
//
//	milled, err := stage.Forward(rho, 0)
func (s *MillingStage) Forward(in []float64, _ float64) ([]float64, error) {
	if len(in) != len(s.lat.CellOf) {
		return nil, fmt.Errorf("mfg: MillingStage.Forward got %d values (expected %d elements)", len(in), len(s.lat.CellOf))
	}
	cells := s.lat.Scatter(in, 0)
	reached, pulls := make([][]float64, len(s.paths)), make([]pullBack, len(s.paths))
	for m, path := range s.paths {
		reached[m], pulls[m] = s.millFrom(cells, path)
	}
	out, split := leastSolid(reached)
	pinPreserve(s.lat, out, 1)
	s.pull = func(adj []float64) []float64 {
		pinPreserve(s.lat, adj, 0)
		return sumOverPaths(split(adj), pulls)
	}
	return s.lat.Gather(out), nil
}

func sumOverPaths(parts [][]float64, pulls []pullBack) []float64 {
	sum := make([]float64, len(parts[0]))
	for m, part := range parts {
		for i, a := range pulls[m](part) {
			sum[i] += a
		}
	}
	return sum
}

// Backward applies the exact adjoint.
//
//	dJdRho, err := stage.Backward(dJdMilled)
func (s *MillingStage) Backward(grad []float64) ([]float64, error) {
	return pullElements(s.lat, s.pull, grad)
}

// millFrom composes shadow, optional terraces, collision, and cutter coverage.
func (s *MillingStage) millFrom(cells []float64, path CutterPath) ([]float64, pullBack) {
	shadow, pullShadow := castShadow(s.lat, cells, path)
	if path.TerraceCells > 1 {
		flat, pullFlat := terrace(newLayerOrder(s.lat, path.Axis, path.Sign), shadow, path.TerraceCells, s.pad)
		inner := pullShadow
		shadow, pullShadow = flat, func(adj []float64) []float64 { return inner(pullFlat(adj)) }
	}
	blocked, pullBlocked := blockedCentres(s.lat, shadow, path)
	solid, pullSolid := stencil(path.Tool).extreme(s.lat, blocked, -extremeSharpness)
	return solid, func(adj []float64) []float64 { return pullShadow(pullBlocked(pullSolid(adj))) }
}

func blockedCentres(lat *voxel.DenseLattice, shadow []float64, path CutterPath) ([]float64, pullBack) {
	tool, pullTool := stencil(path.Tool).extreme(lat, shadow, extremeSharpness)
	if len(path.Head) == 0 {
		return tool, pullTool
	}
	head, pullHead := stencil(path.Head).extreme(lat, shadow, extremeSharpness)
	out, dTool := make([]float64, len(tool)), make([]float64, len(tool))
	for i := range out {
		out[i], dTool[i] = softMax2(tool[i], head[i])
	}
	return out, func(adj []float64) []float64 {
		a, b := make([]float64, len(adj)), make([]float64, len(adj))
		for i, x := range adj {
			a[i], b[i] = x*dTool[i], x*(1-dTool[i])
		}
		sum := pullTool(a)
		for i, x := range pullHead(b) {
			sum[i] += x
		}
		return sum
	}
}

// leastSolid is the soft minimum over the directions: one free direction is sufficient.
func leastSolid(reached [][]float64) ([]float64, func(adj []float64) [][]float64) {
	out, terms := make([]float64, len(reached[0])), make([]softExtreme, len(reached[0]))
	for i := range out {
		terms[i] = boltzmann(-extremeSharpness, len(reached), func(m int) float64 { return reached[m][i] })
		out[i] = terms[i].value
	}
	return out, func(adj []float64) [][]float64 {
		parts := make([][]float64, len(reached))
		for m, field := range reached {
			parts[m] = make([]float64, len(adj))
			for i, a := range adj {
				parts[m][i] = a * terms[i].slope(-extremeSharpness, field[i])
			}
		}
		return parts
	}
}

// pinPreserve sets Preserve cells to value: 1 for densities, 0 for adjoints. An undercut
// below a Preserve face stays filled; the Preserve body itself is made beforehand.
func pinPreserve(lat *voxel.DenseLattice, field []float64, value float64) {
	for i, e := range lat.ElemOf {
		if e >= 0 && lat.Flags[i] == voxel.FlagPreserve {
			field[i] = value
		}
	}
}

func pullElements(lat *voxel.DenseLattice, pull pullBack, grad []float64) ([]float64, error) {
	if pull == nil || len(grad) != len(lat.CellOf) {
		return nil, fmt.Errorf("mfg: Backward got %d values, linearized=%v (expected %d after Forward)", len(grad), pull != nil, len(lat.CellOf))
	}
	return lat.Gather(pull(lat.Scatter(grad, 0))), nil
}
