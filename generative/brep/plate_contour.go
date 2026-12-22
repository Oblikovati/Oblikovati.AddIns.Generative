// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"fmt"
	"math"

	"oblikovati.org/generative/generative/voxel"
)

// point2 is a point in the plane of a plate, in mm. For the cutting axis X, Y, or Z the
// plane axes are (Y, Z), (Z, X), or (X, Y), so the plane normal is the cutting axis.
type point2 = [2]float64

func sub2(a, b point2) point2           { return point2{a[0] - b[0], a[1] - b[1]} }
func add2(a, b point2) point2           { return point2{a[0] + b[0], a[1] + b[1]} }
func scale2(a point2, s float64) point2 { return point2{a[0] * s, a[1] * s} }
func dot2(a, b point2) float64          { return a[0]*b[0] + a[1]*b[1] }
func cross2(a, b point2) float64        { return a[0]*b[1] - a[1]*b[0] }
func norm2(a point2) float64            { return math.Hypot(a[0], a[1]) }
func unit2(a point2) point2             { return scale2(a, 1/max(norm2(a), math.SmallestNonzeroFloat64)) }

// plateField is the profile of a cut plate: negative where the plate has material.
type plateField struct {
	origin point2
	pitch  float64
	dims   [2]int
	phi    []float64
	loMM   float64 // faces of the plate along the cutting axis
	hiMM   float64
}

// plateLayers returns the first and the last lattice layer along the axis with design cells.
func (b *latticeBuilder) plateLayers(axis int) (first, last int, err error) {
	first, last = b.lat.Dims[axis], -1
	for i, f := range b.flags {
		if f == voxel.FlagDesign || f == voxel.FlagStartingShape {
			k := b.lat.coord(i)[axis]
			first, last = min(first, k), max(last, k)
		}
	}
	if last < first {
		return 0, 0, fmt.Errorf("brep: the design has no cell outside the Preserves (expected >= 1 for a cut plate)")
	}
	return first, last, nil
}

// plateField reduces the design to one profile. A column has material only when every layer
// has it, so the plate cannot enter an Obstacle or a cross hole at another height. The outer
// layers count only for the Obstacles: there, the Preserves end with the plate.
func (b *latticeBuilder) plateField(axis int) (*plateField, error) {
	first, last, err := b.plateLayers(axis)
	if err != nil {
		return nil, err
	}
	u, v := (axis+1)%3, (axis+2)%3
	f := &plateField{origin: point2{b.lat.OriginMM[u], b.lat.OriginMM[v]}, pitch: b.lat.PitchMM, dims: [2]int{b.lat.Dims[u], b.lat.Dims[v]}}
	f.phi = make([]float64, f.dims[0]*f.dims[1])
	for i := range f.phi {
		var c [3]int
		c[u], c[v] = i%f.dims[0], i/f.dims[0]
		f.phi[i] = b.worstOfColumn(c, axis, first, last)
	}
	half := 0.5 * b.lat.PitchMM
	f.loMM = b.nearestFace(axis, b.lat.OriginMM[axis]+float64(first)*b.lat.PitchMM-half)
	f.hiMM = b.nearestFace(axis, b.lat.OriginMM[axis]+float64(last)*b.lat.PitchMM+half)
	return f, nil
}

func (b *latticeBuilder) worstOfColumn(c [3]int, axis, first, last int) float64 {
	worst := math.Inf(-1)
	for k := first; k <= last; k++ {
		c[axis] = k
		if last-first >= 2 && (k == first || k == last) {
			worst = max(worst, b.missingClearance(b.lat.PointMM(c)))
			continue
		}
		worst = max(worst, b.lat.Phi[b.lat.index(c)])
	}
	return min(worst, 10*b.lat.PitchMM) // keeps the value finite without an Obstacle
}

// nearestFace moves a voxel boundary to the exact end of a study body, if one is near.
func (b *latticeBuilder) nearestFace(axis int, at float64) float64 {
	best, gap := at, b.lat.PitchMM
	for _, m := range b.design.Meshes {
		for _, face := range [2]float64{m.MinMM[axis], m.MaxMM[axis]} {
			if d := math.Abs(face - at); d < gap {
				best, gap = face, d
			}
		}
	}
	return best
}

func (f *plateField) node(i int) point2 {
	return add2(f.origin, scale2(point2{float64(i % f.dims[0]), float64(i / f.dims[0])}, f.pitch))
}

// loops returns the closed boundary lines (marching squares). The material is on the left, so
// an outer line runs counter-clockwise and a hole runs clockwise.
func (f *plateField) loops() [][]point2 {
	next, starts := f.boundarySegments()
	var out [][]point2
	for _, s := range starts {
		var loop []point2
		for at, ok := next[s]; ok; at, ok = next[s] {
			loop = append(loop, f.crossing(s))
			delete(next, s)
			s = at
		}
		if len(loop) > 2 {
			out = append(out, loop)
		}
	}
	return out
}

// gridEdge is an edge of the node grid: from node, along u (0) or v (1).
type gridEdge struct{ node, along int }

func (f *plateField) boundarySegments() (map[gridEdge]gridEdge, []gridEdge) {
	next, starts := map[gridEdge]gridEdge{}, []gridEdge{}
	w := f.dims[0]
	for i := range f.phi {
		if i%w == w-1 || i/w == f.dims[1]-1 {
			continue
		}
		corners := [4]int{i, i + 1, i + 1 + w, i + w}
		edges := [4]gridEdge{{i, 0}, {i + 1, 1}, {i + w, 0}, {i, 1}}
		for k, to := range f.cellSegments(corners) {
			if to >= 0 {
				next[edges[k]] = edges[to]
				starts = append(starts, edges[k])
			}
		}
	}
	return next, starts
}

// cellSegments returns, for each edge of a cell where the material ends, the edge where the
// boundary line leaves the cell. Edge k goes from corner k to corner k+1.
func (f *plateField) cellSegments(corners [4]int) (to [4]int) {
	inside, mean := [4]bool{}, 0.0
	for k, c := range corners {
		inside[k], mean = f.phi[c] < 0, mean+f.phi[c]
	}
	step := 1 // the line passes around the corner without material
	if mean >= 0 {
		step = 3
	}
	for k := range 4 {
		to[k] = -1
		if !inside[k] || inside[(k+1)%4] {
			continue
		}
		for j := (k + step) % 4; j != k; j = (j + step) % 4 {
			if !inside[j] && inside[(j+1)%4] {
				to[k] = j
				break
			}
		}
	}
	return to
}

func (f *plateField) crossing(e gridEdge) point2 {
	other := e.node + 1
	if e.along == 1 {
		other = e.node + f.dims[0]
	}
	a, b := f.phi[e.node], f.phi[other]
	t := min(max(a/(a-b), 0.02), 0.98) // two lines never touch at a node
	return add2(f.node(e.node), scale2(sub2(f.node(other), f.node(e.node)), t))
}

func loopArea(loop []point2) float64 {
	sum := 0.0
	for i, p := range loop {
		sum += cross2(p, loop[(i+1)%len(loop)])
	}
	return sum / 2
}

func loopContains(loop []point2, p point2) bool {
	inside := false
	for i, a := range loop {
		b := loop[(i+1)%len(loop)]
		if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < a[0]+(b[0]-a[0])*(p[1]-a[1])/(b[1]-a[1]) {
			inside = !inside
		}
	}
	return inside
}

// resample spreads the points of a closed line at equal distances.
func resample(loop []point2, step float64) []point2 {
	total := 0.0
	for i, p := range loop {
		total += norm2(sub2(loop[(i+1)%len(loop)], p))
	}
	n := max(int(math.Ceil(total/step)), 12)
	out, walked, seg := make([]point2, 0, n), 0.0, 0
	for k := range n {
		target := total * float64(k) / float64(n)
		for {
			a, b := loop[seg], loop[(seg+1)%len(loop)]
			d := norm2(sub2(b, a))
			if walked+d >= target || seg == len(loop)-1 {
				out = append(out, add2(a, scale2(sub2(b, a), min((target-walked)/max(d, 1e-300), 1))))
				break
			}
			walked, seg = walked+d, seg+1
		}
	}
	return out
}
