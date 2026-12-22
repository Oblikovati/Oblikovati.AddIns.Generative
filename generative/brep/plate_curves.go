// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"math"
	"slices"
)

// PlateCurve is one curve of a plate profile: an arc, or a clamped cubic B-spline with
// uniform knots. The end points are the first and the last pole of a spline.
type PlateCurve struct {
	Poles [][2]float64 // of the spline; empty for an arc

	Center     [2]float64 // of the arc
	RadiusMM   float64    // 0 for a spline
	Start, End [2]float64
	Clockwise  bool // direction of the arc from Start to End
}

// PlateLoop is a closed boundary line: a full circle, or curves with a common tangent at
// every joint.
type PlateLoop struct {
	Curves   []PlateCurve // empty for a full circle
	Center   [2]float64
	RadiusMM float64 // of the full circle, else 0
	AreaMM2  float64 // positive
}

const (
	minArcTurn    = 100 * math.Pi / 180 // a shorter arc is not clear enough in a voxel design
	minArcCount   = 8                   // points
	minArcCells   = 4                   // radius; a smaller arc is the rounding of a voxel corner
	pointsPerPole = 3                   // more poles follow the noise of the voxels
	maxPoles      = 14                  // of one spline; a longer line gets more splines
	splineError   = 0.35                // tolerance in cells, as for the cage of a solid
	jointReach    = 5                   // points on each side that define the tangent of a joint
)

// curveFitter replaces the points of a boundary line by CAD curves.
type curveFitter struct {
	pts   []point2 // at equal distances
	step  float64
	tolMM float64
	worst float64 // largest distance of a point from its curve
}

// fitLoop returns the curves for a closed boundary line of a design with the given cell size.
func fitLoop(loop []point2, cellMM float64) (PlateLoop, float64) {
	f := &curveFitter{pts: resample(loop, cellMM/2), step: cellMM / 2, tolMM: 0.2 * cellMM}
	out := PlateLoop{AreaMM2: math.Abs(loopArea(loop))}
	if center, r, off := fitCircle(f.pts); off <= f.tolMM {
		out.Center, out.RadiusMM = center, r
		return out, off
	}
	out.Curves = f.chain(f.findArcs())
	return out, f.worst
}

// fitCircle minimizes the algebraic distance (Kasa). It also returns the largest distance.
func fitCircle(pts []point2) (center point2, r, worst float64) {
	var mean point2
	for _, p := range pts {
		mean = add2(mean, scale2(p, 1/float64(len(pts))))
	}
	x := solveSym3(circleEquations(pts, mean))
	half := point2{x[0] / 2, x[1] / 2}
	center, r = add2(mean, half), math.Sqrt(max(x[2]+dot2(half, half), 0))
	for _, p := range pts {
		worst = max(worst, math.Abs(norm2(sub2(p, center))-r))
	}
	return center, r, worst
}

// circleEquations uses coordinates from the mean point, because the squares of large
// coordinates lose digits. A small ridge keeps points on one line finite.
func circleEquations(pts []point2, mean point2) (m [6]float64, rhs [3]float64) {
	for _, p := range pts {
		q := sub2(p, mean)
		s := dot2(q, q)
		m[0], m[1], m[3], m[5] = m[0]+q[0]*q[0], m[1]+q[0]*q[1], m[3]+q[1]*q[1], m[5]+1
		rhs[0], rhs[1], rhs[2] = rhs[0]+q[0]*s, rhs[1]+q[1]*s, rhs[2]+s
	}
	ridge := 1e-12 * (m[0] + m[3])
	m[0], m[3] = m[0]+ridge, m[3]+ridge
	return m, rhs
}

// arcRun is a range of points on one arc. The range can pass the end of the list.
type arcRun struct {
	first, count int
	center       point2
	r, turn, off float64
}

func (f *curveFitter) at(i int) point2 { return f.pts[(i+len(f.pts))%len(f.pts)] }

func (f *curveFitter) window(first, count int) []point2 {
	out := make([]point2, count)
	for i := range out {
		out[i] = f.at(first + i)
	}
	return out
}

// findArcs selects the runs with the largest turn that do not overlap, in line order.
func (f *curveFitter) findArcs() []arcRun {
	var all []arcRun
	for first := range f.pts {
		if run, ok := f.longestArc(first); ok {
			all = append(all, run)
		}
	}
	slices.SortStableFunc(all, func(a, b arcRun) int {
		return b.count - a.count
	})
	taken, out := make([]bool, len(f.pts)), []arcRun{}
	for _, run := range all {
		if f.claim(taken, run) {
			out = append(out, run)
		}
	}
	slices.SortFunc(out, func(a, b arcRun) int { return a.first - b.first })
	return out
}

func (f *curveFitter) longestArc(first int) (best arcRun, ok bool) {
	// Three quarters of the line at most: a full circle is a separate case.
	for count := minArcCount; count < 3*len(f.pts)/4; count += 2 {
		pts := f.window(first, count)
		center, r, off := fitCircle(pts)
		if off > f.tolMM/2 {
			break
		}
		if turn := turnAround(pts, center); math.Abs(turn) >= minArcTurn && r >= 2*minArcCells*f.step {
			best, ok = arcRun{first: first, count: count, center: center, r: r, turn: turn, off: off}, true
		}
	}
	return best, ok
}

func turnAround(pts []point2, center point2) float64 {
	sum := 0.0
	for i := 1; i < len(pts); i++ {
		a, b := sub2(pts[i-1], center), sub2(pts[i], center)
		sum += math.Atan2(cross2(a, b), dot2(a, b))
	}
	return sum
}

// claim keeps a few points free between two arcs for the spline that joins them.
func (f *curveFitter) claim(taken []bool, run arcRun) bool {
	const gap = 4
	for i := -gap; i < run.count+gap; i++ {
		if taken[(run.first+i+len(taken))%len(taken)] {
			return false
		}
	}
	for i := range run.count {
		taken[(run.first+i)%len(taken)] = true
	}
	return true
}

// joint is a point of the line where two curves meet, with the common tangent.
type joint struct {
	index   int
	at, dir point2
}

// freeJoint fits a parabola to the points around i, because one point has the noise of the
// voxels.
func (f *curveFitter) freeJoint(i int) joint {
	var sum, slope, bend point2
	var t2, t4 float64
	for k := -jointReach; k <= jointReach; k++ {
		t, p := float64(k), f.at(i+k)
		sum, slope, bend = add2(sum, p), add2(slope, scale2(p, t)), add2(bend, scale2(p, t*t))
		t2, t4 = t2+t*t, t4+t*t*t*t
	}
	at := scale2(sub2(scale2(sum, t4), scale2(bend, t2)), 1/((2*jointReach+1)*t4-t2*t2))
	return joint{index: i, at: at, dir: unit2(slope)}
}

func (f *curveFitter) arcJoint(run arcRun, i int) joint {
	out := unit2(sub2(f.at(i), run.center))
	dir := point2{-out[1], out[0]}
	if run.turn < 0 {
		dir = scale2(dir, -1)
	}
	return joint{index: i, at: add2(run.center, scale2(out, run.r)), dir: dir}
}

// chain joins the arcs with splines. A line without an arc gets two splines or more, because
// a host sketch needs two curves for a closed profile.
func (f *curveFitter) chain(arcs []arcRun) []PlateCurve {
	if len(arcs) == 0 {
		start, middle := f.freeJoint(0), f.freeJoint(len(f.pts)/2)
		end := start
		end.index = len(f.pts)
		return append(f.splines(start, middle), f.splines(middle, end)...)
	}
	var out []PlateCurve
	for k, run := range arcs {
		start, end := f.arcJoint(run, run.first), f.arcJoint(run, run.first+run.count-1)
		out = append(out, PlateCurve{Center: run.center, RadiusMM: run.r, Start: start.at, End: end.at, Clockwise: run.turn < 0})
		f.worst = max(f.worst, run.off)
		following := arcs[(k+1)%len(arcs)]
		next := f.arcJoint(following, following.first)
		if k == len(arcs)-1 {
			next.index += len(f.pts)
		}
		out = append(out, f.splines(end, next)...)
	}
	return out
}

// splines uses one spline where that is accurate enough. If not, it splits the line at the
// largest error, so a tight corner does not make the poles of the whole line dense.
func (f *curveFitter) splines(from, to joint) []PlateCurve {
	const shortest = 4 * jointReach // points of the two parts together
	curve, off, worstAt := f.spline(from, to)
	count := to.index - from.index
	if off <= splineError*2*f.step || count < shortest {
		f.worst = max(f.worst, off)
		return []PlateCurve{curve}
	}
	split := f.freeJoint(from.index + min(max(worstAt, count/4), count-count/4))
	return append(f.splines(from, split), f.splines(split, to)...)
}

// spline adds poles until the curve is inside the tolerance. It also returns the largest
// error and its point.
func (f *curveFitter) spline(from, to joint) (out PlateCurve, off float64, worstAt int) {
	pts := f.window(from.index, to.index-from.index+1)
	pts[0], pts[len(pts)-1] = from.at, to.at
	out, off = PlateCurve{Start: from.at, End: to.at}, math.Inf(1)
	for n := 5; n <= max(min(len(pts)/pointsPerPole, maxPoles), 5) && off > splineError*2*f.step; n++ {
		if poles, d, at := fitClampedSpline(pts, from.dir, to.dir, n); d < off {
			out.Poles, off, worstAt = poles, d, at
		}
	}
	return out, off, worstAt
}
