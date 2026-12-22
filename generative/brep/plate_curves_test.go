// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"math"
	"testing"
)

// implicitPlate samples a distance function of a profile on a grid of 1 mm.
func implicitPlate(size int, distance func(p point2) float64) *plateField {
	f := &plateField{origin: point2{-float64(size) / 2, -float64(size) / 2}, pitch: 1, dims: [2]int{size + 1, size + 1}}
	f.phi = make([]float64, f.dims[0]*f.dims[1])
	for i := range f.phi {
		f.phi[i] = distance(f.node(i))
	}
	return f
}

func disc(center point2, r float64) func(point2) float64 {
	return func(p point2) float64 { return norm2(sub2(p, center)) - r }
}

// slot is a stadium: two half circles and two straight lines.
func slot(half, r float64) func(point2) float64 {
	return func(p point2) float64 {
		return norm2(point2{max(math.Abs(p[0])-half, 0), p[1]}) - r
	}
}

func TestLoopsKeepTheMaterialOnTheLeft(t *testing.T) {
	outer, hole := disc(point2{0.3, -0.2}, 14), disc(point2{4, 1}, 5)
	loops := implicitPlate(40, func(p point2) float64 { return max(outer(p), -hole(p)) }).loops()
	if len(loops) != 2 {
		t.Fatalf("%d loops (expected 2)", len(loops))
	}
	for _, l := range loops {
		if a := loopArea(l); math.Abs(a-math.Pi*196) > 3 && math.Abs(a+math.Pi*25) > 1 {
			t.Fatalf("loop area %g (expected %g or %g)", a, math.Pi*196, -math.Pi*25)
		}
	}
	if !loopContains(loops[0], point2{4, 1}) || loopContains(loops[0], point2{19, 19}) {
		t.Fatal("loopContains gives a wrong answer")
	}
}

func TestSaddleCellsGiveClosedLoops(t *testing.T) {
	checker := func(p point2) float64 { return math.Sin(1.7*p[0]) * math.Sin(1.7*p[1]) }
	frame := disc(point2{}, 12)
	f := implicitPlate(30, func(p point2) float64 { return max(checker(p), frame(p)) })
	next, starts := f.boundarySegments()
	used := map[gridEdge]int{}
	for _, to := range next {
		used[to]++
	}
	for _, s := range starts {
		if used[s] != 1 {
			t.Fatalf("edge %v has %d incoming segments (expected 1)", s, used[s])
		}
	}
	if len(next) != len(starts) || len(f.loops()) < 4 {
		t.Fatalf("%d segments, %d starts, %d loops (expected closed loops)", len(next), len(starts), len(f.loops()))
	}
}

func TestACircleBecomesOneCircle(t *testing.T) {
	loops := implicitPlate(40, disc(point2{1.3, 2.1}, 9)).loops()
	got, off := fitLoop(loops[0], 1)
	if len(got.Curves) != 0 || math.Abs(got.RadiusMM-9) > 0.05 || norm2(sub2(got.Center, point2{1.3, 2.1})) > 0.05 || off > 0.2 {
		t.Fatalf("fit = %+v, off %g (expected radius 9 at 1.3, 2.1)", got, off)
	}
}

func TestASlotHasTwoArcsWithTangentJoints(t *testing.T) {
	loops := implicitPlate(60, slot(14, 8)).loops()
	got, off := fitLoop(loops[0], 1)
	arcs := 0
	for _, c := range got.Curves {
		if len(c.Poles) == 0 {
			arcs++
			if math.Abs(c.RadiusMM-8) > 0.4 {
				t.Fatalf("arc radius %g (expected 8)", c.RadiusMM)
			}
		}
	}
	if arcs != 2 || off > splineError {
		t.Fatalf("%d arcs, deviation %g (expected 2 and <= %g)", arcs, off, splineError)
	}
	checkJoints(t, got)
}

func TestAFreeFormHasSplinesWithTangentJoints(t *testing.T) {
	wavy := func(p point2) float64 { return norm2(p) - 16 - 2.5*math.Sin(3*math.Atan2(p[1], p[0])) }
	got, off := fitLoop(implicitPlate(50, wavy).loops()[0], 1)
	if len(got.Curves) < 2 || off > splineError {
		t.Fatalf("%d curves, deviation %g (expected >= 2 and <= %g)", len(got.Curves), off, splineError)
	}
	checkJoints(t, got)
}

// A sharp corner on a long line must not make the poles of the whole line dense.
func TestALongLineSplitsAtTightCorners(t *testing.T) {
	star := func(p point2) float64 {
		return max(math.Abs(p[0])-21, math.Abs(p[1])-21, 6-norm2(sub2(p, point2{21, 21})), 5-norm2(sub2(p, point2{-21, 0})))
	}
	got, off := fitLoop(implicitPlate(60, star).loops()[0], 1)
	poles := 0
	for _, c := range got.Curves {
		if len(c.Poles) > maxPoles {
			t.Fatalf("spline with %d poles (expected <= %d)", len(c.Poles), maxPoles)
		}
		poles += len(c.Poles)
	}
	if off > 2*splineError || poles > 160 {
		t.Fatalf("%d poles, deviation %g (expected <= 160 and <= %g)", poles, off, 2*splineError)
	}
	checkJoints(t, got)
}

func checkJoints(t *testing.T, l PlateLoop) {
	t.Helper()
	for i, c := range l.Curves {
		next := l.Curves[(i+1)%len(l.Curves)]
		if gap := norm2(sub2(c.End, next.Start)); gap > 1e-9 {
			t.Fatalf("joint %d: gap %g mm (expected 0)", i, gap)
		}
		_, out := endTangents(c)
		in, _ := endTangents(next)
		if turn := math.Abs(math.Atan2(cross2(out, in), dot2(out, in))); turn > 1e-6 {
			t.Fatalf("joint %d: turn %g rad (expected 0)", i, turn)
		}
	}
}

func endTangents(c PlateCurve) (start, end point2) {
	if n := len(c.Poles); n > 0 {
		return sub2(c.Poles[1], c.Poles[0]), sub2(c.Poles[n-1], c.Poles[n-2])
	}
	turn := func(p point2) point2 {
		r := sub2(p, c.Center)
		if c.Clockwise {
			return point2{r[1], -r[0]}
		}
		return point2{-r[1], r[0]}
	}
	return turn(c.Start), turn(c.End)
}

func TestCubicBasisIsAPartitionOfUnity(t *testing.T) {
	for n := 5; n < 12; n++ {
		for k := range 21 {
			_, b := cubicBasis(n, float64(k)/20)
			if s := b[0] + b[1] + b[2] + b[3]; math.Abs(s-1) > 1e-12 {
				t.Fatalf("n=%d t=%g: sum %g (expected 1)", n, float64(k)/20, s)
			}
		}
	}
}
