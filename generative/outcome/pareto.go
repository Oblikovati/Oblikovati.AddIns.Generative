// SPDX-License-Identifier: Apache-2.0

package outcome

import (
	"cmp"
	"math"
	"slices"
)

// frontAxes are the competing goals of the Pareto front.
var frontAxes = []Axis{AxisMass, AxisDisplacement, AxisSafetyFactor, AxisCost}

// ParetoFront returns the IDs of the outcomes that no other outcome beats in mass,
// displacement, safety factor, and cost together. Outcomes that miss a limit are not
// candidates. The order starts with the best compromise: the smallest distance to the
// ideal point in normalized metrics.
//
//	ids := outcome.ParetoFront(all)
func ParetoFront(all []Outcome) []string {
	var ids []string
	var points [][]float64
	for _, o := range all {
		if cp := o.Final(); cp != nil && cp.LimitsMet {
			ids, points = append(ids, o.ID), append(points, goalVector(cp.Metrics))
		}
	}
	front := make([]int, 0, len(ids))
	for i := range points {
		if !slices.ContainsFunc(points, func(p []float64) bool { return dominates(p, points[i]) }) {
			front = append(front, i)
		}
	}
	dist := idealDistances(points, front)
	slices.SortStableFunc(front, func(a, b int) int { return cmp.Compare(dist[a], dist[b]) })
	out := make([]string, len(front))
	for i, k := range front {
		out[i] = ids[k]
	}
	return out
}

// TradeOff returns the outcomes on the front of two metrics, sorted by x from the best value.
// The scatter plot connects them. Outcomes that miss a limit are not candidates.
//
//	line := outcome.TradeOff(all, outcome.AxisMass, outcome.AxisCost)
func TradeOff(all []Outcome, x, y Axis) []Outcome {
	var candidates []Outcome
	for _, o := range all {
		if cp := o.Final(); cp != nil && cp.LimitsMet {
			candidates = append(candidates, o)
		}
	}
	slices.SortStableFunc(candidates, func(a, b Outcome) int {
		return cmp.Or(cmp.Compare(rankValue(a, x), rankValue(b, x)), cmp.Compare(rankValue(a, y), rankValue(b, y)))
	})
	var front []Outcome
	best := math.MaxFloat64
	for _, o := range candidates {
		if r := rankValue(o, y); r < best && rankValue(o, x) < math.MaxFloat64 {
			front, best = append(front, o), r
		}
	}
	return front
}

func goalVector(m Metrics) []float64 {
	v := make([]float64, len(frontAxes))
	for i, a := range frontAxes {
		v[i] = -float64(a.Better) * a.value(m)
	}
	return v
}

func dominates(a, b []float64) bool {
	better := false
	for i := range a {
		if a[i] > b[i] {
			return false
		}
		better = better || a[i] < b[i]
	}
	return better
}

func idealDistances(points [][]float64, front []int) map[int]float64 {
	dist := make(map[int]float64, len(front))
	for d := range frontAxes {
		lo, hi := math.Inf(1), math.Inf(-1)
		for _, k := range front {
			lo, hi = min(lo, points[k][d]), max(hi, points[k][d])
		}
		if hi <= lo {
			continue
		}
		for _, k := range front {
			t := (points[k][d] - lo) / (hi - lo)
			dist[k] += t * t
		}
	}
	return dist
}
