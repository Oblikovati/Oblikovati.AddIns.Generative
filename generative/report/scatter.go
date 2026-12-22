// SPDX-License-Identifier: Apache-2.0

package report

import (
	"math"
	"slices"

	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
)

// Size of the plot in user units, and the margins for the axis texts.
const (
	plotWidth, plotHeight   = 720.0, 400.0
	marginLeft, marginRight = 64.0, 24.0
	marginTop, marginBottom = 20.0, 52.0
	tickGoal                = 5
	markerSize              = 6.0
)

// marker is one outcome. The shape gives the method, because five colors on a scatter plot
// are not distinct for all readers. The color only separates the best trade-off.
type marker struct {
	X, Y  float64
	Shape string // SVG path
	Best  bool
	Label string
	Tip   string
}

type tick struct {
	At   float64
	Text string
}

type legendEntry struct {
	X      float64
	TextX  float64
	Shape  string
	Method string
}

type scatter struct {
	Title          string
	XTitle, YTitle string
	XTicks, YTicks []tick
	Markers        []marker
	Front          string // SVG points of the trade-off line
	Legend         []legendEntry
	Width, Height  float64
	Left, Right    float64
	Top, Bottom    float64
}

// shapes gives each method one marker around the origin.
var shapes = map[model.ManufacturingMethod]string{
	model.MethodUnrestricted: "M-6,0a6,6 0 1,0 12,0a6,6 0 1,0 -12,0Z",
	model.MethodAdditive:     "M0,-7L7,5.5L-7,5.5Z",
	model.MethodMilling:      "M-5.5,-5.5H5.5V5.5H-5.5Z",
	model.MethodTwoAxisCut:   "M0,-7.5L7.5,0L0,7.5L-7.5,0Z",
	model.MethodDieCasting:   "M-2.2,-7H2.2V-2.2H7V2.2H2.2V7H-2.2V2.2H-7V-2.2H-2.2Z",
}

func emptyScatter(x, y outcome.Axis) scatter {
	return scatter{
		Title: y.Label + " against " + x.Label, XTitle: x.Title(), YTitle: y.Title(), Width: plotWidth, Height: plotHeight,
		Left: marginLeft, Right: plotWidth - marginRight, Top: marginTop, Bottom: plotHeight - marginBottom,
	}
}

func newScatter(all []outcome.Outcome, x, y outcome.Axis) scatter {
	s := emptyScatter(x, y)
	toX, xTicks := axisScale(all, x, s.Left, s.Right)
	toY, yTicks := axisScale(all, y, s.Bottom, s.Top)
	s.XTicks, s.YTicks = xTicks, yTicks
	front := outcome.TradeOff(all, x, y)
	for _, o := range front {
		s.Front += number(toX(value(o, x))) + "," + number(toY(value(o, y))) + " "
	}
	for _, o := range all {
		vx, vy := value(o, x), value(o, y)
		if vx <= 0 || vy <= 0 {
			continue
		}
		s.Markers = append(s.Markers, marker{
			X: toX(vx), Y: toY(vy), Shape: shapes[o.Spec.Method], Best: contains(front, o.ID), Label: number(float64(o.Number)),
			Tip: o.Name() + ": " + number(vx) + " " + x.Unit + ", " + y.Label + " " + number(vy),
		})
	}
	s.Legend = methodLegend(all)
	return s
}

func contains(all []outcome.Outcome, id string) bool {
	return slices.ContainsFunc(all, func(o outcome.Outcome) bool { return o.ID == id })
}

func methodLegend(all []outcome.Outcome) []legendEntry {
	var entries []legendEntry
	for _, m := range model.AllMethods() {
		if slices.ContainsFunc(all, func(o outcome.Outcome) bool { return o.Spec.Method == m && o.Final() != nil }) {
			at := marginLeft + 125*float64(len(entries))
			entries = append(entries, legendEntry{X: at, TextX: at + 2*markerSize, Shape: shapes[m], Method: m.Label()})
		}
	}
	return entries
}

func value(o outcome.Outcome, axis outcome.Axis) float64 {
	if cp := o.Final(); cp != nil {
		v, _ := axis.Value(cp.Metrics)
		return v
	}
	return 0
}

// axisScale starts at zero, so that the distances between the outcomes are honest ratios.
func axisScale(all []outcome.Outcome, axis outcome.Axis, from, to float64) (func(v float64) float64, []tick) {
	top := 0.0
	for _, o := range all {
		top = max(top, value(o, axis))
	}
	if top == 0 {
		top = 1
	}
	step := tickStep(top / tickGoal)
	end := step * math.Ceil(top*1.02/step)
	at := func(v float64) float64 { return from + (to-from)*v/end }
	var ticks []tick
	for i := 0; float64(i)*step <= end*1.001; i++ {
		ticks = append(ticks, tick{At: at(float64(i) * step), Text: number(float64(i) * step)})
	}
	return at, ticks
}

// tickStep rounds up to 1, 2, or 5 times a power of ten.
func tickStep(raw float64) float64 {
	base := math.Pow(10, math.Floor(math.Log10(raw)))
	for _, m := range []float64{1, 2, 5} {
		if raw <= m*base {
			return m * base
		}
	}
	return 10 * base
}
