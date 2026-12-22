// SPDX-License-Identifier: Apache-2.0

package ui

import (
	"fmt"
	"math"
	"slices"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
	"oblikovati.org/generative/generative/preview"
)

const (
	// OutcomeGraphicsID identifies the surfaces of the selected and the compared outcome.
	OutcomeGraphicsID = "generative.outcome.surface"
	// OutcomeLegendID identifies the color bar of the surfaces.
	OutcomeLegendID = "generative.outcome.legend"

	selectedNodeID = "selected"
	comparedNodeID = "compared"
	overlayOpacity = 0.35
	besideGap      = 1.2  // distance between two surfaces / width of the first one
	coordsPerCM    = 1e4  // 1 µm; more digits only make the message longer
	roleBands      = 2    // generated and Preserve
	minStressMPa   = 1e-9 // tol: avoids x/0 at a vertex without stress
)

// colorRamp holds the RGB stops of a host color map. A surface needs a mapper in the units
// of its scalars, and the named maps of the host cover only 0..1.
type colorRamp [][3]float32

var (
	rampViridis  = colorRamp{{.267, .005, .329}, {.230, .322, .546}, {.128, .567, .551}, {.369, .789, .383}, {.993, .906, .144}}
	rampPlasma   = colorRamp{{.050, .030, .528}, {.494, .012, .658}, {.798, .280, .470}, {.973, .586, .254}, {.940, .975, .131}}
	rampCoolWarm = colorRamp{{.230, .299, .754}, {.552, .690, .996}, {.865, .865, .865}, {.958, .602, .480}, {.706, .016, .150}}
	rampRoles    = colorRamp{{.122, .467, .706}, {1, .498, .055}} // the first two colors of obk.categorical
)

// mapper stretches the ramp over lo..hi.
func (r colorRamp) mapper(lo, hi float64) wire.GraphicsColorMapper {
	var m wire.GraphicsColorMapper
	for i, c := range r {
		m.Values = append(m.Values, lo+(hi-lo)*float64(i)/float64(len(r)-1))
		m.Colors = append(m.Colors, c[0], c[1], c[2], 1)
	}
	return m
}

// SurfacePart is one outcome design in the viewport.
type SurfacePart struct {
	Design   *outcome.Checkpoint
	Material model.MaterialCandidate
}

// SurfaceScene is everything that the outcome surfaces and the legend depend on.
type SurfaceScene struct {
	Display      DisplayMode
	LoadCase     int // -1 = worst case
	LoadCaseName string
	SafetyFactor float64 // requirement of the study; the middle of the color range
	Selected     SurfacePart
	Compared     *SurfacePart
	Overlay      bool
}

// fieldStyle is a display mode with its value range.
type fieldStyle struct {
	ramp      colorRamp
	lo, hi    float64
	namedMap  string
	unit      string
	scalarsOf func(p SurfacePart) []float64
}

// Scene returns what the viewport must show, or nil when the selected outcome has no result.
//
//	scene := view.Scene(outcomes, study)
func (v *ExploreView) Scene(all []outcome.Outcome, st *model.Study) *SurfaceScene {
	selected := FindOutcome(all, v.SelectedID)
	design := v.Design(selected)
	if design == nil || st == nil {
		return nil
	}
	cases := loadCaseOptions(st)
	scene := &SurfaceScene{
		Display: v.Display, LoadCase: v.LoadCase, LoadCaseName: cases[min(v.LoadCase+1, len(cases)-1)],
		SafetyFactor: max(st.Objective.SafetyFactor, 1), Overlay: v.CompareOverlay,
		Selected: SurfacePart{Design: design, Material: selected.Material},
	}
	if other := FindOutcome(all, v.CompareID); v.Design(other) != nil {
		scene.Compared = &SurfacePart{Design: v.Design(other), Material: other.Material}
	}
	return scene
}

// ShowSurfaces draws the surfaces and the legend.
//
//	err := ui.ShowSurfaces(cli, view.Scene(outcomes, study))
func ShowSurfaces(c *client.Client, s *SurfaceScene) error {
	style := s.style()
	nodes := []wire.GraphicsNode{surfaceNode(selectedNodeID, s.Selected, style, 0)}
	if s.Compared != nil {
		nodes = append(nodes, s.comparedNode(style))
	}
	if _, err := c.Graphics().Set(wire.SetClientGraphicsArgs{ClientId: OutcomeGraphicsID, Nodes: nodes}); err != nil {
		return fmt.Errorf("ui: draw outcome surface: %w", err)
	}
	return showLegend(c, s, style)
}

// HideSurfaces removes the surfaces and the legend.
//
//	err := ui.HideSurfaces(cli)
func HideSurfaces(c *client.Client) error {
	err := c.Graphics().Delete(OutcomeGraphicsID)
	if _, legendErr := c.Graphics().DeleteLegend(OutcomeLegendID); err == nil {
		err = legendErr
	}
	return err
}

func (s *SurfaceScene) comparedNode(style fieldStyle) wire.GraphicsNode {
	if !s.Overlay {
		lo, hi := boundsX(s.Selected.Design.Surface)
		return surfaceNode(comparedNodeID, *s.Compared, style, besideGap*(hi-lo))
	}
	node := surfaceNode(comparedNodeID, *s.Compared, style, 0)
	p := &node.Primitives[0]
	p.Scalars, p.ColorMapper = nil, nil
	p.Color, p.ColorBinding, p.Opacity = []float32{0.6, 0.6, 0.65, overlayOpacity}, string(types.GraphicsColorOverall), overlayOpacity
	node.Opacity = overlayOpacity
	return node
}

func surfaceNode(id string, part SurfacePart, style fieldStyle, shiftX float64) wire.GraphicsNode {
	mapper := style.ramp.mapper(style.lo, style.hi)
	return wire.GraphicsNode{Id: id, Primitives: []wire.GraphicsPrimitive{{
		Kind: string(types.GraphicsTriangles), Coordinates: shortCoords(part.Design.Surface.CoordsCM, shiftX), Indices: part.Design.Surface.Indices,
		Scalars: style.scalarsOf(part), ColorMapper: &mapper, ColorBinding: string(types.GraphicsColorPerVertex),
	}}}
}

func shortCoords(coords []float64, shiftX float64) []float64 {
	out := make([]float64, len(coords))
	for i, x := range coords {
		if i%3 == 0 {
			x += shiftX
		}
		out[i] = math.Round(x*coordsPerCM) / coordsPerCM
	}
	return out
}

func boundsX(mesh preview.Mesh) (lo, hi float64) {
	lo, hi = math.Inf(1), math.Inf(-1)
	for i := 0; i < len(mesh.CoordsCM); i += 3 {
		lo, hi = min(lo, mesh.CoordsCM[i]), max(hi, mesh.CoordsCM[i])
	}
	return lo, hi
}

func (s *SurfaceScene) style() fieldStyle {
	switch s.Display {
	case DisplaySafetyFactor:
		return s.safetyStyle()
	case DisplayDisplacement:
		return s.measuredStyle(fieldStyle{ramp: rampPlasma, namedMap: types.ColormapPlasma, unit: "mm", scalarsOf: func(p SurfacePart) []float64 {
			return shortScalars(outcome.Envelope(p.Design.Fields.DisplacementMM, s.LoadCase))
		}})
	case DisplayRole:
		return fieldStyle{ramp: rampRoles, hi: 1, scalarsOf: func(p SurfacePart) []float64 { return shortScalars(p.Design.Fields.Role) }}
	default:
		return s.measuredStyle(fieldStyle{ramp: rampViridis, namedMap: types.ColormapViridis, unit: "MPa", scalarsOf: func(p SurfacePart) []float64 {
			return shortScalars(outcome.Envelope(p.Design.Fields.StressMPa, s.LoadCase))
		}})
	}
}

// safetyStyle puts the required factor in the middle of the range. The color map is
// reversed, because a small factor is the dangerous end and must be red.
func (s *SurfaceScene) safetyStyle() fieldStyle {
	reversed := slices.Clone(rampCoolWarm)
	slices.Reverse(reversed)
	end := 2 * s.SafetyFactor
	return fieldStyle{ramp: reversed, hi: end, unit: "x", scalarsOf: func(p SurfacePart) []float64 {
		stress := outcome.Envelope(p.Design.Fields.StressMPa, s.LoadCase)
		out := make([]float64, len(stress))
		for i, v := range stress {
			out[i] = roundDigits(min(p.Material.YieldMPa/max(float64(v), minStressMPa), end))
		}
		return out
	}}
}

// measuredStyle uses one range for both surfaces, so that their colors are comparable.
func (s *SurfaceScene) measuredStyle(style fieldStyle) fieldStyle {
	parts := []SurfacePart{s.Selected}
	if s.Compared != nil && !s.Overlay {
		parts = append(parts, *s.Compared)
	}
	for _, p := range parts {
		for _, v := range style.scalarsOf(p) {
			style.hi = max(style.hi, v)
		}
	}
	if style.hi == 0 {
		style.hi = 1 // the legend needs a range that is not empty
	}
	return style
}

func shortScalars(values []float32) []float64 {
	out := make([]float64, len(values))
	for i, v := range values {
		out[i] = roundDigits(float64(v))
	}
	return out
}

// roundDigits keeps four significant digits.
func roundDigits(v float64) float64 {
	if v == 0 || math.IsInf(v, 0) || math.IsNaN(v) {
		return 0
	}
	step := math.Pow(10, math.Floor(math.Log10(math.Abs(v)))-3)
	return math.Round(v/step) * step
}

func showLegend(c *client.Client, s *SurfaceScene, style fieldStyle) error {
	legend := wire.ViewportLegendSpec{
		ID: OutcomeLegendID, ClientID: OutcomeGraphicsID, Title: s.legendTitle(), Unit: style.unit,
		MapperName: style.namedMap, Min: style.lo, Max: style.hi, TickCount: 5, Placement: types.LegendLowerRight,
	}
	if style.namedMap == "" {
		mapper := style.ramp.mapper(style.lo, style.hi)
		legend.Mapper = &mapper
	}
	if s.Display == DisplayRole {
		legend.DiscreteBands, legend.TickCount = roleBands, roleBands
	}
	if _, err := c.Graphics().SetLegend(legend); err != nil {
		return fmt.Errorf("ui: show %s legend: %w", s.Display, err)
	}
	return nil
}

func (s *SurfaceScene) legendTitle() string {
	switch s.Display {
	case DisplayRole:
		return "Design Role (0 = generated, 1 = Preserve)"
	case DisplaySafetyFactor:
		return fmt.Sprintf("Safety Factor (limit %s), %s", formatNumber(s.SafetyFactor), s.LoadCaseName)
	case DisplayDisplacement:
		return "Displacement, " + s.LoadCaseName
	default:
		return "von Mises Stress, " + s.LoadCaseName
	}
}
