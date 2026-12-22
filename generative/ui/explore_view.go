// SPDX-License-Identifier: Apache-2.0

package ui

import (
	"math"
	"slices"
	"strconv"

	"oblikovati.org/generative/generative/brep"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
)

// DisplayMode selects the field on the outcome surface.
type DisplayMode string

const (
	// DisplayStress shows the von Mises stress.
	DisplayStress DisplayMode = "Stress"
	// DisplaySafetyFactor shows yield strength divided by stress.
	DisplaySafetyFactor DisplayMode = "Safety Factor"
	// DisplayDisplacement shows the length of the displacement vector.
	DisplayDisplacement DisplayMode = "Displacement"
	// DisplayRole separates Preserve geometry from generated material.
	DisplayRole DisplayMode = "Design Role"
)

var displayModes = []DisplayMode{DisplayStress, DisplaySafetyFactor, DisplayDisplacement, DisplayRole}

// WorstCase is the load case choice that takes the envelope of all load cases.
const WorstCase = "Worst case"

const (
	allMethods     = "All methods"
	allMaterials   = "All materials"
	allTiers       = "All results"
	groupMethod    = "By method"
	groupMaterial  = "By material"
	noCompare      = "None"
	compareBeside  = "Side by side"
	compareOverlay = "Overlay"
)

// Control identifiers of the Explore and Outcome docks.
const (
	CtrlPlotX          = "explore:plotX"
	CtrlPlotY          = "explore:plotY"
	CtrlPlotGroup      = "explore:plotGroup"
	CtrlFilterMethod   = "explore:method"
	CtrlFilterMaterial = "explore:material"
	CtrlFilterTier     = "explore:tier"
	CtrlFilterMass     = "explore:maxMass"
	CtrlFilterSafety   = "explore:minSafety"
	CtrlSortBy         = "explore:sortBy"
	CtrlOutcomeTable   = "explore:table"
	CtrlDisplayMode    = "outcome:display"
	CtrlLoadCase       = "outcome:loadCase"
	CtrlCheckpoint     = "outcome:checkpoint"
	CtrlShowPreserve   = "outcome:showPreserve"
	CtrlShowObstacle   = "outcome:showObstacle"
	CtrlCompare        = "outcome:compare"
	CtrlCompareMode    = "outcome:compareMode"
	CtrlPatchDensity   = "outcome:patchDensity"
)

// ExploreView is what the user selected in the Explore workspace.
type ExploreView struct {
	Filter         outcome.Filter
	X, Y, SortBy   outcome.Axis
	GroupMaterial  bool // group the plot by material instead of by method
	SelectedID     string
	CompareID      string
	CompareOverlay bool // draw the second outcome on top of the first
	Checkpoint     int  // 1 = heaviest design .. outcome.CheckpointCount = final design
	Display        DisplayMode
	LoadCase       int // -1 = worst case
	ShowPreserve   bool
	ShowObstacle   bool
	Density        brep.PatchDensity // of the solid from the outcome
}

// NewExploreView returns mass against cost, the final checkpoint, and the stress field.
//
//	view := ui.NewExploreView()
func NewExploreView() ExploreView {
	return ExploreView{
		X: outcome.AxisMass, Y: outcome.AxisCost, SortBy: outcome.AxisMass,
		Checkpoint: outcome.CheckpointCount, Display: DisplayStress, LoadCase: -1,
	}
}

// ViewChange tells which parts of the workspace a control edit affects.
type ViewChange uint8

const (
	// ChangeList affects the plot and the table.
	ChangeList ViewChange = 1 << iota
	// ChangeDesign affects the metrics and the surface geometry.
	ChangeDesign
	// ChangeColors affects only the field on the surface.
	ChangeColors
	// ChangeOverlays affects the Preserve and Obstacle overlays.
	ChangeOverlays
	// ChangeSelection also asks for the fine tier, because the user is interested in this outcome.
	ChangeSelection
)

// Has reports whether all bits of part are set.
//
//	if change.Has(ui.ChangeList) { ... }
func (c ViewChange) Has(part ViewChange) bool { return c&part == part }

type viewEdit func(v *ExploreView, value string, all []outcome.Outcome, st *model.Study) ViewChange

var viewEdits = map[string]viewEdit{
	CtrlPlotX:          axisEdit(func(v *ExploreView) *outcome.Axis { return &v.X }),
	CtrlPlotY:          axisEdit(func(v *ExploreView) *outcome.Axis { return &v.Y }),
	CtrlSortBy:         axisEdit(func(v *ExploreView) *outcome.Axis { return &v.SortBy }),
	CtrlPlotGroup:      editPlotGroup,
	CtrlFilterMethod:   editFilterMethod,
	CtrlFilterMaterial: editFilterMaterial,
	CtrlFilterTier:     editFilterTier,
	CtrlFilterMass:     editFilterMass,
	CtrlFilterSafety:   editFilterSafety,
	CtrlOutcomeTable:   editSelection,
	CtrlDisplayMode:    editDisplay,
	CtrlLoadCase:       editLoadCase,
	CtrlCheckpoint:     editCheckpoint,
	CtrlShowPreserve:   overlayEdit(func(v *ExploreView) *bool { return &v.ShowPreserve }),
	CtrlShowObstacle:   overlayEdit(func(v *ExploreView) *bool { return &v.ShowObstacle }),
	CtrlCompare:        editCompare,
	CtrlCompareMode:    editCompareMode,
	CtrlPatchDensity:   editPatchDensity,
}

// Apply changes the view from a control event. handled is false when the control does not
// belong to the Explore workspace. An invalid value changes nothing.
//
//	change, handled := view.Apply(ui.CtrlDisplayMode, "Displacement", outcomes, study)
func (v *ExploreView) Apply(controlID, value string, all []outcome.Outcome, st *model.Study) (change ViewChange, handled bool) {
	edit, ok := viewEdits[controlID]
	if !ok {
		return 0, false
	}
	return edit(v, value, all, st), true
}

// Select shows an outcome. It returns no change when the outcome does not exist.
//
//	change := view.Select("OUT_3", outcomes)
func (v *ExploreView) Select(id string, all []outcome.Outcome) ViewChange {
	if FindOutcome(all, id) == nil {
		return 0
	}
	v.SelectedID = id
	if v.CompareID == id {
		v.CompareID = ""
	}
	return ChangeList | ChangeDesign | ChangeSelection
}

// FindOutcome returns the outcome with this ID, or nil.
//
//	o := ui.FindOutcome(outcomes, "OUT_3")
func FindOutcome(all []outcome.Outcome, id string) *outcome.Outcome {
	i := slices.IndexFunc(all, func(o outcome.Outcome) bool { return o.ID == id })
	if i < 0 {
		return nil
	}
	return &all[i]
}

// Design returns the checkpoint that the view shows of an outcome, or nil before the first
// result.
//
//	cp := view.Design(ui.FindOutcome(outcomes, view.SelectedID))
func (v *ExploreView) Design(o *outcome.Outcome) *outcome.Checkpoint {
	if o == nil || len(o.Checkpoints) == 0 {
		return nil
	}
	return &o.Checkpoints[min(max(v.Checkpoint, 1), len(o.Checkpoints))-1]
}

func axisEdit(field func(v *ExploreView) *outcome.Axis) viewEdit {
	return func(v *ExploreView, value string, _ []outcome.Outcome, _ *model.Study) ViewChange {
		axis, ok := outcome.AxisByTitle(value)
		if !ok {
			return 0
		}
		*field(v) = axis
		return ChangeList
	}
}

func overlayEdit(field func(v *ExploreView) *bool) viewEdit {
	return func(v *ExploreView, value string, _ []outcome.Outcome, _ *model.Study) ViewChange {
		*field(v) = value == "true"
		return ChangeOverlays
	}
}

func editPlotGroup(v *ExploreView, value string, _ []outcome.Outcome, _ *model.Study) ViewChange {
	v.GroupMaterial = value == groupMaterial
	return ChangeList
}

func editFilterMethod(v *ExploreView, value string, _ []outcome.Outcome, _ *model.Study) ViewChange {
	v.Filter.Method = ""
	for _, m := range model.AllMethods() {
		if m.Label() == value {
			v.Filter.Method = m
		}
	}
	return ChangeList
}

func editFilterMaterial(v *ExploreView, value string, all []outcome.Outcome, _ *model.Study) ViewChange {
	v.Filter.MaterialID = ""
	for _, o := range all {
		if o.Material.Name == value {
			v.Filter.MaterialID = o.Material.ID
		}
	}
	return ChangeList
}

func editFilterTier(v *ExploreView, value string, _ []outcome.Outcome, _ *model.Study) ViewChange {
	v.Filter.Tier = 0
	for _, t := range []outcome.Tier{outcome.TierCoarse, outcome.TierFine} {
		if t.Label() == value {
			v.Filter.Tier = t
		}
	}
	return ChangeList
}

// editFilterMass treats the end of the slider as "no limit".
func editFilterMass(v *ExploreView, value string, all []outcome.Outcome, _ *model.Study) ViewChange {
	kg, err := strconv.ParseFloat(value, 64)
	if err != nil {
		return 0
	}
	v.Filter.MaxMassKg = kg
	if kg >= sliderEnd(all, outcome.AxisMass) {
		v.Filter.MaxMassKg = 0
	}
	return ChangeList
}

func editFilterSafety(v *ExploreView, value string, _ []outcome.Outcome, _ *model.Study) ViewChange {
	factor, err := strconv.ParseFloat(value, 64)
	if err != nil {
		return 0
	}
	v.Filter.MinSafetyFactor = max(factor, 0)
	return ChangeList
}

func editSelection(v *ExploreView, value string, all []outcome.Outcome, _ *model.Study) ViewChange {
	return v.Select(value, all)
}

func editDisplay(v *ExploreView, value string, _ []outcome.Outcome, _ *model.Study) ViewChange {
	if !slices.Contains(displayModes, DisplayMode(value)) {
		return 0
	}
	v.Display = DisplayMode(value)
	return ChangeColors
}

func editLoadCase(v *ExploreView, value string, _ []outcome.Outcome, st *model.Study) ViewChange {
	v.LoadCase = slices.Index(loadCaseOptions(st), value) - 1
	return ChangeColors
}

func editCheckpoint(v *ExploreView, value string, _ []outcome.Outcome, _ *model.Study) ViewChange {
	n, err := strconv.ParseFloat(value, 64)
	if err != nil {
		return 0
	}
	v.Checkpoint = min(max(int(math.Round(n)), 1), outcome.CheckpointCount)
	return ChangeDesign
}

func editCompare(v *ExploreView, value string, all []outcome.Outcome, _ *model.Study) ViewChange {
	v.CompareID = ""
	for _, o := range all {
		if o.Name() == value && o.ID != v.SelectedID {
			v.CompareID = o.ID
		}
	}
	return ChangeDesign
}

func editCompareMode(v *ExploreView, value string, _ []outcome.Outcome, _ *model.Study) ViewChange {
	v.CompareOverlay = value == compareOverlay
	return ChangeDesign
}

// editPatchDensity changes no picture: the density applies to the next solid.
func editPatchDensity(v *ExploreView, value string, _ []outcome.Outcome, _ *model.Study) ViewChange {
	if d, err := brep.PatchDensityByLabel(value); err == nil {
		v.Density = d
	}
	return 0
}

// loadCaseOptions starts with the envelope, so that option index - 1 is the load case.
func loadCaseOptions(st *model.Study) []string {
	options := []string{WorstCase}
	if st == nil {
		return options
	}
	for _, lc := range st.LoadCases {
		options = append(options, lc.Name)
	}
	return options
}

// sliderEnd is the largest final value of a metric, rounded up to two digits.
func sliderEnd(all []outcome.Outcome, axis outcome.Axis) float64 {
	top := 0.0
	for _, o := range all {
		if cp := o.Final(); cp != nil {
			v, _ := axis.Value(cp.Metrics)
			top = max(top, v)
		}
	}
	if top == 0 || math.IsInf(top, 0) {
		return 1
	}
	step := math.Pow(10, math.Floor(math.Log10(top))-1)
	return math.Ceil(top/step) * step
}
