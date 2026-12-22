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
)

const (
	// ExploreDockID identifies the bottom dock with the plot, the table, and the pictures.
	ExploreDockID = "generative.explore.dock"

	// ThumbnailWidth and ThumbnailHeight are the size of the outcome pictures.
	ThumbnailWidth  = 96
	ThumbnailHeight = 72

	ctrlPlot         = "explore:plot"
	ctrlStudyBar     = "explore:progress"
	galleryColumns   = 5
	safetyFactorEnd  = 10
	selectedSeriesID = "selected"
	frontSeriesID    = "front"
)

// ShowExploreDock creates or replaces the Explore dock.
//
//	err := ui.ShowExploreDock(cli, view, outcomes, thumbnails, true)
func ShowExploreDock(c *client.Client, v ExploreView, all []outcome.Outcome, thumbs map[string]outcome.Thumbnail, visible bool) error {
	if c == nil {
		return fmt.Errorf("ui: ShowExploreDock got nil client (expected non-nil *client.Client)")
	}
	_, err := c.DockableWindows().Set(exploreDock(v, all, thumbs, visible))
	return err
}

// PatchExploreDock updates the plot, the table, and the filters without a new layout.
//
//	err := ui.PatchExploreDock(cli, view, outcomes)
func PatchExploreDock(c *client.Client, v ExploreView, all []outcome.Outcome) error {
	controls := append(plotControls(v, all), filterControls(v, all)...)
	_, err := c.DockableWindows().PatchControls(ExploreDockID, append(controls, outcomeTable(v, all), studyProgress(all)))
	return err
}

// PatchThumbnails updates only the pictures that changed.
//
//	err := ui.PatchThumbnails(cli, map[string]outcome.Thumbnail{"OUT_1": thumb})
func PatchThumbnails(c *client.Client, thumbs map[string]outcome.Thumbnail) error {
	controls := make([]wire.PanelControlSpec, 0, len(thumbs))
	for id, thumb := range thumbs {
		controls = append(controls, thumbnailCanvas(id, thumb))
	}
	_, err := c.DockableWindows().PatchControls(ExploreDockID, controls)
	return err
}

func exploreDock(v ExploreView, all []outcome.Outcome, thumbs map[string]outcome.Thumbnail, visible bool) wire.DockableWindowSpec {
	plots := wire.PanelControlSpec{Kind: types.PanelGroup, Title: "Trade-off", Children: plotControls(v, all)}
	list := wire.PanelControlSpec{Kind: types.PanelGroup, Title: "Outcomes", Children: []wire.PanelControlSpec{
		studyProgress(all), grid(3, filterControls(v, all)...), outcomeTable(v, all),
	}}
	return wire.DockableWindowSpec{
		ID: ExploreDockID, Title: "Explore Outcomes", IconSVG: glyphSmall, Dock: types.DockBottom, Visible: visible,
		Placement:        &wire.DockPlacementSpec{Slot: types.DockBottom, Startup: types.StartupWithEnvironment, EnvironmentID: EnvironmentID},
		HeaderCommandIDs: []string{CmdGenerate, CmdStopAll, CmdReport},
		Controls:         []wire.PanelControlSpec{grid(2, plots, list), gallery(all, thumbs)},
	}
}

func grid(columns int, children ...wire.PanelControlSpec) wire.PanelControlSpec {
	tracks := make([]types.GridTrack, columns)
	for i := range tracks {
		tracks[i] = types.GridTrack{Kind: types.GridTrackFraction, Value: 1}
	}
	return wire.PanelControlSpec{Kind: types.PanelGrid, Columns: tracks, ColumnGap: 8, RowGap: 6, Children: children}
}

func plotControls(v ExploreView, all []outcome.Outcome) []wire.PanelControlSpec {
	return []wire.PanelControlSpec{
		dropdown(CtrlPlotX, "X Axis", v.X.Title(), axisTitles()),
		dropdown(CtrlPlotY, "Y Axis", v.Y.Title(), axisTitles()),
		{Kind: types.PanelSegmented, ID: CtrlPlotGroup, Text: "Colors", Value: choose(v.GroupMaterial, groupMaterial, groupMethod), Options: []string{groupMethod, groupMaterial}},
		{Kind: types.PanelPlot, ID: ctrlPlot, Plot: scatterPlot(v, all)},
	}
}

func filterControls(v ExploreView, all []outcome.Outcome) []wire.PanelControlSpec {
	methods, method := []string{allMethods}, allMethods
	names, material := []string{allMaterials}, allMaterials
	for _, o := range all {
		methods, names = appendNew(methods, o.Spec.Method.Label()), appendNew(names, o.Material.Name)
		if o.Material.ID == v.Filter.MaterialID {
			material = o.Material.Name
		}
	}
	if v.Filter.Method != "" {
		method = v.Filter.Method.Label()
	}
	controls := []wire.PanelControlSpec{
		dropdown(CtrlFilterMethod, "Method", method, methods),
		dropdown(CtrlFilterMaterial, "Material", material, names),
		dropdown(CtrlFilterTier, "Status", tierFilterText(v.Filter.Tier), []string{allTiers, outcome.TierCoarse.Label(), outcome.TierFine.Label()}),
	}
	return append(controls, boundControls(v, all)...)
}

func boundControls(v ExploreView, all []outcome.Outcome) []wire.PanelControlSpec {
	end := sliderEnd(all, outcome.AxisMass)
	mass := end
	if v.Filter.MaxMassKg > 0 {
		mass = min(v.Filter.MaxMassKg, end)
	}
	return []wire.PanelControlSpec{
		{Kind: types.PanelSlider, ID: CtrlFilterMass, Text: "Max Mass", Unit: "kg", Value: formatNumber(mass), Min: 0, Max: end, Step: end / 100},
		{Kind: types.PanelSlider, ID: CtrlFilterSafety, Text: "Min Safety Factor", Value: formatNumber(v.Filter.MinSafetyFactor), Min: 0, Max: safetyFactorEnd, Step: 0.1},
		dropdown(CtrlSortBy, "Sort By", v.SortBy.Title(), axisTitles()),
	}
}

func tierFilterText(tier outcome.Tier) string {
	if tier == 0 {
		return allTiers
	}
	return tier.Label()
}

func appendNew(list []string, item string) []string {
	if slices.Contains(list, item) {
		return list
	}
	return append(list, item)
}

func dropdown(id, text, value string, options []string) wire.PanelControlSpec {
	return wire.PanelControlSpec{Kind: types.PanelDropdown, ID: id, Text: text, Value: value, Options: options}
}

func axisTitles() []string {
	var titles []string
	for _, a := range outcome.Axes() {
		titles = append(titles, a.Title())
	}
	return titles
}

// scatterPlot draws one series per method or material. The front and the selected outcome
// are separate series, because a series has only one color.
func scatterPlot(v ExploreView, all []outcome.Outcome) *wire.PanelPlotSpec {
	shown := outcome.Select(all, v.Filter, v.SortBy)
	front := wire.PlotSeriesSpec{ID: frontSeriesID, Label: "Best trade-off", Kind: types.PlotSeriesLine}
	for _, o := range outcome.TradeOff(shown, v.X, v.Y) {
		addPoint(&front, v, o)
	}
	selected := wire.PlotSeriesSpec{ID: selectedSeriesID, Label: "Selected", Kind: types.PlotSeriesScatter}
	if o := FindOutcome(shown, v.SelectedID); o != nil {
		addPoint(&selected, v, *o)
	}
	return &wire.PanelPlotSpec{
		Title:    v.Y.Label + " against " + v.X.Label,
		XAxis:    wire.PlotAxisSpec{Label: v.X.Label, Unit: v.X.Unit},
		YAxis:    wire.PlotAxisSpec{Label: v.Y.Label, Unit: v.Y.Unit},
		Series:   append(groupSeries(v, shown), front, selected),
		HeightPx: 240, AllowExport: true,
	}
}

func groupSeries(v ExploreView, shown []outcome.Outcome) []wire.PlotSeriesSpec {
	var series []wire.PlotSeriesSpec
	for _, o := range orderedByNumber(shown) {
		label := choose(v.GroupMaterial, o.Material.Name, o.Spec.Method.Label())
		i := slices.IndexFunc(series, func(s wire.PlotSeriesSpec) bool { return s.Label == label })
		if i < 0 {
			i = len(series)
			series = append(series, wire.PlotSeriesSpec{ID: "series:" + label, Label: label, Kind: types.PlotSeriesScatter})
		}
		addPoint(&series[i], v, o)
	}
	return series
}

// orderedByNumber keeps the series order, and so the series colors, when the sort changes.
func orderedByNumber(shown []outcome.Outcome) []outcome.Outcome {
	return slices.SortedFunc(slices.Values(shown), func(a, b outcome.Outcome) int { return a.Number - b.Number })
}

func addPoint(series *wire.PlotSeriesSpec, v ExploreView, o outcome.Outcome) {
	cp := o.Final()
	if cp == nil {
		return
	}
	x, okX := v.X.Value(cp.Metrics)
	y, okY := v.Y.Value(cp.Metrics)
	if okX && okY {
		series.X, series.Y = append(series.X, x), append(series.Y, y)
	}
}

func outcomeTable(v ExploreView, all []outcome.Outcome) wire.PanelControlSpec {
	columns := []string{"", "Outcome", "Material", "Method", "Status"}
	for _, a := range outcome.Axes() {
		columns = append(columns, a.Title())
	}
	table := wire.PanelControlSpec{Kind: types.PanelTable, ID: CtrlOutcomeTable, Value: v.SelectedID, TableColumns: columns}
	for _, o := range outcome.Select(all, v.Filter, v.SortBy) {
		cells := []string{choose(o.ID == v.SelectedID, "▶", ""), fmt.Sprint(o.Number), o.Material.Name, o.Spec.Method.Label(), statusText(o)}
		for _, a := range outcome.Axes() {
			cells = append(cells, metricText(o.Final(), a))
		}
		table.TableRows = append(table.TableRows, wire.TableRow{Key: o.ID, Cells: cells})
	}
	if len(table.TableRows) == 0 { // the host ignores an empty list in a patch
		table.TableRows = []wire.TableRow{{Cells: []string{"", "", emptyListText(all)}}}
	}
	return table
}

func emptyListText(all []outcome.Outcome) string {
	return choose(len(all) == 0, "No outcomes. Click Generate.", "No outcome agrees with the filters.")
}

func metricText(cp *outcome.Checkpoint, axis outcome.Axis) string {
	if cp == nil {
		return "–"
	}
	value, ok := axis.Value(cp.Metrics)
	if !ok {
		return "–"
	}
	return formatNumber(value)
}

// statusText shows the tier of a result, or the state of the job.
func statusText(o outcome.Outcome) string {
	percent := int(math.Round(100 * o.Progress))
	switch {
	case o.Status == outcome.StatusRunning && len(o.Checkpoints) > 0:
		return fmt.Sprintf("%s, refining %d %%", o.Tier.Label(), percent)
	case o.Status == outcome.StatusRunning:
		return fmt.Sprintf("Running %d %%", percent)
	case o.Status == outcome.StatusPaused:
		return fmt.Sprintf("Paused at %d %%", percent)
	case len(o.Checkpoints) > 0:
		return o.Tier.Label()
	case o.Status == outcome.StatusQueued:
		return "In queue"
	case o.Status == outcome.StatusFailed:
		return "Failed"
	default:
		return "Cancelled"
	}
}

// studyProgress is the mean progress of the coarse sweep.
func studyProgress(all []outcome.Outcome) wire.PanelControlSpec {
	complete, sum := 0, 0.0
	for _, o := range all {
		if len(o.Checkpoints) > 0 || !o.Status.Active() {
			complete, sum = complete+1, sum+1
			continue
		}
		sum += o.Progress
	}
	bar := wire.PanelControlSpec{Kind: types.PanelProgressBar, ID: ctrlStudyBar, CommandID: CmdStopAll, Text: fmt.Sprintf("%d of %d outcomes complete", complete, len(all))}
	if len(all) > 0 {
		bar.Progress = sum / float64(len(all))
	}
	return bar
}

func gallery(all []outcome.Outcome, thumbs map[string]outcome.Thumbnail) wire.PanelControlSpec {
	var cards []wire.PanelControlSpec
	for _, o := range all {
		cards = append(cards, wire.PanelControlSpec{
			Kind: types.PanelGroup, ID: "card:" + o.ID, Title: o.Name(), Children: []wire.PanelControlSpec{thumbnailCanvas(o.ID, thumbs[o.ID])},
		})
	}
	return wire.PanelControlSpec{Kind: types.PanelAccordion, ID: "acc:gallery", Title: "Pictures", Children: []wire.PanelControlSpec{grid(galleryColumns, cards...)}}
}

func thumbnailCanvas(id string, thumb outcome.Thumbnail) wire.PanelControlSpec {
	if len(thumb.Shade) == 0 {
		thumb = outcome.Thumbnail{Width: 1, Height: 1, Shade: []float32{0}}
	}
	scalars := make([]float32, len(thumb.Shade))
	for i, s := range thumb.Shade { // two digits are enough for a picture and keep the message small
		scalars[i] = float32(math.Round(float64(s)*100) / 100)
	}
	lo, hi := 0.0, 1.0
	return wire.PanelControlSpec{Kind: types.PanelCanvas2D, ID: "thumb:" + id, Canvas: &wire.PanelCanvas2DSpec{
		Kind: types.Canvas2DScalarGrid, Width: thumb.Width, Height: thumb.Height, Scalars: scalars,
		MapperName: types.ColormapCividis, Min: &lo, Max: &hi, LockAspect: true, HeightPx: 2 * ThumbnailHeight,
	}}
}

func choose(condition bool, yes, no string) string {
	if condition {
		return yes
	}
	return no
}

// limitText returns the limit of the study for a metric.
func limitText(axis outcome.Axis, obj model.Objective) string {
	limits := map[string]float64{
		outcome.AxisSafetyFactor.Label: obj.SafetyFactor, outcome.AxisDisplacement.Label: obj.MaxDisplacementMM,
		outcome.AxisModal.Label: obj.MinModalHz, outcome.AxisBuckling.Label: obj.MinBucklingFactor, outcome.AxisMass.Label: obj.TargetMassKg,
	}
	limit := limits[axis.Label]
	if limit <= 0 {
		return ""
	}
	return choose(axis.Better > 0, "≥ ", "≤ ") + formatNumber(limit)
}
