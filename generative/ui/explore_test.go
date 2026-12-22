// SPDX-License-Identifier: Apache-2.0

package ui_test

import (
	"encoding/json"
	"slices"
	"testing"
	"time"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
	"oblikovati.org/generative/generative/outcome/outcometest"
	"oblikovati.org/generative/generative/ui"
)

// fakePanelHost keeps the last content of every control and graphics group, like the host.
type fakePanelHost struct {
	controls map[string]wire.PanelControlSpec
	windows  map[string]wire.DockableWindowSpec
	graphics map[string]wire.SetClientGraphicsArgs
	legend   *wire.ViewportLegendSpec
	fail     string
}

func newFakePanelHost() *fakePanelHost {
	return &fakePanelHost{controls: map[string]wire.PanelControlSpec{}, windows: map[string]wire.DockableWindowSpec{}, graphics: map[string]wire.SetClientGraphicsArgs{}}
}

func (f *fakePanelHost) Call(method string, req []byte) ([]byte, error) {
	if method == f.fail {
		return nil, errFakeHost
	}
	switch method {
	case wire.MethodDockableWindowsSet:
		args := decode[wire.SetDockableWindowArgs](req)
		f.windows[args.Window.ID] = args.Window
		f.store(args.Window.Controls)
	case wire.MethodDockableWindowsPatchControls:
		f.store(decode[wire.PatchDockableWindowControlsArgs](req).Controls)
	case wire.MethodClientGraphicsSet:
		args := decode[wire.SetClientGraphicsArgs](req)
		f.graphics[args.ClientId] = args
	case wire.MethodClientGraphicsDelete:
		delete(f.graphics, decode[wire.DeleteClientGraphicsArgs](req).ClientId)
	case wire.MethodClientGraphicsSetLegend:
		legend := decode[wire.SetViewportLegendArgs](req).Legend
		f.legend = &legend
	case wire.MethodClientGraphicsDeleteLegend:
		f.legend = nil
	}
	return []byte(`{"ok":true}`), nil
}

func (f *fakePanelHost) store(controls []wire.PanelControlSpec) {
	for _, c := range controls {
		f.controls[c.ID] = c
		f.store(c.Children)
	}
}

func decode[T any](raw []byte) T {
	var v T
	if err := json.Unmarshal(raw, &v); err != nil {
		panic(err)
	}
	return v
}

func rowKeys(table wire.PanelControlSpec) []string {
	var keys []string
	for _, r := range table.TableRows {
		keys = append(keys, r.Key)
	}
	return keys
}

func TestExploreDockShowsPlotTableAndPictures(t *testing.T) {
	host, all := newFakePanelHost(), outcometest.Sweep()
	view := ui.NewExploreView()
	view.Select("OUT_2", all)
	thumbs := map[string]outcome.Thumbnail{"OUT_1": outcome.RenderThumbnail(all[0].Final().Surface, 16, 12)}
	if err := ui.ShowExploreDock(client.New(host), view, all, thumbs, true); err != nil {
		t.Fatal(err)
	}
	dock := host.windows[ui.ExploreDockID]
	if dock.Dock != types.DockBottom || dock.Placement.Startup != types.StartupWithEnvironment {
		t.Errorf("explore dock placement: %+v", dock.Placement)
	}
	if got := rowKeys(host.controls[ui.CtrlOutcomeTable]); !slices.Equal(got, []string{"OUT_1", "OUT_2", "OUT_3", "OUT_4"}) {
		t.Errorf("table rows %v (expected all outcomes by mass)", got)
	}
	var labels []string
	for _, s := range host.controls["explore:plot"].Plot.Series {
		labels = append(labels, s.Label)
	}
	if !slices.Equal(labels, []string{"Unrestricted", "Milling", "Best trade-off", "Selected"}) {
		t.Errorf("plot series %v", labels)
	}
	if c := host.controls["thumb:OUT_1"].Canvas; c.Width != 16 || slices.Max(c.Scalars) == 0 {
		t.Error("the picture of outcome 1 is empty")
	}
	if host.controls["thumb:OUT_4"].Canvas.Width != 1 {
		t.Error("an outcome without a picture needs a placeholder")
	}
}

func TestFiltersAndAxesChangeTheList(t *testing.T) {
	all, st := outcometest.Sweep(), outcometest.Study()
	for _, c := range []struct {
		name  string
		edits [][2]string
		want  []string
	}{
		{"method", [][2]string{{ui.CtrlFilterMethod, "Milling"}}, []string{"OUT_3", "OUT_4"}},
		{"material", [][2]string{{ui.CtrlFilterMaterial, "Steel S355"}}, []string{"OUT_2", "OUT_4"}},
		{"back to all", [][2]string{{ui.CtrlFilterMethod, "Milling"}, {ui.CtrlFilterMethod, "All methods"}}, []string{"OUT_1", "OUT_2", "OUT_3", "OUT_4"}},
		{"tier", [][2]string{{ui.CtrlFilterTier, "Hi-Res Tier-2"}}, []string{""}},
		{"mass", [][2]string{{ui.CtrlFilterMass, "2.5"}}, []string{"OUT_1", "OUT_2"}},
		{"end of the mass slider", [][2]string{{ui.CtrlFilterMass, "4"}}, []string{"OUT_1", "OUT_2", "OUT_3", "OUT_4"}},
		{"safety factor and sort", [][2]string{{ui.CtrlFilterSafety, "2.15"}, {ui.CtrlSortBy, "Min Safety Factor"}}, []string{"OUT_4", "OUT_3", "OUT_2"}},
	} {
		host, view := newFakePanelHost(), ui.NewExploreView()
		for _, e := range c.edits {
			if change, handled := view.Apply(e[0], e[1], all, st); !handled || !change.Has(ui.ChangeList) {
				t.Errorf("%s: edit %v gave change %b", c.name, e, change)
			}
		}
		if err := ui.PatchExploreDock(client.New(host), view, all); err != nil {
			t.Fatal(err)
		}
		if got := rowKeys(host.controls[ui.CtrlOutcomeTable]); !slices.Equal(got, c.want) {
			t.Errorf("%s: rows %v (expected %v)", c.name, got, c.want)
		}
	}
}

func TestPlotGroupsByMaterialAndSelectedAxes(t *testing.T) {
	all, view, host := outcometest.Sweep(), ui.NewExploreView(), newFakePanelHost()
	view.Apply(ui.CtrlPlotGroup, "By material", all, nil)
	view.Apply(ui.CtrlPlotX, "Volume (cm³)", all, nil)
	view.Apply(ui.CtrlPlotY, "Fundamental Frequency (Hz)", all, nil)
	if err := ui.PatchExploreDock(client.New(host), view, all); err != nil {
		t.Fatal(err)
	}
	plot := host.controls["explore:plot"].Plot
	if plot.XAxis.Unit != "cm³" || plot.YAxis.Unit != "Hz" || plot.Series[1].Label != "Steel S355" {
		t.Errorf("plot: %+v", plot)
	}
	if len(plot.Series[0].X) != 0 {
		t.Error("a metric that was not computed must not give a point at zero")
	}
}

func TestInvalidEditsChangeNothing(t *testing.T) {
	all, view := outcometest.Sweep(), ui.NewExploreView()
	for _, e := range [][2]string{
		{ui.CtrlPlotX, "Color"}, {ui.CtrlFilterMass, "x"}, {ui.CtrlFilterSafety, ""}, {ui.CtrlDisplayMode, "Temperature"},
		{ui.CtrlCheckpoint, "last"}, {ui.CtrlOutcomeTable, "OUT_9"},
	} {
		if change, handled := view.Apply(e[0], e[1], all, nil); !handled || change != 0 {
			t.Errorf("edit %v gave change %b (expected none)", e, change)
		}
	}
	if _, handled := view.Apply("study:resolution", "fine", all, nil); handled {
		t.Error("the view took a control of the study inspector")
	}
}

func TestOutcomeDockComparesTwoDesigns(t *testing.T) {
	all, st, host, view := outcometest.Sweep(), outcometest.Study(), newFakePanelHost(), ui.NewExploreView()
	view.Select("OUT_1", all)
	view.Apply(ui.CtrlCompare, all[3].Name(), all, st)
	view.Apply(ui.CtrlCheckpoint, "1", all, st)
	if err := ui.ShowOutcomeDock(client.New(host), view, all, st, true); err != nil {
		t.Fatal(err)
	}
	if row := host.controls["outcome:metrics"].TableRows[0].Cells; row[1] != "1.3" || row[2] != "5.2" {
		t.Errorf("mass row %v (expected 1.3 and 5.2 at checkpoint 1)", row)
	}
	if limit := host.controls["outcome:metrics"].TableRows[2].Cells[3]; limit != "≥ 2" {
		t.Errorf("safety factor limit %q", limit)
	}
	if rows := host.controls["outcome:cost"].TableRows; rows[0].Cells[1] != "24 %" {
		t.Errorf("cost shares %v", rows)
	}
	if c := host.controls["outcome:state"]; c.CalloutSeverity != types.CalloutSuccess {
		t.Errorf("callout %+v", c)
	}
	view.Select("OUT_4", all)
	if view.CompareID != "" {
		t.Error("an outcome must not be compared with itself")
	}
	if err := ui.PatchOutcomeDock(client.New(host), view, all, st); err != nil {
		t.Fatal(err)
	}
	if c := host.controls["outcome:state"]; c.CalloutSeverity != types.CalloutWarning {
		t.Errorf("an outcome that misses a limit needs a warning: %+v", c)
	}
}

func TestOutcomeStatesAreVisible(t *testing.T) {
	all, view := outcometest.Sweep(), ui.NewExploreView()
	view.SelectedID = "OUT_1"
	for _, c := range []struct {
		status  outcome.Status
		results bool
		want    string
	}{
		{outcome.StatusQueued, false, "In queue"}, {outcome.StatusRunning, false, "Running 40 %"}, {outcome.StatusPaused, false, "Paused at 40 %"},
		{outcome.StatusFailed, false, "Failed"}, {outcome.StatusCancelled, false, "Cancelled"}, {outcome.StatusRunning, true, "Coarse Tier-1, refining 40 %"},
	} {
		one := all[0]
		one.Status, one.Progress = c.status, 0.4
		if !c.results {
			one.Checkpoints = nil
		}
		host := newFakePanelHost()
		if err := ui.PatchExploreDock(client.New(host), view, []outcome.Outcome{one}); err != nil {
			t.Fatal(err)
		}
		if err := ui.PatchOutcomeDock(client.New(host), view, []outcome.Outcome{one}, nil); err != nil {
			t.Fatal(err)
		}
		if got := host.controls[ui.CtrlOutcomeTable].TableRows[0].Cells[4]; got != c.want {
			t.Errorf("status %q (expected %q)", got, c.want)
		}
	}
}

func TestPanelsWithoutOutcomesSayWhatToDo(t *testing.T) {
	host, view := newFakePanelHost(), ui.NewExploreView()
	if err := ui.ShowExploreDock(client.New(host), view, nil, nil, true); err != nil {
		t.Fatal(err)
	}
	if err := ui.ShowOutcomeDock(client.New(host), view, nil, nil, true); err != nil {
		t.Fatal(err)
	}
	if rows := host.controls[ui.CtrlOutcomeTable].TableRows; rows[0].Cells[2] != "No outcomes. Click Generate." {
		t.Errorf("rows %v", rows)
	}
	if ui.ShowExploreDock(nil, view, nil, nil, true) == nil || ui.ShowOutcomeDock(nil, view, nil, nil, true) == nil {
		t.Error("a nil client was accepted")
	}
}

func TestStudySetupListsMaterialsAndMethods(t *testing.T) {
	host, st := newFakePanelHost(), outcometest.Study()
	catalog := materialCatalog()
	if err := ui.RefreshStudyInspector(client.New(host), st, catalog, true); err != nil {
		t.Fatal(err)
	}
	rows := host.controls[ui.CtrlMaterialTable].TableRows
	if len(rows) != 4 || rows[0].Cells[0] != "✓" || rows[1].Key != "STEEL" || rows[2].Cells[5] != "Orthotropic" || rows[3].Cells[5] != "no yield strength" {
		t.Errorf("material rows %+v", rows)
	}
	axes := host.controls[ui.MethodControlID(model.MethodMilling, model.FieldAxes)]
	if axes.Value != "3" || !*axes.Visible {
		t.Errorf("milling axes control %+v", axes)
	}
	if draft := host.controls["mfg:dieCasting:draft"]; *draft.Visible {
		t.Error("parameters of a disabled method must be hidden")
	}
	if _, _, ok := ui.ParseMethodControlID("study:resolution"); ok {
		t.Error("a study control was read as a method control")
	}
}

func TestPanelUpdateIsFasterThan50Milliseconds(t *testing.T) {
	all, st, host, view := outcometest.Sweep(), outcometest.Study(), newFakePanelHost(), ui.NewExploreView()
	for len(all) < 40 { // 8 materials × 5 methods
		next := all[len(all)%4]
		next.Number = len(all) + 1
		all = append(all, next)
	}
	start := time.Now()
	view.Apply(ui.CtrlFilterMass, "3.5", all, st)
	if err := ui.PatchExploreDock(client.New(host), view, all); err != nil {
		t.Fatal(err)
	}
	if err := ui.PatchOutcomeDock(client.New(host), view, all, st); err != nil {
		t.Fatal(err)
	}
	if took := time.Since(start); took > 50*time.Millisecond {
		t.Errorf("the panel update took %s (expected < 50 ms)", took)
	}
}
