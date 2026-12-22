// SPDX-License-Identifier: Apache-2.0

package ui_test

import (
	"errors"
	"math"
	"testing"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome/outcometest"
	"oblikovati.org/generative/generative/study"
	"oblikovati.org/generative/generative/ui"
)

var errFakeHost = errors.New("simulated host failure")

func materialCatalog() []study.CatalogEntry {
	return []study.CatalogEntry{
		{ID: "STEEL", Name: "Steel S355"},
		{ID: "CFRP", Name: "CFRP", Material: model.MaterialCandidate{Orthotropic: &model.OrthotropicProps{}}},
		{ID: "FOAM", Name: "Foam", Problem: "no yield strength"},
	}
}

func primitive(host *fakePanelHost, node int) wire.GraphicsPrimitive {
	return host.graphics[ui.OutcomeGraphicsID].Nodes[node].Primitives[0]
}

func TestDisplayModesChangeColorsAndLegend(t *testing.T) {
	all, st := outcometest.Sweep(), outcometest.Study()
	for _, c := range []struct {
		mode       ui.DisplayMode
		scalars    []float64
		namedMap   string
		unit       string
		lo, hi     float64
		legendText string
	}{
		{ui.DisplayStress, []float64{10, 60, 30, 138}, types.ColormapViridis, "MPa", 0, 138, "von Mises Stress, Worst case"},
		{ui.DisplaySafetyFactor, []float64{4, 4, 4, 2}, "", "x", 0, 4, "Safety Factor (limit 2), Worst case"},
		{ui.DisplayDisplacement, []float64{0, 0.4, 0.2, 0.3}, types.ColormapPlasma, "mm", 0, 0.4, "Displacement, Worst case"},
		{ui.DisplayRole, []float64{1, 0, 0, 0}, "", "", 0, 1, "Design Role (0 = generated, 1 = Preserve)"},
	} {
		host, view := newFakePanelHost(), ui.NewExploreView()
		view.Select("OUT_1", all)
		view.Apply(ui.CtrlDisplayMode, string(c.mode), all, st)
		if err := ui.ShowSurfaces(client.New(host), view.Scene(all, st)); err != nil {
			t.Fatal(err)
		}
		for i, got := range primitive(host, 0).Scalars {
			if math.Abs(got-c.scalars[i]) > 1e-3 {
				t.Errorf("%s: scalar %d = %g (expected %g)", c.mode, i, got, c.scalars[i])
			}
		}
		l := host.legend
		if l.Title != c.legendText || l.Unit != c.unit || l.MapperName != c.namedMap || l.Min != c.lo || math.Abs(l.Max-c.hi) > 1e-3 {
			t.Errorf("%s: legend %+v", c.mode, l)
		}
		values := primitive(host, 0).ColorMapper.Values
		if values[0] != l.Min || math.Abs(values[len(values)-1]-l.Max) > 1e-9 {
			t.Errorf("%s: surface range %v differs from legend %g..%g", c.mode, values, l.Min, l.Max)
		}
	}
}

func TestLowSafetyFactorIsRed(t *testing.T) {
	all, st, host, view := outcometest.Sweep(), outcometest.Study(), newFakePanelHost(), ui.NewExploreView()
	view.Select("OUT_1", all)
	view.Apply(ui.CtrlDisplayMode, string(ui.DisplaySafetyFactor), all, st)
	if err := ui.ShowSurfaces(client.New(host), view.Scene(all, st)); err != nil {
		t.Fatal(err)
	}
	if c := host.legend.Mapper.Colors; c[0] < c[2] || c[len(c)-4] > c[len(c)-2] {
		t.Errorf("safety factor colors %v (expected red at 0 and blue at the end)", c)
	}
}

func TestOneLoadCaseReplacesTheEnvelope(t *testing.T) {
	all, st, host, view := outcometest.Sweep(), outcometest.Study(), newFakePanelHost(), ui.NewExploreView()
	view.Select("OUT_1", all)
	view.Apply(ui.CtrlLoadCase, "Side load", all, st)
	if err := ui.ShowSurfaces(client.New(host), view.Scene(all, st)); err != nil {
		t.Fatal(err)
	}
	if host.legend.Max != 60 || host.legend.Title != "von Mises Stress, Side load" {
		t.Errorf("legend %+v (expected the maximum of load case 2)", host.legend)
	}
	view.Apply(ui.CtrlLoadCase, ui.WorstCase, all, st)
	if view.LoadCase != -1 {
		t.Errorf("load case %d (expected -1 for the envelope)", view.LoadCase)
	}
}

func TestComparisonBesideAndOnTop(t *testing.T) {
	all, st, host, view := outcometest.Sweep(), outcometest.Study(), newFakePanelHost(), ui.NewExploreView()
	view.Select("OUT_2", all)
	view.Apply(ui.CtrlCompare, all[0].Name(), all, st)
	if err := ui.ShowSurfaces(client.New(host), view.Scene(all, st)); err != nil {
		t.Fatal(err)
	}
	if x := primitive(host, 1).Coordinates[0]; x != 2.4 {
		t.Errorf("second surface starts at x=%g cm (expected 1.2 × the width of 2 cm)", x)
	}
	view.Apply(ui.CtrlCompareMode, "Overlay", all, st)
	if err := ui.ShowSurfaces(client.New(host), view.Scene(all, st)); err != nil {
		t.Fatal(err)
	}
	if p := primitive(host, 1); p.Coordinates[0] != 0 || p.Opacity == 0 || len(p.Scalars) != 0 {
		t.Errorf("overlay surface %+v (expected a translucent surface at the same place)", p)
	}
	if err := ui.HideSurfaces(client.New(host)); err != nil || host.legend != nil || len(host.graphics) != 0 {
		t.Errorf("surfaces remain after HideSurfaces: err=%v", err)
	}
}

func TestSceneNeedsAResult(t *testing.T) {
	all, view := outcometest.Sweep(), ui.NewExploreView()
	if view.Scene(all, outcometest.Study()) != nil {
		t.Error("a scene without a selection was created")
	}
	view.Select("OUT_1", all)
	host := newFakePanelHost()
	for _, method := range []string{wire.MethodClientGraphicsSet, wire.MethodClientGraphicsSetLegend} {
		host.fail = method
		if err := ui.ShowSurfaces(client.New(host), view.Scene(all, outcometest.Study())); !errors.Is(err, errFakeHost) {
			t.Errorf("%s: error %v (expected the host failure)", method, err)
		}
	}
}
