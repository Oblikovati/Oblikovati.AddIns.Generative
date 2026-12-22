// SPDX-License-Identifier: Apache-2.0

package report_test

import (
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
	"oblikovati.org/generative/generative/outcome/outcometest"
	"oblikovati.org/generative/generative/report"
)

func input() report.Input {
	st := outcometest.Study()
	st.Name = "Arm <v2> | test"
	st.Objective.MaxDisplacementMM = 1.5
	st.LoadCases[0].Loads = []model.StructuralLoad{{Name: "Pull", Kind: model.LoadForce, Magnitude: 1200}}
	st.LoadCases[0].Constraints = []model.StructuralConstraint{{Name: "Base", Kind: model.ConstraintFixed}}
	return report.Input{
		Study: st, Outcomes: outcometest.Sweep(), Pictures: map[string][]byte{"OUT_1": []byte("PNG")}, GeneratedAt: time.Date(2026, 12, 22, 9, 30, 0, 0, time.UTC),
	}
}

func TestReportsContainInputsAndResults(t *testing.T) {
	page, err := report.HTML(input())
	if err != nil {
		t.Fatal(err)
	}
	text, err := report.Markdown(input())
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"2026-12-22 09:30", "4 of 4 outcomes have a result", "Steel S355", "Milling", "Pull: 1200 N", "Base (fixed)", "≤ 1.5 mm",
		"data:image/png;base64,UE5H", "Coarse Tier-1", "not met", "direction All", "Relative Cost Index", "not a quotation",
	} {
		if !strings.Contains(string(page), want) {
			t.Errorf("the HTML report has no %q", want)
		}
		if !strings.Contains(string(text), want) {
			t.Errorf("the Markdown report has no %q", want)
		}
	}
	if n := strings.Count(string(page), "<g transform="); n != 4 {
		t.Errorf("the plot has %d markers (expected 4)", n)
	}
}

func TestReportIsSelfContainedAndEscaped(t *testing.T) {
	page, err := report.HTML(input())
	if err != nil {
		t.Fatal(err)
	}
	for _, bad := range []string{"<v2>", "src=\"http", "<script", "ZgotmplZ"} {
		if strings.Contains(string(page), bad) {
			t.Errorf("the HTML report contains %q", bad)
		}
	}
	text, err := report.Markdown(input())
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(text), `Arm &lt;v2> \| test`) {
		t.Error("the study name is not escaped in the Markdown report")
	}
}

func TestReportWithoutAcceptableOutcome(t *testing.T) {
	in := input()
	in.Outcomes = in.Outcomes[3:]
	page, err := report.HTML(in)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(page), "No outcome meets all limits") {
		t.Error("the summary does not say that no outcome is acceptable")
	}
}

func TestReportNeedsAResult(t *testing.T) {
	in := input()
	in.Outcomes = []outcome.Outcome{{ID: "OUT_1", Status: outcome.StatusQueued}}
	if _, err := report.HTML(in); err == nil {
		t.Error("HTML accepted a study without results")
	}
	if _, err := report.Markdown(in); err == nil {
		t.Error("Markdown accepted a study without results")
	}
}

func TestShrinkPNGAveragesBlocks(t *testing.T) {
	img := image.NewNRGBA(image.Rect(0, 0, 8, 4))
	for i := range 32 {
		img.Set(i%8, i/8, color.NRGBA{R: uint8(200 * (i % 2)), A: 255})
	}
	path := filepath.Join(t.TempDir(), "view.png")
	file, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := png.Encode(file, img); err != nil {
		t.Fatal(err)
	}
	_ = file.Close()
	small, err := report.ShrinkPNG(path, 4)
	if err != nil {
		t.Fatal(err)
	}
	out, err := png.Decode(strings.NewReader(string(small)))
	if err != nil {
		t.Fatal(err)
	}
	if r, _, _, _ := out.At(0, 0).RGBA(); out.Bounds().Dx() != 4 || r>>8 != 100 {
		t.Errorf("width %d, red %d (expected 4 and the mean 100)", out.Bounds().Dx(), r>>8)
	}
	if _, err := report.ShrinkPNG(path+".missing", 4); err == nil {
		t.Error("a missing picture was accepted")
	}
}
