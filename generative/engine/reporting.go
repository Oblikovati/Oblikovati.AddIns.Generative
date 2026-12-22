// SPDX-License-Identifier: Apache-2.0

package engine

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"time"

	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/outcome"
	"oblikovati.org/generative/generative/report"
	"oblikovati.org/generative/generative/ui"
)

const (
	reportDialogID = "generative.report.save"

	pictureWidth   = 480
	pictureHeight  = 320
	captureTimeout = 2 * time.Second
	capturePoll    = 20 * time.Millisecond
)

func (e *Engine) askReportPath() error {
	if !e.reportInput().hasResults() {
		e.showStatus("There is no outcome with a result. Click Generate first.")
		return nil
	}
	_, err := e.client.Dialogs().ShowFileDialog(wire.ShowFileDialogArgs{
		ID: reportDialogID, Save: true, Title: "Save Generative Design Report", Filter: "HTML report (*.html)|*.html",
	})
	return err
}

type reportInput report.Input

func (in reportInput) hasResults() bool { return report.Input(in).Validate() == nil }

func (e *Engine) reportInput() reportInput {
	return reportInput{Study: e.explore.study, Outcomes: e.queue.Outcomes(), GeneratedAt: time.Now()}
}

func (e *Engine) onFileChosen(raw []byte) {
	var ev wire.FileDialogChosenEvent
	if err := json.Unmarshal(raw, &ev); err != nil {
		e.logger.Warn("generative: decode file dialog event failed", "err", err)
		return
	}
	if ev.Cancelled || len(ev.Paths) == 0 {
		return
	}
	switch ev.ID {
	case reportDialogID:
		e.onReportPathChosen(ev.Paths[0])
	case meshDialogID:
		e.onMeshPathChosen(ev.Paths[0])
	}
}

func (e *Engine) onReportPathChosen(path string) {
	files, err := e.saveReport(path)
	if err != nil {
		e.showStatus("The report was not saved: " + err.Error())
		return
	}
	e.showStatus("Report saved: " + strings.Join(files, ", "))
}

// saveReport writes the HTML file and a Markdown file with the same name.
func (e *Engine) saveReport(path string) ([]string, error) {
	in := report.Input(e.reportInput())
	in.Pictures = e.takePictures(in.Outcomes)
	base := strings.TrimSuffix(path, filepath.Ext(path))
	files := []string{base + ".html", base + ".md"}
	for i, render := range []func(report.Input) ([]byte, error){report.HTML, report.Markdown} {
		content, err := render(in)
		if err != nil {
			return nil, err
		}
		if err := os.WriteFile(files[i], content, 0o644); err != nil { //nolint:gosec // a report is a document that the user shares
			return nil, fmt.Errorf("generative: write report %q: %w", files[i], err)
		}
	}
	return files, nil
}

// takePictures captures each outcome in the viewport, with the current camera and field. An
// outcome without a capture gets a software picture, so the report is always complete.
func (e *Engine) takePictures(all []outcome.Outcome) map[string][]byte {
	pictures := map[string][]byte{}
	dir, err := os.MkdirTemp("", "generative-report-")
	capture := err == nil && e.explore.open
	e.logIfErr("create picture folder", err)
	defer func() { _ = os.RemoveAll(dir) }()
	for _, o := range all {
		if o.Final() != nil {
			pictures[o.ID], capture = e.takePicture(o, all, dir, capture)
		}
	}
	e.drawDesign(all) // show the selection of the user again
	return pictures
}

// takePicture reports whether the next outcome can use the viewport too. Each failed capture
// costs the full timeout, so there is no second try.
func (e *Engine) takePicture(o outcome.Outcome, all []outcome.Outcome, dir string, capture bool) ([]byte, bool) {
	if !capture {
		return softwarePicture(o), false
	}
	picture, err := e.capturePicture(o.ID, all, filepath.Join(dir, o.ID+".png"))
	if err != nil {
		e.logIfErr("capture "+o.ID, err)
		return softwarePicture(o), false
	}
	return picture, true
}

func (e *Engine) capturePicture(id string, all []outcome.Outcome, path string) ([]byte, error) {
	view := e.explore.view
	view.SelectedID, view.CompareID, view.Checkpoint = id, "", outcome.CheckpointCount
	if err := ui.ShowSurfaces(e.client, view.Scene(all, e.explore.study)); err != nil {
		return nil, err
	}
	if _, err := e.client.View().Capture(wire.CaptureViewportArgs{Path: path}); err != nil {
		return nil, fmt.Errorf("generative: capture viewport: %w", err)
	}
	deadline := time.Now().Add(captureTimeout)
	for { // the host writes the file after its next frame
		if small, err := report.ShrinkPNG(path, pictureWidth); err == nil {
			return small, nil
		} else if time.Now().After(deadline) {
			return nil, errors.Join(fmt.Errorf("generative: no viewport picture at %q after %s", path, captureTimeout), err)
		}
		time.Sleep(capturePoll)
	}
}

func softwarePicture(o outcome.Outcome) []byte {
	var out bytes.Buffer
	if err := png.Encode(&out, outcome.RenderThumbnail(o.Final().Surface, pictureWidth, pictureHeight).Image()); err != nil {
		return nil
	}
	return out.Bytes()
}
