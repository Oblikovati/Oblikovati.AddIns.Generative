// SPDX-License-Identifier: Apache-2.0

package engine

import (
	"bytes"
	"fmt"
	"os"

	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/brep"
)

const meshDialogID = "generative.mesh.export"

func (e *Engine) askMeshPath(job *designJob) error {
	e.explore.export = job
	_, err := e.client.Dialogs().ShowFileDialog(wire.ShowFileDialogArgs{
		ID: meshDialogID, Save: true, Title: "Export " + job.outcome.Name(), Filter: "STL mesh (*.stl)|*.stl|OBJ mesh (*.obj)|*.obj",
	})
	return err
}

func (e *Engine) onMeshPathChosen(path string) {
	job := e.explore.export
	e.explore.export = nil
	if job == nil || e.designing {
		e.showStatus("The mesh was not saved, because another operation started. Click Export Mesh again.")
		return
	}
	e.runDesign(job, "Export "+job.outcome.Name()+": the mesh is in preparation.", func() (commitFunc, error) {
		text, err := saveMesh(job, path)
		return func() (string, error) { return text, nil }, err
	})
}

func saveMesh(job *designJob, path string) (string, error) {
	format, err := brep.FormatForPath(path)
	if err != nil {
		return "", err
	}
	mesh, err := job.design.ExtractWhole()
	if err != nil {
		return "", err
	}
	var content bytes.Buffer
	if err := brep.WriteMesh(&content, mesh, format, job.outcome.Name()); err != nil {
		return "", err
	}
	if err := os.WriteFile(path, content.Bytes(), 0o644); err != nil { //nolint:gosec // a mesh is a document that the user shares
		return "", fmt.Errorf("generative: write mesh %q: %w", path, err)
	}
	return fmt.Sprintf("Mesh saved: %s (%d quads)", path, len(mesh.Quads)), nil
}
