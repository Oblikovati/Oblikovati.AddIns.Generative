// SPDX-License-Identifier: Apache-2.0

package engine

import (
	"oblikovati.org/generative/generative/model"
)

// documentLink tells where the studies in memory belong.
type documentLink struct {
	id         uint64 // session ID, 0 when no document is open
	unreadable bool   // the document has studies that this version cannot read
}

// adoptDocument loads the studies of the active document when it is not the current one.
func (e *Engine) adoptDocument() {
	id, err := model.ActiveDocumentID(e.client)
	if err != nil {
		e.logIfErr("find active document", err)
		return
	}
	if id == e.document.id {
		return
	}
	e.document = documentLink{id: id}
	e.replaceStudies(e.loadStudies(id))
	e.rebindReferences()
	e.logIfErr("sync workbench", e.syncWorkbench())
}

// loadStudies returns a new set for a document without studies.
func (e *Engine) loadStudies(id uint64) *model.StudySet {
	if id == 0 {
		return model.NewDefaultStudySet()
	}
	loaded, err := model.LoadStudySet(e.client, id)
	if err != nil {
		e.document.unreadable = true
		e.logIfErr("load document studies", err)
		e.showStatus("The studies of this document are not readable: " + err.Error())
	}
	if loaded == nil {
		return model.NewDefaultStudySet()
	}
	return loaded
}

// replaceStudies also drops the outcomes, because they show the bodies of the other document.
func (e *Engine) replaceStudies(set *model.StudySet) {
	if e.isPreviewActive() {
		e.logIfErr("stop previewer", e.toggleLivePreviewer())
	}
	e.mu.Lock()
	e.studies, e.activeLoadCaseID, e.drafts = set, "", defaultPanelDrafts()
	e.mu.Unlock()
	e.queue.Clear()
	e.explore.study = set.ActiveStudy() // leaveExplore restores the overlays of this study
	e.leaveExplore()
	e.explore.begin(nil)
}

// rebindReferences finds the bodies and faces that a model change removed.
func (e *Engine) rebindReferences() {
	e.mu.Lock()
	set := e.studies
	e.mu.Unlock()
	stale, err := model.RebindReferences(e.client, set)
	e.logIfErr("rebind references", err)
	if stale > 0 {
		e.logger.Info("generative: flagged stale study references", "staleCount", stale)
	}
}

func (e *Engine) persistStudies() {
	if e.document.id == 0 {
		e.showStatus("The study is not saved, because no document is open.")
		return
	}
	if e.document.unreadable {
		e.showStatus("The study is not saved, because it would replace studies that this version cannot read.")
		return
	}
	if err := model.SaveStudySet(e.client, e.document.id, e.currentStudies()); err != nil {
		e.logIfErr("save studies", err)
		e.showStatus("The study is not saved: " + err.Error())
	}
}
