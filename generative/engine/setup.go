// SPDX-License-Identifier: Apache-2.0

package engine

import (
	"fmt"
	"slices"
	"strconv"
	"strings"

	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/study"
	"oblikovati.org/generative/generative/ui"
)

// loadCatalog reads the host materials. Without a library the study keeps its candidates.
func (e *Engine) loadCatalog() {
	catalog, err := study.LoadCatalog(e.client)
	e.logIfErr("load material catalog", err)
	e.catalog = catalog
}

// handleSetupControl changes materials, methods, and the batch quantity (#16, #18).
func (e *Engine) handleSetupControl(ev wire.PanelValueChangedEvent) bool {
	edit := e.setupEdit(ev.ControlId, strings.TrimSpace(ev.Value))
	if edit == nil {
		return false
	}
	e.mu.Lock()
	err := edit(e.studies.ActiveStudy())
	e.mu.Unlock()
	if err != nil {
		e.showStatus("The change was rejected: " + err.Error())
	} else {
		e.persistStudies()
	}
	// a rejected edit also needs a refresh, because the panel shows the text of the user
	e.logIfErr("sync workbench", e.syncWorkbench())
	return true
}

func (e *Engine) setupEdit(controlID, value string) func(st *model.Study) error {
	if method, field, ok := ui.ParseMethodControlID(controlID); ok {
		return func(st *model.Study) error { return st.SetMethodField(method, field, value) }
	}
	switch controlID {
	case ui.CtrlMaterialTable:
		return func(st *model.Study) error { return study.Toggle(st, e.catalogEntry(value)) }
	case ui.CtrlBatchQuantity:
		return func(st *model.Study) error { return setBatchQuantity(st, value) }
	default:
		return nil
	}
}

// catalogEntry returns an entry that can only be removed when the host does not know the ID.
func (e *Engine) catalogEntry(id string) study.CatalogEntry {
	i := slices.IndexFunc(e.catalog, func(c study.CatalogEntry) bool { return c.ID == id })
	if i < 0 {
		return study.CatalogEntry{ID: id, Name: id, Problem: "the host library does not have this material"}
	}
	return e.catalog[i]
}

func setBatchQuantity(st *model.Study, value string) error {
	quantity, err := strconv.ParseFloat(value, 64)
	if err != nil {
		return fmt.Errorf("generative: batch quantity %q (expected a whole number >= 1)", value)
	}
	return st.SetBatchQuantity(quantity)
}

// showStatus writes one line for the user and for the log.
func (e *Engine) showStatus(text string) {
	e.logger.Info("generative: status", "text", text)
	_, err := e.client.Status().SetText(text)
	e.logIfErr("set status text", err)
}
