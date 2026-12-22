// SPDX-License-Identifier: Apache-2.0

package engine_test

import (
	"slices"
	"strings"
	"testing"

	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/ui"
)

func (s *session) activate(document uint64) {
	s.host.mu.Lock()
	s.host.document = document
	s.host.mu.Unlock()
	s.send(map[string]any{"type": wire.EventDocumentActivated})
}

func (s *session) waitForStatus(part string) {
	s.t.Helper()
	s.waitFor("status "+part, func() bool {
		return slices.ContainsFunc(s.host.status, func(text string) bool { return strings.Contains(text, part) })
	})
}

// The Rust host refuses document 0, so the studies were never loaded or saved there.
func TestStudiesAreSavedInTheActiveDocument(t *testing.T) {
	s := newSession(t)
	s.set(ui.CtrlBatchQuantity, "250")
	s.waitFor("the edit is saved", func() bool { return strings.Contains(s.host.stored[7], ":250") })
	if len(s.host.stored) != 1 {
		t.Errorf("studies in %d documents (expected only document 7)", len(s.host.stored))
	}
}

func TestAnotherDocumentHasItsOwnStudies(t *testing.T) {
	s := newSession(t)
	s.generateWithResults()
	s.activate(8)
	s.waitFor("the outcomes of the first document are removed", func() bool { return s.queue.has("clear") && !s.host.docks[ui.ExploreDockID] })
	s.set(ui.CtrlBatchQuantity, "30")
	s.waitFor("the new study is saved", func() bool { return strings.Contains(s.host.stored[8], ":30") })
	if strings.Contains(s.host.stored[8], "Boss") {
		t.Error("the second document has the bodies of the first one")
	}
	s.activate(7)
	s.waitFor("the first study returns", func() bool { return s.host.controls[ui.CtrlBatchQuantity].Value != "30" })
}

func TestUnreadableStudiesAreNotReplaced(t *testing.T) {
	s := newSession(t)
	s.host.mu.Lock()
	s.host.stored[9] = `{"schemaVersion": 999}`
	s.host.mu.Unlock()
	s.activate(9)
	s.waitForStatus("not readable")
	s.set(ui.CtrlBatchQuantity, "30")
	s.waitForStatus("would replace")
	s.host.mu.Lock()
	defer s.host.mu.Unlock()
	if s.host.stored[9] != `{"schemaVersion": 999}` {
		t.Errorf("the studies were replaced by %s", s.host.stored[9])
	}
}

func TestEditWithoutADocumentIsExplained(t *testing.T) {
	s := newSession(t)
	s.activate(0)
	s.set(ui.CtrlBatchQuantity, "30")
	s.waitForStatus("no document is open")
}
