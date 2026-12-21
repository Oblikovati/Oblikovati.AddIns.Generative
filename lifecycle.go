// SPDX-License-Identifier: Apache-2.0

package main

import (
	"errors"
	"io"
	"log/slog"
	"sync"

	"oblikovati.org/api/client"
	"oblikovati.org/generative/generative/engine"
	"oblikovati.org/generative/generative/meta"
)

// addInSession owns the shared mutex-guarded Engine lifecycle and WaitGroup-tracked
// startup goroutine used by both the native C-ABI and browser WASM shells.
type addInSession struct {
	mu      sync.Mutex
	startWG sync.WaitGroup
	eng     *engine.Engine
	logger  *slog.Logger
}

func newAddInSession(w io.Writer) *addInSession {
	if w == nil {
		w = io.Discard
	}
	return &addInSession{logger: slog.New(slog.NewJSONHandler(w, nil))}
}

func (s *addInSession) activate(caller client.Caller) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.eng != nil {
		return
	}
	e := engine.NewEngineWithLogger(caller, s.logger)
	s.eng = e
	s.startWG.Add(1)
	go s.runStartup(e)
}

func (s *addInSession) runStartup(e *engine.Engine) {
	defer s.startWG.Done()
	if err := e.Start(); err != nil {
		s.logger.Error("generative add-in startup failed", "addInId", meta.AddInID, "err", err)
	}
}

func (s *addInSession) deactivate() {
	s.mu.Lock()
	e := s.eng
	s.eng = nil
	s.mu.Unlock()
	if e != nil {
		e.Shutdown()
	}
	s.startWG.Wait()
}

func (s *addInSession) notify(raw []byte) {
	s.mu.Lock()
	e := s.eng
	s.mu.Unlock()
	if e != nil {
		e.Notify(raw)
	}
}

func (s *addInSession) automation(method string, req []byte) ([]byte, error) {
	s.mu.Lock()
	e := s.eng
	s.mu.Unlock()
	if e == nil {
		return nil, errors.New("generative: add-in is not active (expected active session)")
	}
	return e.Automation(method, req)
}
