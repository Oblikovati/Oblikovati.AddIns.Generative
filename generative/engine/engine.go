// SPDX-License-Identifier: Apache-2.0

// Package engine coordinates the Oblikovati Generative Design add-in lifecycle,
// off-thread host RPC dispatch, study state, and automation endpoints.
package engine

import (
	"encoding/json"
	"errors"
	"fmt"
	"sync"

	"oblikovati.org/api/client"
)

type eventEnvelope struct {
	Type string `json:"type"`
}

// StatusResponse reports the add-in runtime state for automation callers.
type StatusResponse struct {
	AddInID string `json:"addInId"`
	Version string `json:"version"`
	Active  bool   `json:"active"`
}

// Engine owns the active Generative Design session, host client, and
// WaitGroup-tracked background workers.
type Engine struct {
	client *client.Client
	mu     sync.Mutex
	closed bool
	wg     sync.WaitGroup
}

// NewEngine constructs an Engine bound to the given host RPC caller.
//
//	eng := engine.NewEngine(caller)
func NewEngine(caller client.Caller) *Engine {
	return &Engine{client: client.New(caller)}
}

// Start runs one-time workbench registration off the host session goroutine.
//
//	err := eng.Start()
func (e *Engine) Start() error {
	if !e.enterWorker() {
		return nil
	}
	defer e.wg.Done()
	return nil
}

// Shutdown marks the engine closed and waits for active background workers.
//
//	eng.Shutdown()
func (e *Engine) Shutdown() {
	e.mu.Lock()
	e.closed = true
	e.mu.Unlock()
	e.wg.Wait()
}

// Notify parses a host event payload and dispatches handling off-thread.
//
//	eng.Notify(rawEventJSON)
func (e *Engine) Notify(raw []byte) {
	var hdr eventEnvelope
	if err := json.Unmarshal(raw, &hdr); err != nil || hdr.Type == "" {
		return
	}
	payload := append([]byte(nil), raw...)
	if !e.enterWorker() {
		return
	}
	go func() {
		defer e.wg.Done()
		e.handleEvent(hdr.Type, payload)
	}()
}

// Automation handles cross-add-in RPC requests dispatched via ObkAddInAutomation.
//
//	out, err := eng.Automation("generative.status", nil)
func (e *Engine) Automation(method string, _ []byte) ([]byte, error) {
	if method == "" {
		return nil, errors.New("generative: automation method must not be empty")
	}
	switch method {
	case "generative.status":
		return e.marshalStatus()
	default:
		return nil, fmt.Errorf("generative: unknown automation method %q (expected generative.status)", method)
	}
}

func (e *Engine) marshalStatus() ([]byte, error) {
	e.mu.Lock()
	active := !e.closed
	e.mu.Unlock()
	return json.Marshal(StatusResponse{
		AddInID: "org.oblikovati.generative",
		Version: "0.1.0",
		Active:  active,
	})
}

func (e *Engine) enterWorker() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return false
	}
	e.wg.Add(1)
	return true
}

func (e *Engine) handleEvent(_ string, _ []byte) {
	// Event handlers are wired in M1-F03 through M1-F05.
}
