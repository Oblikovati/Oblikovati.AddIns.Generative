//go:build js && wasm

// SPDX-License-Identifier: Apache-2.0

package main

import (
	"errors"
	"sync"

	"oblikovati.org/api/client"
	"oblikovati.org/api/wasmaddin"
	"oblikovati.org/generative/generative/engine"
)

const addInID = "org.oblikovati.generative"

type wasmGenerative struct {
	mu  sync.Mutex
	eng *engine.Engine
}

func (a *wasmGenerative) ID() string       { return addInID }
func (a *wasmGenerative) Manifest() string { return manifestJSON }

func (a *wasmGenerative) Activate(caller client.Caller) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.eng != nil {
		return nil
	}
	e := engine.NewEngine(caller)
	a.eng = e
	go func() { _ = e.Start() }()
	return nil
}

func (a *wasmGenerative) Deactivate() error {
	a.mu.Lock()
	e := a.eng
	a.eng = nil
	a.mu.Unlock()
	if e != nil {
		e.Shutdown()
	}
	return nil
}

func (a *wasmGenerative) Notify(event []byte) {
	a.mu.Lock()
	e := a.eng
	a.mu.Unlock()
	if e != nil {
		e.Notify(event)
	}
}

func (a *wasmGenerative) Automation(method string, req []byte) ([]byte, error) {
	a.mu.Lock()
	e := a.eng
	a.mu.Unlock()
	if e == nil {
		return nil, errors.New("generative: add-in is not active")
	}
	return e.Automation(method, req)
}

func main() {
	wasmaddin.Serve(&wasmGenerative{})
}
