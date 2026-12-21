//go:build js && wasm

// SPDX-License-Identifier: Apache-2.0

package main

import (
	"errors"
	"log/slog"
	"sync"

	"oblikovati.org/api/client"
	"oblikovati.org/api/wasmaddin"
	"oblikovati.org/generative/generative/engine"
	"oblikovati.org/generative/generative/meta"
)

type wasmGenerative struct {
	mu  sync.Mutex
	eng *engine.Engine
}

func (a *wasmGenerative) ID() string       { return meta.AddInID }
func (a *wasmGenerative) Manifest() string { return manifestJSON }

func (a *wasmGenerative) Activate(caller client.Caller) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.eng != nil {
		return nil
	}
	e := engine.NewEngine(caller)
	a.eng = e
	go startWasmEngine(e)
	return nil
}

func startWasmEngine(e *engine.Engine) {
	if err := e.Start(); err != nil {
		slog.Error("generative wasm startup failed", "addInId", meta.AddInID, "err", err)
	}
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
