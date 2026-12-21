//go:build js && wasm

// SPDX-License-Identifier: Apache-2.0

package main

import (
	"os"

	"oblikovati.org/api/client"
	"oblikovati.org/api/wasmaddin"
	"oblikovati.org/generative/generative/meta"
)

type wasmGenerative struct {
	session *addInSession
}

func (a *wasmGenerative) ID() string       { return meta.AddInID }
func (a *wasmGenerative) Manifest() string { return manifestJSON }

func (a *wasmGenerative) Activate(caller client.Caller) error {
	a.session.activate(caller)
	return nil
}

func (a *wasmGenerative) Deactivate() error {
	a.session.deactivate()
	return nil
}

func (a *wasmGenerative) Notify(event []byte) {
	a.session.notify(event)
}

func (a *wasmGenerative) Automation(method string, req []byte) ([]byte, error) {
	return a.session.automation(method, req)
}

func main() {
	wasmaddin.Serve(&wasmGenerative{session: newAddInSession(os.Stderr)})
}
