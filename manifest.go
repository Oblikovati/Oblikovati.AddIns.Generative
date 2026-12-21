// SPDX-License-Identifier: Apache-2.0

package main

// Blank import: the //go:embed directive below requires embed even though no
// symbol from it is referenced directly.
import _ "embed"

// manifestJSON is the add-in manifest returned over the C and WASM ABIs.
// Embedded from manifest.json so the file is the single source of truth.
//
//go:embed manifest.json
var manifestJSON string
