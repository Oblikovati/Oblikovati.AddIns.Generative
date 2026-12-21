// SPDX-License-Identifier: Apache-2.0

// Package meta holds the single source of truth for add-in identity constants
// shared by the C-ABI shell, WASM shell, UI workbench, and persistence layer.
package meta

const (
	// AddInID is the reverse-DNS identifier matching manifest.json (#1).
	AddInID = "com.oblikovati.generative"
	// Version is the semantic version matching manifest.json.
	Version = "0.2.0"
	// EnvironmentID is the reverse-DNS Tier 4 Parallel Environment ID (#3).
	EnvironmentID = "com.oblikovati.generative.env"
)
