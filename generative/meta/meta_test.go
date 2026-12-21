// SPDX-License-Identifier: Apache-2.0

package meta_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"oblikovati.org/generative/generative/meta"
)

type manifestHeader struct {
	ID      string `json:"id"`
	Version string `json:"version"`
}

func TestMetaMatchesManifest(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("..", "..", "manifest.json"))
	if err != nil {
		t.Fatalf("read manifest.json: %v", err)
	}
	var m manifestHeader
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatalf("decode manifest.json: %v", err)
	}
	if m.ID != meta.AddInID {
		t.Fatalf("manifest id %q != meta.AddInID %q", m.ID, meta.AddInID)
	}
	if m.Version != meta.Version {
		t.Fatalf("manifest version %q != meta.Version %q", m.Version, meta.Version)
	}
}
