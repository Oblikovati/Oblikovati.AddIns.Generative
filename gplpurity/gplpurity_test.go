// SPDX-License-Identifier: Apache-2.0

// Package gplpurity enforces the add-in license boundary (ADR-0001).
// No shipped package in this module may import the GPL host module.
package gplpurity_test

import (
	"os/exec"
	"strings"
	"testing"
)

// TestShippedCodeLinksOnlyApacheAPI fails when any non-test package of this
// module transitively imports a non-API oblikovati.org module.
func TestShippedCodeLinksOnlyApacheAPI(t *testing.T) {
	self := strings.TrimSpace(goOutput(t, "list", "-f", "{{.Module.Path}}", "."))
	for _, dep := range strings.Fields(goOutput(t, "list", "-deps", "./...")) {
		if isOblikovati(dep) && !inModule(dep, self) && !inModule(dep, "oblikovati.org/api") {
			t.Errorf("shipped code depends on %q; add-in may link ONLY oblikovati.org/api", dep)
		}
	}
}

func goOutput(t *testing.T, args ...string) string {
	t.Helper()
	cmd := exec.Command("go", args...)
	cmd.Dir = ".."
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("go %v: %v", args, err)
	}
	return string(out)
}

func isOblikovati(dep string) bool {
	return dep == "oblikovati.org" || strings.HasPrefix(dep, "oblikovati.org/")
}

func inModule(dep, mod string) bool {
	return dep == mod || strings.HasPrefix(dep, mod+"/")
}
