// SPDX-License-Identifier: Apache-2.0

// Package buildgraph verifies that every package in the module is covered by
// CI test and lint tiers in .github/ci-packages.env.
package buildgraph_test

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

const modulePath = "oblikovati.org/generative"

var deviceOnlyPackages = map[string]string{
	"gpu": "Vulkan compute tests require a Vulkan device or Mesa lavapipe (`make test-gpu` / `make ci-gpu`)",
}

// TestEveryTestedPackageRunsInCI ensures no tested package falls out of CI_PKGS.
func TestEveryTestedPackageRunsInCI(t *testing.T) {
	patterns := packagePatterns(t, "CI_PKGS")
	for _, pkg := range testedPackages(t) {
		if matchesAny(pkg, patterns) {
			continue
		}
		if why, exempt := deviceOnlyPackages[pkg]; exempt {
			t.Logf("%s/ exempted from portable CI_PKGS: %s", pkg, why)
			continue
		}
		t.Errorf("package %s/ has tests that run in no CI tier; add it to CI_PKGS", pkg)
	}
}

// TestEveryPackageIsLinted ensures every package in the module is covered by CI_LINT_PKGS.
func TestEveryPackageIsLinted(t *testing.T) {
	patterns := packagePatterns(t, "CI_LINT_PKGS")
	for _, pkg := range allPackages(t) {
		if matchesAny(pkg, patterns) {
			continue
		}
		t.Errorf("package %q is not covered by CI_LINT_PKGS", displayName(pkg))
	}
}

// TestNoCITierRunsInShortMode prevents -short from silently skipping tests in CI.
func TestNoCITierRunsInShortMode(t *testing.T) {
	for _, path := range gateFiles(t) {
		body, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("reading %s: %v", path, err)
		}
		for i, line := range strings.Split(string(body), "\n") {
			code, _, _ := strings.Cut(line, "#")
			if strings.Contains(code, "-short") {
				t.Errorf("%s:%d passes -short to go test: %s", path, i+1, strings.TrimSpace(line))
			}
		}
	}
}

func gateFiles(t *testing.T) []string {
	t.Helper()
	workflows, err := filepath.Glob(filepath.Join("..", ".github", "workflows", "*.yml"))
	if err != nil {
		t.Fatalf("globbing workflows: %v", err)
	}
	if len(workflows) == 0 {
		t.Fatal("no workflow files found under .github/workflows")
	}
	return append(workflows, filepath.Join("..", "Makefile"), filepath.Join("..", ".github", "ci-packages.env"))
}

func packagePatterns(t *testing.T, key string) []string {
	t.Helper()
	body, err := os.ReadFile(filepath.Join("..", ".github", "ci-packages.env"))
	if err != nil {
		t.Fatalf("reading .github/ci-packages.env: %v", err)
	}
	for _, line := range strings.Split(strings.ReplaceAll(string(body), "\r", ""), "\n") {
		if name, value, ok := strings.Cut(line, "="); ok && name == key {
			return strings.Fields(value)
		}
	}
	t.Fatalf("no %s= line in .github/ci-packages.env", key)
	return nil
}

func allPackages(t *testing.T) []string {
	t.Helper()
	return relativePaths(strings.Fields(goList(t, "{{.ImportPath}}")))
}

func testedPackages(t *testing.T) []string {
	t.Helper()
	const format = "{{if or .TestGoFiles .XTestGoFiles}}{{.ImportPath}}{{end}}"
	return relativePaths(strings.Fields(goList(t, format)))
}

func goList(t *testing.T, format string) string {
	t.Helper()
	cmd := exec.Command("go", "list", "-f", format, "./...")
	cmd.Dir = ".."
	cmd.Env = append(os.Environ(), "CGO_ENABLED=1")
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("go list -f %q ./...: %v: %s", format, err, stderr.String())
	}
	return string(out)
}

func relativePaths(importPaths []string) []string {
	out := make([]string, 0, len(importPaths))
	for _, p := range importPaths {
		out = append(out, strings.TrimPrefix(strings.TrimPrefix(p, modulePath), "/"))
	}
	return out
}

func matchesAny(pkg string, patterns []string) bool {
	for _, pattern := range patterns {
		if matches(pkg, pattern) {
			return true
		}
	}
	return false
}

func matches(pkg, pattern string) bool {
	dir := strings.TrimPrefix(strings.TrimPrefix(pattern, "./"), ".")
	if dir == "..." {
		return true
	}
	if suffix, wildcard := strings.CutSuffix(dir, "/..."); wildcard {
		return pkg == suffix || strings.HasPrefix(pkg, suffix+"/")
	}
	return pkg == dir
}

func displayName(pkg string) string {
	if pkg == "" {
		return "."
	}
	return fmt.Sprintf("./%s", pkg)
}
