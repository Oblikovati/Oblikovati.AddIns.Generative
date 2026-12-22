// SPDX-License-Identifier: Apache-2.0

// Package study connects the material library of the host to the candidate materials of a
// generative study (#16).
package study

import (
	"fmt"
	"slices"
	"strings"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
)

// MaxCandidates is the largest number of candidate materials in one study.
const MaxCandidates = 8

const (
	mpaPerGPa      = 1000.0
	kgM3PerGCM3    = 1000.0
	defaultCostUSD = 5.0
)

// bulkCostUSDPerKg gives typical stock prices, because the host library has no price. The
// first keyword in the material name wins, so specific names come first.
var bulkCostUSDPerKg = []struct {
	keyword string
	usd     float64
}{
	{"titanium", 45}, {"ti-6al", 45}, {"inconel", 60}, {"carbon fib", 80}, {"cfrp", 80}, {"stainless", 5},
	{"steel", 2}, {"alumin", 6.5}, {"magnesium", 9}, {"brass", 9}, {"bronze", 11}, {"copper", 11}, {"iron", 1.5},
	{"peek", 95}, {"nylon", 7}, {"pa12", 60}, {"abs", 3.5}, {"polycarbonate", 5}, {"glass", 12},
}

// CatalogEntry is one host material. Material is valid only when Problem is empty.
type CatalogEntry struct {
	ID       string
	Name     string
	Material model.MaterialCandidate
	Problem  string
}

// LoadCatalog reads all materials of the active document.
//
//	entries, err := study.LoadCatalog(cli)
func LoadCatalog(c *client.Client) ([]CatalogEntry, error) {
	if c == nil {
		return nil, fmt.Errorf("study: LoadCatalog got a nil client (expected *client.Client)")
	}
	res, err := c.Materials().List()
	if err != nil {
		return nil, fmt.Errorf("study: list host materials: %w", err)
	}
	out := make([]CatalogEntry, 0, len(res.Materials))
	for _, info := range res.Materials {
		entry := CatalogEntry{ID: info.ID, Name: info.DisplayName}
		if entry.Material, err = FromHost(info); err != nil {
			entry.Problem = err.Error()
		}
		out = append(out, entry)
	}
	slices.SortStableFunc(out, func(a, b CatalogEntry) int { return strings.Compare(a.Name, b.Name) })
	return out, nil
}

// FromHost converts a host material to solver units. It fails when a property that the
// solver needs is missing, because a guessed yield stress would make the safety factor
// meaningless.
//
//	mat, err := study.FromHost(info)
func FromHost(info wire.MaterialInfo) (model.MaterialCandidate, error) {
	mat := model.MaterialCandidate{
		ID: info.ID, Name: info.DisplayName,
		YoungsMPa: info.Mechanical.YoungsModulus * mpaPerGPa, Poisson: info.Mechanical.PoissonsRatio,
		DensityKgM3: info.Density * kgM3PerGCM3, YieldMPa: info.Mechanical.YieldStrength,
		CostPerKgUSD: bulkCost(info.DisplayName),
	}
	if info.IsotropyClass != "" && info.IsotropyClass != "isotropic" {
		mat.Orthotropic = orthotropicMPa(info.Anisotropic)
		mat.YoungsMPa, mat.Poisson = mat.Orthotropic.ExMPa, mat.Orthotropic.NuXY
	}
	return mat, checkElastic(mat)
}

func orthotropicMPa(a types.AnisotropicElastic) *model.OrthotropicProps {
	return &model.OrthotropicProps{
		ExMPa: a.E1 * mpaPerGPa, EyMPa: a.E2 * mpaPerGPa, EzMPa: a.E3 * mpaPerGPa,
		NuXY: a.Nu12, NuYZ: a.Nu23, NuXZ: a.Nu13,
		GxyMPa: a.G12 * mpaPerGPa, GyzMPa: a.G23 * mpaPerGPa, GxzMPa: a.G13 * mpaPerGPa,
	}
}

func checkElastic(m model.MaterialCandidate) error {
	for _, p := range []struct {
		name  string
		value float64
	}{{"Young's modulus", m.YoungsMPa}, {"density", m.DensityKgM3}, {"yield strength", m.YieldMPa}} {
		if p.value <= 0 {
			return fmt.Errorf("study: material %q has %s %g (expected > 0)", m.Name, p.name, p.value)
		}
	}
	if m.Poisson <= 0 || m.Poisson >= 0.5 {
		return fmt.Errorf("study: material %q has Poisson's ratio %g (expected 0 < nu < 0.5)", m.Name, m.Poisson)
	}
	return nil
}

func bulkCost(name string) float64 {
	lower := strings.ToLower(name)
	for _, c := range bulkCostUSDPerKg {
		if strings.Contains(lower, c.keyword) {
			return c.usd
		}
	}
	return defaultCostUSD
}

// Toggle adds the entry to the candidate materials, or removes it when it is present.
//
//	err := study.Toggle(activeStudy, entry)
func Toggle(st *model.Study, entry CatalogEntry) error {
	for i, m := range st.Materials {
		if m.ID == entry.ID {
			st.Materials = slices.Delete(st.Materials, i, i+1)
			return nil
		}
	}
	if entry.Problem != "" {
		return fmt.Errorf("study: cannot add %q: %s", entry.Name, entry.Problem)
	}
	if len(st.Materials) >= MaxCandidates {
		return fmt.Errorf("study: study %q has %d candidate materials (expected <= %d)", st.Name, len(st.Materials), MaxCandidates)
	}
	st.Materials = append(st.Materials, entry.Material)
	return nil
}

// RefreshCandidates reads each candidate that comes from the host again, so that a study
// uses the current properties. Candidates that the host does not know stay unchanged. It
// returns the names of host materials that are no longer usable.
//
//	unusable := study.RefreshCandidates(cli, activeStudy)
func RefreshCandidates(c *client.Client, st *model.Study) []string {
	var unusable []string
	for i := range st.Materials {
		info, err := c.Materials().Get(st.Materials[i].ID)
		if err != nil || info.ID != st.Materials[i].ID {
			continue
		}
		mat, err := FromHost(info)
		if err != nil {
			unusable = append(unusable, info.DisplayName)
			continue
		}
		st.Materials[i] = mat
	}
	return unusable
}
