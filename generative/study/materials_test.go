// SPDX-License-Identifier: Apache-2.0

package study_test

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/study"
)

// fakeMaterialHost serves a material library.
type fakeMaterialHost struct {
	materials []wire.MaterialInfo
	fail      bool
}

func (h *fakeMaterialHost) Call(method string, raw []byte) ([]byte, error) {
	if h.fail {
		return nil, errors.New("host is not available")
	}
	switch method {
	case wire.MethodMaterialsList:
		return json.Marshal(wire.ListMaterialsResult{Materials: h.materials})
	case wire.MethodMaterialsGet:
		var args wire.AssetRefArgs
		_ = json.Unmarshal(raw, &args)
		for _, m := range h.materials {
			if m.ID == args.ID {
				return json.Marshal(m)
			}
		}
	}
	return nil, fmt.Errorf("unexpected request %s", method)
}

func hostMaterial(id, name string, youngsGPa, nu, densityGCM3, yieldMPa float64) wire.MaterialInfo {
	return wire.MaterialInfo{ID: id, DisplayName: name, Density: densityGCM3, Mechanical: types.Mechanical{YoungsModulus: youngsGPa, PoissonsRatio: nu, YieldStrength: yieldMPa}}
}

func TestLoadCatalogConvertsUnitsAndNamesProblems(t *testing.T) {
	host := &fakeMaterialHost{materials: []wire.MaterialInfo{
		hostMaterial("ti", "Titanium Ti-6Al-4V", 113.8, 0.342, 4.43, 880),
		hostMaterial("al", "Aluminum 6061", 68.9, 0.33, 2.7, 276),
		hostMaterial("gl", "Glass", 70, 0.22, 2.5, 0),
	}}
	entries, err := study.LoadCatalog(client.New(host))
	if err != nil || len(entries) != 3 {
		t.Fatalf("LoadCatalog: %d entries, err=%v (expected 3)", len(entries), err)
	}
	al := entries[0].Material
	if entries[0].ID != "al" || al.YoungsMPa != 68900 || al.DensityKgM3 != 2700 || al.YieldMPa != 276 || al.CostPerKgUSD != 6.5 || entries[0].Problem != "" {
		t.Fatalf("aluminum %+v (expected solver units and a stock price)", entries[0])
	}
	if !strings.Contains(entries[1].Problem, "yield strength") {
		t.Fatalf("glass problem %q (expected the missing yield strength)", entries[1].Problem)
	}
	host.fail = true
	if _, err := study.LoadCatalog(client.New(host)); err == nil {
		t.Fatal("no error from an unavailable host (expected an error)")
	}
	if _, err := study.LoadCatalog(nil); err == nil {
		t.Fatal("accepted a nil client (expected an error)")
	}
}

func TestFromHostMapsOrthotropicCompositesAndRejectsBadValues(t *testing.T) {
	info := hostMaterial("cf", "Carbon Fiber UD", 0, 0, 1.6, 600)
	info.IsotropyClass = "orthotropic"
	info.Anisotropic = types.AnisotropicElastic{E1: 135, E2: 10, E3: 9, G12: 5, G13: 4, G23: 3, Nu12: 0.3, Nu13: 0.31, Nu23: 0.4}
	mat, err := study.FromHost(info)
	if err != nil {
		t.Fatalf("FromHost: %v", err)
	}
	if o := mat.Orthotropic; o == nil || o.ExMPa != 135000 || o.GxzMPa != 4000 || o.GyzMPa != 3000 || o.NuYZ != 0.4 || mat.YoungsMPa != 135000 {
		t.Fatalf("orthotropic %+v (expected MPa along the material axes)", mat.Orthotropic)
	}
	if _, err := study.FromHost(hostMaterial("ru", "Rubber", 0.01, 0.5, 1.1, 10)); err == nil || !strings.Contains(err.Error(), "0.5") {
		t.Fatalf("err = %v (expected the incompressible ratio)", err)
	}
	if mat, _ := study.FromHost(hostMaterial("x", "Unobtainium", 1, 0.3, 1, 1)); mat.CostPerKgUSD <= 0 {
		t.Fatal("an unknown material needs a default price")
	}
}

func TestToggleLimitsTheNumberOfCandidates(t *testing.T) {
	st := model.NewStudy("S", "S")
	st.Materials = nil
	for i := range study.MaxCandidates {
		if err := study.Toggle(st, study.CatalogEntry{ID: fmt.Sprint(i), Material: model.MaterialCandidate{ID: fmt.Sprint(i)}}); err != nil {
			t.Fatalf("Toggle %d: %v", i, err)
		}
	}
	extra := study.CatalogEntry{ID: "X", Material: model.MaterialCandidate{ID: "X"}}
	if err := study.Toggle(st, extra); err == nil {
		t.Fatal("accepted candidate 9 (expected an error)")
	}
	if err := study.Toggle(st, study.CatalogEntry{ID: "3"}); err != nil || len(st.Materials) != 7 {
		t.Fatalf("%d candidates, err=%v (expected 7 after removal)", len(st.Materials), err)
	}
	if err := study.Toggle(st, study.CatalogEntry{ID: "Y", Problem: "no yield strength"}); err == nil || !strings.Contains(err.Error(), "no yield strength") {
		t.Fatalf("err = %v (expected the problem of the material)", err)
	}
}

func TestRefreshCandidatesReadsCurrentProperties(t *testing.T) {
	host := &fakeMaterialHost{materials: []wire.MaterialInfo{hostMaterial("al", "Aluminum", 70, 0.33, 2.7, 300), hostMaterial("gl", "Glass", 70, 0.22, 2.5, 0)}}
	st := model.NewStudy("S", "S")
	st.Materials = []model.MaterialCandidate{{ID: "al", YieldMPa: 1}, {ID: "gl", YieldMPa: 2}, {ID: "local", YieldMPa: 3}}
	unusable := study.RefreshCandidates(client.New(host), st)
	if st.Materials[0].YieldMPa != 300 || st.Materials[1].YieldMPa != 2 || st.Materials[2].YieldMPa != 3 || len(unusable) != 1 || unusable[0] != "Glass" {
		t.Fatalf("materials %+v, unusable %v (expected only aluminum changed and glass reported)", st.Materials, unusable)
	}
}
