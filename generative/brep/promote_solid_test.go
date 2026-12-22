// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"slices"
	"strings"
	"testing"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/api/wire/featureargs"
	"oblikovati.org/generative/generative/brep/breptest"
	"oblikovati.org/generative/generative/meta"
	"oblikovati.org/generative/generative/voxel"
)

func solidRequest(t *testing.T, h *breptest.Host) SolidRequest {
	t.Helper()
	solid, err := ConvertToPatches(cubeCage(), 0)
	if err != nil {
		t.Fatal(err)
	}
	h.Volumes[-1] = solid.VolumeMM3() / 1e3
	return SolidRequest{OutcomeID: "OUT_7", Name: "Outcome 7", Solid: solid, Preserves: []string{"P1", "P2"}, DrivingParameters: []string{"load"}}
}

func baseFeature(t *testing.T, h *breptest.Host, i int) featureargs.NonParametricBaseFeature {
	t.Helper()
	if len(h.Added) <= i {
		t.Fatalf("%d features (expected > %d)", len(h.Added), i)
	}
	return breptest.Decode[featureargs.NonParametricBaseFeature](t, h.Added[i].Args)
}

func TestPromoteSolidJoinsThePreserves(t *testing.T) {
	h := breptest.NewHost(t, "P1", "P2", "O1")
	h.Cuts = true
	req := solidRequest(t, h)
	req.Obstacles = []ObstacleBody{{Key: "O1"}, {Key: "O1", OffsetHandle: 99}}
	got, err := PromoteSolid(client.New(h), req)
	if err != nil {
		t.Fatal(err)
	}
	base := baseFeature(t, h, 0)
	if !got.Fused || !got.Lineage || base.BodyHandle == 0 || base.Definition != nil || base.ClientID != meta.AddInID || base.ClientFeatureID != "OUT_7" || len(base.DrivingParameters) != 1 {
		t.Fatalf("result %+v, feature %+v (expected a joined body with lineage)", got, base)
	}
	if len(h.Transient) != 0 {
		t.Fatalf("%d transient bodies stay (expected 0)", len(h.Transient))
	}
	if n := len(h.Log); h.Log[n-1] != wire.MethodBrepDelete || !slices.Contains(h.Log, wire.MethodTransactionEnd) || slices.Contains(h.Log, wire.MethodTransactionAbort) {
		t.Fatalf("calls %v (expected a committed transaction)", h.Log)
	}
}

func TestPromoteSolidReportsASeparateBody(t *testing.T) {
	h := breptest.NewHost(t, "P1", "P2")
	h.RefuseHandle, h.BaseProperties = true, `"bodyHandle":{},"definition":{}`
	got, err := PromoteSolid(client.New(h), solidRequest(t, h))
	if err != nil {
		t.Fatal(err)
	}
	base := baseFeature(t, h, 0)
	if got.Fused || got.Lineage || !strings.Contains(got.Reason, "definition-backed") || base.Definition == nil || base.ClientID != "" {
		t.Fatalf("result %+v (expected a separate body, the reason, and no lineage)", got)
	}
}

func TestPromoteSolidRefusesBadInputAndBadBodies(t *testing.T) {
	cases := map[string]struct {
		change func(h *breptest.Host, r *SolidRequest)
		want   string
		abort  bool
	}{
		"no preserve":      {func(_ *breptest.Host, r *SolidRequest) { r.Preserves = nil }, "preserves=0", false},
		"unknown preserve": {func(_ *breptest.Host, r *SolidRequest) { r.Preserves = []string{"X"} }, `Preserve "X"`, false},
		"unknown obstacle": {func(_ *breptest.Host, r *SolidRequest) { r.Obstacles = []ObstacleBody{{Key: "Y"}} }, `Obstacle "Y"`, false},
		"definition issue": {func(h *breptest.Host, _ *SolidRequest) {
			h.Issues = []types.BrepDefinitionIssue{{Path: "faces[1]", Problem: "gap"}}
		}, "faces[1]: gap", false},
		"open shell":      {func(h *breptest.Host, _ *SolidRequest) { h.OpenShell = true }, "not a closed solid", false},
		"wrong volume":    {func(h *breptest.Host, _ *SolidRequest) { h.Volumes[-1] *= 2 }, "expected", false},
		"no feature kind": {func(h *breptest.Host, _ *SolidRequest) { h.NoBaseFeature = true }, "no feature kind", false},
		"sick feature":    {func(h *breptest.Host, _ *SolidRequest) { h.Sick = true }, "not healthy", true},
		"host refuses":    {func(h *breptest.Host, _ *SolidRequest) { h.RefuseAll = true }, "definition-backed", true},
		"obstacle cuts": {func(h *breptest.Host, r *SolidRequest) {
			h.RefuseHandle, h.Cuts, r.Obstacles = true, true, []ObstacleBody{{Key: "P2"}}
		}, "cannot be a separate body", true},
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			h := breptest.NewHost(t, "P1", "P2")
			req := solidRequest(t, h)
			c.change(h, &req)
			_, err := PromoteSolid(client.New(h), req)
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("error %v (expected %q)", err, c.want)
			}
			if slices.Contains(h.Log, wire.MethodTransactionAbort) != c.abort || slices.Contains(h.Log, wire.MethodTransactionEnd) {
				t.Fatalf("calls %v (expected abort=%v and no commit)", h.Log, c.abort)
			}
			if len(h.Transient) != 0 {
				t.Fatalf("%d transient bodies stay (expected 0)", len(h.Transient))
			}
		})
	}
}

func TestNearObstaclesUsesTheBoxes(t *testing.T) {
	solid, err := ConvertToPatches(cubeCage(), 0)
	if err != nil {
		t.Fatal(err)
	}
	at := solid.Patches[0].Poles[0][0]
	near := &voxel.WeldedMesh{BodyKey: "near", MinMM: at, MaxMM: at}
	far := &voxel.WeldedMesh{BodyKey: "far", MinMM: splat(1e4), MaxMM: splat(2e4)}
	if got := NearObstacles(solid, []*voxel.WeldedMesh{far, near}); len(got) != 1 || got[0] != "near" {
		t.Fatalf("near = %v (expected [near])", got)
	}
}
