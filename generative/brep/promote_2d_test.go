// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"math"
	"slices"
	"strings"
	"testing"

	"oblikovati.org/api/client"
	"oblikovati.org/api/wire"
	"oblikovati.org/api/wire/featureargs"
	"oblikovati.org/generative/generative/brep/breptest"
)

// slotPlate has a slot profile (two half circles) with one round hole, and a second region
// of two splines.
func slotPlate(t *testing.T) *PlatePart {
	t.Helper()
	fit := func(f func(point2) float64) PlateLoop {
		loop, _ := fitLoop(implicitPlate(60, f).loops()[0], 1)
		return loop
	}
	wavy := func(p point2) float64 { return norm2(p) - 16 - 2.5*math.Sin(3*math.Atan2(p[1], p[0])) }
	return &PlatePart{Axis: 0, LoMM: 2, HiMM: 8, Regions: []PlateRegion{
		{Outer: fit(slot(14, 8)), Holes: []PlateLoop{fit(disc(point2{0, -3}, 3))}},
		{Outer: fit(wavy)},
	}}
}

func plateHost(t *testing.T, plate *PlatePart) *breptest.Host {
	t.Helper()
	h := breptest.NewHost(t, "P1", "OTHER", "P2")
	for i, r := range plate.Regions {
		h.Sketch.Profiles = append(h.Sketch.Profiles, wire.ProfileInfo{Index: i, Area: r.AreaMM2() / 100, Closed: true, Holes: len(r.Holes)})
	}
	return h
}

func TestPromotePlateAddsConstrainedSketchesAndJoins(t *testing.T) {
	plate := slotPlate(t)
	h := plateHost(t, plate)
	h.Sketch.Params = []wire.ParameterInfo{{Name: "OUT_7_thickness"}}
	got, err := PromotePlate(client.New(h), PlateRequest{OutcomeID: "OUT-7", Plate: plate, Preserves: []string{"P1", "P2"}})
	if err != nil {
		t.Fatal(err)
	}
	if len(got.Features) != 4 || len(h.Sketch.DOF) != 2 || !slices.Contains(got.Parameters, "OUT_7_2_thickness") {
		t.Fatalf("result %+v, %d sketches (expected 2 extrusions, 2 combine features, and a new prefix)", got, len(h.Sketch.DOF))
	}
	if p := h.Sketch.Planes[0]; p.Refs[0] != "origin/plane/yz" || p.Offset != "OUT_7_2_offset" {
		t.Fatalf("work plane %+v (expected a parameter offset from yz)", p)
	}
	second := breptest.Decode[featureargs.Extrude](t, h.Added[1].Args)
	if second.SketchIndex != 1 || second.ProfileIndex != 1 || second.Distance != "OUT_7_2_thickness" {
		t.Fatalf("extrusion %+v (expected sketch 1, profile 1, thickness parameter)", second)
	}
	join, rest := breptest.Decode[featureargs.Combine](t, h.Added[2].Args), breptest.Decode[featureargs.Combine](t, h.Added[3].Args)
	if join.TargetIndex != 3 || !slices.Equal(join.ToolIndices, []int{0, 2}) || !join.KeepToolBodies || join.Operation != "join" {
		t.Fatalf("combine %+v (expected target 3 with the kept tools 0 and 2)", join)
	}
	if rest.TargetIndex != 3 || !slices.Equal(rest.ToolIndices, []int{4}) || rest.KeepToolBodies {
		t.Fatalf("combine %+v (expected target 3 with the consumed tool 4)", rest)
	}
	for _, d := range h.Sketch.Dimensions {
		if !strings.HasPrefix(d.Expression, "OUT_7_2_") {
			t.Fatalf("dimension %+v has no parameter", d)
		}
	}
}

func TestPromotePlateRemovesAPartialResult(t *testing.T) {
	plate := slotPlate(t)
	cases := map[string]struct {
		change func(h *breptest.Host, r *PlateRequest)
		want   string
		abort  bool
	}{
		"unknown preserve": {func(_ *breptest.Host, r *PlateRequest) { r.Preserves = []string{"X"} }, `Preserve "X"`, false},
		"no region":        {func(_ *breptest.Host, r *PlateRequest) { r.Plate = &PlatePart{} }, "1 region", false},
		"free sketch":      {func(h *breptest.Host, _ *PlateRequest) { h.Sketch.Loose = 2 }, "2 degrees of freedom", true},
		"no profile":       {func(h *breptest.Host, _ *PlateRequest) { h.Sketch.Profiles = nil }, "has profiles", true},
		"sick feature":     {func(h *breptest.Host, _ *PlateRequest) { h.Sick = true }, "not healthy", true},
	}
	for name, c := range cases {
		t.Run(name, func(t *testing.T) {
			h := plateHost(t, plate)
			req := PlateRequest{OutcomeID: "OUT_7", Plate: plate, Preserves: []string{"P1", "P2"}}
			c.change(h, &req)
			_, err := PromotePlate(client.New(h), req)
			if err == nil || !strings.Contains(err.Error(), c.want) {
				t.Fatalf("error %v (expected %q)", err, c.want)
			}
			if slices.Contains(h.Log, wire.MethodTransactionAbort) != c.abort || slices.Contains(h.Log, wire.MethodTransactionEnd) {
				t.Fatalf("calls %v (expected abort=%v and no commit)", h.Log, c.abort)
			}
		})
	}
}
