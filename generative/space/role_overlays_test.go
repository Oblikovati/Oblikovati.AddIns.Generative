// SPDX-License-Identifier: Apache-2.0

package space_test

import (
	"encoding/json"
	"errors"
	"slices"
	"testing"

	"oblikovati.org/api/client"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/space"
)

// fakeOverlayHost records which overlays are drawn, and which source bodies are hidden.
type fakeOverlayHost struct {
	drawn, hidden []string
	failOn        string
}

func (f *fakeOverlayHost) Call(method string, req []byte) ([]byte, error) {
	if method == f.failOn {
		return nil, errors.New("simulated host error")
	}
	bodies := []wire.BodyInfo{{Key: "B1", Visible: true}, {Key: "B2"}, {Key: "OTHER", Visible: true}}
	switch method {
	case wire.MethodBodyList:
		return json.Marshal(wire.BodyListResult{Bodies: bodies})
	case wire.MethodBodySetVisible:
		var args wire.BodySetVisibleArgs
		if err := json.Unmarshal(req, &args); err != nil {
			return nil, err
		}
		f.hidden = append(f.hidden, bodies[args.BodyIndex].Key)
	case wire.MethodClientGraphicsSet:
		var args wire.SetClientGraphicsArgs
		if err := json.Unmarshal(req, &args); err != nil {
			return nil, err
		}
		f.drawn = append(f.drawn, args.ClientId)
	}
	return []byte(`{"ok":true}`), nil
}

func TestShowRoleOverlaysDrawsOnlyTheVisibleRoles(t *testing.T) {
	st := model.NewStudy("S1", "Overlays")
	_ = st.AssignBodyRole("B1", "Boss", model.RolePreserve)
	_ = st.AssignBodyRole("B2", "Bolt", model.RoleObstacle)
	host := &fakeOverlayHost{}
	if err := space.ShowRoleOverlays(client.New(host), st, map[model.BodyRole]bool{model.RolePreserve: true}); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(host.drawn, []string{"generative.role.B1"}) || !slices.Equal(host.hidden, []string{"B1"}) {
		t.Fatalf("drawn %v, hidden %v (expected the overlay of B1, and only B1 hidden)", host.drawn, host.hidden)
	}
}

func TestShowRoleOverlaysReportsHostErrors(t *testing.T) {
	st := model.NewStudy("S1", "Overlays")
	_ = st.AssignBodyRole("B1", "Boss", model.RolePreserve)
	visible := map[model.BodyRole]bool{model.RolePreserve: true}
	for _, method := range []string{wire.MethodBodyList, wire.MethodBodySetVisible, wire.MethodClientGraphicsSet} {
		if err := space.ShowRoleOverlays(client.New(&fakeOverlayHost{failOn: method}), st, visible); err == nil {
			t.Errorf("no error when %s fails", method)
		}
	}
	if err := space.ShowRoleOverlays(nil, st, visible); err == nil {
		t.Error("accepted a nil client")
	}
}
