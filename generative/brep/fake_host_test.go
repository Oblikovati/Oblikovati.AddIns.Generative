// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"encoding/json"
	"fmt"
	"testing"

	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/api/wire/featureargs"
)

// fakeHost is a Part with bodies, transient B-rep handles, and transactions. It does no
// geometry: the volume of a Boolean is the sum or the difference of the operands.
type fakeHost struct {
	t         *testing.T
	bodies    []wire.BodyInfo
	volumes   map[int]float64 // per body index
	transient map[int]wire.BrepBodyStats
	last      int
	log       []string
	busy      map[string]int // calls that the host cancels, for each method
	added     []wire.AddFeatureArgs

	baseProperties string // schema properties of the base feature
	refuseHandle   bool   // the host accepts no Boolean result as a base feature
	refuseAll      bool
	noBaseFeature  bool // the host has no base feature kind
	sick           bool
	cuts           bool // Obstacles cut into the organic solid
	issues         []types.BrepDefinitionIssue
	openShell      bool

	sketch fakeSketch
}

func newFakeHost(t *testing.T, keys ...string) *fakeHost {
	h := &fakeHost{t: t, volumes: map[int]float64{}, transient: map[int]wire.BrepBodyStats{}, baseProperties: `"bodyHandle":{},"definition":{},"clientId":{}`}
	for i, k := range keys {
		h.bodies = append(h.bodies, wire.BodyInfo{Index: i, Key: k, Solid: true})
		h.volumes[i] = 1
	}
	return h
}

func decode[T any](t *testing.T, raw []byte) T {
	t.Helper()
	var v T
	if err := json.Unmarshal(raw, &v); err != nil {
		t.Fatalf("decode %s: %v", raw, err)
	}
	return v
}

func (h *fakeHost) Call(method string, req []byte) ([]byte, error) {
	h.log = append(h.log, method)
	if h.busy[method] > 0 {
		h.busy[method]--
		return nil, fmt.Errorf("method %q timed out: request was cancelled before execution", method)
	}
	out, err := h.answer(method, req)
	if err != nil {
		return nil, err
	}
	return json.Marshal(out)
}

func (h *fakeHost) answer(method string, req []byte) (any, error) {
	switch method {
	case wire.MethodBodyList:
		return wire.BodyListResult{Bodies: h.bodies}, nil
	case wire.MethodFeaturesList:
		if h.noBaseFeature {
			return wire.ListFeatureKindsResult{Kinds: []wire.FeatureKindInfo{{Kind: "extrude"}}}, nil
		}
		schema := json.RawMessage(`{"properties":{` + h.baseProperties + `}}`)
		return wire.ListFeatureKindsResult{Kinds: []wire.FeatureKindInfo{{Kind: "extrude"}, {Kind: featureargs.KindNonParametricBaseFeature, Schema: schema}}}, nil
	case wire.MethodFeaturesAdd:
		return h.addFeature(decode[wire.AddFeatureArgs](h.t, req))
	case wire.MethodTransactionBegin:
		return wire.OKResult{OK: true}, nil
	case wire.MethodTransactionEnd, wire.MethodTransactionAbort:
		return wire.UndoState{}, nil
	}
	if out, ok := h.sketch.answer(h.t, method, req); ok {
		return out, h.sketch.err
	}
	return h.answerBrep(method, req)
}

func (h *fakeHost) answerBrep(method string, req []byte) (any, error) {
	switch method {
	case wire.MethodBrepCreateFromDefinition:
		if len(h.issues) > 0 {
			return wire.BrepCreateFromDefinitionResult{Issues: h.issues}, nil
		}
		def := decode[wire.BrepCreateFromDefinitionArgs](h.t, req).Definition
		return wire.BrepCreateFromDefinitionResult{Handle: h.store(wire.BrepBodyStats{Solid: !h.openShell, Faces: max(len(def.Faces), 1), Volume: h.volumes[-1]}), Stats: h.transient[h.last]}, nil
	case wire.MethodBrepCopy:
		from := decode[wire.BrepCopyArgs](h.t, req).Source
		return wire.BrepHandleResult{Handle: h.store(h.transient[from.Handle]), Stats: h.transient[h.last]}, nil
	case wire.MethodBrepBoolean:
		return h.boolean(decode[wire.BrepBooleanArgs](h.t, req))
	case wire.MethodBrepDescribe:
		handle := decode[wire.BrepHandleArgs](h.t, req).Handle
		return wire.BrepHandleResult{Handle: handle, Stats: h.transient[handle]}, nil
	case wire.MethodBrepDelete:
		delete(h.transient, decode[wire.BrepHandleArgs](h.t, req).Handle)
		return wire.OKResult{OK: true}, nil
	}
	return nil, fmt.Errorf("fakeHost: method %q is not expected", method)
}

func (h *fakeHost) store(s wire.BrepBodyStats) int {
	h.last++
	h.transient[h.last] = s
	return h.last
}

func (h *fakeHost) boolean(args wire.BrepBooleanArgs) (any, error) {
	s := h.transient[args.BlankHandle]
	switch args.Operation {
	case types.BooleanUnion.String():
		s.Volume, s.Faces = s.Volume+h.volumes[*args.Tool.BodyIndex], s.Faces+7
	case types.BooleanDifference.String():
		if h.cuts {
			s.Volume, s.Faces = 0.9*s.Volume, s.Faces+1
		}
	}
	h.transient[args.BlankHandle] = s
	return wire.BrepHandleResult{Handle: args.BlankHandle, Stats: s}, nil
}

func (h *fakeHost) addFeature(args wire.AddFeatureArgs) (any, error) {
	if args.Kind == featureargs.KindNonParametricBaseFeature {
		base := decode[featureargs.NonParametricBaseFeature](h.t, args.Args)
		if h.refuseAll || h.refuseHandle && base.BodyHandle != 0 {
			return nil, fmt.Errorf("transient body handle %d: expected a definition-backed body", base.BodyHandle)
		}
	}
	h.added = append(h.added, args)
	if args.Kind == featureargs.KindExtrude {
		h.bodies = append(h.bodies, wire.BodyInfo{Index: len(h.bodies), Key: fmt.Sprintf("NEW%d", len(h.bodies)), Solid: true})
	}
	return map[string]any{"feature": fmt.Sprintf("%s%d", args.Kind, len(h.added)), "healthy": !h.sick, "health": "test"}, nil
}
