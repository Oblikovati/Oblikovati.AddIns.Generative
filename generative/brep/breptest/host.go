// SPDX-License-Identifier: Apache-2.0

// Package breptest gives the tests of the promotion and the engine one common fake CAD host.
// No product code imports it.
package breptest

import (
	"encoding/json"
	"fmt"
	"maps"
	"testing"

	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/api/wire/featureargs"
)

// Host is a Part with bodies, transient B-rep handles, and transactions. It does no
// geometry: the volume of a Boolean is the sum or the difference of the operands.
type Host struct {
	t         testing.TB
	Bodies    []wire.BodyInfo
	Volumes   map[int]float64 // per body index
	Transient map[int]wire.BrepBodyStats
	last      int
	Log       []string
	Busy      map[string]int // calls that the host cancels, for each method
	Added     []wire.AddFeatureArgs

	BaseProperties string // schema properties of the base feature
	RefuseHandle   bool   // the host accepts no Boolean result as a base feature
	RefuseAll      bool
	NoBaseFeature  bool // the host has no base feature kind
	Sick           bool
	Cuts           bool // Obstacles cut into the organic solid
	Issues         []types.BrepDefinitionIssue
	OpenShell      bool

	Sketch Sketch
}

// NewHost returns a Part with one solid body of 1 cm³ for each key.
//
//	host := breptest.NewHost(t, "BOSS", "BOLT")
func NewHost(t testing.TB, keys ...string) *Host {
	h := &Host{t: t, Volumes: map[int]float64{}, Transient: map[int]wire.BrepBodyStats{}, BaseProperties: `"bodyHandle":{},"definition":{},"clientId":{}`}
	for i, k := range keys {
		h.Bodies = append(h.Bodies, wire.BodyInfo{Index: i, Key: k, Solid: true})
		h.Volumes[i] = 1
	}
	return h
}

// Decode parses a request or the arguments of a feature. A wrong shape fails the test.
//
//	args := breptest.Decode[featureargs.Extrude](t, host.Added[0].Args)
func Decode[T any](t testing.TB, raw []byte) T {
	t.Helper()
	var v T
	if err := json.Unmarshal(raw, &v); err != nil {
		t.Fatalf("decode %s: %v", raw, err)
	}
	return v
}

// Call implements client.Caller.
//
//	cli := client.New(host)
func (h *Host) Call(method string, req []byte) ([]byte, error) {
	h.Log = append(h.Log, method)
	if h.Busy[method] > 0 {
		h.Busy[method]--
		return nil, fmt.Errorf("method %q timed out: request was cancelled before execution", method)
	}
	answer, ok := h.handlers()[method]
	if !ok {
		return nil, fmt.Errorf("breptest: method %q is not expected", method)
	}
	out, err := answer(req)
	if err != nil {
		return nil, err
	}
	return json.Marshal(out)
}

// handler answers one method of the host.
type handler func(req []byte) (any, error)

// on makes a handler from a function with a typed request.
func on[T any](t testing.TB, answer func(T) (any, error)) handler {
	return func(req []byte) (any, error) { return answer(Decode[T](t, req)) }
}

func (h *Host) handlers() map[string]handler {
	all := h.Sketch.handlers(h.t)
	maps.Copy(all, h.brepHandlers())
	all[wire.MethodBodyList] = func([]byte) (any, error) { return wire.BodyListResult{Bodies: h.Bodies}, nil }
	all[wire.MethodFeaturesList] = func([]byte) (any, error) { return h.featureKinds(), nil }
	all[wire.MethodFeaturesAdd] = on(h.t, h.addFeature)
	all[wire.MethodTransactionBegin] = func([]byte) (any, error) { return wire.OKResult{OK: true}, nil }
	all[wire.MethodTransactionEnd] = func([]byte) (any, error) { return wire.UndoState{}, nil }
	all[wire.MethodTransactionAbort] = all[wire.MethodTransactionEnd]
	return all
}

func (h *Host) brepHandlers() map[string]handler {
	return map[string]handler{
		wire.MethodBrepCreateFromDefinition: on(h.t, h.create),
		wire.MethodBrepBoolean:              on(h.t, h.boolean),
		wire.MethodBrepCopy: on(h.t, func(a wire.BrepCopyArgs) (any, error) {
			return h.store(h.Transient[a.Source.Handle]), nil
		}),
		wire.MethodBrepDescribe: on(h.t, func(a wire.BrepHandleArgs) (any, error) {
			return wire.BrepHandleResult{Handle: a.Handle, Stats: h.Transient[a.Handle]}, nil
		}),
		wire.MethodBrepDelete: on(h.t, func(a wire.BrepHandleArgs) (any, error) {
			delete(h.Transient, a.Handle)
			return wire.OKResult{OK: true}, nil
		}),
	}
}

func (h *Host) featureKinds() wire.ListFeatureKindsResult {
	kinds := []wire.FeatureKindInfo{{Kind: featureargs.KindExtrude}}
	if !h.NoBaseFeature {
		schema := json.RawMessage(`{"properties":{` + h.BaseProperties + `}}`)
		kinds = append(kinds, wire.FeatureKindInfo{Kind: featureargs.KindNonParametricBaseFeature, Schema: schema})
	}
	return wire.ListFeatureKindsResult{Kinds: kinds}
}

func (h *Host) create(args wire.BrepCreateFromDefinitionArgs) (any, error) {
	if len(h.Issues) > 0 {
		return wire.BrepCreateFromDefinitionResult{Issues: h.Issues}, nil
	}
	made := h.store(wire.BrepBodyStats{Solid: !h.OpenShell, Faces: len(args.Definition.Faces), Volume: h.Volumes[-1]})
	return wire.BrepCreateFromDefinitionResult{Handle: made.Handle, Stats: made.Stats}, nil
}

func (h *Host) store(s wire.BrepBodyStats) wire.BrepHandleResult {
	h.last++
	h.Transient[h.last] = s
	return wire.BrepHandleResult{Handle: h.last, Stats: s}
}

func (h *Host) boolean(args wire.BrepBooleanArgs) (any, error) {
	s := h.Transient[args.BlankHandle]
	switch args.Operation {
	case types.BooleanUnion.String():
		s.Volume, s.Faces = s.Volume+h.Volumes[*args.Tool.BodyIndex], s.Faces+7
	case types.BooleanDifference.String():
		if h.Cuts {
			s.Volume, s.Faces = 0.9*s.Volume, s.Faces+1
		}
	}
	h.Transient[args.BlankHandle] = s
	return wire.BrepHandleResult{Handle: args.BlankHandle, Stats: s}, nil
}

func (h *Host) addFeature(args wire.AddFeatureArgs) (any, error) {
	if args.Kind == featureargs.KindNonParametricBaseFeature {
		base := Decode[featureargs.NonParametricBaseFeature](h.t, args.Args)
		if h.RefuseAll || h.RefuseHandle && base.BodyHandle != 0 {
			return nil, fmt.Errorf("transient body handle %d: expected a definition-backed body", base.BodyHandle)
		}
	}
	h.Added = append(h.Added, args)
	if args.Kind == featureargs.KindExtrude {
		h.Bodies = append(h.Bodies, wire.BodyInfo{Index: len(h.Bodies), Key: fmt.Sprintf("NEW%d", len(h.Bodies)), Solid: true})
	}
	return map[string]any{"feature": fmt.Sprintf("%s%d", args.Kind, len(h.Added)), "healthy": !h.Sick, "health": "test"}, nil
}
