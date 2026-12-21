// SPDX-License-Identifier: Apache-2.0

// Package hostprobe verifies Oblikovati.API v0.171.0 host wire contract
// availability across B-Rep, ParallelEnvironment, DockableWindows, interaction,
// graphics, legend, task panel, modal dialog, and clipping-plane endpoints (#2).
package hostprobe

import (
	"fmt"

	"oblikovati.org/api"
	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/api/wire/featureargs"
	"oblikovati.org/generative/generative/meta"
)

const (
	// MinAPIMajor is the minimum required host API major version.
	MinAPIMajor = 0
	// MinAPIMinor is the minimum required host API minor version (v0.171.0).
	MinAPIMinor = 171
)

// ProbeResult captures the outcome of probing one v0.171.0 host wire endpoint.
type ProbeResult struct {
	Method string
	OK     bool
	Err    error
}

type probeHandles struct {
	blank int
	tool  int
}

type probeEntry struct {
	method string
	call   func(c *client.Client, h probeHandles) error
}

// CheckAPIVersion verifies that the linked oblikovati.org/api version meets
// or exceeds v0.171.0.
//
//	err := hostprobe.CheckAPIVersion(api.Major(), api.Minor())
func CheckAPIVersion(major, minor int) error {
	if major > MinAPIMajor || (major == MinAPIMajor && minor >= MinAPIMinor) {
		return nil
	}
	return fmt.Errorf("hostprobe: API v%d.%d is older than required v%d.%d", major, minor, MinAPIMajor, MinAPIMinor)
}

// ProbeAll exercises every v0.171.0 wire endpoint required by Generative Design
// using two distinct live-valid transient B-Rep handles and procedural lineage arguments.
//
//	results, err := hostprobe.ProbeAll(cli)
func ProbeAll(c *client.Client) ([]ProbeResult, error) {
	if err := CheckAPIVersion(api.Major(), api.Minor()); err != nil {
		return nil, err
	}
	if c == nil {
		return nil, fmt.Errorf("hostprobe: nil client (expected non-nil *client.Client)")
	}
	h, primRes := createProbePrimitives(c)
	defer releaseProbeHandles(c, h)
	results := append([]ProbeResult{primRes}, runEntries(c, h, allProbeEntries())...)
	return results, firstProbeErr(results)
}

func createProbePrimitives(c *client.Client) (probeHandles, ProbeResult) {
	b1, err := c.TransientBRep().CreatePrimitive(wire.CreatePrimitiveArgs{Kind: "block", Min: []float64{0, 0, 0}, Max: []float64{1, 1, 1}})
	if err != nil {
		return probeHandles{}, ProbeResult{Method: wire.MethodBrepCreatePrimitive, OK: false, Err: err}
	}
	b2, err := c.TransientBRep().CreatePrimitive(wire.CreatePrimitiveArgs{Kind: "block", Min: []float64{0.5, 0, 0}, Max: []float64{1.5, 1, 1}})
	return probeHandles{blank: b1.Handle, tool: b2.Handle}, ProbeResult{Method: wire.MethodBrepCreatePrimitive, OK: err == nil, Err: err}
}

func releaseProbeHandles(c *client.Client, h probeHandles) {
	if h.blank > 0 {
		_ = c.TransientBRep().Delete(h.blank)
	}
	if h.tool > 0 {
		_ = c.TransientBRep().Delete(h.tool)
	}
}

func runEntries(c *client.Client, h probeHandles, entries []probeEntry) []ProbeResult {
	results := make([]ProbeResult, 0, len(entries))
	for _, e := range entries {
		err := e.call(c, h)
		results = append(results, ProbeResult{Method: e.method, OK: err == nil, Err: err})
	}
	return results
}

func allProbeEntries() []probeEntry {
	out := append(brepQueryProbes(), brepAuthorProbes()...)
	out = append(out, uiWorkbenchProbes()...)
	return append(out, interactionAndViewProbes()...)
}

func brepQueryProbes() []probeEntry {
	return []probeEntry{
		{wire.MethodBrepToDefinition, func(c *client.Client, _ probeHandles) error {
			_, err := c.TransientBRep().ToDefinition(wire.BrepToDefinitionArgs{BodyIndex: 0})
			return err
		}},
		{wire.MethodBrepOffsetFaces, func(c *client.Client, h probeHandles) error {
			_, err := c.TransientBRep().OffsetFaces(wire.BrepOffsetFacesArgs{Source: wire.BrepBodyRef{Handle: h.blank}, FaceKeys: []string{"F1"}, Distance: 0.1})
			return err
		}},
		{wire.MethodBrepSectionWithPlane, func(c *client.Client, h probeHandles) error {
			_, err := c.TransientBRep().CreateIntersectionWithPlane(wire.BrepBodyRef{Handle: h.blank}, []float64{0, 0, 0.5}, []float64{0, 0, 1})
			return err
		}},
	}
}

func brepAuthorProbes() []probeEntry {
	return []probeEntry{
		{wire.MethodBrepBoolean, func(c *client.Client, h probeHandles) error {
			_, err := c.TransientBRep().DoBoolean(h.blank, wire.BrepBodyRef{Handle: h.tool}, types.BooleanUnion)
			return err
		}},
		{wire.MethodBrepStitch, func(c *client.Client, h probeHandles) error {
			_, err := c.TransientBRep().Stitch(wire.BrepStitchArgs{Sources: []wire.BrepBodyRef{{Handle: h.blank}}, Tolerance: 1e-4})
			return err
		}},
		{wire.MethodBrepSplitFaces, func(c *client.Client, h probeHandles) error {
			_, err := c.TransientBRep().SplitFaces(wire.BrepSplitFacesArgs{Target: wire.BrepBodyRef{Handle: h.blank}, ToolBodies: []wire.BrepBodyRef{{Handle: h.tool}}})
			return err
		}},
		{wire.MethodBrepCreateFromDefinition, func(c *client.Client, _ probeHandles) error {
			_, err := c.TransientBRep().CreateFromDefinition(types.BrepBodyDefinition{})
			return err
		}},
		{wire.MethodFeaturesAdd, probeNonParametricBase},
	}
}

func uiWorkbenchProbes() []probeEntry {
	return []probeEntry{
		{wire.MethodUIRegisterParallelEnvironment, func(c *client.Client, _ probeHandles) error {
			_, err := c.UI().RegisterParallelEnvironment(wire.EnvironmentSpec{ID: meta.EnvironmentID, DisplayName: "Generative Design"})
			return err
		}},
		{wire.MethodDockableWindowsSet, func(c *client.Client, _ probeHandles) error {
			_, err := c.DockableWindows().Set(wire.DockableWindowSpec{ID: "probe.dock", Title: "Probe", Dock: types.DockRight, Visible: false})
			return err
		}},
		{wire.MethodTaskPanelClose, func(c *client.Client, _ probeHandles) error { _, err := c.TaskPanels().Close("probe"); return err }},
		{wire.MethodDialogsCloseModal, func(c *client.Client, _ probeHandles) error { _, err := c.Dialogs().CloseModal("probe"); return err }},
	}
}

func interactionAndViewProbes() []probeEntry {
	return []probeEntry{
		{wire.MethodInteractionBeginPick, func(c *client.Client, _ probeHandles) error {
			_, err := c.Interaction().BeginPick(wire.BeginPickArgs{PickID: "probe"})
			return err
		}},
		{wire.MethodInteractionCancelPick, func(c *client.Client, _ probeHandles) error {
			_, err := c.Interaction().CancelPick("probe")
			return err
		}},
		{wire.MethodClientGraphicsList, func(c *client.Client, _ probeHandles) error { _, err := c.Graphics().List(); return err }},
		{wire.MethodClientGraphicsListLegends, func(c *client.Client, _ probeHandles) error { _, err := c.Graphics().Legends(); return err }},
		{wire.MethodViewGetClippingPlanes, func(c *client.Client, _ probeHandles) error { _, err := c.View().ClippingPlanes(); return err }},
		{wire.MethodViewSetClippingPlanes, func(c *client.Client, _ probeHandles) error {
			_, err := c.View().SetClippingPlanes(wire.SetClippingPlanesArgs{})
			return err
		}},
	}
}

func probeNonParametricBase(c *client.Client, h probeHandles) error {
	_, err := client.AddFeature(c.Features(), featureargs.NonParametricBaseFeature{
		BodyHandle:        uint64(max(h.blank, 1)),
		OutputType:        "solid",
		ClientID:          meta.AddInID,
		ClientFeatureID:   "probe.outcome.1",
		DrivingParameters: []string{"SafetyFactor"},
	})
	return err
}

func firstProbeErr(results []ProbeResult) error {
	for _, r := range results {
		if !r.OK {
			return fmt.Errorf("hostprobe: endpoint %q failed: %w", r.Method, r.Err)
		}
	}
	return nil
}
