// SPDX-License-Identifier: Apache-2.0

// Package hostprobe verifies Oblikovati.API v0.171.0 host wire contract
// availability across B-Rep, interaction, graphics, legend, task panel,
// modal dialog, and clipping-plane endpoints (Issue #2).
package hostprobe

import (
	"fmt"

	"oblikovati.org/api"
	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/api/wire/featureargs"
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

type probeEntry struct {
	method string
	call   func(c *client.Client) error
}

// CheckAPIVersion verifies that the linked oblikovati.org/api version meets
// or exceeds v0.171.0.
//
//	err := hostprobe.CheckAPIVersion(api.Major(), api.Minor())
func CheckAPIVersion(major, minor int) error {
	if major > MinAPIMajor || (major == MinAPIMajor && minor >= MinAPIMinor) {
		return nil
	}
	return fmt.Errorf(
		"hostprobe: API v%d.%d is older than required v%d.%d",
		major, minor, MinAPIMajor, MinAPIMinor,
	)
}

// ProbeAll exercises every v0.171.0 wire endpoint required by Generative Design
// against the provided host client and returns per-endpoint probe results.
//
//	results, err := hostprobe.ProbeAll(cli)
func ProbeAll(c *client.Client) ([]ProbeResult, error) {
	if err := CheckAPIVersion(api.Major(), api.Minor()); err != nil {
		return nil, err
	}
	if c == nil {
		return nil, fmt.Errorf("hostprobe: nil client (expected non-nil *client.Client)")
	}
	entries := append(brepQueryProbes(), append(brepAuthorProbes(), uiProbeEntries()...)...)
	results := make([]ProbeResult, 0, len(entries))
	for _, e := range entries {
		err := e.call(c)
		results = append(results, ProbeResult{Method: e.method, OK: err == nil, Err: err})
	}
	return results, firstProbeErr(results)
}

func brepQueryProbes() []probeEntry {
	return []probeEntry{
		{wire.MethodBrepToDefinition, func(c *client.Client) error {
			_, err := c.TransientBRep().ToDefinition(wire.BrepToDefinitionArgs{})
			return err
		}},
		{wire.MethodBrepOffsetFaces, func(c *client.Client) error {
			_, err := c.TransientBRep().OffsetFaces(wire.BrepOffsetFacesArgs{Distance: 1})
			return err
		}},
		{wire.MethodBrepSectionWithPlane, probeSectionWithPlane},
	}
}

func brepAuthorProbes() []probeEntry {
	return []probeEntry{
		{wire.MethodBrepStitch, func(c *client.Client) error {
			_, err := c.TransientBRep().Stitch(wire.BrepStitchArgs{Tolerance: 1e-4})
			return err
		}},
		{wire.MethodBrepSplitFaces, func(c *client.Client) error {
			_, err := c.TransientBRep().SplitFaces(wire.BrepSplitFacesArgs{})
			return err
		}},
		{wire.MethodBrepCreateFromDefinition, func(c *client.Client) error {
			_, err := c.TransientBRep().CreateFromDefinition(types.BrepBodyDefinition{})
			return err
		}},
		{wire.MethodFeaturesAdd, probeNonParametricBase},
	}
}

func uiProbeEntries() []probeEntry {
	return []probeEntry{
		{wire.MethodInteractionBeginPick, func(c *client.Client) error {
			_, err := c.Interaction().BeginPick(wire.BeginPickArgs{PickID: "probe"})
			return err
		}},
		{wire.MethodInteractionCancelPick, func(c *client.Client) error { _, err := c.Interaction().CancelPick("probe"); return err }},
		{wire.MethodClientGraphicsList, func(c *client.Client) error { _, err := c.Graphics().List(); return err }},
		{wire.MethodClientGraphicsListLegends, func(c *client.Client) error { _, err := c.Graphics().Legends(); return err }},
		{wire.MethodTaskPanelClose, func(c *client.Client) error { _, err := c.TaskPanels().Close("probe"); return err }},
		{wire.MethodDialogsCloseModal, func(c *client.Client) error { _, err := c.Dialogs().CloseModal("probe"); return err }},
		{wire.MethodViewGetClippingPlanes, func(c *client.Client) error { _, err := c.View().ClippingPlanes(); return err }},
	}
}

func probeSectionWithPlane(c *client.Client) error {
	_, err := c.TransientBRep().CreateIntersectionWithPlane(wire.BrepBodyRef{}, []float64{0, 0, 0}, []float64{0, 0, 1})
	return err
}

func probeNonParametricBase(c *client.Client) error {
	_, err := client.AddFeature(c.Features(), featureargs.NonParametricBaseFeature{OutputType: "solid"})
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
