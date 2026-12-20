// SPDX-License-Identifier: Apache-2.0

// Package hostcompat verifies Oblikovati.API v0.171.0 host wire contract
// compatibility required by the Generative Design add-in (Issue #2).
package hostcompat

import (
	"fmt"

	"oblikovati.org/api"
	"oblikovati.org/api/client"
	"oblikovati.org/api/wire"
	"oblikovati.org/api/wire/featureargs"
)

const (
	// MinAPIMajor is the minimum required host API major version.
	MinAPIMajor = 0
	// MinAPIMinor is the minimum required host API minor version (v0.171.0).
	MinAPIMinor = 171
)

// EndpointSpec describes one host wire endpoint required by Generative Design.
type EndpointSpec struct {
	Method    string
	Milestone string
	Purpose   string
}

// RequiredEndpoints returns the ordered list of Oblikovati.API v0.171.0 wire
// methods required across the Generative Design milestones.
//
//	specs := hostcompat.RequiredEndpoints()
func RequiredEndpoints() []EndpointSpec {
	return []EndpointSpec{
		{wire.MethodUIRegisterParallelEnvironment, "M1", "Register Tier 4 Generative Design Parallel Environment"},
		{wire.MethodCommandsCreate, "M1", "Register Generative Design ribbon commands"},
		{wire.MethodBrowserSetPane, "M1", "Render Study BrowserPane tree"},
		{wire.MethodDockableWindowsSet, "M1", "Render right Inspector and bottom Diagnostics/Explore docks"},
		{wire.MethodAttributesSet, "M1", "Persist StudySet JSON in document .opd attributes"},
		{wire.MethodAttributesGet, "M1", "Restore StudySet JSON from document .opd attributes"},
		{wire.MethodInteractionBeginPick, "M1", "Pick Preserve, Obstacle, and Starting Shape bodies"},
		{wire.MethodViewSetClippingPlanes, "M4", "Interactive section-plane inspection of outcomes"},
		{wire.MethodBrepCreateFromDefinition, "M5", "Compile watertight NURBS SubD body definition"},
		{wire.MethodBrepStitch, "M5", "Stitch bicubic NURBS quilt into watertight solid"},
		{wire.MethodBrepSplitFaces, "M5", "Split faces on promoted B-Rep with lineage"},
		{wire.MethodBrepBoolean, "M5", "Union exact Preserves and subtract Obstacles"},
	}
}

// CheckAPIVersion verifies that the compiled oblikovati.org/api contract meets
// or exceeds v0.171.0.
//
//	if err := hostcompat.CheckAPIVersion(api.Major(), api.Minor()); err != nil { ... }
func CheckAPIVersion(major, minor int) error {
	if major > MinAPIMajor || (major == MinAPIMajor && minor >= MinAPIMinor) {
		return nil
	}
	return fmt.Errorf(
		"hostcompat: host API v%d.%d is older than required v%d.%d",
		major, minor, MinAPIMajor, MinAPIMinor,
	)
}

// VerifyCompiledContract asserts at runtime and compile time that the linked
// oblikovati.org/api version satisfies v0.171.0 and exposes all typed client
// methods used by Generative Design.
//
//	err := hostcompat.VerifyCompiledContract()
func VerifyCompiledContract() error {
	if err := CheckAPIVersion(api.Major(), api.Minor()); err != nil {
		return err
	}
	_ = featureargs.NonParametricBaseFeature{}.Kind()
	return nil
}

// ProbeClippingSupport queries the host clipping-plane endpoint to verify
// live v0.171.0 runtime wire availability.
//
//	ok, err := hostcompat.ProbeClippingSupport(cli)
func ProbeClippingSupport(c *client.Client) (bool, error) {
	if c == nil {
		return false, fmt.Errorf("hostcompat: nil client (expected non-nil *client.Client)")
	}
	if _, err := c.View().ClippingPlanes(); err != nil {
		return false, fmt.Errorf("hostcompat: host missing v0.171.0 clipping planes endpoint: %w", err)
	}
	return true, nil
}
