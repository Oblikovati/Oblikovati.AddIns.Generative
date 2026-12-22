// SPDX-License-Identifier: Apache-2.0

package model

import (
	"fmt"
	"math"
	"slices"

	"oblikovati.org/api/types"
)

const (
	defaultOverhangDeg    = 45.0
	defaultToolDiameterMM = 6.0
	defaultDraftDeg       = 3.0
	axisAlignTol          = 1e-6 // tol: unit-vector component, dimensionless
)

// AllMethods lists the manufacturing methods in the order of the study inspector.
//
//	for _, m := range model.AllMethods() { ... }
func AllMethods() []ManufacturingMethod {
	return []ManufacturingMethod{MethodUnrestricted, MethodAdditive, MethodMilling, MethodTwoAxisCut, MethodDieCasting}
}

// Label returns the display name of a method.
//
//	name := model.MethodTwoAxisCut.Label() // "2-axis cutting"
func (m ManufacturingMethod) Label() string {
	switch m {
	case MethodUnrestricted:
		return "Unrestricted"
	case MethodAdditive:
		return "Additive"
	case MethodMilling:
		return "Milling"
	case MethodTwoAxisCut:
		return "2-axis cutting"
	case MethodDieCasting:
		return "Die casting"
	default:
		return string(m)
	}
}

// WithDefaults fills every parameter that the user left at zero.
//
//	spec = spec.WithDefaults()
func (s ManufacturingSpec) WithDefaults() ManufacturingSpec {
	if s.OverhangDeg <= 0 {
		s.OverhangDeg = defaultOverhangDeg
	}
	if s.ToolDiameterMM <= 0 {
		s.ToolDiameterMM = defaultToolDiameterMM
	}
	if s.DraftAngleDeg <= 0 {
		s.DraftAngleDeg = defaultDraftDeg
	}
	if s.MillingAxes == 0 {
		s.MillingAxes = 3
	}
	if len(s.SetupDirections) == 0 {
		s.SetupDirections = defaultDirections(s)
	}
	return s
}

// defaultDirections gives 3-axis milling all six principal setups; the other methods work
// along +Z.
func defaultDirections(s ManufacturingSpec) []types.UnitVector {
	up := types.UnitVector{Z: 1}
	if s.Method != MethodMilling || s.MillingAxes == 5 {
		return []types.UnitVector{up}
	}
	return []types.UnitVector{up, {Z: -1}, {X: 1}, {X: -1}, {Y: 1}, {Y: -1}}
}

// PrincipalAxis returns the axis (0..2) and sign of the first setup direction. The
// layer-based filters accept only directions along a principal axis.
//
//	axis, sign, err := spec.WithDefaults().PrincipalAxis()
func (s ManufacturingSpec) PrincipalAxis() (axis, sign int, err error) {
	if len(s.SetupDirections) == 0 {
		return 0, 0, fmt.Errorf("model: %s has no setup direction (expected >= 1; call WithDefaults)", s.Method)
	}
	d := s.SetupDirections[0]
	for a, v := range [3]float64{d.X, d.Y, d.Z} {
		if math.Abs(math.Abs(v)-1) < axisAlignTol {
			return a, int(math.Copysign(1, v)), nil
		}
	}
	return 0, 0, fmt.Errorf("model: %s setup direction (%g, %g, %g) (expected a principal axis)", s.Method, d.X, d.Y, d.Z)
}

// SetMethodEnabled enables or disables one method and creates its spec when needed.
//
//	err := study.SetMethodEnabled(model.MethodMilling, true)
func (st *Study) SetMethodEnabled(method ManufacturingMethod, enabled bool) error {
	if !slices.Contains(AllMethods(), method) {
		return fmt.Errorf("model: unknown manufacturing method %q (expected one of %v)", method, AllMethods())
	}
	for i := range st.Manufacturing {
		if st.Manufacturing[i].Method == method {
			st.Manufacturing[i].Enabled = enabled
			return nil
		}
	}
	st.Manufacturing = append(st.Manufacturing, ManufacturingSpec{Method: method, Enabled: enabled})
	return nil
}

// EnabledMethods returns the enabled specs with defaults, or Unrestricted when none is
// enabled, which is what Pre-Check announces.
//
//	specs := study.EnabledMethods()
func (st *Study) EnabledMethods() []ManufacturingSpec {
	var out []ManufacturingSpec
	for _, s := range st.Manufacturing {
		if s.Enabled {
			out = append(out, s.WithDefaults())
		}
	}
	if len(out) == 0 {
		out = append(out, ManufacturingSpec{Method: MethodUnrestricted, Enabled: true}.WithDefaults())
	}
	return out
}
