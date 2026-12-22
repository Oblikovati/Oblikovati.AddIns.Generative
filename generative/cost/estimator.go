// SPDX-License-Identifier: Apache-2.0

package cost

import (
	"fmt"
	"math"

	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/preview"
)

const (
	mm3PerCM3 = 1000.0
	mm2PerCM2 = 100.0
	mm3PerM3  = 1e9
)

// Item is one line of an estimate.
type Item struct {
	Label string  `json:"label"`
	USD   float64 `json:"usd"`
}

// Estimate is an itemized cost per part. The items make the model transparent: the user
// sees which driver makes one outcome more expensive than another.
type Estimate struct {
	Items    []Item  `json:"items"`
	TotalUSD float64 `json:"totalUsd"`
}

func newEstimate(items ...Item) Estimate {
	e := Estimate{Items: items}
	for _, it := range items {
		e.TotalUSD += it.USD
	}
	return e
}

// EstimatePart computes the cost per part for the manufacturing method of spec.
//
//	est, err := cost.EstimatePart(surface, spec, material, study.EffectiveCostRates())
func EstimatePart(mesh preview.Mesh, spec model.ManufacturingSpec, mat model.MaterialCandidate, rates model.CostRates) (Estimate, error) {
	if len(mesh.Indices) == 0 || rates.BatchQuantity < 1 {
		return Estimate{}, fmt.Errorf("cost: %d mesh indices and batch quantity %d (expected a mesh and quantity >= 1)", len(mesh.Indices), rates.BatchQuantity)
	}
	spec = spec.WithDefaults()
	axis, sign, err := costAxis(spec)
	if err != nil {
		return Estimate{}, err
	}
	return estimateShape(Measure(mesh, axis, sign, spec.OverhangDeg), axis, spec, mat, rates)
}

func estimateShape(shape Shape, axis int, spec model.ManufacturingSpec, mat model.MaterialCandidate, rates model.CostRates) (Estimate, error) {
	switch spec.Method {
	case model.MethodUnrestricted, model.MethodAdditive:
		return additive(shape, axis, mat, rates), nil
	case model.MethodMilling:
		return milling(shape, spec, mat, rates), nil
	case model.MethodTwoAxisCut:
		return cutting(shape, axis, mat, rates), nil
	case model.MethodDieCasting:
		return casting(shape, axis, spec.DraftAngleDeg, mat, rates), nil
	}
	return Estimate{}, fmt.Errorf("cost: no cost model for method %q (expected one of %v)", spec.Method, model.AllMethods())
}

// costAxis returns the build, cut, or die axis. The milling cost does not depend on one axis.
func costAxis(spec model.ManufacturingSpec) (axis, sign int, err error) {
	if spec.Method == model.MethodMilling {
		return 2, 1, nil
	}
	return spec.PrincipalAxis()
}

func materialUSD(volumeMM3 float64, mat model.MaterialCandidate) float64 {
	return volumeMM3 / mm3PerM3 * mat.DensityKgM3 * mat.CostPerKgUSD
}

func additive(s Shape, axis int, mat model.MaterialCandidate, r model.CostRates) Estimate {
	support := s.SupportMM3 * r.SupportDensity
	layers := math.Ceil(s.SizeMM[axis] / r.LayerMM)
	recoatHours := layers * r.SecondsPerLayer / 3600
	fuseHours := (s.VolumeMM3 + support) / mm3PerCM3 / r.BuildCM3PerHour
	return newEstimate(
		Item{"Powder", materialUSD(s.VolumeMM3, mat) * r.AdditivePowderFactor},
		Item{"Support powder", materialUSD(support, mat) * r.AdditivePowderFactor},
		Item{fmt.Sprintf("Recoating (%.0f layers)", layers), recoatHours * r.AdditiveUSDPerHour},
		Item{"Melting", fuseHours * r.AdditiveUSDPerHour},
	)
}

// milling scales the removal rate with the square of the tool diameter, because both the
// cut width and the permitted feed grow with the diameter.
func milling(s Shape, spec model.ManufacturingSpec, mat model.MaterialCandidate, r model.CostRates) Estimate {
	chips := max(s.StockMM3()-s.VolumeMM3, 0) / mm3PerCM3
	hours := chips / (r.ChipCM3PerMinMM2 * spec.ToolDiameterMM * spec.ToolDiameterMM) / 60
	rate, setups := r.MillingUSDPerHour, len(spec.SetupDirections)
	if spec.MillingAxes == 5 {
		rate, setups = rate*r.FiveAxisMultiplier, 1
	}
	return newEstimate(
		Item{"Stock block", materialUSD(s.StockMM3(), mat)},
		Item{"Chip removal", hours * rate},
		Item{fmt.Sprintf("Setups (%d)", setups), float64(setups) * r.SetupUSD},
	)
}

func cutting(s Shape, axis int, mat model.MaterialCandidate, r model.CostRates) Estimate {
	perimeter := s.WallMM2 / max(s.SizeMM[axis], 1e-9)
	return newEstimate(
		Item{"Sheet", materialUSD(s.StockMM3(), mat)},
		Item{fmt.Sprintf("Cutting (%.0f mm)", perimeter), s.WallMM2 / r.CutMM2PerMin / 60 * r.CuttingUSDPerHour},
	)
}

// casting spreads the die over the batch. The draft offset over the die depth measures how
// far the die walls lean, which adds machining depth.
func casting(s Shape, axis int, draftDeg float64, mat model.MaterialCandidate, r model.CostRates) Estimate {
	draftMM := s.SizeMM[axis] * math.Tan(draftDeg*math.Pi/180)
	die := r.DieBaseUSD + s.SurfaceMM2/mm2PerCM2*r.DieUSDPerCM2 + draftMM*r.DieUSDPerDraftMM
	return newEstimate(
		Item{fmt.Sprintf("Die share (1/%d)", r.BatchQuantity), die / float64(r.BatchQuantity)},
		Item{"Alloy", materialUSD(s.VolumeMM3, mat)},
		Item{"Shot", r.CastingShotUSD},
	)
}
