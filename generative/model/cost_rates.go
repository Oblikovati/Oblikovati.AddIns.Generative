// SPDX-License-Identifier: Apache-2.0

package model

import (
	"fmt"
	"math"
)

// CostRates are the inputs of the relative manufacturing cost model (#18). The defaults
// are typical small-shop rates; only ratios between outcomes are meaningful.
type CostRates struct {
	BatchQuantity int `json:"batchQuantity"`

	AdditiveUSDPerHour   float64 `json:"additiveUsdPerHour"`
	AdditivePowderFactor float64 `json:"additivePowderFactor"` // powder price / bulk price
	LayerMM              float64 `json:"layerMm"`
	SecondsPerLayer      float64 `json:"secondsPerLayer"`
	BuildCM3PerHour      float64 `json:"buildCm3PerHour"`
	SupportDensity       float64 `json:"supportDensity"` // solid fraction of support structures

	MillingUSDPerHour  float64 `json:"millingUsdPerHour"`
	SetupUSD           float64 `json:"setupUsd"`
	FiveAxisMultiplier float64 `json:"fiveAxisMultiplier"`
	ChipCM3PerMinMM2   float64 `json:"chipCm3PerMinMm2"` // removal rate per mm^2 of tool diameter squared

	CuttingUSDPerHour float64 `json:"cuttingUsdPerHour"`
	CutMM2PerMin      float64 `json:"cutMm2PerMin"` // cut wall area per minute

	DieBaseUSD       float64 `json:"dieBaseUsd"`
	DieUSDPerCM2     float64 `json:"dieUsdPerCm2"`
	DieUSDPerDraftMM float64 `json:"dieUsdPerDraftMm"`
	CastingShotUSD   float64 `json:"castingShotUsd"`
}

// DefaultCostRates returns the rates that a study uses until the user changes them.
//
//	rates := model.DefaultCostRates()
func DefaultCostRates() CostRates {
	return CostRates{
		BatchQuantity:      100,
		AdditiveUSDPerHour: 60, AdditivePowderFactor: 8, LayerMM: 0.04, SecondsPerLayer: 9, BuildCM3PerHour: 25, SupportDensity: 0.25,
		MillingUSDPerHour: 75, SetupUSD: 30, FiveAxisMultiplier: 1.6, ChipCM3PerMinMM2: 0.4,
		CuttingUSDPerHour: 90, CutMM2PerMin: 4000,
		DieBaseUSD: 6000, DieUSDPerCM2: 35, DieUSDPerDraftMM: 60, CastingShotUSD: 1.5,
	}
}

// EffectiveCostRates returns the rates of the study or the defaults.
//
//	rates := study.EffectiveCostRates()
func (st *Study) EffectiveCostRates() CostRates {
	if st.CostRates == nil {
		return DefaultCostRates()
	}
	return *st.CostRates
}

// SetBatchQuantity changes the quantity that shares the die cost.
//
//	err := study.SetBatchQuantity(500)
func (st *Study) SetBatchQuantity(quantity float64) error {
	if quantity < 1 || quantity != math.Trunc(quantity) {
		return fmt.Errorf("model: batch quantity %g (expected a whole number >= 1)", quantity)
	}
	rates := st.EffectiveCostRates()
	rates.BatchQuantity = int(quantity)
	st.CostRates = &rates
	return nil
}
