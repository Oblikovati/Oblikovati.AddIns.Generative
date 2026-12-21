// SPDX-License-Identifier: Apache-2.0

package cpu

import (
	"fmt"
	"math"

	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/voxel"
)

// SIMPConfig controls modified SIMP + conic filter + Heaviside continuation + OC (#9, #10).
type SIMPConfig struct {
	YoungsMPa      float64
	EminRatio      float64
	Poisson        float64
	Orthotropic    *model.OrthotropicProps
	Penalty        float64
	FilterRadiusMM float64
	TargetVolFrac  float64
	MaxSteps       int
	MoveLimit      float64
	BetaStart      float64
	BetaMax        float64
	BetaPeriod     int
	Eta            float64
	Solve          SolveConfig
}

// DefaultSIMPConfig returns standard modified-SIMP topology optimization parameters.
//
//	cfg := cpu.DefaultSIMPConfig(68900, 0.33, 0.35)
func DefaultSIMPConfig(youngsMPa, poisson, volFrac float64) SIMPConfig {
	return SIMPConfig{
		YoungsMPa:      youngsMPa,
		EminRatio:      1e-6,
		Poisson:        poisson,
		Penalty:        3.0,
		FilterRadiusMM: 3.0,
		TargetVolFrac:  volFrac,
		MaxSteps:       30,
		MoveLimit:      0.20,
		BetaStart:      1.0,
		BetaMax:        8.0,
		BetaPeriod:     10,
		Eta:            0.50,
		Solve:          DefaultSolveConfig(),
	}
}

// SIMPStepLog records objective compliance, volume fraction, and MGCG iterations at one step.
type SIMPStepLog struct {
	Step       int
	Compliance float64
	VolFrac    float64
	Beta       float64
	MaxChange  float64
	CGIterSum  int
}

// SIMPResult captures the converged physical densities, displacements, and history (#9).
type SIMPResult struct {
	DesignRho      []float64
	FilteredRho    []float64
	PhysicalRho    []float64
	Displacements  [][]float64
	History        []SIMPStepLog
	FrozenPreserve []bool
}

// FilterNeighbor is one deterministic conic-filter stencil entry (Index, normalized Weight).
type FilterNeighbor struct {
	Elem int32
	W    float64
}

// ConicFilter precomputes deterministic 3D conic density filter weights w_ij = max(0, r_min - dist_ij) (#9).
type ConicFilter struct {
	Rows    [][]FilterNeighbor
	RowSums []float64
}

// BuildConicFilter constructs the normalized 3D conic filter over active elements in grid (#9).
//
//	flt := cpu.BuildConicFilter(grid, 3.0)
func BuildConicFilter(grid *voxel.BrickGrid, rMinMM float64) *ConicFilter {
	nElem := grid.ActiveElementCount()
	centers := activeElementCenters(grid)
	rMin := max(rMinMM, grid.PitchMM*1.01)
	cell := rMin
	buckets := make(map[[3]int][]int32, nElem/8+1)
	for i, c := range centers {
		k := [3]int{int(math.Floor(c[0] / cell)), int(math.Floor(c[1] / cell)), int(math.Floor(c[2] / cell))}
		buckets[k] = append(buckets[k], int32(i))
	}
	rows := make([][]FilterNeighbor, nElem)
	sums := make([]float64, nElem)
	for i, ci := range centers {
		rows[i], sums[i] = gatherConicRow(ci, rMin, cell, centers, buckets)
	}
	return &ConicFilter{Rows: rows, RowSums: sums}
}

var neighborBucketOffsets = [27][3]int{
	{-1, -1, -1}, {0, -1, -1}, {1, -1, -1}, {-1, 0, -1}, {0, 0, -1}, {1, 0, -1}, {-1, 1, -1}, {0, 1, -1}, {1, 1, -1},
	{-1, -1, 0}, {0, -1, 0}, {1, -1, 0}, {-1, 0, 0}, {0, 0, 0}, {1, 0, 0}, {-1, 1, 0}, {0, 1, 0}, {1, 1, 0},
	{-1, -1, 1}, {0, -1, 1}, {1, -1, 1}, {-1, 0, 1}, {0, 0, 1}, {1, 0, 1}, {-1, 1, 1}, {0, 1, 1}, {1, 1, 1},
}

func gatherConicRow(ci [3]float64, rMin, cell float64, centers [][3]float64, buckets map[[3]int][]int32) ([]FilterNeighbor, float64) {
	bx, by, bz := int(math.Floor(ci[0]/cell)), int(math.Floor(ci[1]/cell)), int(math.Floor(ci[2]/cell))
	var row []FilterNeighbor
	var sum float64
	for _, d := range neighborBucketOffsets {
		row, sum = appendBucketConicNeighbors(row, sum, ci, rMin, centers, buckets[[3]int{bx + d[0], by + d[1], bz + d[2]}])
	}
	sortFilterRow(row)
	return row, sum
}

func appendBucketConicNeighbors(row []FilterNeighbor, sum float64, ci [3]float64, rMin float64, centers [][3]float64, ids []int32) ([]FilterNeighbor, float64) {
	for _, j := range ids {
		cj := centers[j]
		dist := math.Sqrt((ci[0]-cj[0])*(ci[0]-cj[0]) + (ci[1]-cj[1])*(ci[1]-cj[1]) + (ci[2]-cj[2])*(ci[2]-cj[2]))
		if w := rMin - dist; w > 0 {
			row = append(row, FilterNeighbor{Elem: j, W: w})
			sum += w
		}
	}
	return row, sum
}

func sortFilterRow(row []FilterNeighbor) {
	for i := 1; i < len(row); i++ {
		v := row[i]
		j := i - 1
		for j >= 0 && row[j].Elem > v.Elem {
			row[j+1] = row[j]
			j--
		}
		row[j+1] = v
	}
}

// Forward applies rho_hat_i = (sum_j w_ij rho_j) / (sum_j w_ij).
//
//	flt.Forward(rho, rhoHat)
func (f *ConicFilter) Forward(src, dst []float64) {
	for i, row := range f.Rows {
		var s float64
		for _, nb := range row {
			s += nb.W * src[nb.Elem]
		}
		dst[i] = s / f.RowSums[i]
	}
}

// Adjoint applies chain-rule filter transpose: out_j = sum_i (w_ij / sum_k w_ik) in_i.
// Since w_ij = w_ji, row j contains the exact symmetric neighbors i!
//
//	flt.Adjoint(dPhys, dRho)
func (f *ConicFilter) Adjoint(src, dst []float64) {
	for j, row := range f.Rows {
		var s float64
		for _, nb := range row {
			s += (nb.W / f.RowSums[nb.Elem]) * src[nb.Elem]
		}
		dst[j] = s
	}
}

// HeavisideProject applies the smooth threshold projection (Wang, Lazarov & Sigmund 2011)
// returning projected physical density rho_tilde and derivative d(rho_tilde)/d(rho_hat) (#9).
//
//	phys, deriv := cpu.HeavisideProject(0.4, 4.0, 0.5)
func HeavisideProject(rhoHat, beta, eta float64) (float64, float64) {
	thEta := math.Tanh(beta * eta)
	denom := thEta + math.Tanh(beta*(1.0-eta))
	arg := beta * (rhoHat - eta)
	th := math.Tanh(arg)
	sech2 := 1.0 - th*th
	return (thEta + th) / denom, (beta * sech2) / denom
}

// ModifiedSIMPModulus returns E(rho_tilde) = E_min + rho_tilde^p * (E0 - E_min) and dE/d(rho_tilde).
//
//	eMod, dEdRho := cpu.ModifiedSIMPModulus(0.5, 68900, 68900*1e-6, 3.0)
func ModifiedSIMPModulus(rhoTilde, e0, eMin, penalty float64) (float64, float64) {
	rp := math.Pow(max(rhoTilde, 0), penalty)
	drp := penalty * math.Pow(max(rhoTilde, 1e-12), penalty-1.0)
	return eMin + rp*(e0-eMin), drp * (e0 - eMin)
}

// ResolveUnitStiffness builds the 24x24 reference element stiffness matrix K0
// normalized by cfg.YoungsMPa for either isotropic or AnisotropicElastic
// orthotropic materials (#9, #10).
//
//	k0, err := cpu.ResolveUnitStiffness(cfg, grid.PitchMM)
func ResolveUnitStiffness(cfg SIMPConfig, pitchMM float64) (Stiffness24, error) {
	if cfg.Orthotropic == nil {
		return UnitHex8Stiffness(cfg.Poisson, pitchMM)
	}
	cMat, err := normalizedOrthotropicTensor(cfg.Orthotropic, cfg.YoungsMPa)
	if err != nil {
		return Stiffness24{}, err
	}
	return Hex8StiffnessFromTensor(cMat, pitchMM)
}

func normalizedOrthotropicTensor(ort *model.OrthotropicProps, refYoungs float64) (Tensor6, error) {
	cMat, err := OrthotropicTensor(
		[3]float64{ort.ExMPa, ort.EyMPa, ort.EzMPa},
		[3]float64{ort.NuXY, ort.NuYZ, ort.NuXZ},
		[3]float64{ort.GxyMPa, ort.GyzMPa, ort.GxzMPa},
	)
	if err != nil {
		return Tensor6{}, err
	}
	if refYoungs <= 0 {
		refYoungs = ort.ExMPa
	}
	scale := 1.0 / refYoungs
	for r := range 6 {
		for col := range 6 {
			cMat[r][col] *= scale
		}
	}
	return cMat, nil
}

// RunSIMP executes the deterministic multi-load-case modified-SIMP + conic filter +
// beta-Heaviside continuation + Optimality Criteria topology optimization loop (#9).
//
//	res, err := cpu.RunSIMP(grid, loadCases, cfg)
func RunSIMP(grid *voxel.BrickGrid, loadCases []*bc.AssembledLoadCase, cfg SIMPConfig) (*SIMPResult, error) {
	if grid == nil || len(loadCases) == 0 {
		return nil, fmt.Errorf("cpu: RunSIMP got grid=%v loadCases=%d (expected non-nil BrickGrid and >= 1 AssembledLoadCase)", grid != nil, len(loadCases))
	}
	if cfg.Orthotropic != nil && cfg.YoungsMPa <= 0 {
		cfg.YoungsMPa = cfg.Orthotropic.ExMPa
	}
	k0, err := ResolveUnitStiffness(cfg, grid.PitchMM)
	if err != nil {
		return nil, err
	}
	flt := BuildConicFilter(grid, cfg.FilterRadiusMM)
	return executeSIMPLoop(grid, k0, flt, loadCases, cfg)
}
