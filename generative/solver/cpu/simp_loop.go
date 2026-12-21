// SPDX-License-Identifier: Apache-2.0

package cpu

import (
	"math"

	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/voxel"
)

type simpBuffers struct {
	nElem   int
	frozen  []bool
	rho     []float64
	rhoHat  []float64
	rhoPhys []float64
	dPhys   []float64
	moduli  []float64
	dEdPhys []float64
	dc      []float64
	dv      []float64
	disps   [][]float64
}

func newSIMPBuffers(grid *voxel.BrickGrid, nCases int, initVol float64) *simpBuffers {
	frozen := ActivePreserveFlags(grid)
	n := len(frozen)
	b := &simpBuffers{
		nElem: n, frozen: frozen, rho: make([]float64, n), rhoHat: make([]float64, n),
		rhoPhys: make([]float64, n), dPhys: make([]float64, n), moduli: make([]float64, n),
		dEdPhys: make([]float64, n), dc: make([]float64, n), dv: make([]float64, n),
		disps: make([][]float64, nCases),
	}
	for i, isPres := range frozen {
		b.rho[i] = initVol
		if isPres {
			b.rho[i] = 1.0
		}
	}
	return b
}

func executeSIMPLoop(grid *voxel.BrickGrid, k0 Stiffness24, flt *ConicFilter, cases []*bc.AssembledLoadCase, cfg SIMPConfig) (*SIMPResult, error) {
	volTarget := min(max(cfg.TargetVolFrac, 0.02), 0.98)
	buf := newSIMPBuffers(grid, len(cases), volTarget)
	beta, betaMax, period := max(cfg.BetaStart, 1.0), max(cfg.BetaMax, max(cfg.BetaStart, 1.0)), max(cfg.BetaPeriod, 8)
	eMin, steps := cfg.YoungsMPa*max(cfg.EminRatio, 1e-9), max(cfg.MaxSteps, 1)
	history := make([]SIMPStepLog, 0, steps)

	for step := 1; step <= steps; step++ {
		beta = NextSIMPBeta(step, period, beta, betaMax)
		logEntry, err := runOneSIMPStep(step, grid, k0, flt, cases, buf, cfg, eMin, beta, volTarget)
		if err != nil {
			return nil, err
		}
		history = append(history, logEntry)
	}
	updateSIMPFields(buf, flt, cfg, eMin, beta)
	return &SIMPResult{
		DesignRho: buf.rho, FilteredRho: buf.rhoHat, PhysicalRho: buf.rhoPhys,
		Displacements: buf.disps, History: history, FrozenPreserve: buf.frozen,
	}, nil
}

// NextSIMPBeta advances the Heaviside threshold continuation steepness beta on step boundaries.
//
//	beta := cpu.NextSIMPBeta(step, 8, 1.0, 8.0)
func NextSIMPBeta(step, period int, beta, betaMax float64) float64 {
	if step > 1 && period > 0 && (step-1)%period == 0 && beta < betaMax {
		return min(beta*2.0, betaMax)
	}
	return beta
}

func runOneSIMPStep(step int, grid *voxel.BrickGrid, k0 Stiffness24, flt *ConicFilter, cases []*bc.AssembledLoadCase, buf *simpBuffers, cfg SIMPConfig, eMin, beta, volTarget float64) (SIMPStepLog, error) {
	updateSIMPFields(buf, flt, cfg, eMin, beta)
	comp, cgIters, err := evaluateLoadCasesAndSensitivities(grid, k0, cases, buf, cfg.Solve)
	if err != nil {
		return SIMPStepLog{}, err
	}
	applyFilterChainRule(buf, flt)
	maxChg, volFrac := updateOptimalityCriteria(buf, flt, beta, cfg.Eta, volTarget, max(cfg.MoveLimit, 0.05))
	return SIMPStepLog{Step: step, Compliance: comp, VolFrac: volFrac, Beta: beta, MaxChange: maxChg, CGIterSum: cgIters}, nil
}

func updateSIMPFields(buf *simpBuffers, flt *ConicFilter, cfg SIMPConfig, eMin, beta float64) {
	flt.Forward(buf.rho, buf.rhoHat)
	for i := range buf.nElem {
		if buf.frozen[i] {
			buf.rhoPhys[i], buf.dPhys[i] = 1.0, 0.0
		} else {
			buf.rhoPhys[i], buf.dPhys[i] = HeavisideProject(buf.rhoHat[i], beta, cfg.Eta)
		}
		buf.moduli[i], buf.dEdPhys[i] = ModifiedSIMPModulus(buf.rhoPhys[i], cfg.YoungsMPa, eMin, cfg.Penalty)
	}
}

func evaluateLoadCasesAndSensitivities(grid *voxel.BrickGrid, k0 Stiffness24, cases []*bc.AssembledLoadCase, buf *simpBuffers, solveCfg SolveConfig) (float64, int, error) {
	clearSlice(buf.dc)
	var totalComp float64
	totalIters := 0
	elems := grid.Levels[0].ElemNodes

	for lcIdx, alc := range cases {
		rhs := alc.TotalForces(grid, buf.rhoPhys)
		u, stats, err := SolveElasticity(grid, k0, buf.moduli, alc.Constraints, rhs, solveCfg)
		if err != nil {
			return 0, 0, err
		}
		buf.disps[lcIdx] = u
		totalComp += stats.Compliance
		totalIters += stats.Iterations
		accumulateCaseSensitivity(buf, &k0, elems, u, alc.ElementGravityDerivative())
	}
	return totalComp, totalIters, nil
}

func accumulateCaseSensitivity(buf *simpBuffers, k0 *Stiffness24, elems [][8]int32, u []float64, dfGrav [3]float64) {
	hasGrav := dfGrav[0] != 0 || dfGrav[1] != 0 || dfGrav[2] != 0
	for eIdx, corners := range elems {
		sens := -buf.dEdPhys[eIdx] * ElementStrainEnergy(k0, corners, u)
		if hasGrav {
			sens += 2.0 * elemGravityWork(corners, u, dfGrav)
		}
		buf.dc[eIdx] += sens
	}
}

func elemGravityWork(corners [8]int32, u []float64, dfGrav [3]float64) float64 {
	var uDotDf float64
	for _, nid := range corners {
		b := 3 * int(nid)
		uDotDf += 0.125 * (u[b]*dfGrav[0] + u[b+1]*dfGrav[1] + u[b+2]*dfGrav[2])
	}
	return uDotDf
}

func applyFilterChainRule(buf *simpBuffers, flt *ConicFilter) {
	dCompHat := make([]float64, buf.nElem)
	dVolHat := make([]float64, buf.nElem)
	for i := range buf.nElem {
		dCompHat[i] = buf.dc[i] * buf.dPhys[i]
		dVolHat[i] = buf.dPhys[i]
	}
	flt.Adjoint(dCompHat, buf.dc)
	flt.Adjoint(dVolHat, buf.dv)
}

func updateOptimalityCriteria(buf *simpBuffers, flt *ConicFilter, beta, eta, targetVol, move float64) (float64, float64) {
	return BisectOCUpdate(buf.rho, buf.frozen, buf.dc, buf.dv, flt, beta, eta, targetVol, move)
}

// BisectOCUpdate updates design densities rho in-place via Optimality Criteria
// Lagrange-multiplier bisection enforcing projected volume fraction targetVol
// while keeping frozen Preserve elements pinned to 1.0 (#9, #10).
//
//	maxChange, volFrac := cpu.BisectOCUpdate(rho, frozen, dc, dv, filter, beta, 0.5, 0.35, 0.2)
func BisectOCUpdate(rho []float64, frozen []bool, dc, dv []float64, flt *ConicFilter, beta, eta, targetVol, move float64) (float64, float64) {
	maxChg, volFrac, _ := BisectOCUpdateWithFilter(rho, frozen, dc, dv, func(src, dst []float64) error {
		flt.Forward(src, dst)
		return nil
	}, beta, eta, targetVol, move)
	return maxChg, volFrac
}

// BisectOCUpdateWithFilter updates design densities rho in-place using a custom
// forward density filter callback (such as GPU matrix-free filter_3d.comp; #10).
//
//	maxChg, volFrac, err := cpu.BisectOCUpdateWithFilter(rho, frozen, dc, dv, forwardFn, beta, 0.5, 0.35, 0.2)
func BisectOCUpdateWithFilter(rho []float64, frozen []bool, dc, dv []float64, forward func(src, dst []float64) error, beta, eta, targetVol, move float64) (float64, float64, error) {
	cand, volFrac, err := bisectOCMultiplier(rho, frozen, dc, dv, forward, beta, eta, targetVol, move)
	if err != nil {
		return 0, 0, err
	}
	var maxChg float64
	for i, c := range cand {
		maxChg = max(maxChg, math.Abs(c-rho[i]))
		rho[i] = c
	}
	return maxChg, volFrac, nil
}

func bisectOCMultiplier(rho []float64, frozen []bool, dc, dv []float64, forward func(src, dst []float64) error, beta, eta, targetVol, move float64) ([]float64, float64, error) {
	lo, hi := 0.0, 1e9
	cand, hat := make([]float64, len(rho)), make([]float64, len(rho))
	var volFrac float64
	for range 45 {
		if hi-lo <= 1e-12*(lo+hi+1e-12) {
			break
		}
		lmid := 0.5 * (lo + hi)
		proposeOCDensities(rho, frozen, dc, dv, cand, lmid, move)
		if err := forward(cand, hat); err != nil {
			return nil, 0, err
		}
		volFrac = projectedVolumeFraction(hat, frozen, beta, eta)
		if volFrac > targetVol {
			lo = lmid
		} else {
			hi = lmid
		}
	}
	return cand, volFrac, nil
}

func proposeOCDensities(rho []float64, frozen []bool, dc, dv, cand []float64, lmid, move float64) {
	for i, old := range rho {
		if frozen[i] {
			cand[i] = 1.0
			continue
		}
		be := max(-dc[i], 1e-15) / max(lmid*max(dv[i], 1e-12), 1e-30)
		proposed := old * math.Sqrt(be)
		cand[i] = min(1.0, min(old+move, max(1e-3, max(old-move, proposed))))
	}
}

func projectedVolumeFraction(rhoHat []float64, frozen []bool, beta, eta float64) float64 {
	var sum float64
	for i, h := range rhoHat {
		if frozen[i] {
			sum += 1.0
		} else {
			p, _ := HeavisideProject(h, beta, eta)
			sum += p
		}
	}
	return sum / float64(max(len(rhoHat), 1))
}

func activeElementCenters(grid *voxel.BrickGrid) [][3]float64 {
	out := make([][3]float64, 0, grid.ActiveElementCount())
	grid.ForEachSolidVoxel(func(_, vx, vy, vz int, _ voxel.VoxelFlag) {
		out = append(out, grid.VoxelCenterMM(vx, vy, vz))
	})
	return out
}

// ActivePreserveFlags returns a boolean mask over active elements marking FlagPreserve voxels.
//
//	frozen := cpu.ActivePreserveFlags(grid)
func ActivePreserveFlags(grid *voxel.BrickGrid) []bool {
	out := make([]bool, 0, grid.ActiveElementCount())
	grid.ForEachSolidVoxel(func(_, _, _, _ int, f voxel.VoxelFlag) {
		out = append(out, f == voxel.FlagPreserve)
	})
	return out
}
