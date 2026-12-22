// SPDX-License-Identifier: Apache-2.0

package opt

import (
	"fmt"
	"math"

	"oblikovati.org/generative/generative/solver/cpu"
)

// StressMatrix144 stores the row-major 6x24 centroid stress-displacement matrix
// S0 = C0 * B(0,0,0) (MPa/mm) mapping 24 element nodal displacements to Voigt stress (#11).
type StressMatrix144 [144]float64

var hexCentroidSigns = [8][3]float64{
	{-1, -1, -1}, {+1, -1, -1}, {+1, +1, -1}, {-1, +1, -1},
	{-1, -1, +1}, {+1, -1, +1}, {+1, +1, +1}, {-1, +1, +1},
}

// BuildCentroidStressMatrix evaluates S0 = C0 * B(0,0,0) for solid constitutive
// tensor cMat (MPa) and voxel pitchMM (#11).
//
//	s0, err := opt.BuildCentroidStressMatrix(cTensor, 2.0)
func BuildCentroidStressMatrix(cMat cpu.Tensor6, pitchMM float64) (StressMatrix144, error) {
	if pitchMM <= 0 || math.IsNaN(pitchMM) {
		return StressMatrix144{}, fmt.Errorf("opt: invalid pitchMM=%v (expected > 0)", pitchMM)
	}
	b0 := centroidStrainMatrix(pitchMM)
	var s0 StressMatrix144
	for rj := range 6 * 24 {
		r, j := rj/24, rj%24
		var acc float64
		for m := range 6 {
			acc += cMat[r][m] * b0[m][j]
		}
		s0[rj] = acc
	}
	return s0, nil
}

func centroidStrainMatrix(pitchMM float64) [6][24]float64 {
	var b [6][24]float64
	// At (xi, eta, zeta) = (0,0,0): dN_a/dx_i = (2/h) * (1/8) * sgn_{a,i} = sgn_{a,i} / (4*h).
	inv4h := 0.25 / pitchMM
	for a, sgn := range hexCentroidSigns {
		dx, dy, dz := inv4h*sgn[0], inv4h*sgn[1], inv4h*sgn[2]
		col := 3 * a
		b[0][col+0], b[1][col+1], b[2][col+2] = dx, dy, dz
		b[3][col+0], b[3][col+1] = dy, dx
		b[4][col+1], b[4][col+2] = dz, dy
		b[5][col+0], b[5][col+2] = dz, dx
	}
	return b
}

// ResolveSolidConstitutiveTensor builds the unpenalized solid constitutive tensor C0 (MPa)
// for isotropic or AnisotropicElastic materials (#11, #12).
//
//	c0, err := opt.ResolveSolidConstitutiveTensor(cfg)
func ResolveSolidConstitutiveTensor(cfg cpu.SIMPConfig) (cpu.Tensor6, error) {
	if cfg.Orthotropic != nil {
		ort := cfg.Orthotropic
		return cpu.OrthotropicTensor(
			[3]float64{ort.ExMPa, ort.EyMPa, ort.EzMPa},
			[3]float64{ort.NuXY, ort.NuYZ, ort.NuXZ},
			[3]float64{ort.GxyMPa, ort.GyzMPa, ort.GxzMPa},
		)
	}
	cUnit, err := cpu.IsotropicTensor(cfg.Poisson)
	if err != nil {
		return cpu.Tensor6{}, err
	}
	for rc := range 36 {
		cUnit[rc/6][rc%6] *= cfg.YoungsMPa
	}
	return cUnit, nil
}

// VonMisesAndGrad computes smoothed 3D von Mises stress sqrt(sig^T V sig + eps^2)
// and V * sig from a 6-component Voigt stress vector [sxx, syy, szz, txy, tyz, txz] (#11).
//
//	vm, vSig := opt.VonMisesAndGrad(voigt, 1e-6)
func VonMisesAndGrad(sig [6]float64, epsMPa float64) (float64, [6]float64) {
	vSig := [6]float64{
		sig[0] - 0.5*sig[1] - 0.5*sig[2],
		-0.5*sig[0] + sig[1] - 0.5*sig[2],
		-0.5*sig[0] - 0.5*sig[1] + sig[2],
		3.0 * sig[3],
		3.0 * sig[4],
		3.0 * sig[5],
	}
	var vmSq float64
	for k := range 6 {
		vmSq += sig[k] * vSig[k]
	}
	vm := math.Sqrt(max(vmSq, 0) + epsMPa*epsMPa)
	return vm, vSig
}

// PNormStressEval holds relaxed element von Mises stresses, global p-norm stress,
// true peak stress, and the nodal adjoint RHS -d(sigma_PN)/du (#11).
type PNormStressEval struct {
	ElemStressMPa []float64
	MaxStressMPa  float64
	PNormMPa      float64
	AdjointRHS    []float64
	PartialDRho   []float64
}

// EvalPNormStressCPU evaluates relaxed centroid von Mises stresses
// sigma_hat_e = sqrt(rho_tilde_e) * sigma_vM(u_e), their mean p-norm aggregation,
// and the nodal adjoint RHS -d(sigma_PN)/du in float64 (#11).
//
//	stEval := opt.EvalPNormStressCPU(elems, s0, rhoPhys, u, 8.0, 1e-6)
func EvalPNormStressCPU(elems [][8]int32, nDOF int, s0 StressMatrix144, rhoPhys, u []float64, pExp, epsMPa float64) PNormStressEval {
	nElem := len(elems)
	elemSig := make([]float64, nElem)
	vmRaw := make([]float64, nElem)
	voigts := make([][6]float64, nElem)
	var maxSig float64
	for eIdx, corners := range elems {
		sig := ElementVoigtStress(&s0, corners, u)
		vm, _ := VonMisesAndGrad(sig, epsMPa)
		rt := max(rhoPhys[eIdx], 1e-9)
		hat := math.Sqrt(rt) * vm
		voigts[eIdx], vmRaw[eIdx], elemSig[eIdx] = sig, vm, hat
		maxSig = max(maxSig, hat)
	}
	pNorm := computeNormalizedMeanPNorm(elemSig, maxSig, pExp)
	adjRhs, dRho := assembleStressAdjointRHS(elems, nDOF, &s0, rhoPhys, elemSig, vmRaw, voigts, pNorm, pExp, epsMPa)
	return PNormStressEval{ElemStressMPa: elemSig, MaxStressMPa: maxSig, PNormMPa: pNorm, AdjointRHS: adjRhs, PartialDRho: dRho}
}

// ElementVoigtStress evaluates the solid-material centroid stress S0 u_e in Voigt order
// [xx, yy, zz, xy, yz, zx] (#11, #12).
//
//	sig := opt.ElementVoigtStress(&s0, corners, u)
func ElementVoigtStress(s0 *StressMatrix144, corners [8]int32, u []float64) [6]float64 {
	var ue [24]float64
	for c, nid := range corners {
		b := 3 * int(nid)
		ue[3*c], ue[3*c+1], ue[3*c+2] = u[b], u[b+1], u[b+2]
	}
	var sig [6]float64
	for r := range 6 {
		var acc float64
		for j := range 24 {
			acc += s0[24*r+j] * ue[j]
		}
		sig[r] = acc
	}
	return sig
}

func computeNormalizedMeanPNorm(vals []float64, maxVal, pExp float64) float64 {
	if len(vals) == 0 || maxVal <= 1e-30 {
		return 0
	}
	var sum float64
	for _, v := range vals {
		sum += math.Pow(v/maxVal, pExp)
	}
	return maxVal * math.Pow(sum/float64(len(vals)), 1.0/pExp)
}

func assembleStressAdjointRHS(elems [][8]int32, nDOF int, s0 *StressMatrix144, rhoPhys, elemSig, vmRaw []float64, voigts [][6]float64, pNorm, pExp, epsMPa float64) ([]float64, []float64) {
	nElem := len(elems)
	rhs := make([]float64, nDOF)
	dRho := make([]float64, nElem)
	if pNorm <= 1e-30 || nElem == 0 {
		return rhs, dRho
	}
	invN := 1.0 / float64(nElem)
	for eIdx, corners := range elems {
		rt := max(rhoPhys[eIdx], 1e-9)
		we := invN * math.Pow(elemSig[eIdx]/pNorm, pExp-1.0)
		dRho[eIdx] = 0.5 * we * vmRaw[eIdx] / math.Sqrt(rt)
		_, vSig := VonMisesAndGrad(voigts[eIdx], epsMPa)
		scale := -we * math.Sqrt(rt) / max(vmRaw[eIdx], 1e-30)
		ScatterStressTranspose(rhs, corners, s0, vSig, scale)
	}
	return rhs, dRho
}

// ScatterStressTranspose adds scale * S0^T vSig to the nodal vector rhs. It assembles
// the adjoint load of any function of the centroid stress (#11, #12).
//
//	opt.ScatterStressTranspose(rhs, corners, &s0, dJdSigma, 1.0)
func ScatterStressTranspose(rhs []float64, corners [8]int32, s0 *StressMatrix144, vSig [6]float64, scale float64) {
	for c, nid := range corners {
		b := 3 * int(nid)
		for d := range 3 {
			col := 3*c + d
			var acc float64
			for r := range 6 {
				acc += s0[24*r+col] * vSig[r]
			}
			rhs[b+d] += scale * acc
		}
	}
}

// CompleteAdjointSensitivity combines explicit partial dJ/d(rho_tilde_e) (may be nil)
// with the implicit FEA adjoint term lambda_e^T (dK_e/d(rho_tilde_e) u_e - df_e/d(rho_tilde_e)) (#11).
// Notice K(rho) u = f(rho) => du/drho = K^{-1}(df/drho - dK/drho u), so with K lambda = -dJ/du:
// dJ/drho = partial_J/drho + lambda^T (dK/drho u - df/drho).
//
//	totalSens := opt.CompleteAdjointSensitivity(elems, k0Base, u, lambda, dEdPhys, partialDRho, dfGrav)
func CompleteAdjointSensitivity(elems [][8]int32, k0 cpu.Stiffness24, u, lambda, dEdPhys, partialDRho []float64, dfGrav [3]float64) []float64 {
	out := make([]float64, len(elems))
	hasGrav := dfGrav[0] != 0 || dfGrav[1] != 0 || dfGrav[2] != 0
	for eIdx, corners := range elems {
		val := dEdPhys[eIdx] * ElementBilinearEnergy(&k0, corners, lambda, u)
		if partialDRho != nil {
			val += partialDRho[eIdx]
		}
		if hasGrav {
			val -= elementCornerWork(corners, lambda, dfGrav)
		}
		out[eIdx] = val
	}
	return out
}

// ElementBilinearEnergy evaluates lambda_e^T * K0 * u_e for one 8-node H8 element (#11, #12).
//
//	bilin := opt.ElementBilinearEnergy(&k0, corners, lambda, u)
func ElementBilinearEnergy(k0 *cpu.Stiffness24, corners [8]int32, lam, u []float64) float64 {
	var le, ue [24]float64
	for c, nid := range corners {
		b := 3 * int(nid)
		le[3*c], le[3*c+1], le[3*c+2] = lam[b], lam[b+1], lam[b+2]
		ue[3*c], ue[3*c+1], ue[3*c+2] = u[b], u[b+1], u[b+2]
	}
	var sum float64
	for i := range 24 {
		var row float64
		for j := range 24 {
			row += k0[24*i+j] * ue[j]
		}
		sum += le[i] * row
	}
	return sum
}

func elementCornerWork(corners [8]int32, vec []float64, force [3]float64) float64 {
	var acc float64
	for _, nid := range corners {
		b := 3 * int(nid)
		acc += 0.125 * (vec[b]*force[0] + vec[b+1]*force[1] + vec[b+2]*force[2])
	}
	return acc
}

// PNormDispEval holds global or target-face-local p-norm deflection and its adjoint RHS (#11).
type PNormDispEval struct {
	MaxDispMM  float64
	PNormMM    float64
	AdjointRHS []float64
}

// EvalPNormDisplacementCPU evaluates global (targetNodes == nil) or face-local
// p-norm deflection (mean_{i in Gamma} (||u_i||^2 + eps^2)^(p/2))^(1/p) and
// assembles its adjoint RHS -d(u_PN)/du (#11).
//
//	dEval := opt.EvalPNormDisplacementCPU(u, nil, 8.0, 1e-6)
func EvalPNormDisplacementCPU(u []float64, targetNodes []int32, pExp, epsMM float64) PNormDispEval {
	nNodes := len(u) / 3
	nodes := resolveDispTargetNodes(nNodes, targetNodes)
	if len(nodes) == 0 {
		return PNormDispEval{AdjointRHS: make([]float64, len(u))}
	}
	mags, maxRaw := measureNodalDisplacements(u, nodes, epsMM)
	pNorm := computeNormalizedMeanPNorm(mags, max(maxRaw, epsMM), pExp)
	rhs := assembleDispAdjointRHS(u, nodes, mags, pNorm, pExp)
	return PNormDispEval{MaxDispMM: maxRaw, PNormMM: pNorm, AdjointRHS: rhs}
}

func resolveDispTargetNodes(nNodes int, targetNodes []int32) []int32 {
	if len(targetNodes) > 0 {
		return targetNodes
	}
	all := make([]int32, nNodes)
	for i := range nNodes {
		all[i] = int32(i)
	}
	return all
}

func measureNodalDisplacements(u []float64, nodes []int32, epsMM float64) ([]float64, float64) {
	mags := make([]float64, len(nodes))
	var maxRaw float64
	for idx, nid := range nodes {
		b := 3 * int(nid)
		rawSq := u[b]*u[b] + u[b+1]*u[b+1] + u[b+2]*u[b+2]
		maxRaw = max(maxRaw, math.Sqrt(rawSq))
		mags[idx] = math.Sqrt(rawSq + epsMM*epsMM)
	}
	return mags, maxRaw
}

func assembleDispAdjointRHS(u []float64, nodes []int32, mags []float64, pNorm, pExp float64) []float64 {
	rhs := make([]float64, len(u))
	if pNorm <= 1e-30 {
		return rhs
	}
	invN := 1.0 / float64(len(nodes))
	for idx, nid := range nodes {
		b := 3 * int(nid)
		wi := invN * math.Pow(mags[idx]/pNorm, pExp-1.0) / max(mags[idx], 1e-30)
		rhs[b+0] -= wi * u[b+0]
		rhs[b+1] -= wi * u[b+1]
		rhs[b+2] -= wi * u[b+2]
	}
	return rhs
}
