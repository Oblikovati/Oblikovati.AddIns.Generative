// SPDX-License-Identifier: Apache-2.0

// Package cpu implements the deterministic float64 pure-Go (CGO_ENABLED=0)
// matrix-free H8 finite-element elasticity solver (with 2-level and 4-level
// geometric multigrid preconditioned conjugate gradient) and modified SIMP +
// 3D conic density filter + beta-Heaviside projection + Optimality Criteria
// topology optimization oracle (M2-F09 #9).
package cpu

import (
	"fmt"
	"math"
)

// Stiffness24 is an exact 24x24 symmetric element stiffness matrix in row-major order
// for a regular cubic H8 hexahedral element of side length PitchMM.
type Stiffness24 [24 * 24]float64

// Tensor6 is a 6x6 symmetric 3D constitutive Hooke elasticity matrix C (MPa)
// in engineering Voigt notation: [xx, yy, zz, xy, yz, zx].
type Tensor6 [6][6]float64

var gaussCoord = 1.0 / math.Sqrt(3.0)

var hexParentSigns = [8][3]float64{
	{-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1},
	{-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1},
}

// IsotropicTensor builds the 6x6 3D isotropic constitutive tensor C0(nu) for
// unit Young's modulus E0 = 1.0 and Poisson's ratio nu in (0, 0.5) (#9).
//
//	c0, err := cpu.IsotropicTensor(0.33)
func IsotropicTensor(nu float64) (Tensor6, error) {
	if nu <= -1.0 || nu >= 0.5 || math.IsNaN(nu) {
		return Tensor6{}, fmt.Errorf("cpu: invalid Poisson ratio nu=%v (expected -1 < nu < 0.5)", nu)
	}
	f := 1.0 / ((1.0 + nu) * (1.0 - 2.0*nu))
	diag := (1.0 - nu) * f
	off := nu * f
	shear := (1.0 - 2.0*nu) * 0.5 * f
	return Tensor6{
		{diag, off, off, 0, 0, 0},
		{off, diag, off, 0, 0, 0},
		{off, off, diag, 0, 0, 0},
		{0, 0, 0, shear, 0, 0},
		{0, 0, 0, 0, shear, 0},
		{0, 0, 0, 0, 0, shear},
	}, nil
}

// OrthotropicTensor builds the 6x6 3D orthotropic constitutive tensor C (MPa)
// for AnisotropicElastic materials from engineering constants (#9).
//
//	cMat, err := cpu.OrthotropicTensor([3]float64{130000, 10000, 10000}, [3]float64{0.3, 0.3, 0.3}, [3]float64{5000, 3800, 5000})
func OrthotropicTensor(eMPa, nu12_23_13, gMPa [3]float64) (Tensor6, error) {
	if eMPa[0] <= 0 || eMPa[1] <= 0 || eMPa[2] <= 0 || gMPa[0] <= 0 || gMPa[1] <= 0 || gMPa[2] <= 0 {
		return Tensor6{}, fmt.Errorf("cpu: non-positive orthotropic moduli E=%v G=%v (expected all > 0)", eMPa, gMPa)
	}
	s := [3][3]float64{
		{1.0 / eMPa[0], -nu12_23_13[0] / eMPa[0], -nu12_23_13[2] / eMPa[0]},
		{-nu12_23_13[0] / eMPa[0], 1.0 / eMPa[1], -nu12_23_13[1] / eMPa[1]},
		{-nu12_23_13[2] / eMPa[0], -nu12_23_13[1] / eMPa[1], 1.0 / eMPa[2]},
	}
	c3, err := invert3x3(s)
	if err != nil {
		return Tensor6{}, err
	}
	var out Tensor6
	for r := range 3 {
		for col := range 3 {
			out[r][col] = c3[r][col]
		}
	}
	out[3][3], out[4][4], out[5][5] = gMPa[0], gMPa[1], gMPa[2]
	return out, nil
}

// UnitHex8Stiffness integrates the exact 8-node trilinear H8 24x24 stiffness
// matrix K0(nu, pitchMM) over 2x2x2 Gauss quadrature for unit Young's modulus E=1 (#9).
// Because K_e scales linearly with pitchMM in 3D elasticity (B ~ 2/h, detJ = (h/2)^3),
// K(pitchMM) = pitchMM * K_unit_cube.
//
//	k0, err := cpu.UnitHex8Stiffness(0.33, 2.0)
func UnitHex8Stiffness(nu, pitchMM float64) (Stiffness24, error) {
	c0, err := IsotropicTensor(nu)
	if err != nil {
		return Stiffness24{}, err
	}
	return Hex8StiffnessFromTensor(c0, pitchMM)
}

// Hex8StiffnessFromTensor integrates the 24x24 H8 stiffness matrix K = int B^T C B dV
// using exact 2x2x2 Gauss quadrature for arbitrary constitutive Tensor6 C (#9).
//
//	ke, err := cpu.Hex8StiffnessFromTensor(cTensor, 2.0)
func Hex8StiffnessFromTensor(c Tensor6, pitchMM float64) (Stiffness24, error) {
	if pitchMM <= 0 || math.IsNaN(pitchMM) {
		return Stiffness24{}, fmt.Errorf("cpu: invalid element pitchMM=%v (expected > 0)", pitchMM)
	}
	var k Stiffness24
	gp := [2]float64{-gaussCoord, gaussCoord}
	// Jacobian J = diag(h/2, h/2, h/2): dN/dx = (2/h) dN/dxi, det(J) = (h/2)^3.
	// Thus (dN_a/dx_i)(dN_b/dx_j) det(J) = (2/h)^2 * (h/2)^3 = (h/2) * (dN_a/dxi)(dN_b/deta).
	scale := 0.5 * pitchMM
	for g := range 8 {
		gx, gy, gz := gp[g&1], gp[(g>>1)&1], gp[(g>>2)&1]
		accumulateGaussPoint(&k, c, gx, gy, gz, scale)
	}
	symmetrize24(&k)
	return k, nil
}

func accumulateGaussPoint(k *Stiffness24, c Tensor6, xi, eta, zeta, scale float64) {
	b := evalParentStrainMatrix(xi, eta, zeta)
	cb := mulConstitutiveStrain(c, &b)
	for ij := range 24 * 24 {
		i, j := ij/24, ij%24
		var s float64
		for r := range 6 {
			s += b[r][i] * cb[r][j]
		}
		k[ij] += scale * s
	}
}

func mulConstitutiveStrain(c Tensor6, b *[6][24]float64) [6][24]float64 {
	var cb [6][24]float64
	for rj := range 6 * 24 {
		r, j := rj/24, rj%24
		var s float64
		for m := range 6 {
			s += c[r][m] * b[m][j]
		}
		cb[r][j] = s
	}
	return cb
}

func evalParentStrainMatrix(xi, eta, zeta float64) [6][24]float64 {
	var b [6][24]float64
	for a, sgn := range hexParentSigns {
		dnx := 0.125 * sgn[0] * (1 + sgn[1]*eta) * (1 + sgn[2]*zeta)
		dny := 0.125 * (1 + sgn[0]*xi) * sgn[1] * (1 + sgn[2]*zeta)
		dnz := 0.125 * (1 + sgn[0]*xi) * (1 + sgn[1]*eta) * sgn[2]
		c := 3 * a
		b[0][c+0], b[1][c+1], b[2][c+2] = dnx, dny, dnz
		b[3][c+0], b[3][c+1] = dny, dnx
		b[4][c+1], b[4][c+2] = dnz, dny
		b[5][c+0], b[5][c+2] = dnz, dnx
	}
	return b
}

func symmetrize24(k *Stiffness24) {
	for i := range 24 {
		for j := i + 1; j < 24; j++ {
			avg := 0.5 * (k[24*i+j] + k[24*j+i])
			k[24*i+j], k[24*j+i] = avg, avg
		}
	}
}

// ElementStrainEnergy evaluates u_e^T K0 u_e for one H8 element given nodal displacement u.
//
//	ce := cpu.ElementStrainEnergy(&k0, corners, u)
func ElementStrainEnergy(k0 *Stiffness24, corners [8]int32, u []float64) float64 {
	var ue [24]float64
	for c, nid := range corners {
		base := 3 * int(nid)
		ue[3*c+0], ue[3*c+1], ue[3*c+2] = u[base], u[base+1], u[base+2]
	}
	var energy float64
	for i := range 24 {
		var row float64
		for j := range 24 {
			row += k0[24*i+j] * ue[j]
		}
		energy += ue[i] * row
	}
	return energy
}

func invert3x3(m [3][3]float64) ([3][3]float64, error) {
	m1 := m[0][0]
	m2 := m[0][0]*m[1][1] - m[0][1]*m[1][0]
	det := m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1]) -
		m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0]) +
		m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0])
	if m1 <= 1e-18 || m2 <= 1e-18 || det <= 1e-18 || math.IsNaN(det) {
		return [3][3]float64{}, fmt.Errorf("cpu: non-SPD orthotropic compliance tensor (minors m1=%e m2=%e det=%e; expected all > 1e-18)", m1, m2, det)
	}
	inv := 1.0 / det
	return [3][3]float64{
		{(m[1][1]*m[2][2] - m[1][2]*m[2][1]) * inv, (m[0][2]*m[2][1] - m[0][1]*m[2][2]) * inv, (m[0][1]*m[1][2] - m[0][2]*m[1][1]) * inv},
		{(m[1][2]*m[2][0] - m[1][0]*m[2][2]) * inv, (m[0][0]*m[2][2] - m[0][2]*m[2][0]) * inv, (m[0][2]*m[1][0] - m[0][0]*m[1][2]) * inv},
		{(m[1][0]*m[2][1] - m[1][1]*m[2][0]) * inv, (m[0][1]*m[2][0] - m[0][0]*m[2][1]) * inv, (m[0][0]*m[1][1] - m[0][1]*m[1][0]) * inv},
	}, nil
}
