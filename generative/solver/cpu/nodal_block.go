// SPDX-License-Identifier: Apache-2.0

package cpu

import (
	"fmt"
	"math"
)

// Nodal64 is an 8x8 symmetric scalar element matrix coupling H8 corner shape
// functions. The same matrix acts on each displacement axis, so the 24x24 element
// operator is Nodal64 (x) I3.
type Nodal64 [64]float64

const (
	// BasisMass selects the consistent mass matrix int N_a N_b dV.
	BasisMass = 0
	// BasisStress selects the first of six Voigt stress-stiffness matrices [xx, yy, zz, xy, yz, zx].
	BasisStress = 1
	// NodalBasisCount is the mass matrix plus six stress-stiffness matrices.
	NodalBasisCount = 7
)

// NodalBasis holds the mass matrix followed by the six stress-stiffness matrices of
// one H8 element. Mass and geometric stiffness share this form, so one operator (and
// one shader) serves both the modal and the buckling eigenproblem (#12).
type NodalBasis [NodalBasisCount]Nodal64

// NodalField assigns Stride coefficients per element to consecutive basis matrices
// starting at First: A_e = sum_k Coef[Stride*e+k] * basis[First+k].
type NodalField struct {
	First  int
	Stride int
	Coef   []float64
}

// BuildNodalBasis integrates the H8 mass and stress-stiffness matrices with exact
// 2x2x2 Gauss quadrature for element edge pitchMM (#12).
//
//	basis, err := cpu.BuildNodalBasis(2.0)
func BuildNodalBasis(pitchMM float64) (*NodalBasis, error) {
	if pitchMM <= 0 || math.IsNaN(pitchMM) {
		return nil, fmt.Errorf("cpu: invalid element pitchMM=%v (expected > 0)", pitchMM)
	}
	basis := &NodalBasis{}
	for ab := range 64 {
		basis[BasisMass][ab] = consistentMassEntry(ab/8, ab%8, pitchMM)
	}
	gp := [2]float64{-gaussCoord, gaussCoord}
	for g := range 8 {
		grads := parentShapeGradients(gp[g&1], gp[(g>>1)&1], gp[(g>>2)&1])
		accumulateStressBasis(basis, &grads, 0.5*pitchMM)
	}
	return basis, nil
}

// consistentMassEntry is the product of three 1D integrals (h/4)(1 + s_a s_b / 3).
func consistentMassEntry(a, b int, pitchMM float64) float64 {
	m := 1.0
	for d := range 3 {
		m *= 0.25 * pitchMM * (1 + hexParentSigns[a][d]*hexParentSigns[b][d]/3.0)
	}
	return m
}

func parentShapeGradients(xi, eta, zeta float64) [8][3]float64 {
	var grads [8][3]float64
	for a, s := range hexParentSigns {
		fx, fy, fz := 1+s[0]*xi, 1+s[1]*eta, 1+s[2]*zeta
		grads[a] = [3]float64{0.125 * s[0] * fy * fz, 0.125 * fx * s[1] * fz, 0.125 * fx * fy * s[2]}
	}
	return grads
}

func accumulateStressBasis(basis *NodalBasis, grads *[8][3]float64, scale float64) {
	shearAxes := [3][2]int{{0, 1}, {1, 2}, {2, 0}}
	for ab := range 64 {
		ga, gb := grads[ab/8], grads[ab%8]
		for d, ax := range shearAxes {
			basis[BasisStress+d][ab] += scale * ga[d] * gb[d]
			basis[BasisStress+3+d][ab] += scale * (ga[ax[0]]*gb[ax[1]] + ga[ax[1]]*gb[ax[0]])
		}
	}
}

// ApplyNodalField computes y = P A P x with A assembled from field over elems (#12).
//
//	cpu.ApplyNodalField(op, basis, field, x, y)
func ApplyNodalField(op *LevelOperator, basis *NodalBasis, field NodalField, x, y []float64) {
	px := append([]float64(nil), x...)
	op.applyProjectionsInPlace(px)
	clearSlice(y)
	for eIdx, corners := range op.Level.ElemNodes {
		if m, active := field.elementMatrix(basis, eIdx); active {
			scatterNodalMatrix(&m, corners, px, y)
		}
	}
	op.applyProjectionsInPlace(y)
}

func (f NodalField) elementMatrix(basis *NodalBasis, eIdx int) (Nodal64, bool) {
	var m Nodal64
	active := false
	for k := range f.Stride {
		c := f.Coef[f.Stride*eIdx+k]
		if c == 0 {
			continue
		}
		active = true
		for ab := range m {
			m[ab] += c * basis[f.First+k][ab]
		}
	}
	return m, active
}

func scatterNodalMatrix(m *Nodal64, corners [8]int32, x, y []float64) {
	for a, na := range corners {
		var acc [3]float64
		for b, nb := range corners {
			w, j := m[8*a+b], 3*int(nb)
			acc[0], acc[1], acc[2] = acc[0]+w*x[j], acc[1]+w*x[j+1], acc[2]+w*x[j+2]
		}
		i := 3 * int(na)
		y[i], y[i+1], y[i+2] = y[i]+acc[0], y[i+1]+acc[1], y[i+2]+acc[2]
	}
}

// NodalQuadraticForm evaluates x_e^T (m (x) I3) x_e on one element (#12).
//
//	mu := cpu.NodalQuadraticForm(&basis[cpu.BasisMass], corners, mode)
func NodalQuadraticForm(m *Nodal64, corners [8]int32, x []float64) float64 {
	var sum float64
	for a, na := range corners {
		for b, nb := range corners {
			i, j := 3*int(na), 3*int(nb)
			sum += m[8*a+b] * (x[i]*x[j] + x[i+1]*x[j+1] + x[i+2]*x[j+2])
		}
	}
	return sum
}

// EigenKernel applies the projected stiffness K, the nodal operator A, and one
// multigrid V-cycle (approximately K^-1) for an eigenvalue iteration. It keeps the
// multigrid hierarchy, so repeated applications do not rebuild it (#12).
type EigenKernel struct {
	ops   []*LevelOperator
	basis *NodalBasis
	field NodalField
	cfg   SolveConfig
}

// NewEigenKernel builds the float64 reference kernel (#12).
//
//	kernel, err := cpu.NewEigenKernel(ops, basis, field, cfg)
func NewEigenKernel(ops []*LevelOperator, basis *NodalBasis, field NodalField, cfg SolveConfig) (*EigenKernel, error) {
	if len(ops) == 0 || basis == nil {
		return nil, fmt.Errorf("cpu: NewEigenKernel got levels=%d basis=%v (expected >= 1 level and a basis)", len(ops), basis != nil)
	}
	want := len(ops[0].Level.ElemNodes) * field.Stride
	if field.Stride < 1 || field.First+field.Stride > NodalBasisCount || len(field.Coef) != want {
		return nil, fmt.Errorf("cpu: NodalField first=%d stride=%d len=%d (expected len %d within %d basis matrices)", field.First, field.Stride, len(field.Coef), want, NodalBasisCount)
	}
	return &EigenKernel{ops: ops, basis: basis, field: field, cfg: cfg}, nil
}

// Dim returns the number of displacement DOFs.
//
//	n := kernel.Dim()
func (k *EigenKernel) Dim() int { return 3 * len(k.ops[0].Level.NodeCoords) }

// Project removes constrained displacement components from v in place.
//
//	kernel.Project(v)
func (k *EigenKernel) Project(v []float64) { k.ops[0].applyProjectionsInPlace(v) }

// ApplyStiffness computes y = K x.
//
//	err := kernel.ApplyStiffness(x, y)
func (k *EigenKernel) ApplyStiffness(x, y []float64) error {
	k.ops[0].matVec(x, y)
	return nil
}

// ApplyNodal computes y = A x.
//
//	err := kernel.ApplyNodal(x, y)
func (k *EigenKernel) ApplyNodal(x, y []float64) error {
	ApplyNodalField(k.ops[0], k.basis, k.field, x, y)
	return nil
}

// Precondition computes z = V(r), one multigrid V-cycle.
//
//	err := kernel.Precondition(r, z)
func (k *EigenKernel) Precondition(r, z []float64) error {
	clearSlice(z)
	applyPreconditioner(k.ops, 0, r, z, k.cfg)
	return nil
}

// Close releases nothing on the CPU; the GPU kernel frees its buffers here.
//
//	err := kernel.Close()
func (k *EigenKernel) Close() error { return nil }
