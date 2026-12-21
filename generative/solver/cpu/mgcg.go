// SPDX-License-Identifier: Apache-2.0

package cpu

import (
	"fmt"
	"math"

	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/voxel"
)

// SolveConfig controls the matrix-free MGCG linear elasticity solver (#9, #10).
type SolveConfig struct {
	Tol         float64
	MaxIters    int
	MGLevels    int
	SmoothIters int
	Omega       float64
}

// DefaultSolveConfig returns balanced MGCG defaults (Tol=1e-7, 2-level MG on CPU).
//
//	cfg := cpu.DefaultSolveConfig()
func DefaultSolveConfig() SolveConfig {
	return SolveConfig{
		Tol:         1e-7,
		MaxIters:    400,
		MGLevels:    2,
		SmoothIters: 2,
		Omega:       0.48,
	}
}

// SolveStats reports MGCG iteration count and achieved relative residual.
type SolveStats struct {
	Iterations  int
	RelResidual float64
	Compliance  float64
}

// LevelOperator holds the matrix-free projected H8 stiffness operator, inverse
// diagonal smoother, and optional direct Cholesky coarse solver for one MG level (#9, #10).
type LevelOperator struct {
	Level      voxel.MGLevel
	K0         Stiffness24
	ModuliMPa  []float64
	Projectors []bc.Mat3
	InvDiag    []float64
	cholesky   *denseCholesky
}

type denseCholesky struct {
	n    int
	bw   int
	ld   int
	lMat []float64
}

// HasDirectCoarseSolve reports whether LevelOperator owns a factorized Cholesky coarse solver.
//
//	ok := op.HasDirectCoarseSolve()
func (op *LevelOperator) HasDirectCoarseSolve() bool {
	return op != nil && op.cholesky != nil
}

// SolveDirectCoarse solves A * x = rhs using the factorized float64 Cholesky coarse solver (#10).
//
//	op.SolveDirectCoarse(rhs, x)
func (op *LevelOperator) SolveDirectCoarse(rhs, x []float64) {
	if op != nil && op.cholesky != nil {
		op.cholesky.solve(rhs, x)
		op.applyProjectionsInPlace(x)
	}
}

// BuildHierarchyOperators constructs matrix-free projected stiffness operators across
// [1..maxLevels] geometric multigrid levels and factorizes the coarsest grid via
// direct Cholesky decomposition in float64 (#9, #10).
//
//	ops, err := cpu.BuildHierarchyOperators(grid, k0Base, elemModuliMPa, cset, 4)
func BuildHierarchyOperators(grid *voxel.BrickGrid, k0Fine Stiffness24, elemModuliMPa []float64, cset *bc.ConstraintSet, levels int) ([]*LevelOperator, error) {
	if grid == nil || cset == nil {
		return nil, fmt.Errorf("cpu: BuildHierarchyOperators got nil grid or constraints")
	}
	levels = min(max(levels, 1), voxel.MultigridLevels)
	ops := make([]*LevelOperator, levels)
	ops[0] = newFineLevelOperator(grid.Levels[0], k0Fine, elemModuliMPa, cset.Projectors)
	for l := 1; l < levels; l++ {
		ops[l] = restrictCoarseOperator(grid.Levels[l], ops[l-1])
	}
	coarsest := ops[levels-1]
	// Factorize direct banded Cholesky on the 8h coarse grid when non-trivial (>150 DOFs, <= 36000 DOFs).
	cDOFs := len(coarsest.Level.NodeCoords) * 3
	if cDOFs > 150 && cDOFs <= 36000 {
		coarsest.cholesky = buildCoarseCholesky(coarsest)
	}
	return ops, nil
}

func newFineLevelOperator(lvl voxel.MGLevel, k0 Stiffness24, moduli []float64, projs []bc.Mat3) *LevelOperator {
	op := &LevelOperator{Level: lvl, K0: k0, ModuliMPa: moduli, Projectors: projs}
	op.InvDiag = computeProjectedInvDiag(op)
	return op
}

func restrictCoarseOperator(coarseLvl voxel.MGLevel, fine *LevelOperator) *LevelOperator {
	var kCoarse Stiffness24
	for i := range kCoarse {
		kCoarse[i] = fine.K0[i] * 2.0 // K_coarse(2h) = 2 * K_fine(h)
	}
	cModuli := make([]float64, len(coarseLvl.ElemNodes))
	for ce, fineList := range coarseLvl.ElemFineSource {
		var sum float64
		for _, fe := range fineList {
			sum += fine.ModuliMPa[fe]
		}
		cModuli[ce] = sum / 8.0
	}
	cProjs := restrictNodeProjectors(coarseLvl, fine)
	op := &LevelOperator{Level: coarseLvl, K0: kCoarse, ModuliMPa: cModuli, Projectors: cProjs}
	op.InvDiag = computeProjectedInvDiag(op)
	return op
}

func restrictNodeProjectors(coarseLvl voxel.MGLevel, fine *LevelOperator) []bc.Mat3 {
	nCoarse := len(coarseLvl.NodeCoords)
	cProjs := make([]bc.Mat3, nCoarse)
	for i := range cProjs {
		cProjs[i] = bc.IdentityMat3
	}
	for fn, cids := range coarseLvl.FineToCoarse {
		fp := fine.Projectors[fn]
		if fp == bc.IdentityMat3 {
			continue
		}
		for c, cid := range cids {
			if cid >= 0 && coarseLvl.FineWeights[fn][c] >= 0.49 {
				cProjs[cid] = intersectMat3(cProjs[cid], fp)
			}
		}
	}
	return cProjs
}

func intersectMat3(a, b bc.Mat3) bc.Mat3 {
	prod := a
	for range 4 {
		prod = mul3(a, mul3(b, prod))
	}
	return bc.Mat3{
		prod[0], 0.5 * (prod[1] + prod[3]), 0.5 * (prod[2] + prod[6]),
		0.5 * (prod[1] + prod[3]), prod[4], 0.5 * (prod[5] + prod[7]),
		0.5 * (prod[2] + prod[6]), 0.5 * (prod[5] + prod[7]), prod[8],
	}
}

func mul3(a, b bc.Mat3) bc.Mat3 {
	var out bc.Mat3
	for r := range 3 {
		for c := range 3 {
			out[3*r+c] = a[3*r]*b[c] + a[3*r+1]*b[3+c] + a[3*r+2]*b[6+c]
		}
	}
	return out
}

// SolveElasticity solves (P K(E) P + (I - P)) u = P f using matrix-free MGCG in float64 (#9).
//
//	u, stats, err := cpu.SolveElasticity(grid, k0, elemModuli, cset, rhs, cpu.DefaultSolveConfig())
func SolveElasticity(grid *voxel.BrickGrid, k0 Stiffness24, elemModuliMPa []float64, cset *bc.ConstraintSet, rhs []float64, cfg SolveConfig) ([]float64, SolveStats, error) {
	ops, err := BuildHierarchyOperators(grid, k0, elemModuliMPa, cset, cfg.MGLevels)
	if err != nil {
		return nil, SolveStats{}, err
	}
	return runMGCG(ops, rhs, cfg)
}

type cgState struct {
	u, r, z, p, ap []float64
	rz             float64
}

func runMGCG(ops []*LevelOperator, rhs []float64, cfg SolveConfig) ([]float64, SolveStats, error) {
	fine := ops[0]
	nDOF := len(fine.Level.NodeCoords) * 3
	if len(rhs) != nDOF {
		return nil, SolveStats{}, fmt.Errorf("cpu: rhs length %d != active DOFs %d", len(rhs), nDOF)
	}
	r := append([]float64(nil), rhs...)
	fine.applyProjectionsInPlace(r)
	bNorm := math.Sqrt(dotF64(r, r))
	if bNorm <= 1e-30 {
		return make([]float64, nDOF), SolveStats{}, nil
	}
	z := make([]float64, nDOF)
	applyPreconditioner(ops, 0, r, z, cfg)
	st := &cgState{u: make([]float64, nDOF), r: r, z: z, p: append([]float64(nil), z...), ap: make([]float64, nDOF), rz: dotF64(r, z)}
	return cgLoop(ops, st, rhs, bNorm, cfg)
}

func cgLoop(ops []*LevelOperator, st *cgState, rhs []float64, bNorm float64, cfg SolveConfig) ([]float64, SolveStats, error) {
	tol, maxIt, rel := max(cfg.Tol, 1e-12), max(cfg.MaxIters, 1), 1.0
	for it := 1; it <= maxIt; it++ {
		var ok bool
		rel, ok = cgStep(ops, st, bNorm, tol, cfg)
		if !ok || rel <= tol {
			ops[0].applyProjectionsInPlace(st.u)
			return st.u, SolveStats{Iterations: it, RelResidual: rel, Compliance: dotF64(rhs, st.u)}, nil
		}
	}
	ops[0].applyProjectionsInPlace(st.u)
	return st.u, SolveStats{Iterations: maxIt, RelResidual: rel, Compliance: dotF64(rhs, st.u)}, nil
}

func cgStep(ops []*LevelOperator, st *cgState, bNorm, tol float64, cfg SolveConfig) (float64, bool) {
	ops[0].matVec(st.p, st.ap)
	pAp := dotF64(st.p, st.ap)
	if pAp <= 1e-35 || math.IsNaN(pAp) {
		return math.Sqrt(dotF64(st.r, st.r)) / bNorm, false
	}
	alpha := st.rz / pAp
	axpyF64(alpha, st.p, st.u)
	axpyF64(-alpha, st.ap, st.r)
	rel := math.Sqrt(dotF64(st.r, st.r)) / bNorm
	if rel > tol {
		updateSearchDirection(ops, st, cfg)
	}
	return rel, true
}

func updateSearchDirection(ops []*LevelOperator, st *cgState, cfg SolveConfig) {
	clearSlice(st.z)
	applyPreconditioner(ops, 0, st.r, st.z, cfg)
	rzNew := dotF64(st.r, st.z)
	if rzNew <= 0 {
		copy(st.p, st.r)
		st.rz = dotF64(st.r, st.r)
		return
	}
	xpayF64(st.z, rzNew/math.Max(st.rz, 1e-35), st.p)
	st.rz = rzNew
}
