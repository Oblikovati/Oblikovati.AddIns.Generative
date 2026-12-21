// SPDX-License-Identifier: Apache-2.0

package solver

import (
	"fmt"
	"math"
)

// EigenKernel supplies the operators of the pencil A x = theta K x, with K symmetric
// positive definite and Precondition approximating K^-1. The CPU and Vulkan kernels
// implement it, so one LOBPCG iteration drives both (#12).
type EigenKernel interface {
	Dim() int
	Project(v []float64)
	ApplyStiffness(x, y []float64) error
	ApplyNodal(x, y []float64) error
	Precondition(r, z []float64) error
	Close() error
}

// LOBPCGConfig controls the block eigenvalue iteration.
type LOBPCGConfig struct {
	Modes     int     // number of eigenpairs that must converge
	Guard     int     // extra block vectors that separate the wanted cluster
	MaxIters  int     // upper bound on block iterations
	Tol       float64 // relative residual ||A x - theta K x|| / (||A x|| + |theta| ||K x||)
	AcceptTol float64 // residual above which a stagnated iteration is an error
	RankTol   float64 // Gram eigenvalue ratio below which a search direction is dropped
	WarmStart [][]float64
}

// DefaultLOBPCGConfig returns settings for 4 tracked modes with 2 guard vectors (#12).
//
//	cfg := solver.DefaultLOBPCGConfig()
func DefaultLOBPCGConfig() LOBPCGConfig {
	return LOBPCGConfig{Modes: 4, Guard: 2, MaxIters: 80, Tol: 1e-6, AcceptTol: 1e-3, RankTol: 1e-8}
}

// EigenResult holds ascending eigenvalues theta, K-orthonormal eigenvectors, and the
// complete block, which warm-starts the next optimization step.
type EigenResult struct {
	Values     []float64
	Vectors    [][]float64
	Block      [][]float64
	Iterations int
	Residual   float64
	Converged  bool
}

// vectorBlock keeps vectors with their K and A images so that Rayleigh-Ritz updates
// need no additional operator applications.
type vectorBlock struct{ x, kx, ax [][]float64 }

func (b *vectorBlock) appendAll(o vectorBlock) {
	b.x, b.kx, b.ax = append(b.x, o.x...), append(b.kx, o.kx...), append(b.ax, o.ax...)
}

// SolveLOBPCG finds the smallest eigenvalues of A x = theta K x with the locally
// optimal block preconditioned conjugate gradient method (Knyazev 2001). Modal
// analysis uses A = -M (theta = -1/omega^2) and buckling uses A = K_G
// (theta = -1/lambda): the wanted modes are then extreme eigenvalues of a pencil
// whose metric K is definite even when K_G is not (#12).
//
//	res, err := solver.SolveLOBPCG(kernel, solver.DefaultLOBPCGConfig())
func SolveLOBPCG(kernel EigenKernel, cfg LOBPCGConfig) (EigenResult, error) {
	block := min(cfg.Modes+cfg.Guard, kernel.Dim())
	if cfg.Modes < 1 || block < cfg.Modes {
		return EigenResult{}, fmt.Errorf("solver: LOBPCG modes=%d with %d DOFs (expected 1 <= modes <= DOFs)", cfg.Modes, kernel.Dim())
	}
	cur, err := initialBlock(kernel, cfg.WarmStart, block)
	if err != nil {
		return EigenResult{}, err
	}
	theta, coef := rayleighRitz(cur, block, cfg.RankTol)
	cur = combineBlock(cur, coef, 0)
	return iterateLOBPCG(kernel, cfg, cur, theta, block)
}

func iterateLOBPCG(kernel EigenKernel, cfg LOBPCGConfig, cur vectorBlock, theta []float64, block int) (EigenResult, error) {
	var dirs vectorBlock
	best := bestIterate{residual: math.Inf(1)}
	iterations := 0
	for iterations < max(cfg.MaxIters, 1) {
		iterations++
		w, worst, err := preconditionedResiduals(kernel, cur, theta, cfg.Modes)
		if err != nil {
			return EigenResult{}, err
		}
		if stalled := best.record(worst, theta, cur); stalled || worst <= cfg.Tol {
			break
		}
		theta, cur, dirs = advanceBlock(cur, w, dirs, block, cfg.RankTol)
	}
	return best.finish(cfg, iterations)
}

// bestIterate keeps the most accurate block. The K and A images are updated by linear
// combination, so after the residual reaches the rounding limit their accumulated
// error grows again; later iterates are then worse, not better.
type bestIterate struct {
	residual float64
	theta    []float64
	block    vectorBlock
	stalled  int
}

const maxStalledIterations = 4

func (b *bestIterate) record(residual float64, theta []float64, cur vectorBlock) bool {
	if residual < b.residual {
		b.residual, b.theta, b.block, b.stalled = residual, theta, cur, 0
		return false
	}
	b.stalled++
	return b.stalled >= maxStalledIterations
}

func (b *bestIterate) finish(cfg LOBPCGConfig, iterations int) (EigenResult, error) {
	if len(b.theta) < cfg.Modes {
		return EigenResult{}, fmt.Errorf("solver: LOBPCG kept %d independent vectors (expected >= %d modes)", len(b.theta), cfg.Modes)
	}
	if b.residual > max(cfg.Tol, cfg.AcceptTol) {
		return EigenResult{}, fmt.Errorf("solver: LOBPCG residual %.2e after %d iterations (expected <= %.2e)", b.residual, iterations, cfg.AcceptTol)
	}
	return EigenResult{
		Values: b.theta[:cfg.Modes], Vectors: b.block.x[:cfg.Modes], Block: b.block.x,
		Iterations: iterations, Residual: b.residual, Converged: b.residual <= cfg.Tol,
	}, nil
}

func advanceBlock(cur, w, dirs vectorBlock, block int, rankTol float64) ([]float64, vectorBlock, vectorBlock) {
	subspace := vectorBlock{}
	subspace.appendAll(cur)
	subspace.appendAll(w)
	subspace.appendAll(dirs)
	theta, coef := rayleighRitz(subspace, block, rankTol)
	return theta, combineBlock(subspace, coef, 0), combineBlock(subspace, coef, len(cur.x))
}

func initialBlock(kernel EigenKernel, warm [][]float64, block int) (vectorBlock, error) {
	n := kernel.Dim()
	var out vectorBlock
	for i := range block {
		v := make([]float64, n)
		if i < len(warm) && len(warm[i]) == n {
			copy(v, warm[i])
		} else if err := smoothedNoise(kernel, uint64(i+1), v); err != nil {
			return out, err
		}
		if err := appendWithImages(kernel, &out, v); err != nil {
			return out, err
		}
	}
	return out, nil
}

// smoothedNoise fills v with reproducible noise filtered by one V-cycle, which removes
// the high-frequency content that the low modes do not contain.
func smoothedNoise(kernel EigenKernel, seed uint64, v []float64) error {
	raw := make([]float64, len(v))
	state := seed * 0x9E3779B97F4A7C15
	for i := range raw {
		state ^= state << 13
		state ^= state >> 7
		state ^= state << 17
		raw[i] = float64(state>>11)/(1<<52) - 1
	}
	kernel.Project(raw)
	return kernel.Precondition(raw, v)
}

func appendWithImages(kernel EigenKernel, dst *vectorBlock, v []float64) error {
	kernel.Project(v)
	kv, av := make([]float64, len(v)), make([]float64, len(v))
	if err := kernel.ApplyStiffness(v, kv); err != nil {
		return err
	}
	energy := dotProduct(v, kv)
	if energy <= 0 || math.IsNaN(energy) {
		return nil // direction lies entirely in the constrained space
	}
	if err := kernel.ApplyNodal(v, av); err != nil {
		return err
	}
	inv := 1 / math.Sqrt(energy)
	scaleInPlace(inv, v, kv, av)
	dst.x, dst.kx, dst.ax = append(dst.x, v), append(dst.kx, kv), append(dst.ax, av)
	return nil
}

func scaleInPlace(s float64, vecs ...[]float64) {
	for _, v := range vecs {
		for i := range v {
			v[i] *= s
		}
	}
}

func rayleighRitz(b vectorBlock, count int, rankTol float64) ([]float64, [][]float64) {
	n := len(b.x)
	ga, gb := newSymmetricMatrix(n), newSymmetricMatrix(n)
	for i := range n {
		for j := i; j < n; j++ {
			a := 0.5 * (dotProduct(b.x[i], b.ax[j]) + dotProduct(b.x[j], b.ax[i]))
			k := 0.5 * (dotProduct(b.x[i], b.kx[j]) + dotProduct(b.x[j], b.kx[i]))
			ga.set(i, j, a)
			ga.set(j, i, a)
			gb.set(i, j, k)
			gb.set(j, i, k)
		}
	}
	return solveRitz(ga, gb, count, rankTol)
}

// combineBlock forms the linear combinations given by coef, using only source vectors
// from index first onward. first = 0 gives the new iterates; first = len(X) gives the
// implicit conjugate directions.
func combineBlock(src vectorBlock, coef [][]float64, first int) vectorBlock {
	out := vectorBlock{}
	for _, c := range coef {
		out.x = append(out.x, combineVectors(src.x, c, first))
		out.kx = append(out.kx, combineVectors(src.kx, c, first))
		out.ax = append(out.ax, combineVectors(src.ax, c, first))
	}
	return normalizeColumns(out, first > 0)
}

func normalizeColumns(b vectorBlock, dropZero bool) vectorBlock {
	if !dropZero {
		return b
	}
	out := vectorBlock{}
	for i := range b.x {
		energy := dotProduct(b.x[i], b.kx[i])
		if energy <= 1e-28 {
			continue
		}
		scaleInPlace(1/math.Sqrt(energy), b.x[i], b.kx[i], b.ax[i])
		out.x, out.kx, out.ax = append(out.x, b.x[i]), append(out.kx, b.kx[i]), append(out.ax, b.ax[i])
	}
	return out
}

func combineVectors(src [][]float64, coef []float64, first int) []float64 {
	out := make([]float64, len(src[0]))
	for k := first; k < len(src); k++ {
		w := coef[k]
		for i, v := range src[k] {
			out[i] += w * v
		}
	}
	return out
}

func preconditionedResiduals(kernel EigenKernel, cur vectorBlock, theta []float64, modes int) (vectorBlock, float64, error) {
	var out vectorBlock
	var worst float64
	for i, th := range theta {
		r, rel := relativeResidual(cur.ax[i], cur.kx[i], th)
		if i < modes {
			worst = max(worst, rel)
		}
		z := make([]float64, len(r))
		if err := kernel.Precondition(r, z); err != nil {
			return out, 0, err
		}
		removeBlockComponents(cur, z)
		if err := appendWithImages(kernel, &out, z); err != nil {
			return out, 0, err
		}
	}
	return out, worst, nil
}

// removeBlockComponents makes z K-orthogonal to the K-orthonormal block. Without it the
// new directions become parallel to the iterates near convergence, and rounding in
// their Gram matrix creates spurious extreme eigenvalues.
func removeBlockComponents(cur vectorBlock, z []float64) {
	for range 2 { // the second pass removes the rounding left by the first
		for j, x := range cur.x {
			c := dotProduct(cur.kx[j], z)
			for i, v := range x {
				z[i] -= c * v
			}
		}
	}
}

func relativeResidual(ax, kx []float64, theta float64) ([]float64, float64) {
	r := make([]float64, len(ax))
	for i := range r {
		r[i] = ax[i] - theta*kx[i]
	}
	scale := math.Sqrt(dotProduct(ax, ax)) + math.Abs(theta)*math.Sqrt(dotProduct(kx, kx))
	return r, math.Sqrt(dotProduct(r, r)) / max(scale, 1e-300)
}

func dotProduct(a, b []float64) float64 {
	var sum float64
	for i, v := range a {
		sum += v * b[i]
	}
	return sum
}
