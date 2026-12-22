// SPDX-License-Identifier: Apache-2.0

package solver

import (
	"math"
	"sort"
)

// symmetricMatrix is a small dense row-major n x n matrix used by Rayleigh-Ritz.
type symmetricMatrix struct {
	n int
	a []float64
}

func newSymmetricMatrix(n int) symmetricMatrix {
	return symmetricMatrix{n: n, a: make([]float64, n*n)}
}

func (m symmetricMatrix) at(i, j int) float64     { return m.a[m.n*i+j] }
func (m symmetricMatrix) set(i, j int, v float64) { m.a[m.n*i+j] = v }

// jacobiEigen diagonalizes a symmetric matrix with cyclic Jacobi rotations and
// returns ascending eigenvalues with eigenvectors in columns. Jacobi keeps high
// relative accuracy on the nearly singular Gram matrices that LOBPCG produces.
func jacobiEigen(src symmetricMatrix) ([]float64, symmetricMatrix) {
	n := src.n
	m := symmetricMatrix{n: n, a: append([]float64(nil), src.a...)}
	v := newSymmetricMatrix(n)
	for i := range n {
		v.set(i, i, 1)
	}
	for range 60 {
		if jacobiSweep(m, v) == 0 {
			break
		}
	}
	return sortEigenPairs(m, v)
}

func jacobiSweep(m, v symmetricMatrix) int {
	rotated := 0
	for p := range m.n {
		for q := p + 1; q < m.n; q++ {
			if math.Abs(m.at(p, q)) <= 1e-16*math.Sqrt(math.Abs(m.at(p, p)*m.at(q, q)))+1e-300 {
				continue
			}
			rotated++
			c, s := jacobiAngle(m.at(p, p), m.at(q, q), m.at(p, q))
			rotateColumns(m, p, q, c, s)
			rotateRows(m, p, q, c, s)
			rotateColumns(v, p, q, c, s)
		}
	}
	return rotated
}

func jacobiAngle(app, aqq, apq float64) (float64, float64) {
	tau := (aqq - app) / (2 * apq)
	t := 1 / (math.Abs(tau) + math.Hypot(1, tau))
	if tau < 0 {
		t = -t
	}
	c := 1 / math.Hypot(1, t)
	return c, t * c
}

func rotateColumns(m symmetricMatrix, p, q int, c, s float64) {
	for i := range m.n {
		vp, vq := m.at(i, p), m.at(i, q)
		m.set(i, p, c*vp-s*vq)
		m.set(i, q, s*vp+c*vq)
	}
}

func rotateRows(m symmetricMatrix, p, q int, c, s float64) {
	for i := range m.n {
		vp, vq := m.at(p, i), m.at(q, i)
		m.set(p, i, c*vp-s*vq)
		m.set(q, i, s*vp+c*vq)
	}
}

func sortEigenPairs(m, v symmetricMatrix) ([]float64, symmetricMatrix) {
	order := make([]int, m.n)
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return m.at(order[a], order[a]) < m.at(order[b], order[b]) })
	vals, vecs := make([]float64, m.n), newSymmetricMatrix(m.n)
	for col, src := range order {
		vals[col] = m.at(src, src)
		for i := range m.n {
			vecs.set(i, col, v.at(i, src))
		}
	}
	return vals, vecs
}

// solveRitz returns the count smallest Ritz pairs of the pencil (ga, gb). Directions
// whose Gram eigenvalue is below dropTol times the largest are linearly dependent
// within the kernel's precision and are removed.
func solveRitz(ga, gb symmetricMatrix, count int, dropTol float64) ([]float64, [][]float64) {
	lam, u := jacobiEigen(gb)
	n := gb.n
	var basis [][]float64
	for col, l := range lam {
		if l <= dropTol*lam[n-1] {
			continue
		}
		vec := make([]float64, n)
		for i := range n {
			vec[i] = u.at(i, col) / math.Sqrt(l)
		}
		basis = append(basis, vec)
	}
	vals, y := jacobiEigen(congruence(ga, basis))
	keep := min(count, len(basis))
	return vals[:keep], combineColumns(basis, y, keep)
}

func congruence(ga symmetricMatrix, basis [][]float64) symmetricMatrix {
	r := len(basis)
	out := newSymmetricMatrix(r)
	for i := range r {
		for j := i; j < r; j++ {
			v := bilinear(ga, basis[i], basis[j])
			out.set(i, j, v)
			out.set(j, i, v)
		}
	}
	return out
}

func bilinear(m symmetricMatrix, x, y []float64) float64 {
	var sum float64
	for i, xi := range x {
		var row float64
		for j, yj := range y {
			row += m.at(i, j) * yj
		}
		sum += xi * row
	}
	return sum
}

func combineColumns(basis [][]float64, y symmetricMatrix, keep int) [][]float64 {
	out := make([][]float64, keep)
	for col := range out {
		out[col] = make([]float64, len(basis[0]))
		for k, vec := range basis {
			w := y.at(k, col)
			for i, b := range vec {
				out[col][i] += w * b
			}
		}
	}
	return out
}
