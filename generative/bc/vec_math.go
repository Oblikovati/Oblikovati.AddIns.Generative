// SPDX-License-Identifier: Apache-2.0

package bc

import "math"

func addVec(a, b [3]float64) [3]float64 {
	return [3]float64{a[0] + b[0], a[1] + b[1], a[2] + b[2]}
}

func subVec(a, b [3]float64) [3]float64 {
	return [3]float64{a[0] - b[0], a[1] - b[1], a[2] - b[2]}
}

func scaleVec(a [3]float64, s float64) [3]float64 {
	return [3]float64{a[0] * s, a[1] * s, a[2] * s}
}

func dotVec(a, b [3]float64) float64 {
	return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
}

func crossVec(a, b [3]float64) [3]float64 {
	return [3]float64{
		a[1]*b[2] - a[2]*b[1],
		a[2]*b[0] - a[0]*b[2],
		a[0]*b[1] - a[1]*b[0],
	}
}

func norm3(a [3]float64) float64 {
	return math.Sqrt(dotVec(a, a))
}

func normalize3(a [3]float64) [3]float64 {
	n := norm3(a)
	if n <= 1e-15 {
		return [3]float64{0, 0, 1}
	}
	return [3]float64{a[0] / n, a[1] / n, a[2] / n}
}

func anyPerp(d [3]float64) [3]float64 {
	ref := [3]float64{1, 0, 0}
	if math.Abs(d[0]) > 0.85 {
		ref = [3]float64{0, 1, 0}
	}
	return normalize3(crossVec(d, ref))
}

// solveSym3 solves a symmetric 3x3 linear system A * x = b with Tikhonov regularization
// along any degenerate axis (e.g. collinear points in rigid-arm moment coupling).
func solveSym3(a [3][3]float64, b [3]float64) [3]float64 {
	trace := a[0][0] + a[1][1] + a[2][2]
	reg := max(trace*1e-14, 1e-18)
	m := [3][4]float64{
		{a[0][0] + reg, a[0][1], a[0][2], b[0]},
		{a[1][0], a[1][1] + reg, a[1][2], b[1]},
		{a[2][0], a[2][1], a[2][2] + reg, b[2]},
	}
	return gaussElim3(m)
}

func gaussElim3(m [3][4]float64) [3]float64 {
	m = forwardElim3(m)
	return backSub3(m)
}

func forwardElim3(m [3][4]float64) [3][4]float64 {
	for col := range 3 {
		piv := col
		for r := col + 1; r < 3; r++ {
			if math.Abs(m[r][col]) > math.Abs(m[piv][col]) {
				piv = r
			}
		}
		m[col], m[piv] = m[piv], m[col]
		if math.Abs(m[col][col]) >= 1e-20 {
			m = elimBelow3(m, col)
		}
	}
	return m
}

func elimBelow3(m [3][4]float64, col int) [3][4]float64 {
	for r := col + 1; r < 3; r++ {
		f := m[r][col] / m[col][col]
		for c := col; c < 4; c++ {
			m[r][c] -= f * m[col][c]
		}
	}
	return m
}

func backSub3(m [3][4]float64) [3]float64 {
	var x [3]float64
	for r := 2; r >= 0; r-- {
		if math.Abs(m[r][r]) < 1e-20 {
			continue
		}
		s := m[r][3]
		for c := r + 1; c < 3; c++ {
			s -= m[r][c] * x[c]
		}
		x[r] = s / m[r][r]
	}
	return x
}

// minEigenSym3 runs Jacobi diagonalization on symmetric 3x3 matrix a and returns
// the unit eigenvector corresponding to the smallest eigenvalue.
func minEigenSym3(a [3][3]float64) [3]float64 {
	v := [3][3]float64{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}
	for range 15 {
		p, q := largestOffDiag(a)
		if math.Abs(a[p][q]) < 1e-14 {
			break
		}
		a, v = jacobiRotate(a, v, p, q)
	}
	best := 0
	if a[1][1] < a[best][best] {
		best = 1
	}
	if a[2][2] < a[best][best] {
		best = 2
	}
	return normalize3([3]float64{v[0][best], v[1][best], v[2][best]})
}

func largestOffDiag(a [3][3]float64) (int, int) {
	p, q := 0, 1
	if math.Abs(a[0][2]) > math.Abs(a[p][q]) {
		p, q = 0, 2
	}
	if math.Abs(a[1][2]) > math.Abs(a[p][q]) {
		p, q = 1, 2
	}
	return p, q
}

func jacobiRotate(a, v [3][3]float64, p, q int) ([3][3]float64, [3][3]float64) {
	c, s := jacobiCosSin((a[q][q] - a[p][p]) / (2.0 * a[p][q]))
	app, aqq, apq := a[p][p], a[q][q], a[p][q]
	a[p][p] = c*c*app - 2*s*c*apq + s*s*aqq
	a[q][q] = s*s*app + 2*s*c*apq + c*c*aqq
	a[p][q], a[q][p] = 0, 0
	r := 3 - p - q
	arp, arq := a[r][p], a[r][q]
	a[r][p], a[p][r] = c*arp-s*arq, c*arp-s*arq
	a[r][q], a[q][r] = s*arp+c*arq, s*arp+c*arq
	for i := range 3 {
		v[i][p], v[i][q] = c*v[i][p]-s*v[i][q], s*v[i][p]+c*v[i][q]
	}
	return a, v
}

func jacobiCosSin(tau float64) (float64, float64) {
	t := 1.0 / (math.Abs(tau) + math.Sqrt(1+tau*tau))
	if tau < 0 {
		t = -t
	}
	c := 1.0 / math.Sqrt(1+t*t)
	return c, t * c
}
