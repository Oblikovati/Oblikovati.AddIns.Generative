// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"math"

	"oblikovati.org/generative/generative/voxel"
)

// symTensor is a symmetric 3x3 matrix: xx, xy, xz, yy, yz, zz.
type symTensor [6]float64

func (t *symTensor) addOuter(a, b [3]float64, w float64) {
	k := 0
	for i := range 3 {
		for j := i; j < 3; j++ {
			t[k] += w * (a[i]*b[j] + a[j]*b[i]) / 2
			k++
		}
	}
}

func (t symTensor) form(a, b [3]float64) float64 { return voxel.Dot3(a, symMul(t, b)) }

// curvatureTensors fits the change of the normal along the edges of each vertex. The value
// is positive where the surface is convex.
func curvatureTensors(at, normals [][3]float64, near [][]int32) []symTensor {
	out := make([]symTensor, len(at))
	voxel.ForEachChunk(len(at), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			out[i] = fitCurvature(at, normals, int32(i), near[i])
		}
	})
	return out
}

func fitCurvature(at, normals [][3]float64, i int32, near []int32) symTensor {
	u := voxel.AnyPerp3(normals[i])
	v := voxel.Cross3Vec(normals[i], u)
	var fit shapeFit
	for _, j := range near {
		e, dn := voxel.Sub3(at[j], at[i]), voxel.Sub3(normals[j], normals[i])
		fit.add(voxel.Dot3(e, u), voxel.Dot3(e, v), voxel.Dot3(dn, u), voxel.Dot3(dn, v))
	}
	abc := fit.solve()
	var t symTensor
	t.addOuter(u, u, abc[0])
	t.addOuter(u, v, 2*abc[1])
	t.addOuter(v, v, abc[2])
	return t
}

// shapeFit holds the normal equations of (a b; b c) (x, y) = (dx, dy).
type shapeFit struct {
	m   [6]float64
	rhs [3]float64
}

func (f *shapeFit) add(x, y, dx, dy float64) {
	f.m[0], f.m[1], f.m[3] = f.m[0]+x*x, f.m[1]+x*y, f.m[3]+x*x+y*y
	f.m[4], f.m[5] = f.m[4]+x*y, f.m[5]+y*y
	f.rhs = voxel.Add3(f.rhs, [3]float64{x * dx, x*dy + y*dx, y * dy})
}

func (f *shapeFit) solve() [3]float64 {
	m := f.m
	ridge := 1e-6*(m[0]+m[5]) + math.SmallestNonzeroFloat64
	m[0], m[3], m[5] = m[0]+ridge, m[3]+ridge, m[5]+ridge
	return solveSym3(m, f.rhs)
}

// blurTensors averages each tensor with its neighbors, because the second derivative of a
// voxel surface has much noise.
func blurTensors(t []symTensor, near [][]int32, rounds int) []symTensor {
	for range rounds {
		next := make([]symTensor, len(t))
		for i := range t {
			next[i] = t[i]
			for _, j := range near[i] {
				for k := range next[i] {
					next[i][k] += t[j][k] / float64(len(near[i]))
				}
			}
			for k := range next[i] {
				next[i][k] /= 2
			}
		}
		t = next
	}
	return t
}

// principal returns the direction of the largest absolute curvature in the tangent plane of
// n, and both curvatures.
func (t symTensor) principal(n [3]float64) (dir [3]float64, k1, k2 float64) {
	u := voxel.AnyPerp3(n)
	v := voxel.Cross3Vec(n, u)
	a, b, c := t.form(u, u), t.form(u, v), t.form(v, v)
	mean, root := (a+c)/2, math.Hypot((a-c)/2, b)
	angle := 0.5 * math.Atan2(2*b, a-c)
	k1, k2 = mean+root, mean-root
	if math.Abs(k2) > math.Abs(k1) {
		k1, k2, angle = k2, k1, angle+math.Pi/2
	}
	return voxel.Add3(voxel.Scale3(u, math.Cos(angle)), voxel.Scale3(v, math.Sin(angle))), k1, k2
}
