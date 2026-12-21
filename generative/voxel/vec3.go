// SPDX-License-Identifier: Apache-2.0

package voxel

import "math"

// CMToMM converts Oblikovati host database centimeters to millimeters (1 cm = 10 mm).
const (
	CMToMM = 10.0
	cmToMM = CMToMM
)

// Add3 returns component-wise sum a + b for 3D vectors.
//
//	s := voxel.Add3([3]float64{1, 2, 3}, [3]float64{4, 5, 6})
func Add3(a, b [3]float64) [3]float64 {
	return [3]float64{a[0] + b[0], a[1] + b[1], a[2] + b[2]}
}

// Sub3 returns component-wise difference a - b for 3D vectors.
//
//	d := voxel.Sub3([3]float64{4, 5, 6}, [3]float64{1, 2, 3})
func Sub3(a, b [3]float64) [3]float64 {
	return [3]float64{a[0] - b[0], a[1] - b[1], a[2] - b[2]}
}

// Scale3 multiplies 3D vector a by scalar s.
//
//	v := voxel.Scale3([3]float64{1, 2, 3}, 2.0)
func Scale3(a [3]float64, s float64) [3]float64 {
	return [3]float64{a[0] * s, a[1] * s, a[2] * s}
}

// Dot3 returns Euclidean inner product a . b.
//
//	dp := voxel.Dot3([3]float64{1, 0, 0}, [3]float64{0, 1, 0})
func Dot3(a, b [3]float64) float64 {
	return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]
}

// Cross3Vec returns 3D cross product a x b.
//
//	c := voxel.Cross3Vec([3]float64{1, 0, 0}, [3]float64{0, 1, 0})
func Cross3Vec(a, b [3]float64) [3]float64 {
	return [3]float64{
		a[1]*b[2] - a[2]*b[1],
		a[2]*b[0] - a[0]*b[2],
		a[0]*b[1] - a[1]*b[0],
	}
}

// Norm3 returns Euclidean length ||a||_2.
//
//	n := voxel.Norm3([3]float64{3, 4, 0})
func Norm3(a [3]float64) float64 {
	return math.Sqrt(Dot3(a, a))
}

// Normalize3 returns a / ||a||_2, or zero vector when ||a||_2 <= 1e-15.
//
//	u := voxel.Normalize3([3]float64{0, 0, 5})
func Normalize3(a [3]float64) [3]float64 {
	n := Norm3(a)
	if n <= 1e-15 {
		return [3]float64{}
	}
	return Scale3(a, 1.0/n)
}

// AnyPerp3 returns a deterministic unit vector orthogonal to unit vector axis.
//
//	p := voxel.AnyPerp3([3]float64{0, 0, 1})
func AnyPerp3(axis [3]float64) [3]float64 {
	ref := [3]float64{1, 0, 0}
	if math.Abs(axis[0]) > 0.85 {
		ref = [3]float64{0, 1, 0}
	}
	return Normalize3(Cross3Vec(axis, ref))
}
