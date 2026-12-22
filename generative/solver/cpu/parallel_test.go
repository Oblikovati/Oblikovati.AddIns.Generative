// SPDX-License-Identifier: Apache-2.0

package cpu

import (
	"math"
	"runtime"
	"testing"

	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/voxel"
)

// TestMatVecIsBitIdenticalForAnyProcessorCount guards the determinism of the oracle.
func TestMatVecIsBitIdenticalForAnyProcessorCount(t *testing.T) {
	op := lineOperator(t, 3000)
	x := make([]float64, 3*len(op.Level.NodeCoords))
	for i := range x {
		x[i] = math.Sin(1.7 * float64(i))
	}
	serial, parallel := make([]float64, len(x)), make([]float64, len(x))
	prev := runtime.GOMAXPROCS(1)
	op.matVec(x, serial)
	runtime.GOMAXPROCS(7)
	op.matVec(x, parallel)
	runtime.GOMAXPROCS(prev)
	for i := range serial {
		if serial[i] != parallel[i] {
			t.Fatalf("DOF %d: serial %v, parallel %v (expected identical bits)", i, serial[i], parallel[i])
		}
	}
}

// lineOperator builds a row of n unit elements without any boundary condition.
func lineOperator(t *testing.T, n int) *LevelOperator {
	t.Helper()
	k0, err := UnitHex8Stiffness(0.3, 1)
	if err != nil {
		t.Fatalf("UnitHex8Stiffness: %v", err)
	}
	op := &LevelOperator{K0: k0, Level: voxel.MGLevel{NodeCoords: make([][3]float64, 4*(n+1))}}
	for e := range n {
		a, b := int32(4*e), int32(4*(e+1))
		op.Level.ElemNodes = append(op.Level.ElemNodes, [8]int32{a, b, b + 1, a + 1, a + 2, b + 2, b + 3, a + 3})
		op.ModuliMPa = append(op.ModuliMPa, 0.1+math.Abs(math.Cos(float64(e))))
	}
	for range op.Level.NodeCoords {
		op.Projectors = append(op.Projectors, bc.IdentityMat3)
	}
	return op
}
