// SPDX-License-Identifier: Apache-2.0

package gpu_test

import (
	"math"
	"testing"

	"oblikovati.org/generative/generative/mfg"
)

// These tests are the acceptance benchmarks of #15 on optimized parts.

func TestOptimizedThreeAxisPartHasNoUnmachinableVoid(t *testing.T) {
	dev := openDevice(t, false)
	grid, _ := bridgeStudy(t)
	// the bridge is open below, so a top-only setup cannot make the free design
	setup := mfg.MillingSetup{Directions: [][3]float64{{0, 0, 1}}, ToolDiameterMM: 3}
	stage, err := dev.NewMillingStage(grid, setup)
	if err != nil {
		t.Fatalf("NewMillingStage: %v", err)
	}
	defer func() { _ = stage.Close() }()
	const volFrac = 0.5 // the space below an arch must stay solid
	_, free := optimizeBridge(t, dev, volFrac)
	_, milled := optimizeBridge(t, dev, volFrac, stage)
	before, _ := mfg.UnreachableVoids(grid, free, setup.Directions)
	after, err := mfg.UnreachableVoids(grid, milled, setup.Directions)
	if err != nil || before == 0 || after != 0 {
		t.Fatalf("unmachinable voids: free %d, milled %d, err=%v (expected some, then 0)", before, after, err)
	}
}

func TestOptimizedCastingHasNoDieLock(t *testing.T) {
	dev := openDevice(t, false)
	grid, _ := bridgeStudy(t)
	// along X, the two legs of the bridge lock both dies
	setup := mfg.CastingSetup{Axis: 0, DraftDeg: 3}
	stage, err := dev.NewCastingStage(grid, setup)
	if err != nil {
		t.Fatalf("NewCastingStage: %v", err)
	}
	defer func() { _ = stage.Close() }()
	const volFrac = 0.5
	_, free := optimizeBridge(t, dev, volFrac)
	_, cast := optimizeBridge(t, dev, volFrac, stage)
	reports := make([]mfg.DieLockReport, 2)
	for i, rho := range [][]float64{free, cast} {
		// another beta makes the stage evaluate the parting surface of this design
		if _, err := stage.Forward(rho, float64(-1-i)); err != nil {
			t.Fatalf("Forward: %v", err)
		}
		if reports[i], err = mfg.AuditDieLock(grid, rho, setup, stage.Parting()); err != nil {
			t.Fatalf("AuditDieLock: %v", err)
		}
	}
	if reports[0].Trapped == 0 || reports[1] != (mfg.DieLockReport{}) {
		t.Fatalf("die lock: free design %+v, casting %+v (expected trapped cells only in the free design)", reports[0], reports[1])
	}
}

func TestOptimizedCutPartHasConstantProfile(t *testing.T) {
	dev := openDevice(t, false)
	grid, _ := bridgeStudy(t)
	stage, err := dev.NewColumnTieStage(grid, 1)
	if err != nil {
		t.Fatalf("NewColumnTieStage: %v", err)
	}
	defer func() { _ = stage.Close() }()
	_, rho := optimizeBridge(t, dev, 0.3, stage)
	columns, err := mfg.NewCutColumns(grid, 1)
	if err != nil {
		t.Fatalf("NewCutColumns: %v", err)
	}
	first := map[int32]float64{}
	for e, p := range columns.ColumnOf {
		if v, seen := first[p]; seen && math.Abs(v-rho[e]) > 0 {
			t.Fatalf("column %d has densities %g and %g (expected one value)", p, v, rho[e])
		}
		first[p] = rho[e]
	}
}
