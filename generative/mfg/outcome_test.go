// SPDX-License-Identifier: Apache-2.0

package mfg_test

import (
	"testing"

	"oblikovati.org/generative/generative/mfg"
	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/solver/cpu"
	"oblikovati.org/generative/generative/voxel"
)

// optimizeBridge runs the bridge study with a manufacturing stage after the length scale.
func optimizeBridge(t *testing.T, volFrac float64, stages ...mfg.Stage) (*voxel.BrickGrid, *opt.OptimizeResult) {
	t.Helper()
	grid, cases := bridgeStudy(t)
	scale, err := mfg.NewLengthScaleStage(grid, 2, []float64{0.5})
	if err != nil {
		t.Fatalf("NewLengthScaleStage: %v", err)
	}
	projector := mfg.NewProjector(cpu.ActivePreserveFlags(grid), append([]mfg.Stage{scale}, stages...)...)
	cfg := bridgeConfig(projector)
	cfg.TargetVolFrac = volFrac
	res, err := opt.RunMMAOptimize(grid, cases, cfg)
	if err != nil {
		t.Fatalf("RunMMAOptimize: %v", err)
	}
	t.Logf("%+v", res.Final)
	logSection(t, grid, res.PhysicalRho)
	return grid, res
}

// The three tests below are the acceptance benchmarks of #15 on optimized parts.

func TestOptimizedThreeAxisPartHasNoUnmachinableVoid(t *testing.T) {
	grid, _ := bridgeStudy(t)
	// the bridge is open below, so a top-only setup cannot make the free design
	setup := mfg.MillingSetup{Directions: [][3]float64{fromTop}, ToolDiameterMM: 3}
	const volFrac = 0.5 // the space below an arch must stay solid
	_, free := optimizeBridge(t, volFrac)
	if n, _ := mfg.UnreachableVoids(grid, free.PhysicalRho, setup.Directions); n == 0 {
		t.Fatal("the free design is machinable; the benchmark has lost its undercut")
	}
	grid, res := optimizeBridge(t, volFrac, millingStage(t, grid, setup))
	if n, err := mfg.UnreachableVoids(grid, res.PhysicalRho, setup.Directions); err != nil || n != 0 {
		t.Fatalf("unmachinable voids = %d, err=%v (expected 0)", n, err)
	}
}

func TestOptimizedCastingHasNoDieLock(t *testing.T) {
	grid, _ := bridgeStudy(t)
	// along X, the two legs of the bridge lock both dies
	setup := mfg.CastingSetup{Axis: 0, DraftDeg: 3}
	stage, err := mfg.NewCastingStage(grid, setup)
	if err != nil {
		t.Fatalf("NewCastingStage: %v", err)
	}
	const volFrac = 0.5
	_, free := optimizeBridge(t, volFrac)
	grid, res := optimizeBridge(t, volFrac, stage)
	reports := make([]mfg.DieLockReport, 2)
	for i, rho := range [][]float64{free.PhysicalRho, res.PhysicalRho} {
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
	grid, _ := bridgeStudy(t)
	tie, err := mfg.NewColumnTieStage(grid, 1)
	if err != nil {
		t.Fatalf("NewColumnTieStage: %v", err)
	}
	grid, res := optimizeBridge(t, 0.3, tie)
	again := forward(t, tie, res.PhysicalRho)
	for e, r := range res.PhysicalRho {
		if d := again[e] - r; d > 1e-12 || d < -1e-12 {
			t.Fatalf("element %d of %d differs from its column mean by %g (expected 0)", e, grid.ActiveElementCount(), d)
		}
	}
}
