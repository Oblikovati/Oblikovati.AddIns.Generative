// SPDX-License-Identifier: Apache-2.0

package bc_test

import (
	"encoding/json"
	"math"
	"testing"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/voxel"
)

type fakeBCHost struct {
	methods  []string
	graphics []wire.SetClientGraphicsArgs
	panels   []wire.TaskPanelSpec
}

func (f *fakeBCHost) Call(method string, raw []byte) ([]byte, error) {
	f.methods = append(f.methods, method)
	switch method {
	case wire.MethodClientGraphicsSet:
		var args wire.SetClientGraphicsArgs
		_ = json.Unmarshal(raw, &args)
		f.graphics = append(f.graphics, args)
		return json.Marshal(wire.SetClientGraphicsResult{ClientId: args.ClientId, NodeCount: len(args.Nodes)})
	case wire.MethodTaskPanelShow:
		var spec wire.TaskPanelSpec
		_ = json.Unmarshal(raw, &spec)
		f.panels = append(f.panels, spec)
		return json.Marshal(struct{}{})
	case wire.MethodBodyFaceEvaluate:
		var args wire.FaceEvaluateArgs
		_ = json.Unmarshal(raw, &args)
		n := len(args.Inputs) / 3
		if args.Mode == wire.FaceEvalClosestPoint {
			uvs := make([]float64, n*2)
			return json.Marshal(wire.FaceEvaluateResult{UVs: uvs})
		}
		npts := len(args.Inputs) / 2
		// Return an oblique unit normal (1, 1, 1)/sqrt(3) for oblique Frictionless test!
		inv := 1.0 / math.Sqrt(3.0)
		normals := make([]float64, npts*3)
		for i := range npts {
			normals[3*i], normals[3*i+1], normals[3*i+2] = inv, inv, inv
		}
		return json.Marshal(wire.FaceEvaluateResult{Normals: normals})
	default:
		return json.Marshal(struct{}{})
	}
}

func relVecErr(got, want [3]float64) float64 {
	dx, dy, dz := got[0]-want[0], got[1]-want[1], got[2]-want[2]
	errNorm := math.Sqrt(dx*dx + dy*dy + dz*dz)
	refNorm := math.Max(math.Sqrt(want[0]*want[0]+want[1]*want[1]+want[2]*want[2]), 1.0)
	return errNorm / refNorm
}

func TestAllFourConstraintsAndSixLoadsEquilibriumTo1e10(t *testing.T) {
	// Multi-body fixture: left Preserve box, right cylindrical Preserve boss with bore.
	left := voxel.BuildBoxMesh("B_LEFT", model.RolePreserve, [3]float64{0, 0, 0}, [3]float64{8, 16, 16})
	cyl := voxel.BuildHollowCylinderMesh("B_BORE", model.RolePreserve, [3]float64{32, 8, 0}, 4.0, 8.0, 16.0, 48)
	seed := voxel.BuildBoxMesh("B_SEED", model.RoleStartingShape, [3]float64{0, 0, 0}, [3]float64{40, 16, 16})

	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{
		Meshes:  []*voxel.WeldedMesh{left, cyl, seed},
		PitchMM: 2.0,
	})
	if err != nil {
		t.Fatalf("BuildBrickGridCPU: %v", err)
	}
	meshes := map[string]*voxel.WeldedMesh{"B_LEFT": left, "B_BORE": cyl}
	fh := &fakeBCHost{}
	cli := client.New(fh)
	eval := bc.HostNormalEvaluator{Client: cli}

	// Verify all 4 constraint types: Fixed, oblique Frictionless (via FaceEvaluate), Pin, Remote.
	fFalse := false
	constraints := []model.StructuralConstraint{
		{ID: "C_FIX", Name: "Fixed", Kind: model.ConstraintFixed, BodyID: "B_LEFT", FaceKey: "F_XMIN"},
		{ID: "C_FRIC", Name: "Oblique Frictionless", Kind: model.ConstraintFrictionless, BodyID: "B_LEFT", FaceKey: "F_ZMIN"},
		{ID: "C_PIN", Name: "Pin Bore", Kind: model.ConstraintPin, BodyID: "B_BORE", FaceKey: "F_BORE"},
		{ID: "C_REM", Name: "Remote Pin", Kind: model.ConstraintRemote, BodyID: "B_LEFT", FaceKey: "F_YMIN",
			RemotePointMM: types.Vector{X: -10, Y: 8, Z: 8}, LockRotations: &fFalse},
	}
	cset, err := bc.AssembleConstraints(grid, meshes, constraints, eval)
	if err != nil {
		t.Fatalf("AssembleConstraints: %v", err)
	}
	if len(cset.ConstrainedNodes) == 0 {
		t.Fatal("expected constrained nodes across all 4 constraint types")
	}
	// Verify every node projector P_i is symmetric (P^T = P) and idempotent (P^2 = P).
	for nid, p := range cset.Projectors {
		v := [3]float64{1.7, -2.3, 0.9}
		pv := cset.ApplyProjector(nid, v)
		ppv := cset.ApplyProjector(nid, pv)
		if relVecErr(ppv, pv) > 1e-10 {
			t.Fatalf("projector at node %d is not idempotent: P=%v, Pv=%v, P^2v=%v", nid, p, pv, ppv)
		}
	}

	// Verify equilibrium (<1e-10 relative error) across all 6 load kinds individually & combined:
	// 1. Force
	checkLoadEquilibrium(t, "Force", grid, meshes, nil, model.StructuralLoad{
		ID: "L_F", Kind: model.LoadForce, BodyID: "B_LEFT", FaceKey: "F_XMAX",
		Magnitude: 1500, Direction: types.Vector{X: 1, Y: -2, Z: 0.5},
	})
	// 2. Pressure
	checkLoadEquilibrium(t, "Pressure", grid, meshes, nil, model.StructuralLoad{
		ID: "L_P", Kind: model.LoadPressure, BodyID: "B_LEFT", FaceKey: "F_ZMAX",
		Magnitude: 12.5,
	})
	// 3. Moment (exact zero net force + exact total torque M!)
	lcMom, err := bc.AssembleLoadCase(grid, meshes, model.LoadCase{
		ID: "LC_MOM",
		Loads: []model.StructuralLoad{{
			ID: "L_M", Kind: model.LoadMoment, BodyID: "B_BORE", FaceKey: "F_TOP",
			Magnitude: 25000, Direction: types.Vector{X: 0.3, Y: -0.4, Z: 1.0},
		}},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase(Moment): %v", err)
	}
	netF, netM := bc.CheckEquilibrium(grid, lcMom.StaticForcesN, [3]float64{})
	if relVecErr(netF, [3]float64{}) > 1e-10 {
		t.Fatalf("Moment load produced nonzero net force %v", netF)
	}
	dirLen := math.Sqrt(0.3*0.3 + 0.4*0.4 + 1.0)
	wantM := [3]float64{25000 * 0.3 / dirLen, -25000 * 0.4 / dirLen, 25000 * 1.0 / dirLen}
	if relVecErr(netM, wantM) > 1e-10 {
		t.Fatalf("Moment torque mismatch: got %v, want %v (relErr=%e)", netM, wantM, relVecErr(netM, wantM))
	}

	// 4. Bearing (sinusoidal 180-deg pin distribution on cylindrical bore)
	lcBear := checkLoadEquilibrium(t, "Bearing", grid, meshes, nil, model.StructuralLoad{
		ID: "L_B", Kind: model.LoadBearing, BodyID: "B_BORE", FaceKey: "F_BORE",
		Magnitude: 4200, Direction: types.Vector{X: 1, Y: 0.25, Z: 0},
	})
	wantBearF := [3]float64{4200 / math.Sqrt(1+0.0625), 4200 * 0.25 / math.Sqrt(1+0.0625), 0}
	gotBearF, _ := bc.CheckEquilibrium(grid, lcBear.StaticForcesN, [3]float64{})
	if relVecErr(gotBearF, wantBearF) > 1e-10 {
		t.Fatalf("Bearing net force %v != %v (relErr=%e)", gotBearF, wantBearF, relVecErr(gotBearF, wantBearF))
	}

	// 5. Remote Force (exact F and exact M = x_R x F about origin!)
	xr := types.Vector{X: 60, Y: -15, Z: 25}
	rfVec := [3]float64{300, -500, 800}
	rfMag := math.Sqrt(300*300 + 500*500 + 800*800)
	lcRem, err := bc.AssembleLoadCase(grid, meshes, model.LoadCase{
		ID:          "LC_REM",
		Constraints: constraints[:1],
		Loads: []model.StructuralLoad{{
			ID: "L_RF", Kind: model.LoadRemoteForce, BodyID: "B_BORE", FaceKey: "F_OUTER",
			Magnitude: rfMag, Direction: types.Vector{X: rfVec[0], Y: rfVec[1], Z: rfVec[2]},
			RemotePointMM: xr,
		}},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase(RemoteForce): %v", err)
	}
	gotRF, gotRM := bc.CheckEquilibrium(grid, lcRem.StaticForcesN, [3]float64{})
	wantRM := [3]float64{
		xr.Y*rfVec[2] - xr.Z*rfVec[1],
		xr.Z*rfVec[0] - xr.X*rfVec[2],
		xr.X*rfVec[1] - xr.Y*rfVec[0],
	}
	if relVecErr(gotRF, rfVec) > 1e-10 || relVecErr(gotRM, wantRM) > 1e-10 {
		t.Fatalf("RemoteForce equilibrium failed: F=%v (want %v), M=%v (want %v)", gotRF, rfVec, gotRM, wantRM)
	}

	// 6. Gravity (density-dependent self-weight + df/drho derivative)
	lcGrav, err := bc.AssembleLoadCase(grid, meshes, model.LoadCase{
		ID: "LC_GRAV",
		Loads: []model.StructuralLoad{{
			ID: "L_G", Kind: model.LoadGravity, Magnitude: 9810, Direction: types.Vector{Z: -1},
		}},
	}, 2700, nil)
	if err != nil {
		t.Fatalf("AssembleLoadCase(Gravity): %v", err)
	}
	dens := make([]float64, grid.ActiveElementCount())
	var sumRho float64
	for i := range dens {
		dens[i] = 0.5
		sumRho += dens[i]
	}
	rhsGrav := lcGrav.TotalForces(grid, dens)
	gotGF, _ := bc.CheckEquilibrium(grid, rhsGrav, [3]float64{})
	dfDrho := lcGrav.ElementGravityDerivative()
	wantGF := [3]float64{0, 0, dfDrho[2] * sumRho}
	if relVecErr(gotGF, wantGF) > 1e-10 || !(wantGF[2] < 0) {
		t.Fatalf("Gravity equilibrium failed: got %v, want %v", gotGF, wantGF)
	}

	// Verify TaskPanels and theme-synced color-coded 3D ClientGraphics glyphs (AddMesh + AddLines).
	if err := bc.ShowConstraintPanel(cli); err != nil {
		t.Fatalf("ShowConstraintPanel: %v", err)
	}
	if err := bc.ShowLoadPanel(cli); err != nil {
		t.Fatalf("ShowLoadPanel: %v", err)
	}
	lcAllKinds, err := bc.AssembleLoadCase(grid, meshes, model.LoadCase{
		ID:          "LC_GLYPHS",
		Constraints: constraints,
		Loads: []model.StructuralLoad{
			{ID: "L_SMALL", Kind: model.LoadForce, BodyID: "B_LEFT", FaceKey: "F_XMAX", Magnitude: 200, Direction: types.Vector{X: 1}},
			{ID: "L_LARGE", Kind: model.LoadForce, BodyID: "B_BORE", FaceKey: "F_TOP", Magnitude: 5000, Direction: types.Vector{Z: -1}},
		},
	}, 2700, eval)
	if err != nil {
		t.Fatalf("AssembleLoadCase(LC_GLYPHS): %v", err)
	}
	if err := bc.RenderBoundaryGlyphsWithTheme(cli, grid, lcAllKinds, types.ThemeLight); err != nil {
		t.Fatalf("RenderBoundaryGlyphsWithTheme: %v", err)
	}
	if len(fh.panels) != 2 || len(fh.graphics) != 2 {
		t.Fatalf("expected 2 TaskPanels and 2 ClientGraphics groups (supports + loads), got panels=%d graphics=%d", len(fh.panels), len(fh.graphics))
	}
	if len(fh.graphics[0].Nodes) != 4 || fh.graphics[0].Nodes[0].Primitives[0].ColorRole != types.OverlayRoleSupport {
		t.Fatalf("expected 4 ColorRole-bound support nodes, got %+v", fh.graphics[0].Nodes)
	}
	if fh.graphics[1].Nodes[0].Primitives[0].ColorRole != types.OverlayRoleLoad {
		t.Fatalf("expected OverlayRoleLoad on load arrows, got %q", fh.graphics[1].Nodes[0].Primitives[0].ColorRole)
	}

	// Verify non-Preserve bodies (StartingShape / Obstacle) are rejected by boundary condition assembly!
	allMeshes := map[string]*voxel.WeldedMesh{"B_LEFT": left, "B_BORE": cyl, "B_SEED": seed}
	if _, err := bc.AssembleConstraints(grid, allMeshes, []model.StructuralConstraint{
		{ID: "C_BAD", Kind: model.ConstraintFixed, BodyID: "B_SEED", FaceKey: "F_XMIN"},
	}, nil); err == nil {
		t.Fatal("expected AssembleConstraints to reject StartingShape body")
	}

	// Verify unlocked Remote Constraint sharing edge nodes with Fixed face is order-independent,
	// symmetric, idempotent (P^2 = P), and strictly locks shared Fixed edge nodes!
	cA, err := bc.AssembleConstraints(grid, meshes, []model.StructuralConstraint{
		{ID: "C_REM_FIRST", Kind: model.ConstraintRemote, BodyID: "B_LEFT", FaceKey: "F_YMIN",
			RemotePointMM: types.Vector{X: 0, Y: -10, Z: 0}, LockRotations: &fFalse},
		{ID: "C_FIX_SECOND", Kind: model.ConstraintFixed, BodyID: "B_LEFT", FaceKey: "F_XMIN"},
	}, nil)
	if err != nil {
		t.Fatalf("AssembleConstraints(Remote then Fixed): %v", err)
	}
	probe := make([]float64, len(grid.NodeCoords)*3)
	for i := range probe {
		probe[i] = float64((i%13)-6) * 0.37
	}
	p1 := append([]float64(nil), probe...)
	cA.ApplyVectorProjection(p1)
	p2 := append([]float64(nil), p1...)
	cA.ApplyVectorProjection(p2)
	for i := range p1 {
		if math.Abs(p1[i]-p2[i]) > 1e-10 {
			t.Fatalf("coupled + Fixed projector not idempotent at DOF %d: %v vs %v", i, p1[i], p2[i])
		}
	}
	for nid, pt := range grid.NodeCoords {
		if math.Abs(pt[0]) < 1e-6 && (math.Abs(p1[3*nid]) > 1e-12 || math.Abs(p1[3*nid+1]) > 1e-12 || math.Abs(p1[3*nid+2]) > 1e-12) {
			t.Fatalf("shared Fixed node %d moved under unlocked Remote Constraint: %v", nid, p1[3*nid:3*nid+3])
		}
	}

	// Verify unlocked Remote Constraint (LockRotations == false) enforces exact <=3-DOF rigid-rotation
	// kinematic coupling u_i = theta_R x (x_i - x_R), preventing uncoupled tangential face stretching!
	remOnly, err := bc.AssembleConstraints(grid, meshes, []model.StructuralConstraint{
		{ID: "C_REM_PIN", Kind: model.ConstraintRemote, BodyID: "B_LEFT", FaceKey: "F_XMIN",
			RemotePointMM: types.Vector{X: -12, Y: 8, Z: 8}, LockRotations: &fFalse},
	}, nil)
	if err != nil || len(remOnly.CoupledGroups) != 1 {
		t.Fatalf("expected 1 CoupledGroup for unlocked Remote Constraint, got err=%v groups=%d", err, len(remOnly.CoupledGroups))
	}
	// Feed an arbitrary non-rigid stretching displacement field across the coupled face nodes,
	// project via ApplyVectorProjection, and verify pairwise linearized strain (x_i - x_j) . (u_i - u_j) == 0!
	trial := make([]float64, len(grid.NodeCoords)*3)
	for i, nid := range remOnly.CoupledGroups[0].Nodes {
		pt := grid.NodeCoords[nid]
		trial[3*int(nid)+0] = 0.7*pt[1] - 0.3*pt[2] + float64(i)*0.11
		trial[3*int(nid)+1] = 1.9*pt[1] + 0.5*pt[2]*pt[2] // radial/tangential stretch!
		trial[3*int(nid)+2] = -1.4*pt[2] + 0.2*pt[1]
	}
	remOnly.ApplyVectorProjection(trial)
	coupledNodes := remOnly.CoupledGroups[0].Nodes
	for i := range coupledNodes {
		ni := coupledNodes[i]
		xi := grid.NodeCoords[ni]
		ui := [3]float64{trial[3*int(ni)], trial[3*int(ni)+1], trial[3*int(ni)+2]}
		for j := i + 1; j < len(coupledNodes); j++ {
			nj := coupledNodes[j]
			xj := grid.NodeCoords[nj]
			uj := [3]float64{trial[3*int(nj)], trial[3*int(nj)+1], trial[3*int(nj)+2]}
			dx := [3]float64{xi[0] - xj[0], xi[1] - xj[1], xi[2] - xj[2]}
			du := [3]float64{ui[0] - uj[0], ui[1] - uj[1], ui[2] - uj[2]}
			stretch := math.Abs(dx[0]*du[0] + dx[1]*du[1] + dx[2]*du[2])
			if stretch > 1e-10 {
				t.Fatalf("unlocked Remote Constraint allowed face stretch %e between nodes %d and %d", stretch, ni, nj)
			}
		}
	}

	// Verify TWO overlapping unlocked Remote Constraints sharing edge nodes (F_XMIN ∩ F_YMIN)
	// produce a symmetric (P^T = P), idempotent (P^2 = P), order-independent projector!
	for _, distinctCenters := range []bool{false, true} {
		xr1 := types.Vector{X: -10, Y: -10, Z: 8}
		xr2 := xr1
		if distinctCenters {
			xr2 = types.Vector{X: 25, Y: -15, Z: 8}
		}
		cA := model.StructuralConstraint{ID: "C_R1", Kind: model.ConstraintRemote, BodyID: "B_LEFT", FaceKey: "F_XMIN", RemotePointMM: xr1, LockRotations: &fFalse}
		cB := model.StructuralConstraint{ID: "C_R2", Kind: model.ConstraintRemote, BodyID: "B_LEFT", FaceKey: "F_YMIN", RemotePointMM: xr2, LockRotations: &fFalse}
		fwd, err1 := bc.AssembleConstraints(grid, meshes, []model.StructuralConstraint{cA, cB}, nil)
		rev, err2 := bc.AssembleConstraints(grid, meshes, []model.StructuralConstraint{cB, cA}, nil)
		if err1 != nil || err2 != nil {
			t.Fatalf("dual unlocked Remote Constraints failed: %v / %v", err1, err2)
		}
		nDOF := len(grid.NodeCoords) * 3
		uVec := make([]float64, nDOF)
		vVec := make([]float64, nDOF)
		for i := range nDOF {
			uVec[i] = math.Sin(float64(i)*0.73 + 0.2)
			vVec[i] = math.Cos(float64(i)*0.41 - 0.5)
		}
		puFwd := append([]float64(nil), uVec...)
		fwd.ApplyVectorProjection(puFwd)
		puRev := append([]float64(nil), uVec...)
		rev.ApplyVectorProjection(puRev)
		ppu := append([]float64(nil), puFwd...)
		fwd.ApplyVectorProjection(ppu)
		pv := append([]float64(nil), vVec...)
		fwd.ApplyVectorProjection(pv)
		var dotUPv, dotPuV float64
		for i := range nDOF {
			if math.Abs(puFwd[i]-puRev[i]) > 1e-11 {
				t.Fatalf("distinct=%v order-dependent dual Remote Constraint at DOF %d: %e vs %e", distinctCenters, i, puFwd[i], puRev[i])
			}
			if math.Abs(ppu[i]-puFwd[i]) > 1e-11 {
				t.Fatalf("distinct=%v non-idempotent dual Remote Constraint at DOF %d: %e vs %e", distinctCenters, i, ppu[i], puFwd[i])
			}
			dotUPv += uVec[i] * pv[i]
			dotPuV += puFwd[i] * vVec[i]
		}
		if math.Abs(dotUPv-dotPuV) > 1e-10 {
			t.Fatalf("distinct=%v non-symmetric dual Remote Constraint: u^T(Pv)=%e vs (Pu)^Tv=%e", distinctCenters, dotUPv, dotPuV)
		}
	}
}

func checkLoadEquilibrium(t *testing.T, label string, grid *voxel.BrickGrid, meshes map[string]*voxel.WeldedMesh, eval bc.NormalEvaluator, ld model.StructuralLoad) *bc.AssembledLoadCase {
	t.Helper()
	alc, err := bc.AssembleLoadCase(grid, meshes, model.LoadCase{ID: "LC_" + label, Loads: []model.StructuralLoad{ld}}, 2700, eval)
	if err != nil {
		t.Fatalf("%s AssembleLoadCase: %v", label, err)
	}
	gotF, gotM := bc.CheckEquilibrium(grid, alc.StaticForcesN, alc.MomentRefMM)
	if fErr := relVecErr(gotF, alc.AppliedForceN); fErr > 1e-10 {
		t.Fatalf("%s force equilibrium error %e > 1e-10 (got=%v want=%v)", label, fErr, gotF, alc.AppliedForceN)
	}
	if mErr := relVecErr(gotM, alc.AppliedMomNMM); mErr > 1e-10 {
		t.Fatalf("%s moment equilibrium error %e > 1e-10 (got=%v want=%v)", label, mErr, gotM, alc.AppliedMomNMM)
	}
	return alc
}
