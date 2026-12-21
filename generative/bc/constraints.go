// SPDX-License-Identifier: Apache-2.0

// Package bc assembles multi-load-case structural constraints (Fixed,
// Frictionless, Pin, Remote Constraint) into per-node orthogonal 3x3 projection
// operators P_i and structural loads (Force, Pressure, Moment, Bearing,
// Gravity, Remote Force) into exact equilibrium nodal force vectors and 3D
// ClientGraphics glyphs (M2-F08 #8).
package bc

import (
	"fmt"
	"log/slog"

	"oblikovati.org/api/client"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/voxel"
)

const cmToMM = voxel.CMToMM

// Mat3 is a symmetric or general 3x3 nodal projection matrix in row-major order.
type Mat3 [9]float64

// IdentityMat3 is the unconstrained 3x3 identity projector (free node).
var IdentityMat3 = Mat3{1, 0, 0, 0, 1, 0, 0, 0, 1}

// ZeroMat3 is the fully locked 3x3 zero projector (Fixed / Rigid Remote support).
var ZeroMat3 = Mat3{}

// NormalEvaluator evaluates exact surface normals on CAD faces (implemented by
// HostNormalEvaluator over Body.FaceEvaluate, or nil to use facet normals).
type NormalEvaluator interface {
	ClosestNormals(bodyKey, faceKey string, pointsMM [][3]float64) ([][3]float64, error)
}

// HostNormalEvaluator queries Body.FaceEvaluate (closestPoint + normalAtParam)
// on the Oblikovati host (#8).
type HostNormalEvaluator struct {
	Client *client.Client
	Logger *slog.Logger
}

// ClosestNormals batch-projects pointsMM onto faceKey and evaluates outward unit normals.
//
//	normals, err := bc.HostNormalEvaluator{Client: cli}.ClosestNormals("B1", "F1", pts)
func (h HostNormalEvaluator) ClosestNormals(bodyKey, faceKey string, pointsMM [][3]float64) ([][3]float64, error) {
	if h.Client == nil || len(pointsMM) == 0 {
		return nil, nil
	}
	cp, err := h.Client.Body().FaceEvaluate(wire.FaceEvaluateArgs{
		BodyKey: bodyKey, FaceKey: faceKey, Mode: wire.FaceEvalClosestPoint, Inputs: flattenPointsCM(pointsMM),
	})
	if err != nil || len(cp.UVs) != len(pointsMM)*2 {
		h.logFallback(bodyKey, faceKey, err)
		return nil, err
	}
	nm, err := h.Client.Body().FaceEvaluate(wire.FaceEvaluateArgs{
		BodyKey: bodyKey, FaceKey: faceKey, Mode: wire.FaceEvalNormalAtParam, Inputs: cp.UVs,
	})
	if err != nil || len(nm.Normals) != len(pointsMM)*3 {
		h.logFallback(bodyKey, faceKey, err)
		return nil, err
	}
	return unpackUnitNormals(nm.Normals), nil
}

func flattenPointsCM(pointsMM [][3]float64) []float64 {
	flatCM := make([]float64, len(pointsMM)*3)
	for i, p := range pointsMM {
		flatCM[3*i], flatCM[3*i+1], flatCM[3*i+2] = p[0]/cmToMM, p[1]/cmToMM, p[2]/cmToMM
	}
	return flatCM
}

func (h HostNormalEvaluator) logFallback(bodyKey, faceKey string, err error) {
	if h.Logger != nil && err != nil {
		h.Logger.Warn("bc: FaceEvaluate failed; degrading to welded facet normals", "bodyKey", bodyKey, "faceKey", faceKey, "err", err)
	}
}

func unpackUnitNormals(flat []float64) [][3]float64 {
	out := make([][3]float64, len(flat)/3)
	for i := range out {
		out[i] = normalize3([3]float64{flat[3*i], flat[3*i+1], flat[3*i+2]})
	}
	return out
}

// ConstraintNode records a constrained hex8 node and its local projector P_i.
type ConstraintNode struct {
	NodeID    int32
	Kind      model.ConstraintKind
	Projector Mat3
}

// CoupledMode is one orthonormal rigid-rotation displacement mode over CoupledGroup.Nodes.
type CoupledMode [][3]float64

// CoupledGroup constrains a disjoint set of face nodes to an exact orthonormal
// subspace (such as the <= 3-DOF rigid-rotation subspace {theta_R x (x_i - x_R)}
// of an unlocked Remote Constraint; #8).
type CoupledGroup struct {
	Nodes []int32
	Basis []CoupledMode
}

// ConstraintSet holds per-node 3x3 orthogonal projectors P_i and any multi-node
// CoupledGroups for all active nodes in a BrickGrid.
type ConstraintSet struct {
	Projectors       []Mat3
	DiagProjectors   []Mat3
	CoupledGroups    []CoupledGroup
	ConstrainedNodes []ConstraintNode
}

// ApplyProjector multiplies P_i * v for nodeID.
//
//	pv := cs.ApplyProjector(12, [3]float64{1, 2, 3})
func (cs *ConstraintSet) ApplyProjector(nodeID int, v [3]float64) [3]float64 {
	p := cs.Projectors[nodeID]
	return mulMat3Vec(p, v)
}

// ApplyVectorProjection projects a full 3N nodal vector in-place onto the feasible
// displacement subspace across both per-node projectors and coupled remote groups (#8).
//
//	cs.ApplyVectorProjection(vec)
func (cs *ConstraintSet) ApplyVectorProjection(v []float64) {
	for nid, p := range cs.Projectors {
		if p == IdentityMat3 {
			continue
		}
		b := 3 * nid
		out := mulMat3Vec(p, [3]float64{v[b], v[b+1], v[b+2]})
		v[b], v[b+1], v[b+2] = out[0], out[1], out[2]
	}
	ApplyCoupledGroupsInPlace(cs.CoupledGroups, v)
}

// ApplyCoupledGroupsInPlace projects coupled face DOFs in v onto each group's orthonormal basis.
//
//	bc.ApplyCoupledGroupsInPlace(cset.CoupledGroups, vec)
func ApplyCoupledGroupsInPlace(groups []CoupledGroup, v []float64) {
	for _, g := range groups {
		projectOneCoupledGroup(g, v)
	}
}

func projectOneCoupledGroup(g CoupledGroup, v []float64) {
	coeffs := coupledModeCoeffs(g, v)
	for _, nid := range g.Nodes {
		b := 3 * int(nid)
		v[b], v[b+1], v[b+2] = 0, 0, 0
	}
	for k, mode := range g.Basis {
		for i, nid := range g.Nodes {
			b := 3 * int(nid)
			v[b], v[b+1], v[b+2] = v[b]+coeffs[k]*mode[i][0], v[b+1]+coeffs[k]*mode[i][1], v[b+2]+coeffs[k]*mode[i][2]
		}
	}
}

func coupledModeCoeffs(g CoupledGroup, v []float64) []float64 {
	coeffs := make([]float64, len(g.Basis))
	for k, mode := range g.Basis {
		for i, nid := range g.Nodes {
			b := 3 * int(nid)
			coeffs[k] += mode[i][0]*v[b] + mode[i][1]*v[b+1] + mode[i][2]*v[b+2]
		}
	}
	return coeffs
}

// AssembleConstraints builds per-node 3x3 orthogonal projection operators P_i
// and coupled kinematic groups across all constraints in specs (#8).
//
//	cset, err := bc.AssembleConstraints(grid, meshes, loadCase.Constraints, nil)
func AssembleConstraints(grid *voxel.BrickGrid, meshes map[string]*voxel.WeldedMesh, specs []model.StructuralConstraint, eval NormalEvaluator) (*ConstraintSet, error) {
	if grid == nil {
		return nil, fmt.Errorf("bc: AssembleConstraints got grid=nil (expected non-nil *voxel.BrickGrid)")
	}
	cs := newIdentityConstraintSet(len(grid.NodeCoords))
	var unlocked []unlockedRemoteSpec
	for _, sc := range specs {
		rem, err := applyOrCollectConstraint(cs, grid, meshes[sc.BodyID], sc, eval)
		if err != nil {
			return nil, err
		}
		if rem != nil {
			unlocked = append(unlocked, *rem)
		}
	}
	assembleUnlockedRemoteComponents(cs, grid, unlocked)
	return cs, nil
}

func newIdentityConstraintSet(n int) *ConstraintSet {
	cs := &ConstraintSet{Projectors: make([]Mat3, n), DiagProjectors: make([]Mat3, n)}
	for i := range n {
		cs.Projectors[i], cs.DiagProjectors[i] = IdentityMat3, IdentityMat3
	}
	return cs
}

func isUnlockedRemote(sc model.StructuralConstraint) bool {
	return sc.Kind == model.ConstraintRemote && sc.LockRotations != nil && !*sc.LockRotations
}

func applyOrCollectConstraint(cs *ConstraintSet, grid *voxel.BrickGrid, mesh *voxel.WeldedMesh, sc model.StructuralConstraint, eval NormalEvaluator) (*unlockedRemoteSpec, error) {
	targets, samples, err := findFaceTargetNodes(grid, mesh, sc.BodyID, sc.FaceKey)
	if err != nil {
		return nil, err
	}
	if isUnlockedRemote(sc) {
		return newUnlockedRemoteSpec(sc, targets), nil
	}
	return nil, applyLocalConstraint(cs, grid, sc, targets, samples, eval)
}

func newUnlockedRemoteSpec(sc model.StructuralConstraint, targets []faceNodeMatch) *unlockedRemoteSpec {
	set := make(map[int32]bool, len(targets))
	for _, t := range targets {
		set[t.nodeID] = true
	}
	return &unlockedRemoteSpec{
		xr:      [3]float64{sc.RemotePointMM.X, sc.RemotePointMM.Y, sc.RemotePointMM.Z},
		targets: targets,
		nodeSet: set,
	}
}

func applyLocalConstraint(cs *ConstraintSet, grid *voxel.BrickGrid, sc model.StructuralConstraint, targets []faceNodeMatch, samples []voxel.FaceSample, eval NormalEvaluator) error {
	switch sc.Kind {
	case model.ConstraintFixed, model.ConstraintRemote:
		lockNodesWithProjector(cs, targets, sc.Kind, ZeroMat3)
	case model.ConstraintFrictionless:
		applyFrictionlessProjectors(cs, grid, sc, targets, eval)
	case model.ConstraintPin:
		applyPinProjectors(cs, grid, sc, targets, samples)
	default:
		return fmt.Errorf("bc: unknown constraint kind %q on %q (expected fixed|frictionless|pin|remote)", sc.Kind, sc.ID)
	}
	return nil
}

func setNodeProjector(cs *ConstraintSet, nid int32, kind model.ConstraintKind, p Mat3) {
	composed := ComposeOrthogonalProjectors(cs.Projectors[nid], p)
	cs.Projectors[nid] = composed
	cs.DiagProjectors[nid] = ComposeOrthogonalProjectors(cs.DiagProjectors[nid], p)
	cs.ConstrainedNodes = append(cs.ConstrainedNodes, ConstraintNode{NodeID: nid, Kind: kind, Projector: composed})
}

func lockNodesWithProjector(cs *ConstraintSet, targets []faceNodeMatch, kind model.ConstraintKind, proj Mat3) {
	for _, t := range targets {
		setNodeProjector(cs, t.nodeID, kind, proj)
	}
}

func applyFrictionlessProjectors(cs *ConstraintSet, grid *voxel.BrickGrid, sc model.StructuralConstraint, targets []faceNodeMatch, eval NormalEvaluator) {
	normals := resolveTargetNormals(grid, sc.BodyID, sc.FaceKey, targets, eval)
	for i, t := range targets {
		setNodeProjector(cs, t.nodeID, sc.Kind, subtractRank1Projector(IdentityMat3, normals[i]))
	}
}

func applyPinProjectors(cs *ConstraintSet, grid *voxel.BrickGrid, sc model.StructuralConstraint, targets []faceNodeMatch, samples []voxel.FaceSample) {
	axisOrig, axisDir := inferCylinderAxis(sc, samples)
	lockRad, lockAx, lockTan := sc.PinLocks()
	for _, t := range targets {
		pt := grid.NodeCoords[t.nodeID]
		er, et, ez := cylindricalFrame(pt, axisOrig, axisDir, t.normal)
		setNodeProjector(cs, t.nodeID, sc.Kind, buildPinProjector(er, et, ez, lockRad, lockAx, lockTan))
	}
}

func buildPinProjector(er, et, ez [3]float64, lockRad, lockAx, lockTan bool) Mat3 {
	p := IdentityMat3
	if lockRad {
		p = subtractRank1Projector(p, er)
	}
	if lockAx {
		p = subtractRank1Projector(p, ez)
	}
	if lockTan {
		p = subtractRank1Projector(p, et)
	}
	return p
}
