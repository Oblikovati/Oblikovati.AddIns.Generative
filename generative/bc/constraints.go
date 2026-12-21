// SPDX-License-Identifier: Apache-2.0

// Package bc assembles multi-load-case structural constraints (Fixed,
// Frictionless, Pin, Remote Constraint) into per-node orthogonal 3x3 projection
// operators P_i and structural loads (Force, Pressure, Moment, Bearing,
// Gravity, Remote Force) into exact equilibrium nodal force vectors and 3D
// ClientGraphics glyphs (M2-F08 #8).
package bc

import (
	"fmt"

	"oblikovati.org/api/client"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/voxel"
)

const cmToMM = 10.0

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
}

// ClosestNormals batch-projects pointsMM onto faceKey and evaluates outward unit normals.
//
//	normals, err := bc.HostNormalEvaluator{Client: cli}.ClosestNormals("B1", "F1", pts)
func (h HostNormalEvaluator) ClosestNormals(bodyKey, faceKey string, pointsMM [][3]float64) ([][3]float64, error) {
	if h.Client == nil || len(pointsMM) == 0 {
		return nil, nil
	}
	flatCM := make([]float64, len(pointsMM)*3)
	for i, p := range pointsMM {
		flatCM[3*i], flatCM[3*i+1], flatCM[3*i+2] = p[0]/cmToMM, p[1]/cmToMM, p[2]/cmToMM
	}
	cp, err := h.Client.Body().FaceEvaluate(wire.FaceEvaluateArgs{
		BodyKey: bodyKey, FaceKey: faceKey, Mode: wire.FaceEvalClosestPoint, Inputs: flatCM,
	})
	if err != nil || len(cp.UVs) != len(pointsMM)*2 {
		return nil, err
	}
	nm, err := h.Client.Body().FaceEvaluate(wire.FaceEvaluateArgs{
		BodyKey: bodyKey, FaceKey: faceKey, Mode: wire.FaceEvalNormalAtParam, Inputs: cp.UVs,
	})
	if err != nil || len(nm.Normals) != len(pointsMM)*3 {
		return nil, err
	}
	return unpackUnitNormals(nm.Normals), nil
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

// ConstraintSet holds per-node 3x3 orthogonal projectors P_i for all nodes in a BrickGrid.
type ConstraintSet struct {
	Projectors       []Mat3
	ConstrainedNodes []ConstraintNode
}

// ApplyProjector multiplies P_i * v for nodeID.
//
//	pv := cs.ApplyProjector(12, [3]float64{1, 2, 3})
func (cs *ConstraintSet) ApplyProjector(nodeID int, v [3]float64) [3]float64 {
	p := cs.Projectors[nodeID]
	return mulMat3Vec(p, v)
}

// AssembleConstraints builds per-node 3x3 orthogonal projection operators P_i
// across all constraints in lc (#8).
//
//	cset, err := bc.AssembleConstraints(grid, meshes, loadCase.Constraints, nil)
func AssembleConstraints(grid *voxel.BrickGrid, meshes map[string]*voxel.WeldedMesh, specs []model.StructuralConstraint, eval NormalEvaluator) (*ConstraintSet, error) {
	if grid == nil {
		return nil, fmt.Errorf("bc: AssembleConstraints got nil BrickGrid")
	}
	cs := &ConstraintSet{Projectors: make([]Mat3, len(grid.NodeCoords))}
	for i := range cs.Projectors {
		cs.Projectors[i] = IdentityMat3
	}
	for _, sc := range specs {
		if err := applySingleConstraint(cs, grid, meshes[sc.BodyID], sc, eval); err != nil {
			return nil, err
		}
	}
	return cs, nil
}

func applySingleConstraint(cs *ConstraintSet, grid *voxel.BrickGrid, mesh *voxel.WeldedMesh, sc model.StructuralConstraint, eval NormalEvaluator) error {
	targets, samples, err := findFaceTargetNodes(grid, mesh, sc.BodyID, sc.FaceKey)
	if err != nil {
		return err
	}
	switch sc.Kind {
	case model.ConstraintFixed:
		lockNodesWithProjector(cs, targets, sc.Kind, ZeroMat3)
	case model.ConstraintFrictionless:
		applyFrictionlessProjectors(cs, grid, sc, targets, eval)
	case model.ConstraintPin:
		applyPinProjectors(cs, grid, sc, targets, samples)
	case model.ConstraintRemote:
		applyRemoteConstraint(cs, grid, sc, targets)
	default:
		return fmt.Errorf("bc: unknown constraint kind %q on %q (expected fixed|frictionless|pin|remote)", sc.Kind, sc.ID)
	}
	return nil
}

func lockNodesWithProjector(cs *ConstraintSet, targets []faceNodeMatch, kind model.ConstraintKind, proj Mat3) {
	for _, t := range targets {
		composed := composeOrthogonalProjectors(cs.Projectors[t.nodeID], proj)
		cs.Projectors[t.nodeID] = composed
		cs.ConstrainedNodes = append(cs.ConstrainedNodes, ConstraintNode{NodeID: t.nodeID, Kind: kind, Projector: composed})
	}
}

func applyFrictionlessProjectors(cs *ConstraintSet, grid *voxel.BrickGrid, sc model.StructuralConstraint, targets []faceNodeMatch, eval NormalEvaluator) {
	normals := resolveTargetNormals(grid, sc.BodyID, sc.FaceKey, targets, eval)
	for i, t := range targets {
		p := subtractRank1Projector(IdentityMat3, normals[i])
		composed := composeOrthogonalProjectors(cs.Projectors[t.nodeID], p)
		cs.Projectors[t.nodeID] = composed
		cs.ConstrainedNodes = append(cs.ConstrainedNodes, ConstraintNode{NodeID: t.nodeID, Kind: sc.Kind, Projector: composed})
	}
}

func applyPinProjectors(cs *ConstraintSet, grid *voxel.BrickGrid, sc model.StructuralConstraint, targets []faceNodeMatch, samples []voxel.FaceSample) {
	axisOrig, axisDir := inferCylinderAxis(sc, samples)
	lockRad, lockAx, lockTan := sc.PinLocks()
	for _, t := range targets {
		pt := grid.NodeCoords[t.nodeID]
		er, et, ez := cylindricalFrame(pt, axisOrig, axisDir, t.normal)
		p := buildPinProjector(er, et, ez, lockRad, lockAx, lockTan)
		composed := composeOrthogonalProjectors(cs.Projectors[t.nodeID], p)
		cs.Projectors[t.nodeID] = composed
		cs.ConstrainedNodes = append(cs.ConstrainedNodes, ConstraintNode{NodeID: t.nodeID, Kind: sc.Kind, Projector: composed})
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

func applyRemoteConstraint(cs *ConstraintSet, grid *voxel.BrickGrid, sc model.StructuralConstraint, targets []faceNodeMatch) {
	lockRot := sc.LockRotations == nil || *sc.LockRotations
	if lockRot {
		// Locked remote reference point (u_R = 0, theta_R = 0) rigidifies u_i = 0.
		lockNodesWithProjector(cs, targets, sc.Kind, ZeroMat3)
		return
	}
	// Pin-remote (u_R = 0, theta_R free): u_i = theta_R x (x_i - x_R) => radial arm locked!
	xr := [3]float64{sc.RemotePointMM.X, sc.RemotePointMM.Y, sc.RemotePointMM.Z}
	for _, t := range targets {
		arm := subVec(grid.NodeCoords[t.nodeID], xr)
		p := IdentityMat3
		if norm3(arm) > 1e-9 {
			p = subtractRank1Projector(p, normalize3(arm))
		}
		composed := composeOrthogonalProjectors(cs.Projectors[t.nodeID], p)
		cs.Projectors[t.nodeID] = composed
		cs.ConstrainedNodes = append(cs.ConstrainedNodes, ConstraintNode{NodeID: t.nodeID, Kind: sc.Kind, Projector: composed})
	}
}
