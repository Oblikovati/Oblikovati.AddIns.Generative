// SPDX-License-Identifier: Apache-2.0

package breptest

import (
	"testing"

	"oblikovati.org/api/wire"
)

// Sketch answers the sketch, parameter, and work plane calls of a Part. It counts the
// degrees of freedom as the difference of unknowns and constraint equations.
type Sketch struct {
	Entities   []wire.AddSketchEntityArgs
	Dimensions []wire.AddDimensionArgs
	Params     []wire.ParameterInfo
	Planes     []wire.CreateWorkPlaneArgs
	DOF        []int // per sketch
	points     map[uint64]int
	lastID     uint64
	Profiles   []wire.ProfileInfo
	Loose      int // more degrees of freedom than the constraints leave
}

func (s *Sketch) handlers(t testing.TB) map[string]handler {
	return map[string]handler{
		wire.MethodParametersList:      func([]byte) (any, error) { return wire.ListParametersResult{Parameters: s.Params}, nil },
		wire.MethodParametersAdd:       on(t, s.addParameter),
		wire.MethodWorkPlanesCreate:    on(t, s.addPlane),
		wire.MethodSketchCreate:        on(t, s.create),
		wire.MethodSketchAddEntity:     on(t, s.addEntity),
		wire.MethodSketchAddConstraint: on(t, s.addConstraint),
		wire.MethodSketchAddDimension:  on(t, s.addDimension),
		wire.MethodSketchProfiles:      func([]byte) (any, error) { return wire.ListProfilesResult{Profiles: s.Profiles}, nil },
		wire.MethodSketchConstraintStatus: on(t, func(a wire.SketchArgs) (any, error) {
			return wire.ConstraintStatusResult{DOF: s.DOF[a.SketchIndex] + s.Loose}, nil
		}),
	}
}

func (s *Sketch) addParameter(a wire.ParameterSetArgs) (any, error) {
	info := wire.ParameterInfo{Name: a.Name, Expression: a.Expression}
	s.Params = append(s.Params, info)
	return info, nil
}

func (s *Sketch) addPlane(a wire.CreateWorkPlaneArgs) (any, error) {
	s.Planes = append(s.Planes, a)
	return wire.CreateWorkPlaneResult{Index: 3, Healthy: true}, nil
}

func (s *Sketch) create(wire.CreateSketchArgs) (any, error) {
	s.DOF = append(s.DOF, 0)
	return wire.CreateSketchResult{SketchIndex: len(s.DOF) - 1}, nil
}

// shapeFreedom is the difference to two unknowns for each point: a circle has a radius, and
// the ends of an arc have the same distance from the center.
var shapeFreedom = map[string]int{"circle": 1, "arc": -1}

func (s *Sketch) addEntity(a wire.AddSketchEntityArgs) (any, error) {
	s.Entities = append(s.Entities, a)
	if s.points == nil {
		s.points = map[uint64]int{}
	}
	res := wire.AddSketchEntityResult{Kind: a.Kind}
	for range a.PointExprs {
		s.lastID++
		res.PointIDs = append(res.PointIDs, s.lastID)
	}
	s.lastID++
	res.EntityID = s.lastID
	s.points[res.EntityID] = len(a.PointExprs)
	s.DOF[a.SketchIndex] += 2*len(a.PointExprs) + shapeFreedom[a.Kind]
	return res, nil
}

func (s *Sketch) addConstraint(a wire.AddConstraintArgs) (any, error) {
	equations := 2
	switch a.Kind {
	case "ground":
		equations = 2 * max(s.points[a.Entities[0]], 1)
	case "verticalAlign", "horizontalAlign":
		equations = 1
	}
	s.DOF[a.SketchIndex] -= equations
	return wire.AddConstraintResult{Kind: a.Kind}, nil
}

func (s *Sketch) addDimension(a wire.AddDimensionArgs) (any, error) {
	s.Dimensions = append(s.Dimensions, a)
	s.DOF[a.SketchIndex]--
	return wire.AddDimensionResult{Kind: a.Kind}, nil
}
