// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"fmt"
	"testing"

	"oblikovati.org/api/wire"
)

// fakeSketch answers the sketch, parameter, and work plane calls of a Part. It counts the
// degrees of freedom as the difference of unknowns and constraint equations.
type fakeSketch struct {
	entities   []wire.AddSketchEntityArgs
	dimensions []wire.AddDimensionArgs
	params     []wire.ParameterInfo
	planes     []wire.CreateWorkPlaneArgs
	dof        []int // per sketch
	points     map[uint64]int
	lastID     uint64
	profiles   []wire.ProfileInfo
	loose      int // more degrees of freedom than the constraints leave
	err        error
}

func (s *fakeSketch) answer(t *testing.T, method string, req []byte) (any, bool) {
	switch method {
	case wire.MethodParametersList:
		return wire.ListParametersResult{Parameters: s.params}, true
	case wire.MethodParametersAdd:
		a := decode[wire.ParameterSetArgs](t, req)
		s.params = append(s.params, wire.ParameterInfo{Name: a.Name, Expression: a.Expression})
		return s.params[len(s.params)-1], true
	case wire.MethodWorkPlanesCreate:
		s.planes = append(s.planes, decode[wire.CreateWorkPlaneArgs](t, req))
		return wire.CreateWorkPlaneResult{Index: 3, Healthy: true}, true
	case wire.MethodSketchCreate:
		s.dof = append(s.dof, 0)
		return wire.CreateSketchResult{SketchIndex: len(s.dof) - 1}, true
	case wire.MethodSketchAddEntity:
		return s.addEntity(decode[wire.AddSketchEntityArgs](t, req)), true
	case wire.MethodSketchProfiles:
		return wire.ListProfilesResult{Profiles: s.profiles}, true
	}
	return s.answerConstraint(t, method, req)
}

func (s *fakeSketch) addEntity(a wire.AddSketchEntityArgs) wire.AddSketchEntityResult {
	s.entities = append(s.entities, a)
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
	s.dof[a.SketchIndex] += 2 * len(a.PointExprs)
	switch a.Kind {
	case "circle":
		s.dof[a.SketchIndex]++
	case "arc":
		s.dof[a.SketchIndex]-- // both ends are at the same distance from the center
	}
	return res
}

func (s *fakeSketch) answerConstraint(t *testing.T, method string, req []byte) (any, bool) {
	switch method {
	case wire.MethodSketchAddConstraint:
		a := decode[wire.AddConstraintArgs](t, req)
		equations := 2
		switch a.Kind {
		case "ground":
			equations = 2 * max(s.points[a.Entities[0]], 1)
		case "verticalAlign", "horizontalAlign":
			equations = 1
		}
		s.dof[a.SketchIndex] -= equations
		return wire.AddConstraintResult{Kind: a.Kind}, true
	case wire.MethodSketchAddDimension:
		a := decode[wire.AddDimensionArgs](t, req)
		s.dimensions = append(s.dimensions, a)
		s.dof[a.SketchIndex]--
		return wire.AddDimensionResult{Kind: a.Kind}, true
	case wire.MethodSketchConstraintStatus:
		i := decode[wire.SketchArgs](t, req).SketchIndex
		return wire.ConstraintStatusResult{Status: fmt.Sprint(s.dof[i]), DOF: s.dof[i] + s.loose}, true
	}
	return nil, false
}
