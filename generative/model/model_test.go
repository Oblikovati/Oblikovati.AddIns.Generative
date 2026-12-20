// SPDX-License-Identifier: Apache-2.0

package model_test

import (
	"encoding/json"
	"errors"
	"testing"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
)

type fakeAttrHost struct {
	stored  map[string]types.Variant
	failSet bool
	failGet bool
}

func (f *fakeAttrHost) Call(method string, req []byte) ([]byte, error) {
	switch method {
	case wire.MethodAttributesSet:
		if f.failSet {
			return nil, errors.New("host set failed")
		}
		var args wire.SetAttributeArgs
		if err := json.Unmarshal(req, &args); err != nil {
			return nil, err
		}
		if f.stored == nil {
			f.stored = make(map[string]types.Variant)
		}
		f.stored[args.Set+"/"+args.Name] = args.Value
		return json.Marshal(wire.AttributeResult{
			Found:     true,
			Attribute: wire.AttributeInfo{Set: args.Set, Name: args.Name, Value: args.Value},
		})
	case wire.MethodAttributesGet:
		if f.failGet {
			return nil, errors.New("host get failed")
		}
		var args wire.GetAttributeArgs
		if err := json.Unmarshal(req, &args); err != nil {
			return nil, err
		}
		v, ok := f.stored[args.Set+"/"+args.Name]
		if !ok {
			return []byte(`{"found":false}`), nil
		}
		return json.Marshal(wire.AttributeResult{
			Found:     true,
			Attribute: wire.AttributeInfo{Set: args.Set, Name: args.Name, Value: v},
		})
	default:
		return []byte(`{"ok":true}`), nil
	}
}

func TestStudySetLifecycleAndClone(t *testing.T) {
	set := model.NewDefaultStudySet()
	active := set.ActiveStudy()
	if active == nil || active.ID != "STUDY_1" {
		t.Fatalf("unexpected default study: %+v", active)
	}
	s2 := set.AddStudy("")
	if s2.ID != "STUDY_2" || set.ActiveStudy().ID != "STUDY_2" {
		t.Fatalf("AddStudy failed: %+v", s2)
	}
	s2.DesignSpace.Bodies = append(s2.DesignSpace.Bodies, model.BodyAssignment{
		BodyID: "BODY_1", Name: "Mount", Role: model.RolePreserve,
	})
	cloned, err := set.CloneActiveStudy()
	if err != nil {
		t.Fatalf("CloneActiveStudy failed: %v", err)
	}
	cloned.DesignSpace.Bodies[0].BodyID = "BODY_MUTATED"
	if s2.DesignSpace.Bodies[0].BodyID != "BODY_1" {
		t.Fatal("CloneActiveStudy aliased source slice")
	}

	empty := &model.StudySet{}
	if empty.ActiveStudy() != nil {
		t.Fatal("expected nil ActiveStudy for empty set")
	}
	if _, err := empty.CloneActiveStudy(); err == nil {
		t.Fatal("expected error cloning empty StudySet")
	}
}

func TestEvaluatePreCheckErrorsAndReady(t *testing.T) {
	nilRep := model.EvaluatePreCheck(nil)
	if nilRep.Ready || nilRep.ErrorCount != 1 {
		t.Fatalf("expected error for nil study, got %+v", nilRep)
	}

	st := model.NewStudy("S1", "Bracket")
	rep := model.EvaluatePreCheck(st)
	if rep.Ready || rep.ErrorCount < 3 {
		t.Fatalf("default study should fail Pre-Check (missing preserve/constraint/load), got %+v", rep)
	}

	st.DesignSpace.Bodies = []model.BodyAssignment{
		{BodyID: "B1", Name: "Boss1", Role: model.RolePreserve},
		{BodyID: "B2", Name: "Keepout", Role: model.RoleObstacle},
		{BodyID: "B3", Name: "Seed", Role: model.RoleStartingShape},
	}
	st.LoadCases[0].Constraints = []model.StructuralConstraint{
		{ID: "C1", Name: "Fixed1", Kind: model.ConstraintFixed, FaceKey: "B1:F1"},
	}
	st.LoadCases[0].Loads = []model.StructuralLoad{
		{ID: "L1", Name: "Force1", Kind: model.LoadForce, FaceKey: "B1:F2", Magnitude: 500, Direction: model.Vec3{Z: -1}},
	}
	readyRep := model.EvaluatePreCheck(st)
	if !readyRep.Ready || readyRep.ErrorCount != 0 {
		t.Fatalf("expected ready study, got %+v", readyRep)
	}
}

func TestEvaluatePreCheckEdgeDiagnostics(t *testing.T) {
	st := model.NewStudy("S_EDGE", "Edge")
	st.DesignSpace.Bodies = []model.BodyAssignment{
		{BodyID: "B1", Role: model.RolePreserve},
		{BodyID: "B1", Role: model.RoleObstacle},
	}
	st.LoadCases = nil
	st.Objective = model.Objective{
		Goal:              model.GoalMaximizeStiffness,
		SafetyFactor:      0,
		TargetMassKg:      0,
		MaxDisplacementMM: -1,
	}
	st.Materials = []model.MaterialCandidate{{ID: "BAD", Name: "Bad", YoungsMPa: -1, Poisson: 0.6}}
	st.Manufacturing = nil

	rep := model.EvaluatePreCheck(st)
	if rep.Ready || rep.ErrorCount < 5 || rep.WarnCount == 0 {
		t.Fatalf("expected multiple errors and warnings, got %+v", rep)
	}

	st.Materials = nil
	repNoMat := model.EvaluatePreCheck(st)
	if repNoMat.ErrorCount == 0 {
		t.Fatal("expected NO_MATERIALS error")
	}
}

func TestStudySetPersistenceRoundTrip(t *testing.T) {
	host := &fakeAttrHost{}
	cli := client.New(host)

	none, err := model.LoadStudySet(cli, 0)
	if err != nil || none != nil {
		t.Fatalf("expected (nil, nil) on empty doc, got (%+v, %v)", none, err)
	}

	set := model.NewDefaultStudySet()
	set.ActiveStudy().DesignSpace.Bodies = []model.BodyAssignment{
		{BodyID: "B1", Name: "Lug", Role: model.RolePreserve},
	}
	if err := model.SaveStudySet(cli, 1, set); err != nil {
		t.Fatalf("SaveStudySet failed: %v", err)
	}

	loaded, err := model.LoadStudySet(cli, 1)
	if err != nil || loaded == nil {
		t.Fatalf("LoadStudySet failed: loaded=%+v err=%v", loaded, err)
	}
	if loaded.ActiveStudyID != "STUDY_1" || len(loaded.ActiveStudy().DesignSpace.Bodies) != 1 {
		t.Fatalf("round-trip mismatch: %+v", loaded)
	}
}

func TestStudySetPersistenceErrors(t *testing.T) {
	if _, err := model.MarshalStudySet(nil); err == nil {
		t.Fatal("expected error marshaling nil StudySet")
	}
	if _, err := model.UnmarshalStudySet(nil); err == nil {
		t.Fatal("expected error unmarshaling empty bytes")
	}
	if _, err := model.UnmarshalStudySet([]byte(`{bad`)); err == nil {
		t.Fatal("expected error on invalid JSON")
	}
	if _, err := model.UnmarshalStudySet([]byte(`{"schemaVersion":99}`)); err == nil {
		t.Fatal("expected error on unsupported schemaVersion")
	}
	if err := model.SaveStudySet(nil, 0, model.NewDefaultStudySet()); err == nil {
		t.Fatal("expected error for nil client in SaveStudySet")
	}
	if _, err := model.LoadStudySet(nil, 0); err == nil {
		t.Fatal("expected error for nil client in LoadStudySet")
	}

	host := &fakeAttrHost{failSet: true, failGet: true}
	cli := client.New(host)
	if err := model.SaveStudySet(cli, 0, model.NewDefaultStudySet()); err == nil {
		t.Fatal("expected host set error")
	}
	if _, err := model.LoadStudySet(cli, 0); err == nil {
		t.Fatal("expected host get error")
	}

	host.failGet = false
	host.stored = map[string]types.Variant{
		model.AttributeSetName + "/" + model.AttributePayloadName: types.IntegerVariant(42),
	}
	if _, err := model.LoadStudySet(cli, 0); err == nil {
		t.Fatal("expected type mismatch error for integer attribute")
	}
}
