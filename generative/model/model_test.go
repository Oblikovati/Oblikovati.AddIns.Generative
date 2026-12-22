// SPDX-License-Identifier: Apache-2.0

package model_test

import (
	"encoding/json"
	"errors"
	"math"
	"testing"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
)

type fakeAttrHost struct {
	stored   map[string]types.Variant
	bodies   []wire.BodyInfo
	docs     []wire.DocumentInfo
	failSet  bool
	failGet  bool
	failList bool
}

func (f *fakeAttrHost) Call(method string, req []byte) ([]byte, error) {
	switch method {
	case wire.MethodAttributesSet:
		if f.failSet {
			return nil, errors.New("host set failed")
		}
		var args wire.SetAttributeArgs
		_ = json.Unmarshal(req, &args)
		if f.stored == nil {
			f.stored = make(map[string]types.Variant)
		}
		f.stored[args.Set+"/"+args.Name] = args.Value
		return json.Marshal(wire.AttributeResult{Found: true, Attribute: wire.AttributeInfo{Set: args.Set, Name: args.Name, Value: args.Value}})
	case wire.MethodAttributesGet:
		if f.failGet {
			return nil, errors.New("host get failed")
		}
		var args wire.GetAttributeArgs
		_ = json.Unmarshal(req, &args)
		v, ok := f.stored[args.Set+"/"+args.Name]
		if !ok {
			return []byte(`{"found":false}`), nil
		}
		return json.Marshal(wire.AttributeResult{Found: true, Attribute: wire.AttributeInfo{Set: args.Set, Name: args.Name, Value: v}})
	case wire.MethodDocumentsList:
		if f.failList {
			return nil, errors.New("host list failed")
		}
		return json.Marshal(wire.ListDocumentsResult{Documents: f.docs})
	case wire.MethodBodyList:
		if f.failList {
			return nil, errors.New("body list failed")
		}
		return json.Marshal(wire.BodyListResult{Bodies: f.bodies})
	default:
		return []byte(`{"ok":true}`), nil
	}
}

type fakeOverlapChecker struct{ hit bool }

func (f fakeOverlapChecker) BodiesOverlap(_, _ string) (bool, error) { return f.hit, nil }

func TestStudySetCRUDAndObjectiveValidation(t *testing.T) {
	set := model.NewDefaultStudySet()
	if set.ActiveStudy().Resolution.VoxelPitchMM() != 2.0 || model.ResolutionCoarse.VoxelPitchMM() != 4.0 || model.ResolutionFine.VoxelPitchMM() != 1.0 {
		t.Fatal("unexpected voxel pitch")
	}
	s2 := set.AddStudy("")
	if err := set.RenameStudy(s2.ID, "Renamed"); err != nil || s2.Name != "Renamed" {
		t.Fatalf("RenameStudy failed: %v", err)
	}
	if err := set.RenameStudy(s2.ID, ""); err == nil {
		t.Fatal("expected error for empty rename")
	}
	if err := set.RenameStudy("NOPE", "X"); err == nil {
		t.Fatal("expected error for missing study rename")
	}
	if clonedLC, err := s2.CloneLoadCase("LC_1"); err != nil || clonedLC.ID != "LC_2" {
		t.Fatalf("CloneLoadCase failed: %+v %v", clonedLC, err)
	}
	if _, err := s2.CloneLoadCase("MISSING"); err == nil {
		t.Fatal("expected error for missing load case")
	}
	for _, f := range []model.ObjectiveField{model.FieldSafetyFactor, model.FieldTargetMass, model.FieldMaxDisplacement, model.FieldMinModalHz, model.FieldMinBuckling} {
		if err := s2.SetObjectiveField(f, 1.5); err != nil {
			t.Fatalf("SetObjectiveField(%s) failed: %v", f, err)
		}
	}
	if err := s2.SetObjectiveField(model.FieldSafetyFactor, 0); err == nil {
		t.Fatal("expected error for zero safety factor")
	}
	if err := s2.SetObjectiveField(model.FieldTargetMass, -1); err == nil {
		t.Fatal("expected error for negative mass")
	}
	if err := s2.SetObjectiveField(model.FieldTargetMass, math.NaN()); err == nil {
		t.Fatal("expected error for NaN")
	}
	if err := s2.SetObjectiveField(model.ObjectiveField("bogus"), 1); err == nil {
		t.Fatal("expected error for unknown field")
	}
	if _, err := set.CloneActiveStudy(); err != nil {
		t.Fatalf("CloneActiveStudy failed: %v", err)
	}
	if err := set.DeleteStudy(set.ActiveStudyID); err != nil {
		t.Fatalf("DeleteStudy failed: %v", err)
	}
	if err := set.DeleteStudy("MISSING"); err == nil {
		t.Fatal("expected error deleting missing study")
	}
	empty := &model.StudySet{}
	if empty.ActiveStudy() != nil {
		t.Fatal("expected nil ActiveStudy on empty set")
	}
	if _, err := empty.CloneActiveStudy(); err == nil {
		t.Fatal("expected error cloning empty StudySet")
	}
}

func TestEvaluatePreCheckFullMatrix(t *testing.T) {
	if rep := model.EvaluatePreCheck(nil, nil); rep.Ready || rep.Badge != model.BadgeBlocked {
		t.Fatalf("expected blocked nil study, got %+v", rep)
	}
	st := model.NewStudy("S1", "Bracket")
	st.DesignSpace.Bodies = []model.BodyAssignment{
		{BodyID: "B1", Name: "Boss1", Role: model.RolePreserve},
		{BodyID: "B2", Name: "Keepout", Role: model.RoleObstacle},
		{BodyID: "B3", Name: "Seed", Role: model.RoleStartingShape},
	}
	st.LoadCases[0].Constraints = []model.StructuralConstraint{{ID: "C1", Name: "Fixed1", Kind: model.ConstraintFixed, BodyID: "B1", FaceKey: "B1:F1"}}
	st.LoadCases[0].Loads = []model.StructuralLoad{{ID: "L1", Name: "Force1", Kind: model.LoadForce, BodyID: "B1", FaceKey: "B1:F2", Magnitude: 500}}
	if ready := model.EvaluatePreCheck(st, fakeOverlapChecker{hit: false}); !ready.Ready || ready.Badge != model.BadgeReady {
		t.Fatalf("expected BadgeReady, got %+v", ready)
	}
	st.LoadCases[0].Loads = []model.StructuralLoad{{ID: "L1", Name: "ForceOnFixed", Kind: model.LoadForce, BodyID: "B2", FaceKey: "B1:F1", Magnitude: 100}}
	st.Manufacturing = []model.ManufacturingSpec{{Method: model.MethodMilling, Enabled: true, MinThicknessMM: 0.5, ToolDiameterMM: 1.0}}
	if blocked := model.EvaluatePreCheck(st, fakeOverlapChecker{hit: true}); blocked.Ready || blocked.ErrorCount < 3 || blocked.WarnCount < 2 {
		t.Fatalf("expected overlap/zero-strain/non-preserve/pitch findings, got %+v", blocked)
	}
}

func TestPersistenceAndRebindBodiesAndFaces(t *testing.T) {
	host := &fakeAttrHost{
		bodies: []wire.BodyInfo{{Key: "B1", Name: "RenamedBoss", FaceKeys: []string{"F_LIVE"}}},
	}
	cli := client.New(host)
	set := model.NewDefaultStudySet()
	st := set.ActiveStudy()
	st.DesignSpace.Bodies = []model.BodyAssignment{
		{BodyID: "B1", Name: "OldBoss", Role: model.RolePreserve},
		{BodyID: "B_GONE", Name: "Deleted", Role: model.RoleObstacle},
	}
	st.LoadCases[0].Constraints = []model.StructuralConstraint{{ID: "C1", BodyID: "B1", FaceKey: "F_LIVE"}, {ID: "C2", BodyID: "B1", FaceKey: "F_GONE"}}
	st.LoadCases[0].Loads = []model.StructuralLoad{{ID: "L1", BodyID: "B1", FaceKey: "F_GONE"}}

	if err := model.SaveStudySet(cli, 1, set); err != nil {
		t.Fatalf("SaveStudySet failed: %v", err)
	}
	loaded, err := model.LoadStudySet(cli, 1)
	if err != nil || loaded == nil {
		t.Fatalf("LoadStudySet failed: %v", err)
	}
	stale, err := model.RebindReferences(cli, loaded)
	if err != nil || stale != 3 {
		t.Fatalf("expected 3 stale refs (1 body + 1 constraint face + 1 load face), got stale=%d err=%v", stale, err)
	}
	if _, err := model.RebindReferences(nil, loaded); err == nil {
		t.Fatal("expected error for nil client")
	}
	host.failList = true
	if _, err := model.RebindReferences(cli, loaded); err == nil {
		t.Fatal("expected error when body.list fails")
	}
}

func TestActiveDocumentIDReturnsTheSessionID(t *testing.T) {
	host := &fakeAttrHost{}
	if id, err := model.ActiveDocumentID(client.New(host)); err != nil || id != 0 {
		t.Fatalf("no open document: id %d, error %v (expected 0)", id, err)
	}
	host.docs = []wire.DocumentInfo{{ID: 3}, {ID: 7, Active: true}}
	if id, err := model.ActiveDocumentID(client.New(host)); err != nil || id != 7 {
		t.Fatalf("id %d, error %v (expected the active document 7)", id, err)
	}
	host.failList = true
	if _, err := model.ActiveDocumentID(client.New(host)); err == nil {
		t.Fatal("the host failure is lost (expected an error)")
	}
	if _, err := model.ActiveDocumentID(nil); err == nil {
		t.Fatal("a nil client is accepted (expected an error)")
	}
}
