// SPDX-License-Identifier: Apache-2.0

package engine_test

import (
	"log/slog"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/engine"
	"oblikovati.org/generative/generative/meta"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/preview"
	"oblikovati.org/generative/generative/scheduler"
	"oblikovati.org/generative/generative/solver"
	"oblikovati.org/generative/generative/ui"
	"oblikovati.org/generative/generative/voxel"
)

// designTools maps the calls of a promotion to MCPBridge tools.
var designTools = map[string]string{
	wire.MethodFeaturesList: "list_feature_kinds", wire.MethodFeaturesAdd: "add_feature",
	wire.MethodTransactionBegin: "transaction_begin", wire.MethodTransactionEnd: "transaction_end", wire.MethodTransactionAbort: "transaction_abort",
	wire.MethodBrepCreateFromDefinition: "brep_create_from_definition", wire.MethodBrepDescribe: "brep_describe",
	wire.MethodSketchCreate: "create_sketch", wire.MethodSketchAddEntity: "add_sketch_entity", wire.MethodSketchAddConstraint: "add_sketch_constraint",
	wire.MethodSketchAddDimension: "add_sketch_dimension", wire.MethodSketchConstraintStatus: "get_sketch_constraint_status", wire.MethodSketchProfiles: "list_sketch_profiles",
	wire.MethodParametersList: "list_parameters", wire.MethodParametersAdd: "add_parameter", wire.MethodWorkPlanesCreate: "create_work_plane",
}

// liveDesignHost also sends the calls of a promotion to the running host.
type liveDesignHost struct{ *liveHost }

func (h *liveDesignHost) Call(method string, req []byte) ([]byte, error) {
	tool, ok := designTools[method]
	if !ok {
		return h.liveHost.Call(method, req)
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	h.used[tool]++
	return h.tool(tool, req)
}

// storeLiveLink makes a study from the bodies of e2e_m5_design.py: two bushings, the pins in
// their bores, and the start shape.
func storeLiveLink(t *testing.T, h *liveDesignHost) {
	t.Helper()
	cli := client.New(h)
	roles := []model.BodyRole{model.RolePreserve, model.RolePreserve, model.RoleObstacle, model.RoleObstacle, model.RoleStartingShape}
	list, err := cli.Body().List()
	if err != nil || len(list.Bodies) != len(roles) {
		t.Fatalf("%d bodies, %v (expected the %d bodies of e2e_m5_design.py)", len(list.Bodies), err, len(roles))
	}
	st := model.NewStudy("STUDY_1", "Live link")
	for i, role := range roles {
		if err := st.AssignBodyRole(list.Bodies[i].Key, list.Bodies[i].Name, role); err != nil {
			t.Fatal(err)
		}
	}
	st.Manufacturing = []model.ManufacturingSpec{{Method: model.MethodTwoAxisCut, Enabled: true}, {Method: model.MethodUnrestricted, Enabled: true}}
	meshes, err := preview.FetchAssignedBodyMeshes(cli, st)
	if err != nil {
		t.Fatal(err)
	}
	st.LoadCases = []model.LoadCase{{
		ID: "LC_1", Name: "Side load",
		Constraints: []model.StructuralConstraint{{ID: "C", Kind: model.ConstraintFixed, BodyID: meshes[0].BodyKey, FaceKey: roundFace(t, meshes[0])}},
		Loads:       []model.StructuralLoad{{ID: "F", Kind: model.LoadForce, BodyID: meshes[1].BodyKey, FaceKey: roundFace(t, meshes[1]), Magnitude: 3000, Direction: types.Vector{Y: -1}}},
	}}
	doc, err := model.ActiveDocumentID(cli)
	if err != nil || doc == 0 {
		t.Fatalf("active document %d, %v", doc, err)
	}
	if err := model.SaveStudySet(cli, doc, &model.StudySet{ActiveStudyID: st.ID, Studies: []*model.Study{st}, NextSeq: 1}); err != nil {
		t.Fatal(err)
	}
}

func roundFace(t *testing.T, mesh *voxel.WeldedMesh) string {
	t.Helper()
	for _, key := range mesh.FaceKeys {
		if s := mesh.SamplesForFace(key); len(s) > 0 && s[0].Normal[2]*s[0].Normal[2] < 0.1 {
			return key
		}
	}
	t.Fatalf("body %s has no face parallel to Z", mesh.BodyKey)
	return ""
}

// designResult waits for the status line that ends a promotion.
func designResult(t *testing.T, h *liveDesignHost, start string) string {
	t.Helper()
	for begin := time.Now(); time.Since(begin) < 15*time.Minute; time.Sleep(200 * time.Millisecond) {
		h.mu.Lock()
		last := h.status[len(h.status)-1]
		h.mu.Unlock()
		if strings.Contains(last, start) && !strings.Contains(last, "in preparation") {
			return last
		}
	}
	t.Fatalf("no end of the promotion of %s", start)
	return ""
}

// TestLiveDesignOnARunningHost makes a plate, a solid, and two mesh files from computed
// outcomes. livetest/e2e_m5_design.py builds the part, starts this test, and takes pictures.
// OBLIKOVATI_LIVE_DENSITY is the density of the solid; without it, Coarse is used.
func TestLiveDesignOnARunningHost(t *testing.T) {
	endpoint, out := os.Getenv("OBLIKOVATI_LIVE_MCP"), os.Getenv("OBLIKOVATI_LIVE_OUT")
	if endpoint == "" || out == "" {
		t.Skip("OBLIKOVATI_LIVE_MCP and OBLIKOVATI_LIVE_OUT are not set")
	}
	host := &liveDesignHost{connectLiveHost(t, endpoint)}
	storeLiveLink(t, host)
	backend := solver.SelectBackend(nil)
	defer func() { _ = backend.Close() }()
	var queue queueSpy
	eng := engine.NewEngineWithQueue(host, slog.New(slog.DiscardHandler), backend, func(deps scheduler.Deps) engine.OutcomeQueue {
		queue = queueSpy{scheduler.New(scheduler.DefaultConfig(), deps)}
		return queue
	})
	s := &session{t: t, host: host.fakeDocumentHost, eng: eng}
	if err := eng.Start(); err != nil {
		t.Fatal(err)
	}
	defer eng.Shutdown()
	s.send(wire.EnvironmentChangedEvent{Type: wire.EventEnvironmentChanged, ID: meta.EnvironmentID})
	s.command(ui.CmdGenerate)
	density := os.Getenv("OBLIKOVATI_LIVE_DENSITY")
	if density == "" {
		density = "Coarse"
	}
	s.set(ui.CtrlPatchDensity, density)
	for _, o := range waitForLiveOutcomes(t, host.liveHost, queue) {
		s.set(ui.CtrlOutcomeTable, o.ID)
		s.command(ui.CmdExportMesh)
		s.send(wire.FileDialogChosenEvent{Type: wire.EventFileDialogChosen, ID: "generative.mesh.export", Paths: []string{filepath.Join(out, o.ID+".stl")}})
		s.waitForText("Mesh saved: " + filepath.Join(out, o.ID+".stl"))
		command := ui.CmdDesignSolid
		if o.Spec.Method == model.MethodTwoAxisCut {
			command = ui.CmdDesignPlate
		}
		s.command(command)
		result := designResult(t, host, o.Name())
		t.Run(o.ID, func(t *testing.T) { checkLiveDesign(t, result) })
	}
	t.Logf("host calls %v", host.used)
}

func checkLiveDesign(t *testing.T, result string) {
	t.Helper()
	// The schema of brep_create_from_definition refuses the poles of each surface.
	if strings.Contains(result, "tool brep_create_from_definition") && strings.Contains(result, "invalid params") {
		t.Skip("no solid: blocked by Oblikovati/Oblikovati.AddIns.MCPBridge#112")
	}
	if !strings.Contains(result, " is now ") {
		t.Fatalf("no design: %s", result)
	}
	t.Log(result)
}
