// SPDX-License-Identifier: Apache-2.0

package engine_test

import (
	"bytes"
	"encoding/binary"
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
	"oblikovati.org/generative/generative/outcome"
	"oblikovati.org/generative/generative/preview"
	"oblikovati.org/generative/generative/scheduler"
	"oblikovati.org/generative/generative/solver"
	"oblikovati.org/generative/generative/study"
	"oblikovati.org/generative/generative/ui"
	"oblikovati.org/generative/generative/voxel"
)

// storeLiveStudy makes a study from the first three bodies: a wall, a lug, and the start shape.
func storeLiveStudy(t *testing.T, h *liveHost) {
	t.Helper()
	cli := client.New(h)
	list, err := cli.Body().List()
	if err != nil || len(list.Bodies) != 3 {
		t.Fatalf("%d bodies, %v (expected the 3 bodies of e2e_m4_explore.py)", len(list.Bodies), err)
	}
	st := model.NewStudy("STUDY_1", "Live bracket")
	for i, role := range []model.BodyRole{model.RolePreserve, model.RolePreserve, model.RoleStartingShape} {
		if err := st.AssignBodyRole(list.Bodies[i].Key, list.Bodies[i].Name, role); err != nil {
			t.Fatal(err)
		}
	}
	catalog, err := study.LoadCatalog(cli)
	if err != nil {
		t.Fatal(err)
	}
	st.Materials = nil
	for _, entry := range catalog {
		if err := study.Toggle(st, entry); err != nil {
			t.Fatal(err)
		}
	}
	st.Manufacturing = []model.ManufacturingSpec{{Method: model.MethodUnrestricted, Enabled: true}, {Method: model.MethodAdditive, Enabled: true}, {Method: model.MethodMilling, Enabled: true}}
	meshes, err := preview.FetchAssignedBodyMeshes(cli, st)
	if err != nil {
		t.Fatal(err)
	}
	wall, lug := meshes[0], meshes[1]
	st.LoadCases = []model.LoadCase{{
		ID: "LC_1", Name: "Tip load",
		Constraints: []model.StructuralConstraint{{ID: "C", Kind: model.ConstraintFixed, BodyID: wall.BodyKey, FaceKey: faceFacing(t, wall, -1)}},
		Loads:       []model.StructuralLoad{{ID: "F", Kind: model.LoadForce, BodyID: lug.BodyKey, FaceKey: faceFacing(t, lug, 1), Magnitude: 6000, Direction: types.Vector{Z: -1}}},
	}}
	doc, err := model.ActiveDocumentID(cli)
	if err != nil || doc == 0 {
		t.Fatalf("active document %d, %v", doc, err)
	}
	if err := model.SaveStudySet(cli, doc, &model.StudySet{ActiveStudyID: st.ID, Studies: []*model.Study{st}, NextSeq: 1}); err != nil {
		t.Fatal(err)
	}
}

func faceFacing(t *testing.T, mesh *voxel.WeldedMesh, sign float64) string {
	t.Helper()
	for _, key := range mesh.FaceKeys {
		if s := mesh.SamplesForFace(key); len(s) > 0 && s[0].Normal[0]*sign > 0.99 {
			return key
		}
	}
	t.Fatalf("body %s has no face with normal x = %g", mesh.BodyKey, sign)
	return ""
}

// queueSpy keeps the real queue of the engine visible to the test.
type queueSpy struct{ *scheduler.Cascade }

// TestLiveStudyOnARunningHost needs OBLIKOVATI_LIVE_MCP (the MCPBridge URL) and
// OBLIKOVATI_LIVE_OUT (a folder for the report and the surfaces). livetest/e2e_m4_explore.py
// builds the part, starts this test, and imports the surfaces into the host.
func TestLiveStudyOnARunningHost(t *testing.T) {
	endpoint, out := os.Getenv("OBLIKOVATI_LIVE_MCP"), os.Getenv("OBLIKOVATI_LIVE_OUT")
	if endpoint == "" || out == "" {
		t.Skip("OBLIKOVATI_LIVE_MCP and OBLIKOVATI_LIVE_OUT are not set")
	}
	host := connectLiveHost(t, endpoint)
	storeLiveStudy(t, host)
	backend := solver.SelectBackend(nil)
	defer func() { _ = backend.Close() }()
	var log bytes.Buffer
	var queue queueSpy
	eng := engine.NewEngineWithQueue(host, slog.New(slog.NewJSONHandler(&log, nil)), backend, func(deps scheduler.Deps) engine.OutcomeQueue {
		queue = queueSpy{scheduler.New(scheduler.DefaultConfig(), deps)}
		return queue
	})
	s := &session{t: t, host: host.fakeDocumentHost, eng: eng}
	if err := eng.Start(); err != nil {
		t.Fatal(err)
	}
	s.send(wire.EnvironmentChangedEvent{Type: wire.EventEnvironmentChanged, ID: meta.EnvironmentID})
	start := time.Now()
	s.command(ui.CmdGenerate)
	all := waitForLiveOutcomes(t, host, queue)
	t.Logf("%s: %d outcomes in %v; host calls %v", backend.Info().DeviceName, len(all), time.Since(start), host.used)
	s.send(wire.FileDialogChosenEvent{Type: wire.EventFileDialogChosen, ID: "generative.report.save", Paths: []string{filepath.Join(out, "report.html")}})
	s.waitForStatus("Report saved")
	s.eng.Shutdown()
	for _, o := range all {
		m := o.Final().Metrics
		t.Logf("%s: %s, tier %d, %.3f kg, safety factor %.2f, %.3f mm, limits met %v", o.Name(), o.Status, o.Tier, m.MassKg, m.MinSafetyFactor, m.MaxDisplacementMM, o.Final().LimitsMet)
		// many triangles in one plane block the host after the import (Oblikovati/Oblikovati#4410)
		writeSTL(t, filepath.Join(out, o.ID+".stl"), preview.WeldCells(o.Final().Surface, [3]float64{}, 2.5))
	}
	if strings.Contains(log.String(), `"level":"ERROR"`) || strings.Contains(log.String(), "degrading") {
		t.Errorf("the engine reported problems:\n%s", log.String())
	}
}

func waitForLiveOutcomes(t *testing.T, host *liveHost, queue queueSpy) []outcome.Outcome {
	t.Helper()
	start, coarse := time.Now(), time.Duration(0)
	for ; time.Since(start) < 10*time.Minute; time.Sleep(100 * time.Millisecond) {
		all, busy, swept := queue.Outcomes(), false, true
		for _, o := range all {
			busy = busy || o.Status.Active()
			swept = swept && len(o.Checkpoints) > 0
		}
		if coarse == 0 && swept && len(all) > 0 {
			coarse = time.Since(start)
			t.Logf("Tier 1 in %v", coarse)
		}
		if len(all) == 0 || busy {
			continue
		}
		for _, o := range all {
			if len(o.Checkpoints) != outcome.CheckpointCount {
				t.Fatalf("%s: %s %q (expected %d checkpoints)", o.Name(), o.Status, o.Message, outcome.CheckpointCount)
			}
		}
		return all
	}
	host.mu.Lock()
	defer host.mu.Unlock()
	t.Fatalf("the study did not end; status %q", host.status)
	return nil
}

// writeSTL writes a binary STL file in millimetres.
func writeSTL(t *testing.T, path string, mesh preview.Mesh) {
	t.Helper()
	var out bytes.Buffer
	out.Write(make([]byte, 80))
	count := len(mesh.Indices) / 3
	_ = binary.Write(&out, binary.LittleEndian, uint32(count))
	for i := range count {
		var facet [12]float32 // the normal stays zero, so that the reader computes it
		for k, v := range mesh.Indices[3*i : 3*i+3] {
			for d := range 3 {
				facet[3+3*k+d] = float32(mesh.CoordsCM[3*v+d] * voxel.CMToMM)
			}
		}
		_ = binary.Write(&out, binary.LittleEndian, facet)
		_ = binary.Write(&out, binary.LittleEndian, uint16(0))
	}
	if err := os.WriteFile(path, out.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
}
