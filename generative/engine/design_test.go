// SPDX-License-Identifier: Apache-2.0

package engine_test

import (
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/brep"
	"oblikovati.org/generative/generative/brep/breptest"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
	"oblikovati.org/generative/generative/outcome/outcometest"
	"oblikovati.org/generative/generative/ui"
	"oblikovati.org/generative/generative/voxel"
)

// cadCall selects the calls that the fake CAD host answers.
func cadCall(method string) bool {
	group, _, _ := strings.Cut(method, ".")
	return slices.Contains([]string{"features", "brep", "transaction", "sketch", "parameters", "workPlanes"}, group) || method == wire.MethodBodyList
}

// ribDensity is a rib of 16 x 12 x 10 mm on the side of the Boss (40 x 10 x 10 mm).
func ribDensity(t *testing.T) *voxel.DesignSnapshot {
	t.Helper()
	grid, err := voxel.BuildBrickGridCPU(voxel.DomainInput{PitchMM: 1, PaddingMM: 2, Meshes: []*voxel.WeldedMesh{
		voxel.BuildBoxMesh("B1", model.RolePreserve, [3]float64{}, [3]float64{40, 10, 10}),
		voxel.BuildBoxMesh("SPACE", model.RoleStartingShape, [3]float64{8, 10, 0}, [3]float64{32, 26, 10}),
	}})
	if err != nil {
		t.Fatal(err)
	}
	rho := make([]float64, grid.ActiveElementCount())
	grid.ForEachSolidVoxel(func(e, x, y, z int, flag voxel.VoxelFlag) {
		p := grid.VoxelCenterMM(x, y, z)
		outside := max(math.Abs(p[0]-20)-8, p[1]-22)
		rho[e] = min(max(0.5-outside, 0.02), 1)
		if flag == voxel.FlagPreserve {
			rho[e] = 1
		}
	})
	snap, err := voxel.NewDesignSnapshot(grid, rho)
	if err != nil {
		t.Fatal(err)
	}
	return snap
}

// designSession has a complete sweep with one common design, and a fake CAD host. The Bolt
// is far from the design.
func designSession(t *testing.T, edit func(all []outcome.Outcome)) (*session, brep.DesignSolid) {
	t.Helper()
	s := newSession(t)
	s.host.mu.Lock()
	s.host.cad = breptest.NewHost(t, "B1", "B2")
	s.host.cad.Bodies[0].FaceKeys = []string{"F1", "F2"}
	s.host.mu.Unlock()
	s.generateWithResults()
	snap, all := ribDensity(t), outcometest.Sweep()
	for i := range all {
		for k := range all[i].Checkpoints {
			all[i].Checkpoints[k].Design, all[i].Checkpoints[k].Level = snap, 0.45
		}
	}
	if edit != nil {
		edit(all)
	}
	s.queue.publish(all)
	return s, brep.DesignSolid{Snapshot: snap, Level: 0.45, Meshes: s.queue.problem.Meshes}
}

func (s *session) waitForText(part string) {
	s.t.Helper()
	s.waitFor(part, func() bool {
		return slices.ContainsFunc(s.host.status, func(text string) bool { return strings.Contains(text, part) })
	})
}

func TestDesignFromOutcomeAddsASolid(t *testing.T) {
	s, design := designSession(t, nil)
	solid, _, err := brep.BuildSolid(design, brep.PatchCoarse)
	if err != nil {
		t.Fatal(err)
	}
	s.host.mu.Lock()
	s.host.cad.Volumes[-1], s.host.cad.RefuseHandle = solid.VolumeMM3()/1e3, true
	s.host.mu.Unlock()
	s.set(ui.CtrlPatchDensity, "Coarse")
	s.command(ui.CmdDesignSolid)
	s.command(ui.CmdDesignSolid)
	s.waitForText("A design operation runs")
	s.waitForText("because the host refused the joined solid")
	s.waitFor("the preview is closed", func() bool { return len(s.host.cad.Added) == 1 && !s.host.docks[ui.OutcomeDockID] })
}

func TestSketchAndExtrudeNeedsACutOutcome(t *testing.T) {
	s, design := designSession(t, func(all []outcome.Outcome) { all[2].Spec.Method = model.MethodTwoAxisCut })
	plate, err := design.ExtractPlate(2)
	if err != nil {
		t.Fatal(err)
	}
	s.host.mu.Lock()
	for _, r := range plate.Regions {
		s.host.cad.Sketch.Profiles = append(s.host.cad.Sketch.Profiles, wire.ProfileInfo{Area: r.AreaMM2() / 100, Closed: true, Holes: len(r.Holes)})
	}
	s.host.mu.Unlock()
	s.set(ui.CtrlOutcomeTable, "OUT_1")
	s.command(ui.CmdDesignPlate)
	s.waitForText("needs an outcome of the 2-axis cutting method")
	s.set(ui.CtrlOutcomeTable, "OUT_3")
	s.command(ui.CmdDesignPlate)
	s.waitForText("is now 2 native features")
}

func TestExportMeshSavesTheSelectedOutcome(t *testing.T) {
	s, _ := designSession(t, nil)
	folder := t.TempDir()
	for _, c := range []struct{ file, want string }{{"part.stl", "Mesh saved"}, {"part.step", "gave no design"}, {"missing/part.obj", "write mesh"}} {
		s.command(ui.CmdExportMesh)
		s.send(wire.FileDialogChosenEvent{Type: wire.EventFileDialogChosen, ID: "generative.mesh.export", Paths: []string{filepath.Join(folder, c.file)}})
		s.waitForText(c.want)
	}
	s.send(wire.FileDialogChosenEvent{Type: wire.EventFileDialogChosen, ID: "generative.mesh.export", Paths: []string{filepath.Join(folder, "late.stl")}})
	s.waitForText("Click Export Mesh again")
	if info, err := os.Stat(filepath.Join(folder, "part.stl")); err != nil || info.Size() < 1000 {
		t.Fatalf("file %v, err %v (expected a mesh)", info, err)
	}
}

func TestDesignCommandsExplainWhatIsMissing(t *testing.T) {
	s := newSession(t)
	s.command(ui.CmdDesignSolid)
	s.waitForText("Select an outcome with a result first")
	broken, _ := designSession(t, func(all []outcome.Outcome) {
		for i := range all {
			for k := range all[i].Checkpoints {
				all[i].Checkpoints[k].Broken = true
			}
		}
	})
	broken.command(ui.CmdDesignSolid)
	broken.waitForText("does not connect the loads")
}

func TestADesignStaysInTheDocumentOfItsStudy(t *testing.T) {
	s, _ := designSession(t, nil)
	s.command(ui.CmdDesignSolid)
	s.activate(8)
	s.waitForText("another document is active now")
	s.host.mu.Lock()
	defer s.host.mu.Unlock()
	if len(s.host.cad.Added) != 0 {
		t.Fatalf("%d features in the wrong document (expected 0)", len(s.host.cad.Added))
	}
}
