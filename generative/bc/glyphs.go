// SPDX-License-Identifier: Apache-2.0

package bc

import (
	"fmt"
	"math"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/voxel"
)

const (
	// SupportsGraphicsID identifies the 3D constraint markers ClientGraphics group.
	SupportsGraphicsID = "generative.bc.supports"
	// LoadsGraphicsID identifies the 3D load arrows ClientGraphics group.
	LoadsGraphicsID = "generative.bc.loads"
	// TaskConstraintID identifies the floating Structural Constraints TaskPanel (#8).
	TaskConstraintID = "generative.task.constraint"
	// TaskLoadID identifies the floating Structural Loads TaskPanel (#8).
	TaskLoadID = "generative.task.load"

	// TaskPanel control identifiers for interactive constraint and load creation (#8).
	CtrlConstraintKind = "bc:constraintKind"
	CtrlConstraintRefs = "refs:constraintFace"
	CtrlPinRadial      = "bc:pinRadial"
	CtrlPinAxial       = "bc:pinAxial"
	CtrlPinTangent     = "bc:pinTangent"
	CtrlLoadKind       = "bc:loadKind"
	CtrlLoadRefs       = "refs:loadFace"
	CtrlLoadMag        = "bc:loadMagnitude"
	CtrlLoadDirX       = "bc:loadDirX"
	CtrlLoadDirY       = "bc:loadDirY"
	CtrlLoadDirZ       = "bc:loadDirZ"
)

var (
	supportGlyphColor = []float32{0.18, 0.72, 0.98, 0.95}
	loadArrowColor    = []float32{0.96, 0.34, 0.16, 0.95}
)

// ShowConstraintPanel opens the floating Structural Constraints TaskPanel (#8).
//
//	err := bc.ShowConstraintPanel(cli)
func ShowConstraintPanel(c *client.Client) error {
	if c == nil {
		return fmt.Errorf("bc: ShowConstraintPanel got nil client (expected non-nil *client.Client)")
	}
	panel := wire.TaskPanelSpec{
		ID:      TaskConstraintID,
		Title:   "Structural Constraints",
		OKLabel: "Apply",
		Controls: []wire.PanelControlSpec{
			{Kind: types.PanelDropdown, ID: CtrlConstraintKind, Text: "Type", Value: string(model.ConstraintFixed),
				Options: []string{string(model.ConstraintFixed), string(model.ConstraintPin), string(model.ConstraintFrictionless), string(model.ConstraintRemote)}},
			{Kind: types.PanelReferenceList, ID: CtrlConstraintRefs, Text: "Preserve Faces", Accepts: []string{"face", "body"}},
			{Kind: types.PanelCheckBox, ID: CtrlPinRadial, Text: "Pin: Lock Radial", Value: "true"},
			{Kind: types.PanelCheckBox, ID: CtrlPinAxial, Text: "Pin: Lock Axial", Value: "true"},
			{Kind: types.PanelCheckBox, ID: CtrlPinTangent, Text: "Pin: Lock Tangential", Value: "false"},
		},
	}
	_, err := c.TaskPanels().Show(panel)
	return err
}

// ShowLoadPanel opens the floating Structural Loads TaskPanel (#8).
//
//	err := bc.ShowLoadPanel(cli)
func ShowLoadPanel(c *client.Client) error {
	if c == nil {
		return fmt.Errorf("bc: ShowLoadPanel got nil client (expected non-nil *client.Client)")
	}
	panel := wire.TaskPanelSpec{
		ID:      TaskLoadID,
		Title:   "Structural Loads",
		OKLabel: "Apply",
		Controls: []wire.PanelControlSpec{
			{Kind: types.PanelDropdown, ID: CtrlLoadKind, Text: "Type", Value: string(model.LoadForce),
				Options: []string{string(model.LoadForce), string(model.LoadPressure), string(model.LoadMoment), string(model.LoadBearing), string(model.LoadGravity), string(model.LoadRemoteForce)}},
			{Kind: types.PanelReferenceList, ID: CtrlLoadRefs, Text: "Target Preserve Faces", Accepts: []string{"face", "body"}},
			{Kind: types.PanelValueEditor, ID: CtrlLoadMag, Text: "Magnitude", Value: "1000", Min: 0, Max: 1e9, Unit: "N"},
			{Kind: types.PanelValueEditor, ID: CtrlLoadDirX, Text: "Direction X", Value: "0", Min: -1e6, Max: 1e6},
			{Kind: types.PanelValueEditor, ID: CtrlLoadDirY, Text: "Direction Y", Value: "0", Min: -1e6, Max: 1e6},
			{Kind: types.PanelValueEditor, ID: CtrlLoadDirZ, Text: "Direction Z", Value: "-1", Min: -1e6, Max: 1e6},
		},
	}
	_, err := c.TaskPanels().Show(panel)
	return err
}

// RenderBoundaryGlyphs draws color-coded 3D constraint markers via Graphics.AddMesh
// and scaled 3D load arrows via Graphics.AddLines + AddMesh in host cm units (#8).
//
//	err := bc.RenderBoundaryGlyphs(cli, grid, assembledCase)
func RenderBoundaryGlyphs(c *client.Client, grid *voxel.BrickGrid, alc *AssembledLoadCase) error {
	if c == nil || grid == nil || alc == nil {
		return fmt.Errorf("bc: RenderBoundaryGlyphs got nil argument (client=%v grid=%v case=%v)", c != nil, grid != nil, alc != nil)
	}
	scaleCM := glyphScaleCM(grid)
	if err := renderSupportCubes(c, grid, alc.Constraints, scaleCM); err != nil {
		return err
	}
	return renderLoadArrows(c, alc.Arrows, scaleCM)
}

func glyphScaleCM(grid *voxel.BrickGrid) float64 {
	dx := float64(grid.VoxelDims[0]) * grid.PitchMM
	dy := float64(grid.VoxelDims[1]) * grid.PitchMM
	dz := float64(grid.VoxelDims[2]) * grid.PitchMM
	diagCM := math.Sqrt(dx*dx+dy*dy+dz*dz) / cmToMM
	return max(diagCM*0.08, 0.25)
}

func renderSupportCubes(c *client.Client, grid *voxel.BrickGrid, cs *ConstraintSet, scaleCM float64) error {
	if cs == nil || len(cs.ConstrainedNodes) == 0 {
		return nil
	}
	var coords []float64
	var indices []int
	step := max(1, len(cs.ConstrainedNodes)/24)
	half := scaleCM * 0.18
	for i := 0; i < len(cs.ConstrainedNodes); i += step {
		pt := grid.NodeCoords[cs.ConstrainedNodes[i].NodeID]
		centerCM := [3]float64{pt[0] / cmToMM, pt[1] / cmToMM, pt[2] / cmToMM}
		coords, indices = appendCubeMesh(coords, indices, centerCM, half)
	}
	_, err := c.Graphics().AddMesh(SupportsGraphicsID, coords, indices, supportGlyphColor)
	return err
}

func renderLoadArrows(c *client.Client, arrows []ArrowGlyph, scaleCM float64) error {
	if len(arrows) == 0 {
		return nil
	}
	var lineCoords, headCoords []float64
	var lineIdx, headIdx []int
	for _, ar := range arrows {
		tip := [3]float64{ar.AnchorMM[0] / cmToMM, ar.AnchorMM[1] / cmToMM, ar.AnchorMM[2] / cmToMM}
		tail := subVec(tip, scaleVec(ar.Dir, scaleCM))
		neck := subVec(tip, scaleVec(ar.Dir, scaleCM*0.32))
		base := len(lineCoords) / 3
		lineCoords = append(lineCoords, tail[0], tail[1], tail[2], tip[0], tip[1], tip[2])
		lineIdx = append(lineIdx, base, base+1)
		headCoords, headIdx = appendConeHead(headCoords, headIdx, neck, tip, scaleCM*0.14)
	}
	if _, err := c.Graphics().AddLines(LoadsGraphicsID+".shafts", lineCoords, lineIdx, loadArrowColor); err != nil {
		return err
	}
	_, err := c.Graphics().AddMesh(LoadsGraphicsID+".heads", headCoords, headIdx, loadArrowColor)
	return err
}

var unitCubeFaces = [6][4]int{{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}}

func appendCubeMesh(coords []float64, idx []int, c [3]float64, h float64) ([]float64, []int) {
	base := len(coords) / 3
	for _, oz := range [2]float64{-h, h} {
		coords = append(coords,
			c[0]-h, c[1]-h, c[2]+oz,
			c[0]+h, c[1]-h, c[2]+oz,
			c[0]+h, c[1]+h, c[2]+oz,
			c[0]-h, c[1]+h, c[2]+oz,
		)
	}
	for _, f := range unitCubeFaces {
		idx = append(idx, base+f[0], base+f[1], base+f[2], base+f[0], base+f[2], base+f[3])
	}
	return coords, idx
}

func appendConeHead(coords []float64, idx []int, neck, tip [3]float64, r float64) ([]float64, []int) {
	axis := normalize3(subVec(tip, neck))
	u := anyPerp(axis)
	v := normalize3(crossVec(axis, u))
	const segs = 8
	base := len(coords) / 3
	coords = append(coords, tip[0], tip[1], tip[2], neck[0], neck[1], neck[2])
	for s := range segs {
		a := 2.0 * math.Pi * float64(s) / segs
		pt := addVec(neck, addVec(scaleVec(u, r*math.Cos(a)), scaleVec(v, r*math.Sin(a))))
		coords = append(coords, pt[0], pt[1], pt[2])
	}
	for s := range segs {
		p0, p1 := base+2+s, base+2+(s+1)%segs
		idx = append(idx, p0, p1, base, p1, p0, base+1)
	}
	return coords, idx
}
