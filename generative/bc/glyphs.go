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
	CtrlAxisDirX       = "bc:axisDirX"
	CtrlAxisDirY       = "bc:axisDirY"
	CtrlAxisDirZ       = "bc:axisDirZ"
	CtrlLockRotations  = "bc:lockRotations"
	CtrlRemoteX        = "bc:remoteX"
	CtrlRemoteY        = "bc:remoteY"
	CtrlRemoteZ        = "bc:remoteZ"

	CtrlLoadKind    = "bc:loadKind"
	CtrlLoadRefs    = "refs:loadFace"
	CtrlLoadMag     = "bc:loadMagnitude"
	CtrlLoadDirX    = "bc:loadDirX"
	CtrlLoadDirY    = "bc:loadDirY"
	CtrlLoadDirZ    = "bc:loadDirZ"
	CtrlLoadRemoteX = "bc:loadRemoteX"
	CtrlLoadRemoteY = "bc:loadRemoteY"
	CtrlLoadRemoteZ = "bc:loadRemoteZ"
)

// ShowConstraintPanel opens the sectioned Structural Constraints TaskPanel (#8).
//
//	err := bc.ShowConstraintPanel(cli)
func ShowConstraintPanel(c *client.Client) error {
	if c == nil {
		return fmt.Errorf("bc: ShowConstraintPanel got client=nil (expected non-nil *client.Client)")
	}
	panel := wire.TaskPanelSpec{ID: TaskConstraintID, Title: "Structural Constraints", OKLabel: "Apply", Controls: constraintPanelControls()}
	_, err := c.TaskPanels().Show(panel)
	return err
}

func constraintPanelControls() []wire.PanelControlSpec {
	kinds := []string{string(model.ConstraintFixed), string(model.ConstraintPin), string(model.ConstraintFrictionless), string(model.ConstraintRemote)}
	return []wire.PanelControlSpec{
		{Kind: types.PanelAccordion, Title: "Target Geometry", Children: []wire.PanelControlSpec{
			{Kind: types.PanelDropdown, ID: CtrlConstraintKind, Text: "Type", Value: string(model.ConstraintFixed), Options: kinds},
			{Kind: types.PanelReferenceList, ID: CtrlConstraintRefs, Text: "Preserve Faces", Accepts: []string{"face", "body"}},
		}},
		{Kind: types.PanelAccordion, Title: "Pin & Remote Options", Children: constraintParamControls()},
	}
}

func constraintParamControls() []wire.PanelControlSpec {
	return []wire.PanelControlSpec{
		{Kind: types.PanelCheckBox, ID: CtrlPinRadial, Text: "Pin: Lock Radial", Value: "true"},
		{Kind: types.PanelCheckBox, ID: CtrlPinAxial, Text: "Pin: Lock Axial", Value: "true"},
		{Kind: types.PanelCheckBox, ID: CtrlPinTangent, Text: "Pin: Lock Tangential", Value: "false"},
		{Kind: types.PanelValueEditor, ID: CtrlAxisDirX, Text: "Pin Axis X", Value: "0", Min: -1e6, Max: 1e6},
		{Kind: types.PanelValueEditor, ID: CtrlAxisDirY, Text: "Pin Axis Y", Value: "0", Min: -1e6, Max: 1e6},
		{Kind: types.PanelValueEditor, ID: CtrlAxisDirZ, Text: "Pin Axis Z", Value: "0", Min: -1e6, Max: 1e6},
		{Kind: types.PanelCheckBox, ID: CtrlLockRotations, Text: "Remote: Lock Rotations", Value: "true"},
		{Kind: types.PanelValueEditor, ID: CtrlRemoteX, Text: "Remote Point X", Value: "0", Min: -1e6, Max: 1e6, Unit: "mm"},
		{Kind: types.PanelValueEditor, ID: CtrlRemoteY, Text: "Remote Point Y", Value: "0", Min: -1e6, Max: 1e6, Unit: "mm"},
		{Kind: types.PanelValueEditor, ID: CtrlRemoteZ, Text: "Remote Point Z", Value: "0", Min: -1e6, Max: 1e6, Unit: "mm"},
	}
}

// ShowLoadPanel opens the sectioned Structural Loads TaskPanel (#8).
//
//	err := bc.ShowLoadPanel(cli)
func ShowLoadPanel(c *client.Client) error {
	if c == nil {
		return fmt.Errorf("bc: ShowLoadPanel got client=nil (expected non-nil *client.Client)")
	}
	panel := wire.TaskPanelSpec{ID: TaskLoadID, Title: "Structural Loads", OKLabel: "Apply", Controls: loadPanelControls()}
	_, err := c.TaskPanels().Show(panel)
	return err
}

func loadPanelControls() []wire.PanelControlSpec {
	kinds := []string{string(model.LoadForce), string(model.LoadPressure), string(model.LoadMoment), string(model.LoadBearing), string(model.LoadGravity), string(model.LoadRemoteForce)}
	return []wire.PanelControlSpec{
		{Kind: types.PanelAccordion, Title: "Target Geometry", Children: []wire.PanelControlSpec{
			{Kind: types.PanelDropdown, ID: CtrlLoadKind, Text: "Type", Value: string(model.LoadForce), Options: kinds},
			{Kind: types.PanelReferenceList, ID: CtrlLoadRefs, Text: "Target Preserve Faces", Accepts: []string{"face", "body"}},
		}},
		{Kind: types.PanelAccordion, Title: "Load Definition", Children: []wire.PanelControlSpec{
			{Kind: types.PanelValueEditor, ID: CtrlLoadMag, Text: "Magnitude (N / MPa / N*mm / mm/s^2)", Value: "1000", Min: 0, Max: 1e9},
			{Kind: types.PanelValueEditor, ID: CtrlLoadDirX, Text: "Direction X", Value: "0", Min: -1e6, Max: 1e6},
			{Kind: types.PanelValueEditor, ID: CtrlLoadDirY, Text: "Direction Y", Value: "0", Min: -1e6, Max: 1e6},
			{Kind: types.PanelValueEditor, ID: CtrlLoadDirZ, Text: "Direction Z", Value: "-1", Min: -1e6, Max: 1e6},
			{Kind: types.PanelValueEditor, ID: CtrlLoadRemoteX, Text: "Remote Point X", Value: "0", Min: -1e6, Max: 1e6, Unit: "mm"},
			{Kind: types.PanelValueEditor, ID: CtrlLoadRemoteY, Text: "Remote Point Y", Value: "0", Min: -1e6, Max: 1e6, Unit: "mm"},
			{Kind: types.PanelValueEditor, ID: CtrlLoadRemoteZ, Text: "Remote Point Z", Value: "0", Min: -1e6, Max: 1e6, Unit: "mm"},
		}},
	}
}

// ClearBoundaryGlyphs removes all active support and load 3D ClientGraphics groups (#8).
//
//	err := bc.ClearBoundaryGlyphs(cli)
func ClearBoundaryGlyphs(c *client.Client) error {
	if c == nil {
		return fmt.Errorf("bc: ClearBoundaryGlyphs got client=nil (expected non-nil *client.Client)")
	}
	errS := c.Graphics().Delete(SupportsGraphicsID)
	errL := c.Graphics().Delete(LoadsGraphicsID)
	if errS != nil {
		return errS
	}
	return errL
}

// RenderBoundaryGlyphs draws theme-synced color-coded 3D constraint markers
// and magnitude-scaled Coral-Rose 3D load arrows in host cm units (#8).
//
//	err := bc.RenderBoundaryGlyphs(cli, grid, assembledCase)
func RenderBoundaryGlyphs(c *client.Client, grid *voxel.BrickGrid, alc *AssembledLoadCase) error {
	return RenderBoundaryGlyphsWithTheme(c, grid, alc, types.ThemeDark)
}

// RenderBoundaryGlyphsWithTheme binds 3D constraint markers and magnitude-scaled
// load arrows to semantic OverlayColorRoles via ClientGraphics.Set and deletes
// stale groups when a load case has zero supports or loads (#8).
//
//	err := bc.RenderBoundaryGlyphsWithTheme(cli, grid, assembledCase, types.ThemeLight)
func RenderBoundaryGlyphsWithTheme(c *client.Client, grid *voxel.BrickGrid, alc *AssembledLoadCase, theme types.ThemeKind) error {
	if c == nil || grid == nil || alc == nil {
		return fmt.Errorf("bc: RenderBoundaryGlyphsWithTheme got client=%v grid=%v case=%v (expected all non-nil)", c != nil, grid != nil, alc != nil)
	}
	scaleCM := glyphScaleCM(grid)
	if err := renderSupportCubes(c, grid, alc.Constraints, scaleCM, theme); err != nil {
		return err
	}
	return renderLoadArrows(c, alc.Arrows, scaleCM, theme)
}

func glyphScaleCM(grid *voxel.BrickGrid) float64 {
	dx := float64(grid.VoxelDims[0]) * grid.PitchMM
	dy := float64(grid.VoxelDims[1]) * grid.PitchMM
	dz := float64(grid.VoxelDims[2]) * grid.PitchMM
	diagCM := math.Sqrt(dx*dx+dy*dy+dz*dz) / cmToMM
	return max(diagCM*0.08, 0.25)
}

func constraintKindRole(kind model.ConstraintKind) types.OverlayColorRole {
	switch kind {
	case model.ConstraintPin:
		return types.OverlayRoleToolpathLead
	case model.ConstraintFrictionless:
		return types.OverlayRoleToolpathFeed
	case model.ConstraintRemote:
		return types.OverlayRoleDomain
	default:
		return types.OverlayRoleSupport
	}
}

// OverlayRoleFloats resolves an OverlayColorRole into [R, G, B, A] floats in [0..1] for theme.
//
//	rgba := bc.OverlayRoleFloats(types.OverlayRoleSupport, types.ThemeDark)
func OverlayRoleFloats(role types.OverlayColorRole, theme types.ThemeKind) []float32 {
	rgba, ok := role.DefaultColor(theme)
	if !ok {
		return []float32{0.08, 0.72, 0.65, 0.95}
	}
	return []float32{float32(rgba.R) / 255.0, float32(rgba.G) / 255.0, float32(rgba.B) / 255.0, 0.95}
}

var orderedConstraintKinds = []model.ConstraintKind{
	model.ConstraintFixed, model.ConstraintPin, model.ConstraintFrictionless, model.ConstraintRemote,
}

func renderSupportCubes(c *client.Client, grid *voxel.BrickGrid, cs *ConstraintSet, scaleCM float64, theme types.ThemeKind) error {
	if cs == nil || len(cs.ConstrainedNodes) == 0 {
		return c.Graphics().Delete(SupportsGraphicsID)
	}
	byKind := groupNodesByConstraintKind(cs.ConstrainedNodes)
	var nodes []wire.GraphicsNode
	for _, kind := range orderedConstraintKinds {
		if ids := byKind[kind]; len(ids) > 0 {
			coords, indices := buildSampledCubeBatch(grid, ids, scaleCM*0.18)
			role := constraintKindRole(kind)
			nodes = append(nodes, wire.GraphicsNode{
				Id: SupportsGraphicsID + "." + string(kind),
				Primitives: []wire.GraphicsPrimitive{{
					Kind: string(types.GraphicsTriangles), Coordinates: coords, Indices: indices,
					Color: OverlayRoleFloats(role, theme), ColorRole: role, ColorBinding: string(types.GraphicsColorOverall),
				}},
			})
		}
	}
	_, err := c.Graphics().Set(wire.SetClientGraphicsArgs{ClientId: SupportsGraphicsID, Nodes: nodes})
	return err
}

func groupNodesByConstraintKind(nodes []ConstraintNode) map[model.ConstraintKind][]int32 {
	out := make(map[model.ConstraintKind][]int32, 4)
	for _, cn := range nodes {
		out[cn.Kind] = append(out[cn.Kind], cn.NodeID)
	}
	return out
}

func buildSampledCubeBatch(grid *voxel.BrickGrid, nodeIDs []int32, half float64) ([]float64, []int) {
	var coords []float64
	var indices []int
	step := max(1, len(nodeIDs)/24)
	for i := 0; i < len(nodeIDs); i += step {
		pt := grid.NodeCoords[nodeIDs[i]]
		centerCM := [3]float64{pt[0] / cmToMM, pt[1] / cmToMM, pt[2] / cmToMM}
		coords, indices = appendCubeMesh(coords, indices, centerCM, half)
	}
	return coords, indices
}

func renderLoadArrows(c *client.Client, arrows []ArrowGlyph, scaleCM float64, theme types.ThemeKind) error {
	if len(arrows) == 0 {
		return c.Graphics().Delete(LoadsGraphicsID)
	}
	lineCoords, lineIdx, headCoords, headIdx := buildArrowBatches(arrows, scaleCM)
	role := types.OverlayRoleLoad
	color := OverlayRoleFloats(role, theme)
	_, err := c.Graphics().Set(wire.SetClientGraphicsArgs{
		ClientId: LoadsGraphicsID,
		Nodes: []wire.GraphicsNode{{
			Id: LoadsGraphicsID + ".node",
			Primitives: []wire.GraphicsPrimitive{
				{Kind: string(types.GraphicsLines), Coordinates: lineCoords, Indices: lineIdx, Color: color, ColorRole: role, ColorBinding: string(types.GraphicsColorOverall)},
				{Kind: string(types.GraphicsTriangles), Coordinates: headCoords, Indices: headIdx, Color: color, ColorRole: role, ColorBinding: string(types.GraphicsColorOverall)},
			},
		}},
	})
	return err
}

func buildArrowBatches(arrows []ArrowGlyph, scaleCM float64) (lineCoords []float64, lineIdx []int, headCoords []float64, headIdx []int) {
	maxMag := maxArrowMagnitude(arrows)
	for _, ar := range arrows {
		arrowLen := scaledArrowLengthCM(scaleCM, ar.Magnitude, maxMag)
		tip := [3]float64{ar.AnchorMM[0] / cmToMM, ar.AnchorMM[1] / cmToMM, ar.AnchorMM[2] / cmToMM}
		tail := voxel.Sub3(tip, voxel.Scale3(ar.Dir, arrowLen))
		neck := voxel.Sub3(tip, voxel.Scale3(ar.Dir, arrowLen*0.32))
		base := len(lineCoords) / 3
		lineCoords = append(lineCoords, tail[0], tail[1], tail[2], tip[0], tip[1], tip[2])
		lineIdx = append(lineIdx, base, base+1)
		headCoords, headIdx = appendConeHead(headCoords, headIdx, neck, tip, arrowLen*0.14)
	}
	return lineCoords, lineIdx, headCoords, headIdx
}

func maxArrowMagnitude(arrows []ArrowGlyph) float64 {
	m := 0.0
	for _, ar := range arrows {
		m = max(m, math.Abs(ar.Magnitude))
	}
	if m <= 1e-15 {
		return 1.0
	}
	return m
}

func scaledArrowLengthCM(baseCM, mag, maxMag float64) float64 {
	ratio := min(max(math.Abs(mag)/maxMag, 0.0), 1.0)
	return baseCM * (0.55 + 0.75*math.Sqrt(ratio))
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
	axis := normalize3(voxel.Sub3(tip, neck))
	u := voxel.AnyPerp3(axis)
	v := normalize3(voxel.Cross3Vec(axis, u))
	const segs = 8
	base := len(coords) / 3
	coords = append(coords, tip[0], tip[1], tip[2], neck[0], neck[1], neck[2])
	for s := range segs {
		a := 2.0 * math.Pi * float64(s) / segs
		pt := voxel.Add3(neck, voxel.Add3(voxel.Scale3(u, r*math.Cos(a)), voxel.Scale3(v, r*math.Sin(a))))
		coords = append(coords, pt[0], pt[1], pt[2])
	}
	for s := range segs {
		p0, p1 := base+2+s, base+2+(s+1)%segs
		idx = append(idx, p0, p1, base, p1, p0, base+1)
	}
	return coords, idx
}
