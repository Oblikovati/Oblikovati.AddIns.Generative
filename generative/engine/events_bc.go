// SPDX-License-Identifier: Apache-2.0

package engine

import (
	"fmt"
	"strings"

	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/preview"
	"oblikovati.org/generative/generative/voxel"
)

func (e *Engine) clearTargetSelection() {
	e.mu.Lock()
	e.drafts.target.bodyKey = ""
	e.drafts.target.faceKeys = nil
	e.drafts.target.faceRefs = nil
	e.mu.Unlock()
}

func (e *Engine) handleBCPanelStringControl(ev wire.PanelValueChangedEvent) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	switch ev.ControlId {
	case bc.CtrlConstraintKind:
		e.drafts.constraint.kind = model.ConstraintKind(ev.Value)
	case bc.CtrlLoadKind:
		e.drafts.load.kind = model.LoadKind(ev.Value)
	default:
		return e.applyConstraintBoolControl(ev.ControlId, parsePanelBool(ev.Value))
	}
	return true
}

func (e *Engine) applyConstraintBoolControl(ctrlID string, flag bool) bool {
	switch ctrlID {
	case bc.CtrlPinRadial:
		e.drafts.constraint.pinRadial = flag
	case bc.CtrlPinAxial:
		e.drafts.constraint.pinAxial = flag
	case bc.CtrlPinTangent:
		e.drafts.constraint.pinTangent = flag
	case bc.CtrlLockRotations:
		e.drafts.constraint.lockRotations = flag
	default:
		return false
	}
	return true
}

func parsePanelBool(raw string) bool {
	v := strings.ToLower(strings.TrimSpace(raw))
	return v == "true" || v == "1" || v == "yes"
}

func parseEntityReferences(refs []string) (string, []string, []faceTargetRef) {
	var bodyKey string
	var faces []string
	var pairs []faceTargetRef
	for _, r := range refs {
		b, f := splitEntityReference(r)
		if b != "" && bodyKey == "" {
			bodyKey = b
		}
		if b != "" && f != "" {
			faces = append(faces, f)
			pairs = append(pairs, faceTargetRef{bodyKey: b, faceKey: f})
		}
	}
	return bodyKey, faces, pairs
}

func splitEntityReference(raw string) (string, string) {
	trimmed := strings.TrimPrefix(strings.TrimPrefix(strings.TrimSpace(raw), "face:"), "body:")
	if b, f, ok := strings.Cut(trimmed, ":"); ok && b != "" && f != "" {
		return b, f
	}
	return trimmed, ""
}

func (e *Engine) applyBCDraftNumericEdit(ctrlID string, val float64) bool {
	if e.applyConstraintNumericEdit(ctrlID, val) {
		return true
	}
	return e.applyLoadNumericEdit(ctrlID, val)
}

func (e *Engine) applyConstraintNumericEdit(ctrlID string, val float64) bool {
	if setVecAxis(&e.drafts.constraint.axisDir, ctrlID, bc.CtrlAxisDirX, bc.CtrlAxisDirY, bc.CtrlAxisDirZ, val) {
		return true
	}
	return setVecAxis(&e.drafts.constraint.remoteMM, ctrlID, bc.CtrlRemoteX, bc.CtrlRemoteY, bc.CtrlRemoteZ, val)
}

func (e *Engine) applyLoadNumericEdit(ctrlID string, val float64) bool {
	if ctrlID == bc.CtrlLoadMag {
		e.drafts.load.magnitude = val
		return true
	}
	if setVecAxis(&e.drafts.load.dir, ctrlID, bc.CtrlLoadDirX, bc.CtrlLoadDirY, bc.CtrlLoadDirZ, val) {
		return true
	}
	return setVecAxis(&e.drafts.load.remoteMM, ctrlID, bc.CtrlLoadRemoteX, bc.CtrlLoadRemoteY, bc.CtrlLoadRemoteZ, val)
}

func setVecAxis(dst *[3]float64, ctrlID, idX, idY, idZ string, val float64) bool {
	switch ctrlID {
	case idX:
		dst[0] = val
	case idY:
		dst[1] = val
	case idZ:
		dst[2] = val
	default:
		return false
	}
	return true
}

func resolveTargetLoadCase(st *model.Study, activeID string) *model.LoadCase {
	if st == nil || len(st.LoadCases) == 0 {
		return nil
	}
	for i := range st.LoadCases {
		if st.LoadCases[i].ID == activeID {
			return &st.LoadCases[i]
		}
	}
	return &st.LoadCases[0]
}

func (e *Engine) applyConstraintDraft(st *model.Study, lcID string, target targetDraft, draft constraintDraft) {
	refs, ok := e.resolveDraftFaceTargets(st, target, true)
	if !ok {
		return
	}
	e.mu.Lock()
	lc := resolveTargetLoadCase(st, lcID)
	for _, ref := range refs {
		lc.Constraints = append(lc.Constraints, buildConstraintSpec(len(lc.Constraints)+1, ref.bodyKey, ref.faceKey, draft))
	}
	e.mu.Unlock()
	e.finishBCUpdate()
}

func buildConstraintSpec(seq int, bodyKey, faceKey string, d constraintDraft) model.StructuralConstraint {
	id := fmt.Sprintf("C_%d", seq)
	r, a, t, lr := d.pinRadial, d.pinAxial, d.pinTangent, d.lockRotations
	return model.StructuralConstraint{
		ID: id, Name: string(d.kind) + " " + id, Kind: d.kind, BodyID: bodyKey, FaceKey: faceKey,
		LockRadial: &r, LockAxial: &a, LockTangent: &t, LockRotations: &lr,
		AxisDir:       types.Vector{X: d.axisDir[0], Y: d.axisDir[1], Z: d.axisDir[2]},
		RemotePointMM: types.Vector{X: d.remoteMM[0], Y: d.remoteMM[1], Z: d.remoteMM[2]},
	}
}

func (e *Engine) applyLoadDraft(st *model.Study, lcID string, target targetDraft, draft loadDraft) {
	refs, ok := e.resolveDraftFaceTargets(st, target, draft.kind != model.LoadGravity)
	if !ok {
		return
	}
	e.mu.Lock()
	lc := resolveTargetLoadCase(st, lcID)
	for _, ref := range refs {
		id := fmt.Sprintf("L_%d", len(lc.Loads)+1)
		lc.Loads = append(lc.Loads, model.StructuralLoad{
			ID: id, Name: string(draft.kind) + " " + id, Kind: draft.kind,
			BodyID: ref.bodyKey, FaceKey: ref.faceKey, Magnitude: draft.magnitude,
			Direction:     types.Vector{X: draft.dir[0], Y: draft.dir[1], Z: draft.dir[2]},
			RemotePointMM: types.Vector{X: draft.remoteMM[0], Y: draft.remoteMM[1], Z: draft.remoteMM[2]},
		})
	}
	e.mu.Unlock()
	e.finishBCUpdate()
}

func (e *Engine) finishBCUpdate() {
	e.persistStudies()
	e.logIfErr("sync workbench", e.syncWorkbench())
	e.refreshBoundaryGlyphs()
	e.logIfErr("refresh preview", e.refreshPreviewIfActive())
}

func (e *Engine) resolveDraftFaceTargets(st *model.Study, target targetDraft, needFace bool) ([]faceTargetRef, bool) {
	if st == nil || len(st.LoadCases) == 0 {
		return nil, false
	}
	if !needFace {
		return []faceTargetRef{{}}, true
	}
	if len(target.faceRefs) > 0 {
		return target.faceRefs, true
	}
	if target.bodyKey == "" {
		return nil, false
	}
	_, allFaces, err := e.resolveBodyTarget(target.bodyKey)
	if err != nil || len(allFaces) == 0 {
		e.logIfErr("resolve body faces for boundary condition", err)
		return nil, false
	}
	return []faceTargetRef{{bodyKey: target.bodyKey, faceKey: allFaces[0]}}, true
}

func (e *Engine) refreshBoundaryGlyphs() {
	e.mu.Lock()
	st, lcID, theme := e.studies.ActiveStudy(), e.activeLoadCaseID, e.themeKind
	e.mu.Unlock()
	lc := resolveTargetLoadCase(st, lcID)
	if !hasRenderableBCs(st, lc) {
		e.logIfErr("clear stale boundary glyphs", bc.ClearBoundaryGlyphs(e.client))
		return
	}
	e.assembleAndDrawGlyphs(st, *lc, theme)
}

func hasRenderableBCs(st *model.Study, lc *model.LoadCase) bool {
	return st != nil && lc != nil && len(st.Materials) > 0 && (len(lc.Constraints) > 0 || len(lc.Loads) > 0)
}

func (e *Engine) assembleAndDrawGlyphs(st *model.Study, lc model.LoadCase, theme types.ThemeKind) {
	meshes, err := preview.FetchAssignedBodyMeshes(e.client, st)
	if err != nil || len(meshes) == 0 {
		e.logIfErr("fetch meshes for boundary glyphs", err)
		return
	}
	grid, err := e.backend.Voxelize(voxel.DomainInput{
		Meshes: meshes, PitchMM: max(st.Resolution.VoxelPitchMM(), 2.0), SymmetryPlanes: st.DesignSpace.SymmetryPlanes,
	})
	if err != nil {
		e.logger.Warn("generative: voxelize for boundary glyphs failed", "loadCase", lc.ID, "err", err)
		return
	}
	eval := bc.HostNormalEvaluator{Client: e.client, Logger: e.logger}
	alc, err := bc.AssembleLoadCase(grid, preview.IndexMeshesByKey(meshes), lc, st.Materials[0].DensityKgM3, eval)
	if err != nil {
		e.logger.Warn("generative: assemble load case for boundary glyphs failed", "loadCase", lc.ID, "err", err)
		return
	}
	e.logIfErr("render boundary glyphs", bc.RenderBoundaryGlyphsWithTheme(e.client, grid, alc, theme))
}
