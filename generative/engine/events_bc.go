// SPDX-License-Identifier: Apache-2.0

package engine

import (
	"fmt"
	"strings"

	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/model"
)

func (e *Engine) handleBCPanelStringControl(ev wire.PanelValueChangedEvent) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	switch ev.ControlId {
	case bc.CtrlConstraintKind:
		e.draft.constraintKind = model.ConstraintKind(ev.Value)
	case bc.CtrlPinRadial:
		e.draft.pinRadial = parsePanelBool(ev.Value)
	case bc.CtrlPinAxial:
		e.draft.pinAxial = parsePanelBool(ev.Value)
	case bc.CtrlPinTangent:
		e.draft.pinTangent = parsePanelBool(ev.Value)
	case bc.CtrlLoadKind:
		e.draft.loadKind = model.LoadKind(ev.Value)
	default:
		return false
	}
	return true
}

func parsePanelBool(raw string) bool {
	v := strings.ToLower(strings.TrimSpace(raw))
	return v == "true" || v == "1" || v == "yes"
}

func (e *Engine) applyBCDraftNumericEdit(ctrlID string, val float64) bool {
	switch ctrlID {
	case bc.CtrlLoadMag:
		e.draft.loadMag = val
	case bc.CtrlLoadDirX:
		e.draft.loadDir[0] = val
	case bc.CtrlLoadDirY:
		e.draft.loadDir[1] = val
	case bc.CtrlLoadDirZ:
		e.draft.loadDir[2] = val
	default:
		return false
	}
	return true
}

func (e *Engine) applyConstraintDraft(st *model.Study, draft prepDraft) {
	faceKey, ok := e.resolveDraftTargetFace(st, draft, true)
	if !ok {
		return
	}
	r, a, t := draft.pinRadial, draft.pinAxial, draft.pinTangent
	e.mu.Lock()
	lc := &st.LoadCases[0]
	id := fmt.Sprintf("C_%d", len(lc.Constraints)+1)
	lc.Constraints = append(lc.Constraints, model.StructuralConstraint{
		ID: id, Name: string(draft.constraintKind) + " " + id, Kind: draft.constraintKind,
		BodyID: draft.bodyKey, FaceKey: faceKey, LockRadial: &r, LockAxial: &a, LockTangent: &t,
	})
	e.mu.Unlock()
	e.persistStudies()
	_ = e.syncWorkbench()
	_ = e.refreshPreviewIfActive()
}

func (e *Engine) applyLoadDraft(st *model.Study, draft prepDraft) {
	faceKey, ok := e.resolveDraftTargetFace(st, draft, draft.loadKind != model.LoadGravity)
	if !ok {
		return
	}
	e.mu.Lock()
	lc := &st.LoadCases[0]
	id := fmt.Sprintf("L_%d", len(lc.Loads)+1)
	lc.Loads = append(lc.Loads, model.StructuralLoad{
		ID: id, Name: string(draft.loadKind) + " " + id, Kind: draft.loadKind,
		BodyID: draft.bodyKey, FaceKey: faceKey, Magnitude: draft.loadMag,
		Direction: types.Vector{X: draft.loadDir[0], Y: draft.loadDir[1], Z: draft.loadDir[2]},
	})
	e.mu.Unlock()
	e.persistStudies()
	_ = e.syncWorkbench()
	_ = e.refreshPreviewIfActive()
}

func (e *Engine) resolveDraftTargetFace(st *model.Study, draft prepDraft, needFace bool) (string, bool) {
	if st == nil || len(st.LoadCases) == 0 {
		return "", false
	}
	if !needFace {
		return "", true
	}
	if draft.bodyKey == "" {
		return "", false
	}
	if len(draft.faceKeys) > 0 && draft.faceKeys[0] != "" {
		return draft.faceKeys[0], true
	}
	_, allFaces, err := e.resolveBodyTarget(draft.bodyKey)
	if err != nil || len(allFaces) == 0 {
		return "", false
	}
	return allFaces[0], true
}
