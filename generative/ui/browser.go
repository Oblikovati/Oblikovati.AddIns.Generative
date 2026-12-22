// SPDX-License-Identifier: Apache-2.0

package ui

import (
	"fmt"
	"strings"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
)

// NodeKind classifies typed Study BrowserPane node identifiers.
type NodeKind string

const (
	// NodeStudy identifies a top-level Study node.
	NodeStudy NodeKind = "study"
	// NodeBody identifies a Preserve, Obstacle, Starting Shape, or Fluid Path body node.
	NodeBody NodeKind = "body"
	// NodeSymmetry identifies a Symmetry plane/axis node.
	NodeSymmetry NodeKind = "sym"
	// NodeLoadCase identifies a Load Case node.
	NodeLoadCase NodeKind = "lc"
	// NodeManufacturing identifies a Manufacturing method node.
	NodeManufacturing NodeKind = "mfg"
	// NodeMaterial identifies a Candidate Material node.
	NodeMaterial NodeKind = "mat"
	// NodeOutcome identifies one generated outcome.
	NodeOutcome NodeKind = "out"
)

// NodeRef is a parsed typed BrowserPane node address.
type NodeRef struct {
	Kind     NodeKind
	StudyID  string
	EntityID string
}

// FormatNodeRef encodes a typed NodeRef into a deterministic BrowserNodeSpec.ID.
//
//	id := ui.FormatNodeRef(ui.NodeStudy, "STUDY_1", "")
func FormatNodeRef(kind NodeKind, studyID, entityID string) string {
	if entityID == "" {
		return fmt.Sprintf("%s:%s", kind, studyID)
	}
	return fmt.Sprintf("%s:%s:%s", kind, studyID, entityID)
}

// ParseNodeRef decodes a BrowserNodeSpec.ID into a typed NodeRef.
//
//	ref, ok := ui.ParseNodeRef("study:STUDY_1")
func ParseNodeRef(raw string) (NodeRef, bool) {
	parts := strings.Split(raw, ":")
	if len(parts) < 2 || parts[0] == "" || parts[1] == "" {
		return NodeRef{}, false
	}
	ref := NodeRef{Kind: NodeKind(parts[0]), StudyID: parts[1]}
	if len(parts) >= 3 {
		ref.EntityID = parts[2]
	}
	return ref, true
}

// RefreshStudyBrowser updates the Left-dock Study BrowserPane tree from a StudySet.
//
//	err := ui.RefreshStudyBrowser(cli, studySet, outcomes)
func RefreshStudyBrowser(c *client.Client, set *model.StudySet, outcomes []outcome.Outcome) error {
	if c == nil {
		return fmt.Errorf("ui: RefreshStudyBrowser got nil client (expected non-nil *client.Client)")
	}
	if set == nil {
		return nil
	}
	nodes := make([]wire.BrowserNodeSpec, 0, len(set.Studies))
	for _, st := range set.Studies {
		nodes = append(nodes, buildStudyNode(st, st.ID == set.ActiveStudyID, outcomes))
	}
	_, err := c.Browser().SetPane(wire.BrowserPaneSpec{ID: BrowserPaneID, Title: "Generative Studies", Nodes: nodes})
	return err
}

func buildStudyNode(st *model.Study, active bool, outcomes []outcome.Outcome) wire.BrowserNodeSpec {
	status := types.BrowserStatusNone
	if active {
		status = types.BrowserStatusActive
	}
	return wire.BrowserNodeSpec{
		ID:       FormatNodeRef(NodeStudy, st.ID, ""),
		Label:    st.Name,
		IconSVG:  glyphSmall,
		Status:   status,
		Expanded: active,
		Children: []wire.BrowserNodeSpec{
			buildDesignSpaceNode(st),
			buildLoadCasesNode(st),
			{ID: "obj:" + st.ID, Label: fmt.Sprintf("Objectives & Limits (SF %.2g)", st.Objective.SafetyFactor), IconSVG: glyphSmall},
			buildManufacturingNode(st),
			buildMaterialsNode(st),
			buildOutcomesNode(st.ID, outcomes),
		},
	}
}

func buildOutcomesNode(studyID string, outcomes []outcome.Outcome) wire.BrowserNodeSpec {
	var children []wire.BrowserNodeSpec
	for _, o := range outcomes {
		if o.StudyID == studyID {
			children = append(children, wire.BrowserNodeSpec{ID: FormatNodeRef(NodeOutcome, studyID, o.ID), Label: fmt.Sprintf("%s (%s)", o.Name(), statusText(o)), IconSVG: glyphSmall})
		}
	}
	return wire.BrowserNodeSpec{ID: "outcomes:" + studyID, Label: fmt.Sprintf("Outcomes (%d)", len(children)), IconSVG: glyphSmall, Children: children}
}

func buildDesignSpaceNode(st *model.Study) wire.BrowserNodeSpec {
	children := buildBodyNodes(st)
	for _, p := range st.DesignSpace.SymmetryPlanes {
		children = append(children, wire.BrowserNodeSpec{ID: FormatNodeRef(NodeSymmetry, st.ID, p.ID), Label: "Symmetry: " + p.Name, IconSVG: glyphSmall})
	}
	children = append(children, buildFluidPathNode(st))
	return wire.BrowserNodeSpec{ID: "ds:" + st.ID, Label: "Design Space", IconSVG: glyphSmall, Expanded: true, Children: children}
}

func buildBodyNodes(st *model.Study) []wire.BrowserNodeSpec {
	var children []wire.BrowserNodeSpec
	for _, b := range st.DesignSpace.Bodies {
		if b.Role == model.RoleFluidPath {
			continue
		}
		children = append(children, wire.BrowserNodeSpec{
			ID:            FormatNodeRef(NodeBody, st.ID, b.BodyID),
			Label:         fmt.Sprintf("%s (%s)", b.Name, b.Role),
			IconSVG:       glyphSmall,
			HighlightRefs: []string{b.BodyID},
		})
	}
	return children
}

func buildFluidPathNode(st *model.Study) wire.BrowserNodeSpec {
	var children []wire.BrowserNodeSpec
	for _, b := range st.DesignSpace.Bodies {
		if b.Role == model.RoleFluidPath {
			children = append(children, wire.BrowserNodeSpec{ID: FormatNodeRef(NodeBody, st.ID, b.BodyID), Label: b.Name, IconSVG: glyphSmall, HighlightRefs: []string{b.BodyID}})
		}
	}
	return wire.BrowserNodeSpec{ID: "fluid:" + st.ID, Label: fmt.Sprintf("Fluid Path (%d)", len(children)), IconSVG: glyphSmall, Children: children}
}

func buildLoadCasesNode(st *model.Study) wire.BrowserNodeSpec {
	children := make([]wire.BrowserNodeSpec, 0, len(st.LoadCases))
	for _, lc := range st.LoadCases {
		children = append(children, buildLoadCaseChild(st.ID, lc))
	}
	return wire.BrowserNodeSpec{ID: "lcs:" + st.ID, Label: fmt.Sprintf("Load Cases (%d)", len(st.LoadCases)), IconSVG: glyphSmall, Children: children}
}

func buildLoadCaseChild(studyID string, lc model.LoadCase) wire.BrowserNodeSpec {
	return wire.BrowserNodeSpec{
		ID:      FormatNodeRef(NodeLoadCase, studyID, lc.ID),
		Label:   lc.Name,
		IconSVG: glyphSmall,
		Children: []wire.BrowserNodeSpec{
			{ID: "lc.c:" + studyID + ":" + lc.ID, Label: fmt.Sprintf("Constraints (%d)", len(lc.Constraints)), IconSVG: glyphSmall},
			{ID: "lc.l:" + studyID + ":" + lc.ID, Label: fmt.Sprintf("Loads (%d)", len(lc.Loads)), IconSVG: glyphSmall},
		},
	}
}

func buildManufacturingNode(st *model.Study) wire.BrowserNodeSpec {
	children := make([]wire.BrowserNodeSpec, 0, len(st.Manufacturing))
	for _, m := range st.Manufacturing {
		children = append(children, wire.BrowserNodeSpec{ID: FormatNodeRef(NodeManufacturing, st.ID, string(m.Method)), Label: string(m.Method), IconSVG: glyphSmall})
	}
	return wire.BrowserNodeSpec{ID: "mfg:" + st.ID, Label: fmt.Sprintf("Manufacturing (%d)", len(st.Manufacturing)), IconSVG: glyphSmall, Children: children}
}

func buildMaterialsNode(st *model.Study) wire.BrowserNodeSpec {
	children := make([]wire.BrowserNodeSpec, 0, len(st.Materials))
	for _, m := range st.Materials {
		children = append(children, wire.BrowserNodeSpec{ID: FormatNodeRef(NodeMaterial, st.ID, m.ID), Label: m.Name, IconSVG: glyphSmall})
	}
	return wire.BrowserNodeSpec{ID: "mats:" + st.ID, Label: fmt.Sprintf("Materials (%d)", len(st.Materials)), IconSVG: glyphSmall, Children: children}
}
