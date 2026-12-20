// SPDX-License-Identifier: Apache-2.0

package ui

import (
	"fmt"

	"oblikovati.org/api/client"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
)

// RefreshStudyBrowser updates the Left-dock Study BrowserPane tree from a StudySet.
//
//	err := ui.RefreshStudyBrowser(cli, studySet)
func RefreshStudyBrowser(c *client.Client, set *model.StudySet) error {
	if c == nil {
		return fmt.Errorf("ui: nil host client (expected non-nil *client.Client)")
	}
	if set == nil {
		return nil
	}
	nodes := make([]wire.BrowserNodeSpec, 0, len(set.Studies))
	for _, st := range set.Studies {
		nodes = append(nodes, buildStudyNode(st, st.ID == set.ActiveStudyID))
	}
	pane := wire.BrowserPaneSpec{
		ID:    BrowserPaneID,
		Title: "Generative Studies",
		Nodes: nodes,
	}
	_, err := c.Browser().SetPane(pane)
	return err
}

func buildStudyNode(st *model.Study, active bool) wire.BrowserNodeSpec {
	label := st.Name
	if active {
		label = st.Name + " [Active]"
	}
	return wire.BrowserNodeSpec{
		ID:       "study:" + st.ID,
		Label:    label,
		Expanded: active,
		Children: []wire.BrowserNodeSpec{
			buildDesignSpaceNode(st),
			buildLoadCasesNode(st),
			buildCriteriaNode(st),
			buildMaterialsNode(st),
		},
	}
}

func buildDesignSpaceNode(st *model.Study) wire.BrowserNodeSpec {
	var children []wire.BrowserNodeSpec
	for _, b := range st.DesignSpace.Bodies {
		children = append(children, wire.BrowserNodeSpec{
			ID:    fmt.Sprintf("body:%s:%s", st.ID, b.BodyID),
			Label: fmt.Sprintf("%s (%s)", b.Name, b.Role),
		})
	}
	for _, p := range st.DesignSpace.SymmetryPlanes {
		children = append(children, wire.BrowserNodeSpec{
			ID:    fmt.Sprintf("sym:%s:%s", st.ID, p.ID),
			Label: fmt.Sprintf("Symmetry: %s", p.Name),
		})
	}
	return wire.BrowserNodeSpec{
		ID:       "ds:" + st.ID,
		Label:    fmt.Sprintf("Design Space (%d bodies)", len(st.DesignSpace.Bodies)),
		Expanded: true,
		Children: children,
	}
}

func buildLoadCasesNode(st *model.Study) wire.BrowserNodeSpec {
	children := make([]wire.BrowserNodeSpec, 0, len(st.LoadCases))
	for _, lc := range st.LoadCases {
		children = append(children, wire.BrowserNodeSpec{
			ID:    fmt.Sprintf("lc:%s:%s", st.ID, lc.ID),
			Label: fmt.Sprintf("%s (%d C, %d L)", lc.Name, len(lc.Constraints), len(lc.Loads)),
		})
	}
	return wire.BrowserNodeSpec{
		ID:       "lcs:" + st.ID,
		Label:    fmt.Sprintf("Load Cases (%d)", len(st.LoadCases)),
		Children: children,
	}
}

func buildCriteriaNode(st *model.Study) wire.BrowserNodeSpec {
	return wire.BrowserNodeSpec{
		ID:    "criteria:" + st.ID,
		Label: fmt.Sprintf("Criteria: %s (SF %.2g)", st.Objective.Goal, st.Objective.SafetyFactor),
	}
}

func buildMaterialsNode(st *model.Study) wire.BrowserNodeSpec {
	children := make([]wire.BrowserNodeSpec, 0, len(st.Materials))
	for _, m := range st.Materials {
		children = append(children, wire.BrowserNodeSpec{
			ID:    fmt.Sprintf("mat:%s:%s", st.ID, m.ID),
			Label: m.Name,
		})
	}
	return wire.BrowserNodeSpec{
		ID:       "mats:" + st.ID,
		Label:    fmt.Sprintf("Materials (%d)", len(st.Materials)),
		Children: children,
	}
}
