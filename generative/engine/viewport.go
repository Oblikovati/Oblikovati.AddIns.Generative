// SPDX-License-Identifier: Apache-2.0

package engine

import (
	"fmt"

	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/outcome"
	"oblikovati.org/generative/generative/space"
	"oblikovati.org/generative/generative/ui"
)

// designKey changes when the geometry in the viewport is no longer the selected one.
func designKey(v *ui.ExploreView, all []outcome.Outcome) string {
	key := ""
	for _, id := range []string{v.SelectedID, v.CompareID} {
		if o := ui.FindOutcome(all, id); v.Design(o) != nil {
			key += fmt.Sprintf("%s/%d/%d;", id, o.Tier, v.Design(o).Step)
		}
	}
	return key
}

// drawDesign shows the selected design with its field and legend.
func (e *Engine) drawDesign(all []outcome.Outcome) {
	scene := e.explore.view.Scene(all, e.explore.study)
	if scene == nil || !e.explore.open {
		return
	}
	if err := ui.ShowSurfaces(e.client, scene); err != nil {
		e.logger.Warn("generative: show outcome", "err", err)
		return
	}
	e.explore.drawn = designKey(&e.explore.view, all)
}

// drawOverlays shows the translucent input bodies that the user wants to see. Outside of the
// Explore workspace all of them are visible.
func (e *Engine) drawOverlays() {
	if !e.explore.open || e.explore.study == nil {
		return
	}
	v := e.explore.view
	visible := map[model.BodyRole]bool{model.RolePreserve: v.ShowPreserve, model.RoleObstacle: v.ShowObstacle}
	e.logIfErr("draw input overlays", space.ShowRoleOverlays(e.client, e.explore.study, visible))
}
