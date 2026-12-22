// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"math"

	"oblikovati.org/generative/generative/voxel"
)

// relax moves the vertices in the surface. A regular vertex also aligns its edges with the
// cross field.
func (e *quadEditor) relax(rounds int) {
	for range rounds {
		for v := range int32(len(e.at)) {
			if len(e.fans[v]) == 0 {
				continue
			}
			// Without the check, a coarse sleeve slides off the end of a thin member.
			if to := e.relaxed(v); e.fitsAround(v, to, none, e.validQuad) || e.repairs(v, to) {
				e.at[v] = to
			}
		}
	}
}

// repairs accepts a move that brings a quad closer that is already too far from the surface.
// Such a quad would otherwise hold its corners in place.
func (e *quadEditor) repairs(v int32, to guidePoint) bool {
	before := e.farthestAround(v, e.at[v])
	return before > e.chordMM && e.farthestAround(v, to) < before
}

// farthestAround returns the largest distance of the quads at v from the isosurface when v
// moves. A quad that turns over is infinitely far.
func (e *quadEditor) farthestAround(v int32, to guidePoint) float64 {
	far := 0.0
	e.fitsAround(v, to, none, func(p [4]guidePoint) bool {
		if !facesOutward(p) {
			far = math.Inf(1)
			return false
		}
		far = max(far, e.chord(p))
		return true
	})
	return far
}

const alignment = 0.6 // share of the field-aligned target on a cylinder

func (e *quadEditor) relaxed(v int32) guidePoint {
	here := e.at[v]
	edges, _ := e.surroundings(v)
	share := 0.0
	if len(edges) == 4 {
		share = alignment * here.trust
	}
	var target [3]float64
	for _, w := range edges {
		step := voxel.Sub3(here.at, e.at[w].at)
		aligned := voxel.Scale3(closestArm(step, here.dir, here.normal), voxel.Norm3(step))
		target = voxel.Add3(target, voxel.Add3(e.at[w].at, voxel.Scale3(aligned, share)))
	}
	target = voxel.Scale3(target, 1/float64(len(edges)))
	return e.guide.project(voxel.Add3(here.at, voxel.Scale3(e.slide(here, target), 0.7)))
}

// slide returns the allowed move to the target: in the tangent plane, and along a sharp edge
// instead of away from it.
func (e *quadEditor) slide(here guidePoint, target [3]float64) [3]float64 {
	move := voxel.Sub3(target, here.at)
	move = voxel.Sub3(move, voxel.Scale3(here.normal, voxel.Dot3(move, here.normal)))
	stiff := here.bend * here.size * e.scale
	return voxel.Sub3(move, voxel.Scale3(here.across, voxel.Dot3(move, here.across)*stiff*stiff/(1+stiff*stiff)))
}
