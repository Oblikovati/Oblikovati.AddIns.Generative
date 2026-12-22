// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"encoding/binary"
	"hash/fnv"
	"slices"

	"oblikovati.org/api/types"
	"oblikovati.org/generative/generative/voxel"
)

// Definition returns the solid as a B-rep recipe in cm, with one lump per connected part
// (#21). Every face covers the full range of its patch, so it needs no trim loop: the host
// finds the shared edges from the identical boundary polygons.
//
// The associative ID of a face depends on the outcome and on the control vertices around it,
// not on a counter. The same outcome gives the same IDs again (ADR-0043).
//
//	def := solid.Definition("OUT_3")
func (s *PatchSolid) Definition(outcomeID string) types.BrepBodyDefinition {
	def := types.BrepBodyDefinition{Solid: true, Faces: make([]types.BrepFaceDef, len(s.Patches))}
	used := map[int]bool{}
	for i := range s.Patches {
		p := &s.Patches[i]
		id := faceID(outcomeID, p.Corners)
		for used[id] {
			id = nextID(id)
		}
		used[id] = true
		surface := p.surfaceDef()
		def.Faces[i] = types.BrepFaceDef{Surface: types.BrepSurfaceDef{Kind: "bspline", BSpline: &surface}, AssociativeID: id}
	}
	for _, faces := range s.shells() {
		def.Lumps = append(def.Lumps, types.BrepLumpDef{Shells: []types.BrepShellDef{{Faces: faces}}})
	}
	return def
}

func (p *BezierPatch) surfaceDef() types.BSplineSurfaceDef {
	n := len(p.Poles)
	def := types.BSplineSurfaceDef{DegreeU: n - 1, DegreeV: n - 1, PolesU: n, PolesV: n, KnotsU: bezierKnots(n), KnotsV: bezierKnots(n)}
	for _, row := range p.Poles {
		for _, v := range row {
			def.Poles = append(def.Poles, types.Point{X: v[0] / voxel.CMToMM, Y: v[1] / voxel.CMToMM, Z: v[2] / voxel.CMToMM})
		}
	}
	return def
}

func bezierKnots(order int) []float64 {
	out := make([]float64, 2*order)
	for i := order; i < 2*order; i++ {
		out[i] = 1
	}
	return out
}

// shells groups the faces by connected part.
func (s *PatchSolid) shells() [][]int {
	parts := newDisjointSet(len(s.Control.Vertices))
	for _, p := range s.Patches {
		for _, v := range p.Corners[1:] {
			parts.join(p.Corners[0], v)
		}
	}
	index, out := map[int32]int{}, [][]int{}
	for i, p := range s.Patches {
		root := parts.find(p.Corners[0])
		if _, ok := index[root]; !ok {
			index[root] = len(out)
			out = append(out, nil)
		}
		out[index[root]] = append(out[index[root]], i)
	}
	return out
}

const idMask = 1<<31 - 1 // the host stores the ID in 32 signed bits, and 0 means "no ID"

func faceID(outcomeID string, corners [4]int32) int {
	slices.Sort(corners[:])
	h := fnv.New64a()
	_, _ = h.Write([]byte(outcomeID))
	for _, c := range corners {
		_ = binary.Write(h, binary.LittleEndian, c)
	}
	return max(int(h.Sum64()&idMask), 1)
}

func nextID(id int) int { return id%idMask + 1 }
