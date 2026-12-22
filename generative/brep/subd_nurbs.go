// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"fmt"

	"oblikovati.org/generative/generative/voxel"
)

// maxSubdivisionLevels limits the number of patches: each level multiplies it by four.
const maxSubdivisionLevels = 2

// PatchSolid is a closed solid bounded by Bezier patches, one per quad of the control mesh.
type PatchSolid struct {
	Control *QuadMesh
	Patches []BezierPatch
	// Irregular counts the patches that touch a vertex with a valence other than 4.
	Irregular int
	// SkippedIrregularFaces counts the quads without a patch. It is always 0: the patch
	// construction accepts every valence from 3 to 8. The host has the same counter for its
	// own converter, where it is not always 0.
	SkippedIrregularFaces int
}

// ConvertToPatches replaces a Catmull-Clark surface by polynomial patches (#21). Patches at
// regular quads are the exact bicubic B-spline, so they join with continuous curvature. The
// other patches have degree 6 and join with continuous tangent planes at every point of
// their edges.
//
// Each level of exact Catmull-Clark subdivision before the conversion brings the irregular
// patches closer to the subdivision surface, but needs four times as many patches. Level 0
// is valid too, because the construction accepts several irregular corners per quad.
//
// Degree 6 is higher than the bi-quartic patches of the literature. Those need a vertex
// separation of two subdivision levels, or give up the exact tangent plane at even valence.
//
//	solid, err := brep.ConvertToPatches(control, 0)
func ConvertToPatches(control *QuadMesh, levels int) (*PatchSolid, error) {
	if levels < 0 || levels > maxSubdivisionLevels {
		return nil, fmt.Errorf("brep: %d subdivision levels (expected 0 to %d)", levels, maxSubdivisionLevels)
	}
	for range levels {
		control = CatmullClark(control)
	}
	out, err := convert(control)
	if err != nil {
		return nil, err
	}
	if folded := out.foldedPatches(); len(folded) > 0 {
		return nil, fmt.Errorf("brep: patch %d is folded near %v (expected normals within 90 degrees)", folded[0], control.Vertices[out.Patches[folded[0]].Corners[0]])
	}
	return out, nil
}

func convert(control *QuadMesh) (*PatchSolid, error) {
	t, err := newQuadTopology(control)
	if err != nil {
		return nil, err
	}
	if err := checkValences(control); err != nil {
		return nil, err
	}
	out := &PatchSolid{Control: control, Patches: make([]BezierPatch, len(control.Quads))}
	out.build(cornerJets(buildFans(t), len(control.Quads)))
	return out, nil
}

func checkValences(m *QuadMesh) error {
	for v, n := range m.Valences() {
		if n < minValence || n > 8 {
			return fmt.Errorf("brep: vertex %d has valence %d (expected 3 to 8)", v, n)
		}
	}
	return nil
}

func cornerJets(fans []vertexFan, quads int) [][4]cornerJet {
	jets := make([][4]cornerJet, quads)
	for i := range fans {
		for k, c := range fans[i].ring {
			jets[c.quad][c.slot] = fans[i].jet(k)
		}
	}
	return jets
}

func (s *PatchSolid) build(jets [][4]cornerJet) {
	voxel.ForEachChunk(len(jets), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			p := BezierPatch{Quad: int32(i), Corners: s.Control.Quads[i]}
			if isRegular(jets[i]) {
				p.Poles = splinePatch(jets[i])
			} else {
				p.Poles = coonsPatch(jets[i])
			}
			s.Patches[i] = p
		}
	})
	for i := range jets {
		if !isRegular(jets[i]) {
			s.Irregular++
		}
	}
}

func isRegular(j [4]cornerJet) bool {
	return j[0].cosine == 0 && j[1].cosine == 0 && j[2].cosine == 0 && j[3].cosine == 0
}

const foldSamples = 4

// foldedPatches lists the patches whose normal turns away from their center normal. The host
// would accept such a face, but its trim curves and offsets fail later.
func (s *PatchSolid) foldedPatches() []int { return s.selectPatches(s.isFolded) }

// selectPatches returns the numbers of the patches that match.
func (s *PatchSolid) selectPatches(match func(p *BezierPatch) bool) []int {
	found := make([]bool, len(s.Patches))
	voxel.ForEachChunk(len(found), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			found[i] = match(&s.Patches[i])
		}
	})
	var out []int
	for i, yes := range found {
		if yes {
			out = append(out, i)
		}
	}
	return out
}

func (s *PatchSolid) isFolded(p *BezierPatch) bool {
	center := p.normal(0.5, 0.5)
	for a := range foldSamples + 1 {
		for b := range foldSamples + 1 {
			if voxel.Dot3(center, p.normal(float64(a)/foldSamples, float64(b)/foldSamples)) <= 0 {
				return true
			}
		}
	}
	return false
}

// gaussNodes and gaussWeights integrate a polynomial of degree 9 on [0, 1] exactly. The
// volume integrand of a bicubic patch has degree 8 in each direction.
var (
	gaussNodes   = [5]float64{0.04691007703066800, 0.23076534494715845, 0.5, 0.76923465505284155, 0.95308992296933200}
	gaussWeights = [5]float64{0.11846344252809454, 0.23931433524968324, 0.28444444444444444, 0.23931433524968324, 0.11846344252809454}
)

// VolumeMM3 integrates the patches, not a mesh of them. The degree-6 patches have a small
// quadrature error, far below the accuracy of the isosurface.
//
//	v := solid.VolumeMM3()
func (s *PatchSolid) VolumeMM3() float64 {
	parts := make([]float64, len(s.Patches))
	voxel.ForEachChunk(len(parts), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			for a, u := range gaussNodes {
				for b, v := range gaussNodes {
					at, du, dv := s.Patches[i].Eval(u, v)
					parts[i] += gaussWeights[a] * gaussWeights[b] * voxel.Dot3(at, voxel.Cross3Vec(du, dv)) / 3
				}
			}
		}
	})
	sum := 0.0
	for _, p := range parts {
		sum += p
	}
	return sum
}
