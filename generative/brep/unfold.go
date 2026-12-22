// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"fmt"

	"oblikovati.org/generative/generative/voxel"
)

const (
	unfoldRounds = 12
	// maxUnfoldShift is the largest movement of a control vertex, in cells. A larger one
	// would change the design, not only repair a corner.
	maxUnfoldShift = 0.75
)

// UnfoldPatches converts a control mesh like ConvertToPatches, and repairs folded patches. The
// limit fit can push the control vertices of a sharp corner past each other. This step moves
// only the vertices of the folded patches toward their neighbors, until no patch is folded.
// It returns the largest movement, which is 0 for a mesh without folds.
//
//	solid, shiftMM, err := brep.UnfoldPatches(control, 0.5)
func UnfoldPatches(control *QuadMesh, cellMM float64) (*PatchSolid, float64, error) {
	current, shift := control, 0.0
	for range unfoldRounds {
		solid, err := convert(current)
		if err != nil {
			return nil, shift, err
		}
		folded := solid.foldedPatches()
		if len(folded) == 0 {
			return solid, shift, nil
		}
		current = averageAt(current, folded)
		for v, p := range current.Vertices {
			shift = max(shift, voxel.Norm3(voxel.Sub3(p, control.Vertices[v])))
		}
		if shift > maxUnfoldShift*cellMM {
			return nil, shift, fmt.Errorf("brep: %d folded patches need a shift of %g mm (expected <= %g mm)", len(folded), shift, maxUnfoldShift*cellMM)
		}
	}
	return nil, shift, fmt.Errorf("brep: patches are folded after %d repairs (expected none)", unfoldRounds)
}

// averageAt moves each vertex of the given quads halfway to the mean of its neighbors.
func averageAt(m *QuadMesh, quads []int) *QuadMesh {
	sum, count := make([][3]float64, len(m.Vertices)), make([]float64, len(m.Vertices))
	for _, q := range m.Quads {
		for k, v := range q {
			sum[v] = voxel.Add3(sum[v], voxel.Add3(m.Vertices[q[(k+1)%4]], m.Vertices[q[(k+3)%4]]))
			count[v] += 2
		}
	}
	out := m.Clone()
	for _, q := range quads {
		for _, v := range m.Quads[q] {
			mean := voxel.Scale3(sum[v], 1/count[v])
			out.Vertices[v] = voxel.Scale3(voxel.Add3(m.Vertices[v], mean), 0.5)
		}
	}
	return out
}
