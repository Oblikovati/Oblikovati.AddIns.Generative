// SPDX-License-Identifier: Apache-2.0

package preview

import (
	"math"

	"oblikovati.org/generative/generative/voxel"
)

// WeldCells merges all vertices in one cell of the lattice to their mean. Marching over
// tetrahedra makes up to seven vertices per cell, but the density has only one value there, so
// the extra triangles cost message size and drawing time without more detail. A wall that is
// thinner than one cell can collapse; use the original mesh for volume and area.
//
//	display := preview.WeldCells(surface, grid.OriginMM, grid.PitchMM)
func WeldCells(mesh Mesh, originMM [3]float64, pitchMM float64) Mesh {
	clusterOf := make([]int, len(mesh.CoordsCM)/3)
	index := make(map[[3]int32]int, len(clusterOf)/4)
	var sums [][4]float64
	for v := range clusterOf {
		var cell [3]int32
		for d := range 3 { // the surface vertices lie between the cell centers
			cell[d] = int32(math.Floor((mesh.CoordsCM[3*v+d]*voxel.CMToMM-originMM[d])/pitchMM - 0.5))
		}
		c, ok := index[cell]
		if !ok {
			c = len(sums)
			index[cell], sums = c, append(sums, [4]float64{})
		}
		clusterOf[v] = c
		for d := range 3 {
			sums[c][d] += mesh.CoordsCM[3*v+d]
		}
		sums[c][3]++
	}
	return weldedMesh(mesh, clusterOf, sums)
}

func weldedMesh(mesh Mesh, clusterOf []int, sums [][4]float64) Mesh {
	out := Mesh{CoordsCM: make([]float64, 0, 3*len(sums))}
	for _, s := range sums {
		out.CoordsCM = append(out.CoordsCM, s[0]/s[3], s[1]/s[3], s[2]/s[3])
	}
	for i := 0; i+2 < len(mesh.Indices); i += 3 {
		a, b, c := clusterOf[mesh.Indices[i]], clusterOf[mesh.Indices[i+1]], clusterOf[mesh.Indices[i+2]]
		if a != b && b != c && c != a {
			out.Indices = append(out.Indices, a, b, c)
		}
	}
	return out
}
