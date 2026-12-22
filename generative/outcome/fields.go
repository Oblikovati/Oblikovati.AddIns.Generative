// SPDX-License-Identifier: Apache-2.0

package outcome

import (
	"fmt"
	"math"

	"oblikovati.org/generative/generative/opt"
	"oblikovati.org/generative/generative/preview"
	"oblikovati.org/generative/generative/voxel"
)

// solidDensity separates material from void when element stress is averaged to nodes.
const solidDensity = 0.5

// weightMargin is the smallest share of a node in the interpolation of a vertex.
const weightMargin = 1e-6 // tol: dimensionless weight

// SurfaceFields holds one value per surface vertex. Stress and displacement have one row
// per load case. Role is 1 on Preserve geometry and 0 on generated material.
type SurfaceFields struct {
	StressMPa      [][]float32
	DisplacementMM [][]float32
	Role           []float32
}

// Envelope returns the largest value of all load cases per vertex, or one load case when
// loadCase is a valid index.
//
//	worst := outcome.Envelope(fields.StressMPa, -1)
func Envelope(rows [][]float32, loadCase int) []float32 {
	if loadCase >= 0 && loadCase < len(rows) {
		return rows[loadCase]
	}
	if len(rows) == 0 {
		return nil
	}
	out := append([]float32(nil), rows[0]...)
	for _, row := range rows[1:] {
		for i, v := range row {
			out[i] = max(out[i], v)
		}
	}
	return out
}

// ProjectFields smooths the element stress to the nodes and interpolates stress and
// displacement at the vertices of surface.
//
//	fields, err := outcome.ProjectFields(grid, rho, analysis, surface)
func ProjectFields(grid *voxel.BrickGrid, rho []float64, res *opt.DesignAnalysis, surface preview.Mesh) (SurfaceFields, error) {
	if grid == nil || res == nil || len(rho) != grid.ActiveElementCount() {
		return SurfaceFields{}, fmt.Errorf("outcome: ProjectFields got grid=%v analysis=%v densities=%d (expected one density per element)", grid != nil, res != nil, len(rho))
	}
	sampler := newNodeSampler(grid, rho, surface)
	var out SurfaceFields
	for l := range res.ElemStressMPa {
		out.StressMPa = append(out.StressMPa, sampler.sample(sampler.nodalMean(res.ElemStressMPa[l])))
		out.DisplacementMM = append(out.DisplacementMM, sampler.sample(nodalLength(res.Displacements[l])))
	}
	role := make([]float64, len(rho))
	grid.ForEachSolidVoxel(func(e, _, _, _ int, flag voxel.VoxelFlag) {
		if flag == voxel.FlagPreserve {
			role[e] = 1
		}
	})
	out.Role = sampler.sample(sampler.nodalMean(role))
	for i, v := range out.Role {
		out.Role[i] = float32(math.Round(float64(v)))
	}
	return out, nil
}

// vertexWeights are the trilinear weights of one vertex on the nodes of its cell.
type vertexWeights struct {
	node   [8]int32
	weight [8]float32
}

type nodeSampler struct {
	elems   [][8]int32
	solid   []bool    // per element
	touched []float64 // solid elements per node
	verts   []vertexWeights
}

func newNodeSampler(grid *voxel.BrickGrid, rho []float64, surface preview.Mesh) *nodeSampler {
	s := &nodeSampler{elems: grid.Levels[0].ElemNodes, solid: make([]bool, len(rho)), touched: make([]float64, len(grid.NodeCoords))}
	for e, corners := range s.elems {
		s.solid[e] = rho[e] >= solidDensity
		for _, n := range corners {
			if s.solid[e] {
				s.touched[n]++
			}
		}
	}
	s.locate(grid, surface)
	return s
}

// locate finds the nodes around each vertex. Only nodes of solid elements count, because
// the displacement of void nodes has no physical meaning.
func (s *nodeSampler) locate(grid *voxel.BrickGrid, surface preview.Mesh) {
	index := newNodeIndex(grid)
	s.verts = make([]vertexWeights, len(surface.CoordsCM)/3)
	for v := range s.verts {
		var base [3]int
		var frac [3]float64
		for d := range 3 {
			x := (surface.CoordsCM[3*v+d]*voxel.CMToMM - grid.OriginMM[d]) / grid.PitchMM
			base[d] = int(math.Floor(x + 1e-9)) // tol: lattice units, far below one cell
			// the margin keeps every solid node of the cell as a fallback for a vertex that
			// lies exactly on a void node
			frac[d] = min(max(x-float64(base[d]), weightMargin), 1-weightMargin)
		}
		s.verts[v] = s.weigh(index, base, frac)
	}
}

func (s *nodeSampler) weigh(index *nodeIndex, base [3]int, frac [3]float64) vertexWeights {
	var vw vertexWeights
	var sum float32
	for c := range 8 {
		at, w := voxel.TrilinearCorner(c, base, frac)
		n := index.at(at)
		if n < 0 || s.touched[n] == 0 {
			continue
		}
		vw.node[c], vw.weight[c] = n, float32(w)
		sum += float32(w)
	}
	for c := range vw.weight {
		if sum > 0 {
			vw.weight[c] /= sum
		}
	}
	return vw
}

func (s *nodeSampler) sample(nodal []float64) []float32 {
	out := make([]float32, len(s.verts))
	for v, vw := range s.verts {
		for c, w := range vw.weight {
			out[v] += w * float32(nodal[vw.node[c]])
		}
	}
	return out
}

func (s *nodeSampler) nodalMean(elem []float64) []float64 {
	out := make([]float64, len(s.touched))
	for e, corners := range s.elems {
		if !s.solid[e] {
			continue
		}
		for _, n := range corners {
			out[n] += elem[e] / s.touched[n]
		}
	}
	return out
}

func nodalLength(u []float64) []float64 {
	out := make([]float64, len(u)/3)
	for n := range out {
		out[n] = voxel.Norm3([3]float64{u[3*n], u[3*n+1], u[3*n+2]})
	}
	return out
}

// nodeIndex maps lattice coordinates to active nodes.
type nodeIndex struct {
	dims [3]int
	node []int32
}

func newNodeIndex(grid *voxel.BrickGrid) *nodeIndex {
	x := &nodeIndex{}
	for d := range 3 {
		x.dims[d] = grid.VoxelDims[d] + 1
	}
	x.node = make([]int32, x.dims[0]*x.dims[1]*x.dims[2])
	for i := range x.node {
		x.node[i] = -1
	}
	for n, p := range grid.NodeCoords {
		var c [3]int
		for d := range 3 {
			c[d] = int(math.Round((p[d] - grid.OriginMM[d]) / grid.PitchMM))
		}
		x.node[(c[2]*x.dims[1]+c[1])*x.dims[0]+c[0]] = int32(n)
	}
	return x
}

func (x *nodeIndex) at(c [3]int) int32 {
	for d := range 3 {
		if c[d] < 0 || c[d] >= x.dims[d] {
			return -1
		}
	}
	return x.node[(c[2]*x.dims[1]+c[1])*x.dims[0]+c[0]]
}
