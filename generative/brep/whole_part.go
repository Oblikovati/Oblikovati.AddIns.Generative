// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"oblikovati.org/generative/generative/voxel"
)

// wholeRefine divides the cells of the design for the mesh export. The Preserves are sampled
// from their exact shape, so a finer lattice makes their edges and holes more accurate.
const wholeRefine = 2

// ExtractWhole returns one closed surface around the organic solid and all Preserves (#22).
// A slicer needs this for a part that is one piece. The B-rep promotion does not use it,
// because a mesh cannot keep the faces of the Preserves exact.
//
//	part, err := design.ExtractWhole()
func (d DesignSolid) ExtractWhole() (*QuadMesh, error) {
	b, _, err := d.sample()
	if err != nil {
		return nil, err
	}
	return b.wholeSurface()
}

func (b *latticeBuilder) wholeSurface() (*QuadMesh, error) {
	preserves := newPreserveField(b.preserves, 2*b.lat.PitchMM)
	fine := b.lat.refined(wholeRefine)
	voxel.ForEachChunk(len(fine.Phi), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			p := fine.PointMM(fine.coord(i))
			fine.Phi[i] = min(b.lat.At(p), preserves.at(p))
		}
	})
	WellCompose(fine, nil)
	mesh, err := ExtractDualSurface(fine)
	if err != nil {
		return nil, err
	}
	opts := DefaultSmoothOptions(fine.PitchMM)
	opts.KeepOut = b.keepOut
	opts.Fixed = func(p [3]float64) bool { return preserves.at(p) < fine.PitchMM }
	if mesh, err = Smooth(mesh, opts); err != nil {
		return nil, err
	}
	return mesh, ValidateSurface(mesh)
}

// refined returns an empty lattice over the same box with smaller cells.
func (l *ScalarLattice) refined(factor int) *ScalarLattice {
	out := &ScalarLattice{OriginMM: l.OriginMM, PitchMM: l.PitchMM / float64(factor)}
	for d := range 3 {
		out.Dims[d] = (l.Dims[d]-1)*factor + 1
	}
	out.Phi = make([]float64, out.Dims[0]*out.Dims[1]*out.Dims[2])
	return out
}

// preserveField is the signed distance to the nearest Preserve, limited to a band.
type preserveField struct {
	meshes []*voxel.WeldedMesh
	trees  []*voxel.BVH
	bandMM float64
}

func newPreserveField(meshes []*voxel.WeldedMesh, bandMM float64) *preserveField {
	f := &preserveField{meshes: meshes, bandMM: bandMM}
	for _, m := range meshes {
		f.trees = append(f.trees, voxel.BuildBVH(m))
	}
	return f
}

func (f *preserveField) at(p [3]float64) float64 {
	out := f.bandMM
	for i, m := range f.meshes {
		if nearBox(p, m, f.bandMM) {
			_, phi := f.trees[i].ClassifyAndSDF(p, f.bandMM)
			out = min(out, phi)
		}
	}
	return out
}
