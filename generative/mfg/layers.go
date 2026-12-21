// SPDX-License-Identifier: Apache-2.0

package mfg

import (
	"math"

	"oblikovati.org/generative/generative/voxel"
)

// layerOrder walks a lattice plane by plane along a signed axis. Layer 0 is the first
// layer in the direction of the axis.
type layerOrder struct {
	lat    *voxel.DenseLattice
	axis   int
	sign   int
	planeU int
	planeV int
}

func newLayerOrder(lat *voxel.DenseLattice, axis, sign int) layerOrder {
	return layerOrder{lat: lat, axis: axis, sign: sign, planeU: (axis + 1) % 3, planeV: (axis + 2) % 3}
}

func (o layerOrder) layers() int { return o.lat.Dims[o.axis] }

func (o layerOrder) layerSize() int { return o.lat.Dims[o.planeU] * o.lat.Dims[o.planeV] }

// cell returns the lattice index of in-plane position (u, v) in layer k.
func (o layerOrder) cell(k, u, v int) int {
	var c [3]int
	c[o.axis], c[o.planeU], c[o.planeV] = k, u, v
	if o.sign < 0 {
		c[o.axis] = o.layers() - 1 - k
	}
	return o.lat.Index(c[0], c[1], c[2])
}

func (o layerOrder) plane(n int) (int, int) {
	return n % o.lat.Dims[o.planeU], n / o.lat.Dims[o.planeU]
}

// forDisc visits the cells of layer k within radius cells of (u, v).
func (o layerOrder) forDisc(k, u, v, radius int, visit func(cell int)) {
	nu, nv := o.lat.Dims[o.planeU], o.lat.Dims[o.planeV]
	for dv := max(-radius, -v); dv <= min(radius, nv-1-v); dv++ {
		for du := max(-radius, -u); du <= min(radius, nu-1-u); du++ {
			if du*du+dv*dv <= radius*radius {
				visit(o.cell(k, u+du, v+dv))
			}
		}
	}
}

// LayerRadius returns the disc radius (whole cells) that connects layer k to layer k-1.
// The sum over layers follows k*spread to within one cell, so any angle is met on average
// although each step is a whole number of cells.
//
//	r := mfg.LayerRadius(5, 0.5)
func LayerRadius(k int, spread float64) int {
	const round = 1e-9 // tan(45 deg) is slightly less than 1 in floating point
	return int(math.Floor(float64(k)*spread+round)) - int(math.Floor(float64(k-1)*spread+round))
}

// discArea counts the cells of a full disc.
func discArea(radius int) int {
	n := 0
	for dv := -radius; dv <= radius; dv++ {
		for du := -radius; du <= radius; du++ {
			if du*du+dv*dv <= radius*radius {
				n++
			}
		}
	}
	return n
}
