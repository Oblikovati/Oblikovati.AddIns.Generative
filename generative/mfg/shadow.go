// SPDX-License-Identifier: Apache-2.0

package mfg

import (
	"math"

	"oblikovati.org/generative/generative/voxel"
)

// castShadow fills each cell that has material between it and the spindle. The value one
// layer nearer the spindle is interpolated bilinearly for oblique directions.
func castShadow(lat *voxel.DenseLattice, cells []float64, path CutterPath) ([]float64, pullBack) {
	order := newLayerOrder(lat, path.Axis, path.Sign)
	shadow, dIn := make([]float64, len(cells)), make([]float64, len(cells))
	for k := range order.layers() {
		for p := range order.layerSize() {
			u, v := order.plane(p)
			c := order.cell(k, u, v)
			above := 0.0
			order.forUpstream(k, u, v, path.Drift, func(j int, w float64) { above += w * shadow[j] })
			shadow[c], dIn[c] = softMax2(cells[c], above)
		}
	}
	return shadow, func(adj []float64) []float64 { return order.pullShadow(adj, dIn, path.Drift) }
}

func (o layerOrder) pullShadow(adj, dIn []float64, drift [2]float64) []float64 {
	full, back := append([]float64(nil), adj...), make([]float64, len(adj))
	for k := o.layers() - 1; k >= 0; k-- {
		for p := range o.layerSize() {
			u, v := o.plane(p)
			c := o.cell(k, u, v)
			back[c] = full[c] * dIn[c]
			o.forUpstream(k, u, v, drift, func(j int, w float64) { full[j] += w * full[c] * (1 - dIn[c]) })
		}
	}
	return back
}

// forUpstream visits the cells of layer k-1 around (u, v) + drift with bilinear weights.
func (o layerOrder) forUpstream(k, u, v int, drift [2]float64, visit func(cell int, weight float64)) {
	if k == 0 {
		return
	}
	bu, bv := math.Floor(drift[0]), math.Floor(drift[1])
	fu, fv := drift[0]-bu, drift[1]-bv
	for n, w := range [4]float64{(1 - fu) * (1 - fv), fu * (1 - fv), (1 - fu) * fv, fu * fv} {
		a, b := u+int(bu)+n%2, v+int(bv)+n/2
		if w > 0 && a >= 0 && b >= 0 && a < o.lat.Dims[o.planeU] && b < o.lat.Dims[o.planeV] {
			visit(o.cell(k-1, a, b), w)
		}
	}
}

// TerraceFloor returns the deepest layer of the terrace that contains layer k. Terraces
// start at the first layer of the part, which is layer pad of the padded lattice.
//
//	floor := mfg.TerraceFloor(7, 4, 2, 30) // 9: layers 6..9 form one terrace
func TerraceFloor(k, cells, pad, layers int) int {
	if k < pad {
		return k
	}
	return min(pad+((k-pad)/cells+1)*cells, layers) - 1
}

// terrace gives all layers of a terrace the shadow at its floor, so a pocket is either
// open down to the floor or closed.
func terrace(order layerOrder, shadow []float64, cells, pad int) ([]float64, pullBack) {
	floorOf := make([]int, len(shadow))
	for k := range order.layers() {
		for p := range order.layerSize() {
			u, v := order.plane(p)
			floorOf[order.cell(k, u, v)] = order.cell(TerraceFloor(k, cells, pad, order.layers()), u, v)
		}
	}
	out := make([]float64, len(shadow))
	for i, f := range floorOf {
		out[i] = shadow[f]
	}
	return out, func(adj []float64) []float64 {
		back := make([]float64, len(adj))
		for i, f := range floorOf {
			back[f] += adj[i]
		}
		return back
	}
}
