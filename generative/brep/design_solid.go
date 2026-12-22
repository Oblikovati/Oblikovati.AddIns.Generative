// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"fmt"
	"math"
	"strings"

	"oblikovati.org/generative/generative/model"
	"oblikovati.org/generative/generative/voxel"
)

const (
	// overlapLayers is how many cells the organic solid continues into a Preserve. The
	// Boolean union then cuts through a real volume, not along two surfaces that almost
	// coincide.
	overlapLayers = 3
	// flushInset keeps the organic solid below the free faces of a Preserve, so those faces
	// stay exact after the union. The unit is one cell.
	flushInset = 0.25
	// latticePad is the number of outside layers around the design.
	latticePad = 2
	noAnchor   = int32(-1)
)

// DesignSolid is an optimized design with the study bodies that limit it.
type DesignSolid struct {
	Snapshot *voxel.DesignSnapshot
	Level    float64             // density at the surface
	Meshes   []*voxel.WeldedMesh // Preserves, and Obstacles with their offset
	// ClearanceMM is the smallest distance to an Obstacle.
	ClearanceMM float64
}

// Validate reports an input that has no surface.
//
//	err := design.Validate()
func (d DesignSolid) Validate() error {
	if d.Snapshot == nil || len(d.Snapshot.Rho) == 0 || d.Level <= 0 || d.Level >= 1 || d.ClearanceMM < 0 {
		return fmt.Errorf("brep: design has snapshot=%v level=%g clearance=%g (expected a snapshot, 0 < level < 1, clearance >= 0)", d.Snapshot != nil, d.Level, d.ClearanceMM)
	}
	return nil
}

// Extract returns the closed organic surface of the design (#19). It continues into the
// Preserves, and it stays out of the Obstacles.
//
//	mesh, report, err := brep.DesignSolid{Snapshot: snap, Level: 0.45, Meshes: meshes}.Extract()
func (d DesignSolid) Extract() (*QuadMesh, CleanupReport, error) {
	b, report, err := d.sample()
	if err != nil {
		return nil, report, err
	}
	mesh, err := b.surface()
	return mesh, report, err
}

// sample returns the organic solid as a clean lattice.
func (d DesignSolid) sample() (*latticeBuilder, CleanupReport, error) {
	if err := d.Validate(); err != nil {
		return nil, CleanupReport{}, err
	}
	b := newLatticeBuilder(d)
	b.fillFromDensity()
	report, err := b.finish()
	return b, report, err
}

// finish applies the limits of the study bodies and repairs the topology.
func (b *latticeBuilder) finish() (CleanupReport, error) {
	b.limitByPreserves()
	b.limitByObstacles()
	return b.cleanUp()
}

func (b *latticeBuilder) cleanUp() (CleanupReport, error) {
	report := CleanupReport{RepairedNodes: WellCompose(b.lat, b.locked), FilledCavities: FillCavities(b.lat)}
	report.RemovedIslands = DropIslands(b.lat, b.anchors())
	report.RemovedDeadEnds = b.dropDeadEnds()
	if apart := b.unbridged(); len(apart) > 0 {
		return report, fmt.Errorf("brep: the design does not connect Preserve %s to the other Preserves (expected one load path)", strings.Join(apart, ", "))
	}
	return report, nil
}

func (b *latticeBuilder) surface() (*QuadMesh, error) {
	mesh, err := ExtractDualSurface(b.lat)
	if err != nil {
		return nil, err
	}
	opts := DefaultSmoothOptions(b.lat.PitchMM)
	opts.KeepOut = b.keepOut
	if mesh, err = Smooth(mesh, opts); err != nil {
		return nil, err
	}
	return mesh, ValidateSurface(mesh)
}

// latticeBuilder samples the design at the cell centers.
type latticeBuilder struct {
	design    DesignSolid
	lat       *ScalarLattice
	flags     []voxel.VoxelFlag
	preserves []*voxel.WeldedMesh
	owner     []int32   // Preserve that contains the node, or noAnchor
	depth     []float64 // signed distance to the nearest Preserve
	obstacles []*voxel.BVH
	locked    []bool // nodes in an Obstacle
}

func newLatticeBuilder(d DesignSolid) *latticeBuilder {
	s := d.Snapshot
	b := &latticeBuilder{design: d, lat: &ScalarLattice{PitchMM: s.PitchMM}}
	for k := range 3 {
		b.lat.Dims[k] = s.Dims[k] + 2*latticePad
		b.lat.OriginMM[k] = s.OriginMM[k] + (0.5-latticePad)*s.PitchMM
	}
	n := b.lat.Dims[0] * b.lat.Dims[1] * b.lat.Dims[2]
	b.lat.Phi, b.flags, b.locked = make([]float64, n), make([]voxel.VoxelFlag, n), make([]bool, n)
	for _, m := range d.Meshes {
		switch m.Role {
		case model.RolePreserve:
			b.preserves = append(b.preserves, m)
		case model.RoleObstacle:
			b.obstacles = append(b.obstacles, voxel.BuildBVH(m))
		}
	}
	return b
}

// fillFromDensity sets phi from the density.
func (b *latticeBuilder) fillFromDensity() {
	outside := b.design.Level * b.lat.PitchMM
	known := make([]bool, len(b.lat.Phi))
	for i := range b.lat.Phi {
		b.flags[i], b.lat.Phi[i] = voxel.FlagVoid, outside
		if cell := b.snapshotCell(b.lat.coord(i)); cell >= 0 {
			b.flags[i] = b.design.Snapshot.Flags[cell]
			known[i] = b.flags[i] == voxel.FlagDesign || b.flags[i] == voxel.FlagStartingShape
			if known[i] {
				b.lat.Phi[i] = outside - float64(b.design.Snapshot.Rho[cell])*b.lat.PitchMM
			}
		}
	}
	b.extendIntoPreserves(known)
}

// extendIntoPreserves gives the Preserve cells the values of the design next to them, for a
// few layers, so a member continues straight into the Preserve.
func (b *latticeBuilder) extendIntoPreserves(known []bool) {
	for range overlapLayers {
		b.extendLayer(b.lat.Phi, known)
	}
}

func (b *latticeBuilder) snapshotCell(c [3]int) int {
	s := b.design.Snapshot
	for d := range 3 {
		if c[d] -= latticePad; c[d] < 0 || c[d] >= s.Dims[d] {
			return -1
		}
	}
	return (c[2]*s.Dims[1]+c[1])*s.Dims[0] + c[0]
}

func (b *latticeBuilder) extendLayer(phi []float64, known []bool) {
	var fresh []int
	for i, flag := range b.flags {
		if flag != voxel.FlagPreserve || known[i] {
			continue
		}
		sum, n := 0.0, 0.0
		b.lat.forEachNeighbor(i, func(j int) {
			if known[j] {
				sum, n = sum+phi[j], n+1
			}
		})
		if n > 0 {
			phi[i] = sum / n
			fresh = append(fresh, i)
		}
	}
	for _, i := range fresh {
		known[i] = true
	}
}

// limitByPreserves keeps the free faces of the Preserves clear.
func (b *latticeBuilder) limitByPreserves() {
	b.measurePreserves()
	inset := flushInset * b.lat.PitchMM
	for i, flag := range b.flags {
		switch {
		case flag == voxel.FlagPreserve && b.touches(i, isOutside):
			b.lat.Phi[i] = max(b.lat.Phi[i], b.depth[i]+inset)
		case isOutside(flag) && b.touches(i, isPreserve):
			b.lat.Phi[i] = max(b.depth[i]+inset, 0.1*b.lat.PitchMM)
		}
	}
}

func isOutside(f voxel.VoxelFlag) bool  { return f == voxel.FlagVoid || f == voxel.FlagObstacle }
func isPreserve(f voxel.VoxelFlag) bool { return f == voxel.FlagPreserve }

// touches looks at the 26 nodes around i.
func (b *latticeBuilder) touches(i int, match func(voxel.VoxelFlag) bool) bool {
	c := b.lat.coord(i)
	for k := range 27 {
		n := [3]int{c[0] + k%3 - 1, c[1] + k/3%3 - 1, c[2] + k/9 - 1}
		if b.lat.contains(n) && match(b.flags[b.lat.index(n)]) {
			return true
		}
	}
	return false
}

func (l *ScalarLattice) contains(c [3]int) bool {
	for d := range 3 {
		if c[d] < 0 || c[d] >= l.Dims[d] {
			return false
		}
	}
	return true
}

func (b *latticeBuilder) measurePreserves() {
	n, band := len(b.lat.Phi), 4*b.lat.PitchMM
	b.owner, b.depth = make([]int32, n), make([]float64, n)
	for i := range b.owner {
		b.owner[i], b.depth[i] = noAnchor, band
	}
	for id, mesh := range b.preserves {
		tree := voxel.BuildBVH(mesh)
		voxel.ForEachChunk(n, func(lo, hi int) {
			for i := lo; i < hi; i++ {
				if p := b.lat.PointMM(b.lat.coord(i)); nearBox(p, mesh, band) {
					b.measureNode(i, p, tree, int32(id))
				}
			}
		})
	}
}

func (b *latticeBuilder) measureNode(i int, p [3]float64, tree *voxel.BVH, id int32) {
	_, phi := tree.ClassifyAndSDF(p, 4*b.lat.PitchMM)
	if phi >= b.depth[i] {
		return
	}
	b.depth[i] = phi
	if phi < 0 {
		b.owner[i] = id
	}
}

func nearBox(p [3]float64, m *voxel.WeldedMesh, band float64) bool {
	for d := range 3 {
		if p[d] < m.MinMM[d]-band || p[d] > m.MaxMM[d]+band {
			return false
		}
	}
	return true
}

func (b *latticeBuilder) limitByObstacles() {
	voxel.ForEachChunk(len(b.lat.Phi), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			missing := b.missingClearance(b.lat.PointMM(b.lat.coord(i)))
			b.lat.Phi[i] = max(b.lat.Phi[i], missing)
			b.locked[i] = missing > 0
		}
	})
}

// missingClearance is positive inside an Obstacle or too close to it.
func (b *latticeBuilder) missingClearance(p [3]float64) float64 {
	missing := math.Inf(-1)
	for _, tree := range b.obstacles {
		_, phi := tree.ClassifyAndSDF(p, 4*b.lat.PitchMM)
		missing = max(missing, b.design.ClearanceMM-phi)
	}
	return missing
}

func (b *latticeBuilder) keepOut(p [3]float64) (missingMM float64, away [3]float64) {
	if missingMM = b.missingClearance(p); missingMM <= 0 {
		return missingMM, away
	}
	h := 0.25 * b.lat.PitchMM
	for d := range 3 {
		lo, hi := p, p
		lo[d], hi[d] = p[d]-h, p[d]+h
		away[d] = b.missingClearance(lo) - b.missingClearance(hi)
	}
	return missingMM, voxel.Normalize3(away)
}

// anchors returns the owner of each node, or nil when the design has no Preserve.
func (b *latticeBuilder) anchors() []int32 {
	if len(b.preserves) == 0 {
		return nil
	}
	return b.owner
}

// dropDeadEnds removes the organic regions that touch only one of several Preserves. They
// carry no load from one Preserve to another, but each one is a separate piece in the CAD
// model. The largest region stays, because Preserves can also touch each other.
func (b *latticeBuilder) dropDeadEnds() int {
	if len(b.preserves) < 2 {
		return 0
	}
	label, count := b.lat.labelRegions(true)
	first, keep := make([]int32, count), largestRegion(label, count)
	for k := range first {
		first[k] = noAnchor
	}
	for i, k := range label {
		if k < 0 || b.owner[i] == noAnchor {
			continue
		}
		keep[k] = keep[k] || first[k] != noAnchor && first[k] != b.owner[i]
		first[k] = b.owner[i]
	}
	return b.lat.clearRegions(label, keep)
}

// unbridged returns the names of the Preserves that no organic part connects to the first
// one. Preserves that touch each other are connected.
func (b *latticeBuilder) unbridged() []string {
	links := b.connections()
	var apart []string
	for id := int32(1); id < int32(len(b.preserves)); id++ {
		if links.find(id) != links.find(0) {
			apart = append(apart, fmt.Sprintf("%q", b.preserves[id].BodyKey))
		}
	}
	return apart
}

// connections joins the Preserves (first numbers) with the organic regions (after them).
func (b *latticeBuilder) connections() disjointSet {
	label, count := b.lat.labelRegions(true)
	n := int32(len(b.preserves))
	links := newDisjointSet(int(n) + count)
	for i, a := range b.owner {
		if a == noAnchor {
			continue
		}
		if label[i] >= 0 {
			links.join(a, n+label[i])
		}
		b.lat.forEachNeighbor(i, func(j int) {
			if b.owner[j] != noAnchor {
				links.join(a, b.owner[j])
			}
		})
	}
	return links
}
