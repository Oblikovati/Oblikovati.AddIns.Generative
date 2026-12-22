// SPDX-License-Identifier: Apache-2.0

package brep

import "math"

// facePairs are the two in-plane axes of a lattice face for each normal axis.
var facePairs = [3][2]int{{1, 2}, {2, 0}, {0, 1}}

// CleanupReport tells what the topology cleanup changed. The caller shows it to the user,
// because each number is a difference between the optimized design and the solid.
type CleanupReport struct {
	RemovedDeadEnds int // parts at only one Preserve, which carry no load
	RemovedIslands  int // parts that touch no Preserve
	FilledCavities  int // closed voids, which no process can make
	RepairedNodes   int // diagonal contacts: pinch vertices and tunnels below the lattice pitch
}

// WellCompose removes every diagonal contact of the solid, so that the surface through the
// lattice is a 2-manifold. It fills the outside node with the smallest value; where locked
// forbids that, it clears an inside node instead.
//
// Both passes only move in one direction, so they terminate. The clearing pass can always
// finish, because it has no forbidden nodes.
//
//	repaired := brep.WellCompose(lattice, nil)
func WellCompose(l *ScalarLattice, locked []bool) int {
	repaired := l.sweepFaces(func(face [4]int) int { return l.nodeToFill(face, locked) })
	return repaired + l.sweepFaces(l.nodeToClear)
}

// sweepFaces changes the sign of the picked node of every diagonal face until none is left.
func (l *ScalarLattice) sweepFaces(pick func(face [4]int) int) int {
	total := 0
	for {
		changed := 0
		for i := range l.Phi {
			for axis := range 3 {
				if face, ok := l.face(i, axis); ok && l.isDiagonal(face) {
					if n := pick(face); n >= 0 {
						l.flip(n)
						changed++
					}
				}
			}
		}
		if total += changed; changed == 0 {
			return total
		}
	}
}

// face returns the nodes of the unit face at node i with the given normal, in cyclic order.
func (l *ScalarLattice) face(i, axis int) (nodes [4]int, ok bool) {
	c, pair, s := l.coord(i), facePairs[axis], l.strides()
	if c[pair[0]]+1 >= l.Dims[pair[0]] || c[pair[1]]+1 >= l.Dims[pair[1]] {
		return nodes, false
	}
	u, v := s[pair[0]], s[pair[1]]
	return [4]int{i, i + u, i + u + v, i + v}, true
}

func (l *ScalarLattice) isDiagonal(f [4]int) bool {
	a, b := l.Phi[f[0]] < 0, l.Phi[f[1]] < 0
	return a != b && a == (l.Phi[f[2]] < 0) && b == (l.Phi[f[3]] < 0)
}

// flip keeps a small distance from zero, so that the surface stays away from the node.
func (l *ScalarLattice) flip(n int) {
	size := max(math.Abs(l.Phi[n]), 0.1*l.PitchMM)
	if l.Phi[n] < 0 {
		l.Phi[n] = min(size, 0.5*l.PitchMM)
	} else {
		l.Phi[n] = -min(size, 0.5*l.PitchMM)
	}
}

func (l *ScalarLattice) nodeToFill(face [4]int, locked []bool) int {
	best := -1
	for _, n := range face {
		free := l.Phi[n] >= 0 && (locked == nil || !locked[n]) && !l.onBoundary(l.coord(n))
		if free && (best < 0 || l.Phi[n] < l.Phi[best]) {
			best = n
		}
	}
	return best
}

func (l *ScalarLattice) nodeToClear(face [4]int) int {
	best := -1
	for _, n := range face {
		if l.Phi[n] < 0 && (best < 0 || l.Phi[n] > l.Phi[best]) {
			best = n
		}
	}
	return best
}

// labelRegions numbers the 6-connected regions of inside nodes or of outside nodes. Other
// nodes get -1.
func (l *ScalarLattice) labelRegions(inside bool) (label []int32, count int) {
	label = make([]int32, len(l.Phi))
	for i := range label {
		label[i] = -1
	}
	for i := range l.Phi {
		if label[i] < 0 && (l.Phi[i] < 0) == inside {
			l.floodRegion(i, int32(count), label)
			count++
		}
	}
	return label, count
}

func (l *ScalarLattice) floodRegion(seed int, id int32, label []int32) {
	inside, stack := l.Phi[seed] < 0, []int{seed}
	label[seed] = id
	for len(stack) > 0 {
		i := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		l.forEachNeighbor(i, func(n int) {
			if label[n] < 0 && (l.Phi[n] < 0) == inside {
				label[n] = id
				stack = append(stack, n)
			}
		})
	}
}

func (l *ScalarLattice) forEachNeighbor(i int, visit func(n int)) {
	c, s := l.coord(i), l.strides()
	for d := range 3 {
		if c[d] > 0 {
			visit(i - s[d])
		}
		if c[d]+1 < l.Dims[d] {
			visit(i + s[d])
		}
	}
}

// FillCavities closes every void that has no connection to the exterior.
//
//	filled := brep.FillCavities(lattice)
func FillCavities(l *ScalarLattice) int {
	label, count := l.labelRegions(false)
	for i, id := range label {
		if id > 0 { // region 0 contains node 0, which is always exterior
			l.flip(i)
		}
	}
	return count - 1
}

// DropIslands clears the solid regions that contain no anchor node. An anchor node is
// inside a Preserve, so an island carries no load. Without anchors the largest region stays.
//
//	removed := brep.DropIslands(lattice, anchor)
func DropIslands(l *ScalarLattice, anchor []int32) int {
	label, count := l.labelRegions(true)
	keep := regionsWithAnchor(label, count, anchor)
	if anchor == nil {
		keep = largestRegion(label, count)
	}
	return l.clearRegions(label, keep)
}

// clearRegions makes the regions outside that are not in keep, and returns their number.
func (l *ScalarLattice) clearRegions(label []int32, keep []bool) (removed int) {
	for _, kept := range keep {
		if !kept {
			removed++
		}
	}
	for i, id := range label {
		if id >= 0 && !keep[id] {
			l.flip(i)
		}
	}
	return removed
}

func regionsWithAnchor(label []int32, count int, anchor []int32) []bool {
	keep := make([]bool, count)
	for i, a := range anchor {
		if a >= 0 && label[i] >= 0 {
			keep[label[i]] = true
		}
	}
	return keep
}

func largestRegion(label []int32, count int) []bool {
	size, best := make([]int, count), 0
	for _, id := range label {
		if id >= 0 {
			size[id]++
		}
	}
	for id := range size {
		if size[id] > size[best] {
			best = id
		}
	}
	keep := make([]bool, count)
	if count > 0 {
		keep[best] = true
	}
	return keep
}
