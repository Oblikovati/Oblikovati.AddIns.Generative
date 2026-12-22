// SPDX-License-Identifier: Apache-2.0

package scheduler

import (
	"oblikovati.org/generative/generative/bc"
	"oblikovati.org/generative/generative/voxel"
)

// loadPathHolds reports whether solid cells connect every loaded node to a support. A solver
// cannot see a broken member: the weak material in the gap still carries the load, and the
// stress in the remaining parts decreases, so the design looks better than an intact one.
func loadPathHolds(grid *voxel.BrickGrid, cases []*bc.AssembledLoadCase, rho []float64, solidLevel float64) (bool, error) {
	lat, err := voxel.BuildDenseLattice(grid, 0)
	if err != nil {
		return false, err
	}
	elemNodes, solid := grid.Levels[0].ElemNodes, func(e int32) bool { return rho[e] >= solidLevel }
	for _, lc := range cases {
		reached := reachFrom(lat, elemNodes, supportNodes(lc.Constraints), solid)
		if !coversLoads(elemNodes, reached, solid, lc.StaticForcesN) {
			return false, nil
		}
	}
	return true, nil
}

func supportNodes(set *bc.ConstraintSet) map[int32]bool {
	nodes := map[int32]bool{}
	for _, c := range set.ConstrainedNodes {
		nodes[c.NodeID] = true
	}
	for _, g := range set.CoupledGroups {
		for _, n := range g.Nodes {
			nodes[n] = true
		}
	}
	return nodes
}

// reachFrom marks the solid elements that a chain of common faces connects to a start node.
// A common edge or corner is not a connection, because it cannot carry a moment.
func reachFrom(lat *voxel.DenseLattice, elemNodes [][8]int32, start map[int32]bool, solid func(e int32) bool) []bool {
	reached := make([]bool, len(elemNodes))
	var open []int32
	visit := func(e int32) {
		if e >= 0 && !reached[e] && solid(e) {
			reached[e] = true
			open = append(open, e)
		}
	}
	for e, nodes := range elemNodes {
		if touches(nodes, start) {
			visit(int32(e))
		}
	}
	for len(open) > 0 {
		cell := int(lat.CellOf[open[len(open)-1]])
		open = open[:len(open)-1]
		for side := range 6 {
			visit(lat.ElemOf[lat.Neighbor(cell, side/2, 2*(side%2)-1)])
		}
	}
	return reached
}

func touches(nodes [8]int32, set map[int32]bool) bool {
	for _, n := range nodes {
		if set[n] {
			return true
		}
	}
	return false
}

// coversLoads fails when a load acts on solid material that is not connected. A loaded node
// without any solid neighbour is normal: a CAD edge between two grid lines puts some nodes
// next to the body, and the body itself takes their force through the shared cells.
func coversLoads(elemNodes [][8]int32, reached []bool, solid func(e int32) bool, forces []float64) bool {
	onSolid := touchedNodes(elemNodes, len(forces)/3, solid)
	carried := touchedNodes(elemNodes, len(forces)/3, func(e int32) bool { return reached[e] })
	loaded, held := 0, 0
	for n := range carried {
		if !isLoaded(forces, n) {
			continue
		}
		if onSolid[n] && !carried[n] {
			return false
		}
		loaded++
		if carried[n] {
			held++
		}
	}
	return loaded == 0 || held > 0
}

func isLoaded(forces []float64, node int) bool {
	return forces[3*node] != 0 || forces[3*node+1] != 0 || forces[3*node+2] != 0
}

func touchedNodes(elemNodes [][8]int32, nodeCount int, member func(e int32) bool) []bool {
	touched := make([]bool, nodeCount)
	for e, nodes := range elemNodes {
		if !member(int32(e)) {
			continue
		}
		for _, n := range nodes {
			touched[n] = true
		}
	}
	return touched
}
