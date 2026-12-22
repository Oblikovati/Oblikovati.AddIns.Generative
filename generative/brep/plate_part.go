// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"cmp"
	"fmt"
	"math"
	"slices"
	"strings"
)

// PlatePart is a cut plate as CAD curves. The curves are in the plane axes that follow the
// cutting axis: (Y, Z) for X, (Z, X) for Y, and (X, Y) for Z.
type PlatePart struct {
	Axis    int
	LoMM    float64 // faces of the plate along the axis
	HiMM    float64
	Regions []PlateRegion
	// DeviationMM is the largest distance between the design and the curves.
	DeviationMM  float64
	DroppedLoops int // islands, dead ends, and holes below the resolution of the design
}

// PlateRegion is one connected profile with its holes.
type PlateRegion struct {
	Outer PlateLoop
	Holes []PlateLoop
}

// AreaMM2 returns the area of the material.
//
//	area := region.AreaMM2()
func (r PlateRegion) AreaMM2() float64 {
	area := r.Outer.AreaMM2
	for _, h := range r.Holes {
		area -= h.AreaMM2
	}
	return area
}

// smallestLoopCells is the side of the smallest hole or island that the plate keeps.
const smallestLoopCells = 2.5

// ExtractPlate reconstructs a design of the 2-Axis Cutting method as a plate normal to the
// axis (0 = X, 1 = Y, 2 = Z) with arcs, circles, and cubic B-splines (#22). It refuses a
// design that one plate cannot replace.
//
//	plate, err := design.ExtractPlate(2)
func (d DesignSolid) ExtractPlate(axis int) (*PlatePart, error) {
	if axis < 0 || axis > 2 {
		return nil, fmt.Errorf("brep: plate axis %d (expected 0, 1, or 2)", axis)
	}
	b, _, err := d.sample()
	if err != nil {
		return nil, err
	}
	field, err := b.plateField(axis)
	if err != nil {
		return nil, err
	}
	out := &PlatePart{Axis: axis, LoMM: field.loMM, HiMM: field.hiMM}
	profiles := out.sortLoops(field)
	found := len(profiles)
	if profiles, err = b.connectedProfiles(field, axis, profiles); err != nil {
		return nil, err
	}
	out.DroppedLoops += found - len(profiles)
	out.fit(profiles, field.pitch)
	return out, nil
}

// profile is a region before the fit: the outer line and the lines of the holes.
type profile struct {
	outer []point2
	holes [][]point2
}

func (p profile) contains(at point2) bool {
	return loopContains(p.outer, at) && !slices.ContainsFunc(p.holes, func(h []point2) bool { return loopContains(h, at) })
}

// sortLoops gives each hole to the smallest outer line around it.
func (o *PlatePart) sortLoops(f *plateField) []profile {
	var out []profile
	var holes [][]point2
	smallest := smallestLoopCells * smallestLoopCells * f.pitch * f.pitch
	for _, loop := range f.loops() {
		area := loopArea(loop)
		switch {
		case math.Abs(area) < smallest:
			o.DroppedLoops++
		case area > 0:
			out = append(out, profile{outer: loop})
		default:
			holes = append(holes, loop)
		}
	}
	return assignHoles(out, holes)
}

func assignHoles(all []profile, holes [][]point2) []profile {
	slices.SortStableFunc(all, func(a, b profile) int { return cmp.Compare(loopArea(a.outer), loopArea(b.outer)) })
	for _, h := range holes {
		if i := slices.IndexFunc(all, func(p profile) bool { return loopContains(p.outer, h[0]) }); i >= 0 {
			all[i].holes = append(all[i].holes, h)
		}
	}
	return all
}

// connectedProfiles drops the regions that carry no load: they touch no Preserve, or only one
// of several. It returns an error when the
// plate does not connect all Preserves, because the part would then be in pieces.
func (b *latticeBuilder) connectedProfiles(f *plateField, axis int, all []profile) ([]profile, error) {
	links, ends := b.plateLinks(f, axis, all)
	var apart []string
	for id := 1; id < len(b.preserves); id++ {
		if links.find(int32(id)) != links.find(0) {
			apart = append(apart, fmt.Sprintf("%q", b.preserves[id].BodyKey))
		}
	}
	if len(apart) > 0 {
		return nil, fmt.Errorf("brep: one plate normal to axis %d does not connect Preserve %s to the other Preserves (expected one load path; use the solid instead)", axis, strings.Join(apart, ", "))
	}
	var out []profile
	for k, p := range all {
		if len(ends[k]) >= min(2, len(b.preserves)) {
			out = append(out, p)
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("brep: the plate normal to axis %d has no profile at a Preserve (expected >= 1)", axis)
	}
	return out, nil
}

// plateLinks joins each Preserve with the profiles that enter it, and lists the Preserves of
// each profile.
func (b *latticeBuilder) plateLinks(f *plateField, axis int, all []profile) (links disjointSet, ends []map[int32]bool) {
	n := len(b.preserves)
	links, ends = newDisjointSet(n+len(all)), make([]map[int32]bool, len(all))
	for k := range ends {
		ends[k] = map[int32]bool{}
	}
	for i, owner := range b.owner {
		c := b.lat.coord(i)
		column := c[(axis+1)%3] + c[(axis+2)%3]*f.dims[0]
		if owner == noAnchor || f.phi[column] >= 0 {
			continue
		}
		at := f.node(column)
		if k := slices.IndexFunc(all, func(p profile) bool { return p.contains(at) }); k >= 0 {
			links.join(owner, int32(n+k))
			ends[k][owner] = true
		}
	}
	return links, ends
}

func (o *PlatePart) fit(profiles []profile, cellMM float64) {
	one := func(loop []point2) PlateLoop {
		curves, off := fitLoop(loop, cellMM)
		o.DeviationMM = max(o.DeviationMM, off)
		return curves
	}
	for _, p := range profiles {
		region := PlateRegion{Outer: one(p.outer)}
		for _, h := range p.holes {
			region.Holes = append(region.Holes, one(h))
		}
		o.Regions = append(o.Regions, region)
	}
}
