// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"fmt"
	"math"

	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
)

// drawnCurve holds the sketch points of a curve.
type drawnCurve struct {
	id          uint64
	first, last uint64
	poles       []uint64 // of a spline
	center      uint64   // of an arc
}

func (w *sketchWriter) drawLoop(l PlateLoop) error {
	if len(l.Curves) == 0 {
		return w.drawCircle(l)
	}
	drawn := make([]drawnCurve, len(l.Curves))
	for i, c := range l.Curves {
		var err error
		if drawn[i], err = w.drawCurve(c); err != nil {
			return err
		}
	}
	if err := w.fixSplines(l.Curves, drawn); err != nil {
		return err
	}
	if err := w.closeLoop(drawn); err != nil {
		return err
	}
	return w.dimensionArcs(l.Curves, drawn) // the ends of an arc are fixed now
}

func (w *sketchWriter) dimensionArcs(curves []PlateCurve, drawn []drawnCurve) error {
	for i, c := range curves {
		if err := w.dimensionArc(c, drawn[i]); err != nil {
			return err
		}
	}
	return nil
}

func (w *sketchWriter) closeLoop(drawn []drawnCurve) error {
	for i, c := range drawn {
		if err := w.constrain(types.GeoConstraintCoincident, c.last, drawn[(i+1)%len(drawn)].first); err != nil {
			return err
		}
	}
	return nil
}

func (w *sketchWriter) drawCurve(c PlateCurve) (drawnCurve, error) {
	args := wire.AddSketchEntityArgs{Kind: "arc", Variant: "centerStartEnd", CCW: !c.Clockwise, PointExprs: [][]string{pointExpr(c.Center), pointExpr(c.Start), pointExpr(c.End)}}
	if len(c.Poles) > 0 {
		args = wire.AddSketchEntityArgs{Kind: "spline", Variant: "controlPoint"}
		for _, p := range c.Poles {
			args.PointExprs = append(args.PointExprs, pointExpr(p))
		}
	}
	res, err := w.entity(args)
	if err != nil {
		return drawnCurve{}, err
	}
	ids := res.PointIDs
	if len(ids) != len(args.PointExprs) {
		return drawnCurve{}, fmt.Errorf("brep: the host gave %d points for a %s (expected %d)", len(ids), args.Kind, len(args.PointExprs))
	}
	if len(c.Poles) > 0 {
		return drawnCurve{id: res.EntityID, first: ids[0], last: ids[len(ids)-1], poles: ids}, nil
	}
	return drawnCurve{id: res.EntityID, center: ids[0], first: ids[1], last: ids[2]}, nil
}

// fixSplines fixes every pole one time. A joint between two splines gets its position from
// one of them: a point that is fixed twice makes the sketch over-constrained.
func (w *sketchWriter) fixSplines(curves []PlateCurve, drawn []drawnCurve) error {
	for i, c := range drawn {
		if len(c.poles) == 0 {
			continue
		}
		free := c.poles
		if i > 0 && len(curves[i-1].Poles) > 0 {
			free = free[1:]
			if i == len(drawn)-1 && len(curves[0].Poles) > 0 {
				free = free[:len(free)-1] // the first spline of the loop fixes this joint
			}
		}
		if err := w.fixPoles(c, free); err != nil {
			return err
		}
	}
	return nil
}

func (w *sketchWriter) fixPoles(c drawnCurve, free []uint64) error {
	if len(free) == len(c.poles) {
		return w.constrain(types.GeoConstraintGround, c.id)
	}
	for _, p := range free {
		if err := w.constrain(types.GeoConstraintFix, p); err != nil {
			return err
		}
	}
	return nil
}

// dimensionArc removes the last freedom of an arc between two fixed points. The radius does
// not control a half circle, because the radius has its minimum there. The position of the
// center controls it.
func (w *sketchWriter) dimensionArc(c PlateCurve, d drawnCurve) error {
	if len(c.Poles) > 0 {
		return nil
	}
	*w.shapes++
	chord := sub2(c.End, c.Start)
	if half := norm2(chord) / 2; half < 0.95*c.RadiusMM {
		return w.dimensionRadius(fmt.Sprintf("arc%d_radius", *w.shapes), c.RadiusMM, d.id)
	}
	axis := 0 // the center moves normal to the chord
	if math.Abs(chord[0]) > math.Abs(chord[1]) {
		axis = 1
	}
	return w.dimensionPosition(fmt.Sprintf("arc%d", *w.shapes), axis, c.Center[axis], d.center)
}

func (w *sketchWriter) dimensionRadius(name string, mm float64, curve uint64) error {
	param, err := w.params.add(name, mm)
	if err != nil {
		return err
	}
	return w.dimension(wire.AddDimensionArgs{Kind: string(types.DimConstraintRadius), Entities: []uint64{curve}, Expression: param})
}

func (w *sketchWriter) dimension(args wire.AddDimensionArgs) error {
	args.SketchIndex = w.index
	if _, err := w.api.Sketch().Dimension(w.index).AddWith(args); err != nil {
		return fmt.Errorf("brep: %s dimension %s in sketch %d: %w", args.Kind, args.Expression, w.index, err)
	}
	return nil
}

// dimensionPosition puts a point at a parameter distance from the origin along one sketch
// axis. A distance of zero has no direction, so an alignment replaces it.
func (w *sketchWriter) dimensionPosition(name string, axis int, mm float64, point uint64) error {
	const zeroMM = 1e-3
	if math.Abs(mm) < zeroMM {
		kinds := [2]types.GeometricConstraintKind{types.GeoConstraintVerticalAlign, types.GeoConstraintHorizontalAlign}
		return w.constrain(kinds[axis], w.origin, point)
	}
	param, err := w.params.add(name+[2]string{"_x", "_y"}[axis], math.Abs(mm))
	if err != nil {
		return err
	}
	orientation := [2]string{"horizontal", "vertical"}[axis]
	return w.dimension(wire.AddDimensionArgs{Kind: string(types.DimConstraintDistance), Entities: []uint64{w.origin, point}, Expression: param, Orientation: orientation})
}

func (w *sketchWriter) drawCircle(l PlateLoop) error {
	*w.shapes++
	center := point2{math.Round(l.Center[0]*1e3) / 1e3, math.Round(l.Center[1]*1e3) / 1e3}
	res, err := w.entity(wire.AddSketchEntityArgs{Kind: "circle", Variant: "centerRadius", PointExprs: [][]string{pointExpr(center)}, Radius: lengthExpr(l.RadiusMM)})
	if err != nil {
		return err
	}
	if len(res.PointIDs) != 1 {
		return fmt.Errorf("brep: the host gave %d points for a circle (expected 1)", len(res.PointIDs))
	}
	name := fmt.Sprintf("circle%d", *w.shapes)
	for axis := range 2 {
		if err := w.dimensionPosition(name, axis, center[axis], res.PointIDs[0]); err != nil {
			return err
		}
	}
	return w.dimensionRadius(name+"_radius", l.RadiusMM, res.EntityID)
}
