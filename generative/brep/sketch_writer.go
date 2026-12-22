// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"fmt"
	"strings"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
)

// lengthExpr has a unit, because a host can read a plain number as its own length unit.
func lengthExpr(mm float64) string { return fmt.Sprintf("%.6f mm", mm) }

func pointExpr(p point2) []string { return []string{lengthExpr(p[0]), lengthExpr(p[1])} }

// parameterWriter adds user parameters with a common prefix that no other parameter has.
type parameterWriter struct {
	api    client.Parameters
	prefix string
	names  []string
}

func newParameterWriter(c *client.Client, base string) (*parameterWriter, error) {
	list, err := c.Parameters().List()
	if err != nil {
		return nil, fmt.Errorf("brep: list parameters: %w", err)
	}
	clean := strings.Map(func(r rune) rune {
		if r >= '0' && r <= '9' || r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' {
			return r
		}
		return '_'
	}, base)
	w := &parameterWriter{api: c.Parameters(), prefix: clean + "_"}
	for n := 2; w.taken(list.Parameters); n++ {
		w.prefix = fmt.Sprintf("%s_%d_", clean, n)
	}
	return w, nil
}

func (w *parameterWriter) taken(list []wire.ParameterInfo) bool {
	for _, p := range list {
		if strings.HasPrefix(p.Name, w.prefix) {
			return true
		}
	}
	return false
}

// add creates a length parameter and returns its name.
func (w *parameterWriter) add(name string, mm float64) (string, error) {
	full := w.prefix + name
	if _, err := w.api.Add(wire.ParameterSetArgs{Name: full, Expression: lengthExpr(mm)}); err != nil {
		return "", fmt.Errorf("brep: add parameter %s = %s: %w", full, lengthExpr(mm), err)
	}
	w.names = append(w.names, full)
	return full, nil
}

// sketchWriter draws one profile and constrains it fully. Circles and arcs get parameters.
// The poles of a spline are fixed, because a free form has no dimension with a meaning.
type sketchWriter struct {
	api    *client.Client
	index  int
	params *parameterWriter
	origin uint64
	shapes *int // number of circles and arcs in the part, for the parameter names
}

func (w *sketchWriter) drawRegion(r PlateRegion) error {
	origin, err := w.entity(wire.AddSketchEntityArgs{Kind: "point", PointExprs: [][]string{pointExpr(point2{})}})
	if err != nil {
		return err
	}
	w.origin = origin.EntityID
	if len(origin.PointIDs) > 0 {
		w.origin = origin.PointIDs[0]
	}
	if err := w.constrain(types.GeoConstraintGround, w.origin); err != nil {
		return err
	}
	for _, loop := range append([]PlateLoop{r.Outer}, r.Holes...) {
		if err := w.drawLoop(loop); err != nil {
			return err
		}
	}
	return nil
}

func (w *sketchWriter) entity(args wire.AddSketchEntityArgs) (wire.AddSketchEntityResult, error) {
	args.SketchIndex = w.index
	res, err := w.api.Sketch().AddEntity(args)
	if err != nil {
		return res, fmt.Errorf("brep: add %s %v to sketch %d: %w", args.Kind, args.PointExprs, w.index, err)
	}
	return res, nil
}

func (w *sketchWriter) constrain(kind types.GeometricConstraintKind, entities ...uint64) error {
	if _, err := w.api.Sketch().Constrain(w.index).Add(kind, entities...); err != nil {
		return fmt.Errorf("brep: constraint %s on %v in sketch %d: %w", kind, entities, w.index, err)
	}
	return nil
}
