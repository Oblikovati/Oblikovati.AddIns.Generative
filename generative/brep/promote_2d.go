// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"fmt"
	"math"
	"slices"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/api/wire/featureargs"
)

// PlateRequest is one outcome of the 2-Axis Cutting method for native features (#22).
type PlateRequest struct {
	OutcomeID string
	Plate     *PlatePart
	Preserves []string // body keys
}

// PlateResult lists what the promotion added to the Part.
type PlateResult struct {
	Features   []string // extrusions, then the combine feature
	Parameters []string
}

// PromotePlate adds the plate to the active Part as an editable model, in one transaction:
// a work plane, one fully constrained sketch and one extrusion for each region, and a
// combine feature that joins them with the Preserves. The Preserve faces stay exact.
//
//	result, err := brep.PromotePlate(cli, brep.PlateRequest{OutcomeID: "OUT_3", Plate: plate, Preserves: keys})
func PromotePlate(c *client.Client, req PlateRequest) (PlateResult, error) {
	if c == nil || req.Plate == nil || len(req.Plate.Regions) == 0 || req.OutcomeID == "" || len(req.Preserves) == 0 {
		return PlateResult{}, fmt.Errorf("brep: 2D promotion with client=%v plate=%v outcome=%q preserves=%d (expected all, and >= 1 region)", c != nil, req.Plate != nil, req.OutcomeID, len(req.Preserves))
	}
	before, err := bodyIndices(c)
	if err != nil {
		return PlateResult{}, err
	}
	for _, key := range req.Preserves {
		if _, ok := before[key]; !ok {
			return PlateResult{}, fmt.Errorf("brep: Preserve %q is not in the document (expected a live body key)", key)
		}
	}
	p := &platePromotion{api: c, req: req, before: before}
	if p.params, err = newParameterWriter(c, req.OutcomeID); err != nil {
		return PlateResult{}, err
	}
	err = inTransaction(c, "Design from Outcome (2D)", p.run)
	return PlateResult{Features: p.features, Parameters: p.params.names}, err
}

type platePromotion struct {
	api      *client.Client
	req      PlateRequest
	before   map[string]int
	params   *parameterWriter
	features []string
	shapes   int
}

func (p *platePromotion) run() error {
	plane, err := p.addWorkPlane()
	if err != nil {
		return err
	}
	thickness, err := p.params.add("thickness", p.req.Plate.HiMM-p.req.Plate.LoMM)
	if err != nil {
		return err
	}
	for _, region := range p.req.Plate.Regions {
		if err := p.extrude(region, plane, thickness); err != nil {
			return err
		}
	}
	return p.combine()
}

// plateFrames holds, for each cutting axis, the origin plane normal to it and the origin axis
// that is the first plane axis.
var plateFrames = [3][2]string{
	{types.WorkRefYZPlane, types.WorkRefYAxis},
	{types.WorkRefXZPlane, types.WorkRefZAxis},
	{types.WorkRefXYPlane, types.WorkRefXAxis},
}

func (p *platePromotion) addWorkPlane() (int, error) {
	offset, err := p.params.add("offset", p.req.Plate.LoMM)
	if err != nil {
		return 0, err
	}
	res, err := p.api.WorkPlanes().Create(wire.CreateWorkPlaneArgs{Kind: "plane-offset", Refs: []string{plateFrames[p.req.Plate.Axis][0]}, Offset: offset})
	if err != nil {
		return 0, fmt.Errorf("brep: work plane at %s: %w", offset, err)
	}
	if !res.Healthy {
		return 0, fmt.Errorf("brep: work plane %q at %s is not healthy (expected a healthy plane)", res.Name, offset)
	}
	return res.Index, nil
}

func (p *platePromotion) extrude(r PlateRegion, plane int, thickness string) error {
	created, err := p.api.Sketch().CreateOnWorkPlaneOriented(plane, wire.SketchOrientation{Axis: plateFrames[p.req.Plate.Axis][1], AxisIsX: true})
	if err != nil {
		return fmt.Errorf("brep: sketch on work plane %d: %w", plane, err)
	}
	w := &sketchWriter{api: p.api, index: created.SketchIndex, params: p.params, shapes: &p.shapes}
	if err := w.drawRegion(r); err != nil {
		return err
	}
	if err := w.checkConstrained(); err != nil {
		return err
	}
	profile, err := w.findProfile(r)
	if err != nil {
		return err
	}
	name, err := addHealthyFeature(p.api, featureargs.Extrude{SketchIndex: w.index, ProfileIndex: profile, Distance: thickness, Operation: "new"})
	p.features = append(p.features, name)
	return err
}

func (w *sketchWriter) checkConstrained() error {
	s, err := w.api.Sketch().ConstraintStatus(w.index)
	if err != nil {
		return fmt.Errorf("brep: constraint status of sketch %d: %w", w.index, err)
	}
	if s.DOF != 0 || s.Redundant != 0 {
		return fmt.Errorf("brep: sketch %d has %d degrees of freedom and %d redundant constraints (expected 0 and 0)", w.index, s.DOF, s.Redundant)
	}
	return nil
}

// findProfile returns the profile with the material. The host also lists each hole.
func (w *sketchWriter) findProfile(r PlateRegion) (int, error) {
	list, err := w.api.Sketch().Profiles(w.index)
	if err != nil {
		return 0, fmt.Errorf("brep: profiles of sketch %d: %w", w.index, err)
	}
	const mm2PerCM2, share = 100, 0.05
	want := r.AreaMM2() / mm2PerCM2
	for _, p := range list.Profiles {
		if p.Closed && p.Holes == len(r.Holes) && math.Abs(p.Area-want) <= share*want {
			return p.Index, nil
		}
	}
	return 0, fmt.Errorf("brep: sketch %d has profiles %+v (expected one with %d holes and about %g cm²)", w.index, list.Profiles, len(r.Holes), want)
}

// combine joins the plate with the Preserves. The Preserve bodies stay in the Part, because
// the study and its other outcomes refer to them.
func (p *platePromotion) combine() error {
	plates, now, err := p.newBodies()
	if err != nil {
		return err
	}
	args := featureargs.Combine{TargetIndex: now[plates[0]], Operation: "join", KeepToolBodies: true}
	for _, key := range p.req.Preserves {
		args.ToolIndices = append(args.ToolIndices, now[key])
	}
	if err := p.addFeature(args); err != nil || len(plates) == 1 {
		return err
	}
	if now, err = bodyIndices(p.api); err != nil {
		return err
	}
	rest := featureargs.Combine{TargetIndex: now[plates[0]], Operation: "join"}
	for _, key := range plates[1:] { // these bodies become a part of the first one
		rest.ToolIndices = append(rest.ToolIndices, now[key])
	}
	return p.addFeature(rest)
}

func (p *platePromotion) addFeature(args featureargs.Combine) error {
	name, err := addHealthyFeature(p.api, args)
	p.features = append(p.features, name)
	return err
}

// newBodies returns the keys of the extruded regions in body order, and all body indices.
func (p *platePromotion) newBodies() (keys []string, now map[string]int, err error) {
	if now, err = bodyIndices(p.api); err != nil {
		return nil, nil, err
	}
	for key := range now {
		if _, old := p.before[key]; !old {
			keys = append(keys, key)
		}
	}
	if len(keys) != len(p.req.Plate.Regions) {
		return nil, nil, fmt.Errorf("brep: the extrusions made %d bodies (expected %d)", len(keys), len(p.req.Plate.Regions))
	}
	slices.SortFunc(keys, func(a, b string) int { return now[a] - now[b] }) // the order of a map is random
	return keys, now, nil
}
