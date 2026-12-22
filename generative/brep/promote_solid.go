// SPDX-License-Identifier: Apache-2.0

package brep

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/api/wire/featureargs"
	"oblikovati.org/generative/generative/meta"
	"oblikovati.org/generative/generative/voxel"
)

// ObstacleBody is a keep-out body of the study.
type ObstacleBody struct {
	Key string
	// OffsetHandle is the transient body with the Obstacle Offset, or 0 without an offset.
	OffsetHandle int
}

// SolidRequest is one outcome for the "Design from Outcome" solid (#22).
type SolidRequest struct {
	OutcomeID         string
	Name              string
	Solid             *PatchSolid
	Preserves         []string // body keys
	Obstacles         []ObstacleBody
	DrivingParameters []string
}

// SolidResult tells which body the host accepted.
type SolidResult struct {
	Feature string
	// Fused is true when the Preserves are part of the new body. It is false when the organic
	// solid is a separate body that overlaps the Preserves; Reason then holds the answer of
	// the host. The faces of the Preserves are exact in both cases.
	Fused  bool
	Reason string
	// Lineage reports whether the feature stores the outcome ID.
	Lineage bool
	Stats   wire.BrepBodyStats
}

// PromoteSolid adds the outcome to the active Part as one base feature, in one transaction.
// It joins the organic solid with the exact Preserve bodies and removes the Obstacles.
//
// The B-rep contract accepts any transient handle for a base feature, but a host can refuse
// the result of a Boolean operation. The organic solid is then added as a separate body.
//
//	result, err := brep.PromoteSolid(cli, brep.SolidRequest{OutcomeID: "OUT_3", Name: "Outcome 3", Solid: solid, Preserves: keys})
func PromoteSolid(c *client.Client, req SolidRequest) (SolidResult, error) {
	if c == nil || req.Solid == nil || req.OutcomeID == "" || len(req.Preserves) == 0 {
		return SolidResult{}, fmt.Errorf("brep: promotion with client=%v solid=%v outcome=%q preserves=%d (expected all of them)", c != nil, req.Solid != nil, req.OutcomeID, len(req.Preserves))
	}
	p := &solidPromotion{api: c, brep: c.TransientBRep(), req: req}
	defer p.release()
	if err := p.prepare(); err != nil {
		return SolidResult{}, err
	}
	var out SolidResult
	err := inTransaction(c, "Design from Outcome", func() (err error) {
		out, err = p.commit()
		return err
	})
	return out, err
}

type solidPromotion struct {
	api  *client.Client
	brep client.TransientBRep
	req  SolidRequest

	definition types.BrepBodyDefinition
	bodies     map[string]int // body key -> index in the document
	handles    []int          // transient bodies to delete
	organic    wire.BrepHandleResult
	fused      wire.BrepHandleResult
	trimmed    bool // an Obstacle removed material, so the definition is not current
	lineage    bool
}

func (p *solidPromotion) release() {
	for _, h := range p.handles {
		_ = untilExecuted(func() error { return p.brep.Delete(h) }) // a body that stays only uses memory
	}
}

// prepare builds and checks all bodies before the document changes.
func (p *solidPromotion) prepare() (err error) {
	if p.bodies, err = bodyIndices(p.api); err != nil {
		return err
	}
	if p.lineage, err = acceptsArgument(p.api, featureargs.KindNonParametricBaseFeature, "clientId"); err != nil {
		return err
	}
	if err := p.buildOrganic(); err != nil {
		return err
	}
	if err := p.cutObstacles(); err != nil {
		return err
	}
	return p.fusePreserves()
}

func bodyIndices(c *client.Client) (map[string]int, error) {
	list, err := c.Body().List()
	if err != nil {
		return nil, fmt.Errorf("brep: list bodies: %w", err)
	}
	out := make(map[string]int, len(list.Bodies))
	for _, b := range list.Bodies {
		out[b.Key] = b.Index
	}
	return out, nil
}

// acceptsArgument reads the schema of a feature kind. A host refuses arguments that its
// schema does not have.
func acceptsArgument(c *client.Client, kind, argument string) (bool, error) {
	list, err := c.Features().List()
	if err != nil {
		return false, fmt.Errorf("brep: list feature kinds: %w", err)
	}
	for _, k := range list.Kinds {
		if k.Kind != kind {
			continue
		}
		var schema struct {
			Properties map[string]json.RawMessage `json:"properties"`
		}
		if err := json.Unmarshal(k.Schema, &schema); err != nil {
			return false, fmt.Errorf("brep: schema of feature kind %q: %w", kind, err)
		}
		_, ok := schema.Properties[argument]
		return ok, nil
	}
	return false, fmt.Errorf("brep: the host has no feature kind %q (expected it in features.list)", kind)
}

func (p *solidPromotion) buildOrganic() error {
	p.definition = p.req.Solid.Definition(p.req.OutcomeID)
	res, err := p.brep.CreateFromDefinition(p.definition)
	if err != nil {
		return fmt.Errorf("brep: create the organic solid with %d faces: %w", len(p.definition.Faces), err)
	}
	if len(res.Issues) > 0 {
		return fmt.Errorf("brep: the host found %d problems in the definition, first at %s: %s (expected 0)", len(res.Issues), res.Issues[0].Path, res.Issues[0].Problem)
	}
	p.organic = wire.BrepHandleResult{Handle: res.Handle, Stats: res.Stats}
	p.handles = append(p.handles, res.Handle)
	const mm3PerCM3, share = 1e3, 0.01
	want := p.req.Solid.VolumeMM3() / mm3PerCM3
	if err := checkSolid("organic solid", res.Stats); err != nil {
		return err
	}
	if math.Abs(res.Stats.Volume-want) > share*want {
		return fmt.Errorf("brep: organic solid has %g cm³ in the host (expected %g)", res.Stats.Volume, want)
	}
	return nil
}

func checkSolid(name string, s wire.BrepBodyStats) error {
	if !s.Solid || s.Volume <= 0 {
		return fmt.Errorf("brep: %s is not a closed solid: %+v (expected solid with a positive volume)", name, s)
	}
	return nil
}

// cutObstacles comes before the union, so an Obstacle that touches a Preserve, such as a bolt
// in its hole, cannot change the Preserve.
func (p *solidPromotion) cutObstacles() error {
	for _, o := range p.req.Obstacles {
		ref := wire.BrepBodyRef{Handle: o.OffsetHandle}
		if o.OffsetHandle == 0 {
			index, ok := p.bodies[o.Key]
			if !ok {
				return fmt.Errorf("brep: Obstacle %q is not in the document (expected a live body key)", o.Key)
			}
			ref = wire.BrepBodyRef{BodyIndex: &index}
		}
		cut, err := p.brep.DoBoolean(p.organic.Handle, ref, types.BooleanDifference)
		if err != nil {
			return fmt.Errorf("brep: remove Obstacle %q: %w", o.Key, err)
		}
		if err := checkSolid(fmt.Sprintf("organic solid without Obstacle %q", o.Key), cut.Stats); err != nil {
			return err
		}
		p.trimmed = p.trimmed || cut.Stats.Faces != p.organic.Stats.Faces
		p.organic = cut
	}
	return nil
}

func (p *solidPromotion) fusePreserves() error {
	copied, err := p.brep.Copy(wire.BrepBodyRef{Handle: p.organic.Handle})
	if err != nil {
		return fmt.Errorf("brep: copy the organic solid: %w", err)
	}
	p.handles, p.fused = append(p.handles, copied.Handle), copied
	for _, key := range p.req.Preserves {
		index, ok := p.bodies[key]
		if !ok {
			return fmt.Errorf("brep: Preserve %q is not in the document (expected a live body key)", key)
		}
		if p.fused, err = p.brep.DoBoolean(copied.Handle, wire.BrepBodyRef{BodyIndex: &index}, types.BooleanUnion); err != nil {
			return fmt.Errorf("brep: join Preserve %q: %w", key, err)
		}
	}
	if p.fused, err = p.brep.Describe(copied.Handle); err != nil {
		return fmt.Errorf("brep: describe the joined solid: %w", err)
	}
	return checkSolid("joined solid", p.fused.Stats)
}

func (p *solidPromotion) commit() (SolidResult, error) {
	out := SolidResult{Fused: true, Lineage: p.lineage, Stats: p.fused.Stats}
	args := p.featureArgs()
	args.BodyHandle = uint64(p.fused.Handle)
	var refusal error
	if out.Feature, refusal = addHealthyFeature(p.api, args); refusal == nil {
		return out, nil
	}
	if p.trimmed {
		return SolidResult{}, fmt.Errorf("brep: the host refused the joined solid, and an Obstacle cuts the organic solid, so it cannot be a separate body: %w", refusal)
	}
	args.BodyHandle, args.Definition = 0, &p.definition
	name, err := addHealthyFeature(p.api, args)
	if err != nil {
		return SolidResult{}, errors.Join(refusal, err)
	}
	return SolidResult{Feature: name, Reason: refusal.Error(), Lineage: p.lineage, Stats: p.organic.Stats}, nil
}

func (p *solidPromotion) featureArgs() featureargs.NonParametricBaseFeature {
	args := featureargs.NonParametricBaseFeature{OutputType: "solid", Name: p.req.Name}
	if p.lineage {
		args.ClientID, args.ClientFeatureID, args.DrivingParameters = meta.AddInID, p.req.OutcomeID, p.req.DrivingParameters
	}
	return args
}

// addHealthyFeature returns the name of the new feature. A sick feature is an error, because
// the caller must remove it.
func addHealthyFeature[A featureargs.Arg](c *client.Client, args A) (string, error) {
	raw, err := client.AddFeature(c.Features(), args)
	if err != nil {
		return "", fmt.Errorf("brep: add %s: %w", args.Kind(), err)
	}
	var added struct {
		Feature string `json:"feature"`
		Healthy *bool  `json:"healthy"`
		Health  string `json:"health"`
	}
	if err := json.Unmarshal(raw, &added); err != nil {
		return "", fmt.Errorf("brep: reply of %s: %w", args.Kind(), err)
	}
	if added.Healthy != nil && !*added.Healthy {
		return "", fmt.Errorf("brep: %s %q is not healthy: %s (expected a healthy feature)", args.Kind(), added.Feature, strings.TrimSpace(added.Health))
	}
	return added.Feature, nil
}

// NearObstacles returns the Obstacles whose box touches the box of the solid. The others
// cannot cut it.
//
//	near := brep.NearObstacles(solid, obstacleMeshes)
func NearObstacles(s *PatchSolid, obstacles []*voxel.WeldedMesh) []string {
	lo, hi := s.poleBox()
	var out []string
	for _, m := range obstacles {
		apart := false
		for d := range 3 {
			apart = apart || m.MinMM[d] > hi[d] || m.MaxMM[d] < lo[d]
		}
		if !apart {
			out = append(out, m.BodyKey)
		}
	}
	return out
}

// poleBox contains the solid, because a patch lies in the convex hull of its poles.
func (s *PatchSolid) poleBox() (lo, hi [3]float64) {
	lo, hi = splat(math.Inf(1)), splat(math.Inf(-1))
	for _, p := range s.Patches {
		for _, row := range p.Poles {
			for _, v := range row {
				for d := range 3 {
					lo[d], hi[d] = min(lo[d], v[d]), max(hi[d], v[d])
				}
			}
		}
	}
	return lo, hi
}
