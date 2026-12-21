// SPDX-License-Identifier: Apache-2.0

package space

import (
	"fmt"
	"sync"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
)

const (
	// TaskObstacleOffsetID identifies the floating Obstacle Offset TaskPanel.
	TaskObstacleOffsetID = "generative.task.obstacleOffset"
	// CtrlOffsetMM identifies the clearance offset editor control in TaskObstacleOffsetID.
	CtrlOffsetMM = "offset:mm"
	// mmToCm converts millimeters (UI/model units) to host database units (cm).
	mmToCm = 0.1
)

// OffsetRegistry tracks live transient offset handles per Obstacle body key so
// handles are freed on update/shutdown and fed into Pre-Check overlap tests (#5).
type OffsetRegistry struct {
	mu      sync.Mutex
	handles map[string]int
}

// NewOffsetRegistry constructs an empty OffsetRegistry.
//
//	reg := space.NewOffsetRegistry()
func NewOffsetRegistry() *OffsetRegistry {
	return &OffsetRegistry{handles: make(map[string]int)}
}

// HandleFor returns the active transient offset handle for bodyKey, if any.
//
//	handle, ok := reg.HandleFor("B2")
func (r *OffsetRegistry) HandleFor(bodyKey string) (int, bool) {
	if r == nil {
		return 0, false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	h, ok := r.handles[bodyKey]
	return h, ok
}

// ReleaseAll deletes every tracked transient offset handle on the host.
//
//	reg.ReleaseAll(cli)
func (r *OffsetRegistry) ReleaseAll(c *client.Client) {
	if r == nil || c == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	for k, h := range r.handles {
		_ = c.TransientBRep().Delete(h)
		delete(r.handles, k)
	}
}

// ShowObstacleOffsetPanel opens the floating Obstacle Offset clearance dialog.
//
//	err := space.ShowObstacleOffsetPanel(cli)
func ShowObstacleOffsetPanel(c *client.Client) error {
	if c == nil {
		return fmt.Errorf("space: ShowObstacleOffsetPanel got nil client (expected non-nil *client.Client)")
	}
	panel := wire.TaskPanelSpec{
		ID:      TaskObstacleOffsetID,
		Title:   "Obstacle Offset",
		OKLabel: "Apply",
		Controls: []wire.PanelControlSpec{
			{Kind: types.PanelReferenceList, ID: "refs:obstacle", Text: "Obstacle Body", Accepts: []string{"body", "face"}},
			{Kind: types.PanelValueEditor, ID: CtrlOffsetMM, Text: "Clearance Offset", Value: "2.0", Min: 0, Max: 200, Unit: "mm"},
		},
	}
	_, err := c.TaskPanels().Show(panel)
	return err
}

// CreateObstacleOffset records clearance on an Obstacle body, builds the inflated
// transient solid via TransientBRep.OffsetFaces, and replaces any prior handle.
//
//	handle, err := space.CreateObstacleOffset(cli, reg, study, target, faceKeys, 3.0)
func CreateObstacleOffset(c *client.Client, reg *OffsetRegistry, study *model.Study, target BodyTarget, faceKeys []string, offsetMM float64) (int, error) {
	if c == nil || study == nil {
		return 0, fmt.Errorf("space: CreateObstacleOffset got client=%v study=%v (expected both non-nil)", c != nil, study != nil)
	}
	if err := study.SetObstacleOffset(target.Key, offsetMM); err != nil {
		return 0, err
	}
	idx := target.Index
	res, err := c.TransientBRep().OffsetFaces(wire.BrepOffsetFacesArgs{
		Source:   wire.BrepBodyRef{BodyIndex: &idx},
		FaceKeys: faceKeys,
		Distance: offsetMM * mmToCm,
	})
	if err != nil {
		return 0, fmt.Errorf("space: offset obstacle faces for %q: %w", target.Key, err)
	}
	storeOffsetHandle(c, reg, target.Key, res.Handle)
	return res.Handle, nil
}

func storeOffsetHandle(c *client.Client, reg *OffsetRegistry, bodyKey string, handle int) {
	if reg == nil {
		return
	}
	reg.mu.Lock()
	defer reg.mu.Unlock()
	if prev, ok := reg.handles[bodyKey]; ok && prev != handle {
		_ = c.TransientBRep().Delete(prev)
	}
	reg.handles[bodyKey] = handle
}

// TransientBRepOverlapChecker checks Preserve/Obstacle geometric intersection,
// using the inflated Obstacle Offset handle from Offsets when available (#5).
type TransientBRepOverlapChecker struct {
	Client  *client.Client
	Offsets *OffsetRegistry
}

// BodiesOverlap returns true when Preserve bodyA intersects Obstacle bodyB
// (or its inflated offset envelope when registered in Offsets).
//
//	hit, err := space.TransientBRepOverlapChecker{Client: cli, Offsets: reg}.BodiesOverlap("B1", "B2")
func (t TransientBRepOverlapChecker) BodiesOverlap(bodyA, bodyB string) (bool, error) {
	if t.Client == nil {
		return false, fmt.Errorf("space: TransientBRepOverlapChecker got nil client (expected non-nil *client.Client)")
	}
	idxA, toolRef, err := resolveOverlapOperands(t.Client, t.Offsets, bodyA, bodyB)
	if err != nil {
		return false, err
	}
	copied, err := t.Client.TransientBRep().Copy(wire.BrepBodyRef{BodyIndex: &idxA})
	if err != nil {
		return false, err
	}
	defer func() { _ = t.Client.TransientBRep().Delete(copied.Handle) }()
	res, err := t.Client.TransientBRep().DoBoolean(copied.Handle, toolRef, types.BooleanIntersect)
	if err != nil {
		return false, err
	}
	return res.Stats.Faces > 0, nil
}

func resolveOverlapOperands(c *client.Client, reg *OffsetRegistry, keyA, keyB string) (int, wire.BrepBodyRef, error) {
	list, err := c.Body().List()
	if err != nil {
		return 0, wire.BrepBodyRef{}, err
	}
	idxA, idxB := findBodyPair(list.Bodies, keyA, keyB)
	if idxA < 0 {
		return 0, wire.BrepBodyRef{}, fmt.Errorf("space: preserve body %q not found in document (expected live body key)", keyA)
	}
	if h, ok := reg.HandleFor(keyB); ok {
		return idxA, wire.BrepBodyRef{Handle: h}, nil
	}
	if idxB < 0 {
		return 0, wire.BrepBodyRef{}, fmt.Errorf("space: obstacle body %q not found in document (expected live body key)", keyB)
	}
	return idxA, wire.BrepBodyRef{BodyIndex: &idxB}, nil
}

func findBodyPair(bodies []wire.BodyInfo, keyA, keyB string) (int, int) {
	idxA, idxB := -1, -1
	for i, b := range bodies {
		if b.Key == keyA {
			idxA = i
		}
		if b.Key == keyB {
			idxB = i
		}
	}
	return idxA, idxB
}
