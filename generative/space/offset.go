// SPDX-License-Identifier: Apache-2.0

package space

import (
	"fmt"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
	"oblikovati.org/generative/generative/model"
)

// CreateObstacleOffset records the keep-out clearance on an Obstacle body and
// builds a non-destructive transient offset envelope via TransientBRep.OffsetFaces.
//
//	handle, err := space.CreateObstacleOffset(cli, study, "B2", 1, []string{"B2:F1"}, 3.0)
func CreateObstacleOffset(c *client.Client, study *model.Study, bodyID string, bodyIndex int, faceKeys []string, offsetMM float64) (int, error) {
	if c == nil {
		return 0, fmt.Errorf("space: nil host client (expected non-nil *client.Client)")
	}
	if err := model.SetObstacleOffset(study, bodyID, offsetMM); err != nil {
		return 0, err
	}
	res, err := c.TransientBRep().OffsetFaces(wire.BrepOffsetFacesArgs{
		Source:   wire.BrepBodyRef{BodyIndex: &bodyIndex},
		FaceKeys: faceKeys,
		Distance: offsetMM,
	})
	if err != nil {
		return 0, fmt.Errorf("space: offset obstacle faces for %q: %w", bodyID, err)
	}
	return res.Handle, nil
}

// TransientBRepOverlapChecker checks Preserve/Obstacle geometric intersection
// using TransientBRep.Copy and BooleanIntersect.
type TransientBRepOverlapChecker struct {
	Client *client.Client
}

// BodiesOverlap returns true when two persistent CAD bodies intersect geometrically.
//
//	hit, err := space.TransientBRepOverlapChecker{Client: cli}.BodiesOverlap("B1", "B2")
func (t TransientBRepOverlapChecker) BodiesOverlap(bodyA, bodyB string) (bool, error) {
	if t.Client == nil {
		return false, fmt.Errorf("space: nil client in TransientBRepOverlapChecker")
	}
	idxA, idxB, err := resolveBodyIndices(t.Client, bodyA, bodyB)
	if err != nil {
		return false, err
	}
	copied, err := t.Client.TransientBRep().Copy(wire.BrepBodyRef{BodyIndex: &idxA})
	if err != nil {
		return false, err
	}
	defer func() { _ = t.Client.TransientBRep().Delete(copied.Handle) }()
	res, err := t.Client.TransientBRep().DoBoolean(copied.Handle, wire.BrepBodyRef{BodyIndex: &idxB}, types.BooleanIntersect)
	if err != nil {
		return false, err
	}
	return res.Stats.Faces > 0, nil
}

func resolveBodyIndices(c *client.Client, keyA, keyB string) (int, int, error) {
	list, err := c.Body().List()
	if err != nil {
		return 0, 0, err
	}
	idxA, idxB := -1, -1
	for i, b := range list.Bodies {
		if b.Key == keyA {
			idxA = i
		}
		if b.Key == keyB {
			idxB = i
		}
	}
	if idxA < 0 || idxB < 0 {
		return 0, 0, fmt.Errorf("space: body key not found (keyA=%q idxA=%d, keyB=%q idxB=%d)", keyA, idxA, keyB, idxB)
	}
	return idxA, idxB, nil
}
