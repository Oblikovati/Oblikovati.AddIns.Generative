// SPDX-License-Identifier: Apache-2.0

package model

import (
	"encoding/json"
	"fmt"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
)

const (
	// AttributeSetName is the versioned .opd document attribute namespace (#4).
	AttributeSetName = "generative.studies.v1"
	// AttributePayloadName is the attribute key holding the versioned StudySet JSON.
	AttributePayloadName = "payload"
)

// MarshalStudySet serializes a StudySet to deterministic JSON with schema version stamping.
//
//	raw, err := model.MarshalStudySet(set)
func MarshalStudySet(set *StudySet) ([]byte, error) {
	if set == nil {
		return nil, fmt.Errorf("model: cannot marshal nil StudySet")
	}
	stamped := *set
	stamped.SchemaVersion = SchemaVersion
	return json.Marshal(&stamped)
}

// UnmarshalStudySet decodes a StudySet JSON payload and validates its schema version.
//
//	set, err := model.UnmarshalStudySet(raw)
func UnmarshalStudySet(raw []byte) (*StudySet, error) {
	if len(raw) == 0 {
		return nil, fmt.Errorf("model: empty StudySet payload (expected JSON object)")
	}
	var set StudySet
	if err := json.Unmarshal(raw, &set); err != nil {
		return nil, fmt.Errorf("model: decode StudySet JSON: %w", err)
	}
	if set.SchemaVersion != SchemaVersion {
		return nil, fmt.Errorf(
			"model: unsupported StudySet schemaVersion %d (expected %d)",
			set.SchemaVersion, SchemaVersion,
		)
	}
	return &set, nil
}

// SaveStudySet persists the StudySet into the target document's .opd attribute set.
//
//	err := model.SaveStudySet(cli, 0, set)
func SaveStudySet(c *client.Client, docID uint64, set *StudySet) error {
	if c == nil {
		return fmt.Errorf("model: nil host client (expected non-nil *client.Client)")
	}
	raw, err := MarshalStudySet(set)
	if err != nil {
		return err
	}
	_, err = c.Attributes().Set(docID, AttributeSetName, AttributePayloadName, types.StringVariant(string(raw)))
	if err != nil {
		return fmt.Errorf("model: persist StudySet attribute on doc %d: %w", docID, err)
	}
	return nil
}

// LoadStudySet restores a StudySet from the target document's .opd attribute set.
// Returns (nil, nil) when no Generative Design attribute is stored on the document.
//
//	set, err := model.LoadStudySet(cli, 0)
func LoadStudySet(c *client.Client, docID uint64) (*StudySet, error) {
	if c == nil {
		return nil, fmt.Errorf("model: nil host client (expected non-nil *client.Client)")
	}
	res, err := c.Attributes().Get(docID, AttributeSetName, AttributePayloadName)
	if err != nil {
		return nil, fmt.Errorf("model: read StudySet attribute on doc %d: %w", docID, err)
	}
	if !res.Found {
		return nil, nil
	}
	payload, ok := res.Attribute.Value.Str()
	if !ok {
		return nil, fmt.Errorf("model: StudySet attribute has type %s (expected string)", res.Attribute.Value.Type())
	}
	return UnmarshalStudySet([]byte(payload))
}

// RebindReferences reconciles persistent BodyID keys in set against live host
// document bodies after parametric recompute, marking missing bodies as Stale
// and returning the count of stale references.
//
//	staleCount, err := model.RebindReferences(cli, set)
func RebindReferences(c *client.Client, set *StudySet) (int, error) {
	if c == nil || set == nil {
		return 0, fmt.Errorf("model: RebindReferences requires non-nil client and StudySet")
	}
	list, err := c.Body().List()
	if err != nil {
		return 0, fmt.Errorf("model: list document bodies for rebind: %w", err)
	}
	live := make(map[string]string, len(list.Bodies))
	for _, b := range list.Bodies {
		live[b.Key] = b.Name
	}
	return markLiveBodies(set, live), nil
}

func markLiveBodies(set *StudySet, live map[string]string) int {
	stale := 0
	for _, st := range set.Studies {
		for i := range st.DesignSpace.Bodies {
			b := &st.DesignSpace.Bodies[i]
			if name, ok := live[b.BodyID]; ok {
				b.Stale = false
				if name != "" {
					b.Name = name
				}
				continue
			}
			b.Stale = true
			stale++
		}
	}
	return stale
}
