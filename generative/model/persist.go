// SPDX-License-Identifier: Apache-2.0

package model

import (
	"encoding/json"
	"fmt"

	"oblikovati.org/api/client"
	"oblikovati.org/api/types"
	"oblikovati.org/api/wire"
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
		return nil, fmt.Errorf("model: cannot marshal nil StudySet (expected non-nil *StudySet)")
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
		return nil, fmt.Errorf("model: unsupported StudySet schemaVersion %d (expected %d)", set.SchemaVersion, SchemaVersion)
	}
	return &set, nil
}

// ActiveDocumentID returns the session ID of the active document, or 0 when none is open. The
// attribute calls need this ID: unlike the view calls, they do not accept 0 for "active".
//
//	id, err := model.ActiveDocumentID(cli)
func ActiveDocumentID(c *client.Client) (uint64, error) {
	if c == nil {
		return 0, fmt.Errorf("model: ActiveDocumentID got a nil client (expected *client.Client)")
	}
	res, err := c.Documents().List()
	if err != nil {
		return 0, fmt.Errorf("model: list documents: %w", err)
	}
	for _, d := range res.Documents {
		if d.Active {
			return d.ID, nil
		}
	}
	return 0, nil
}

// SaveStudySet persists the StudySet into the target document's .opd attribute set.
//
//	err := model.SaveStudySet(cli, documentID, set)
func SaveStudySet(c *client.Client, docID uint64, set *StudySet) error {
	if c == nil {
		return fmt.Errorf("model: nil host client for doc %d (expected non-nil *client.Client)", docID)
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
//	set, err := model.LoadStudySet(cli, documentID)
func LoadStudySet(c *client.Client, docID uint64) (*StudySet, error) {
	if c == nil {
		return nil, fmt.Errorf("model: nil host client for doc %d (expected non-nil *client.Client)", docID)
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

// RebindReferences reconciles persistent BodyID and FaceKey references in set
// against live host document bodies after parametric recompute (#4).
//
//	staleCount, err := model.RebindReferences(cli, set)
func RebindReferences(c *client.Client, set *StudySet) (int, error) {
	if c == nil || set == nil {
		return 0, fmt.Errorf("model: RebindReferences got client=%v set=%v (expected both non-nil)", c != nil, set != nil)
	}
	list, err := c.Body().List()
	if err != nil {
		return 0, fmt.Errorf("model: list document bodies for rebind: %w", err)
	}
	liveBodies, liveFaces := indexLiveTopology(list.Bodies)
	stale := 0
	for _, st := range set.Studies {
		stale += rebindStudyBodies(st, liveBodies)
		stale += rebindStudyFaces(st, liveFaces)
	}
	return stale, nil
}

func indexLiveTopology(bodies []wire.BodyInfo) (map[string]string, map[string]bool) {
	liveBodies := make(map[string]string, len(bodies))
	liveFaces := make(map[string]bool)
	for _, b := range bodies {
		liveBodies[b.Key] = b.Name
		for _, fk := range b.FaceKeys {
			liveFaces[fk] = true
		}
	}
	return liveBodies, liveFaces
}

func rebindStudyBodies(st *Study, live map[string]string) int {
	stale := 0
	for i := range st.DesignSpace.Bodies {
		b := &st.DesignSpace.Bodies[i]
		name, ok := live[b.BodyID]
		b.Stale = !ok
		if !ok {
			stale++
			continue
		}
		if name != "" {
			b.Name = name
		}
	}
	return stale
}

func rebindStudyFaces(st *Study, liveFaces map[string]bool) int {
	stale := 0
	for i := range st.LoadCases {
		stale += rebindLoadCaseFaces(&st.LoadCases[i], liveFaces)
	}
	return stale
}

func rebindLoadCaseFaces(lc *LoadCase, liveFaces map[string]bool) int {
	stale := 0
	for i := range lc.Constraints {
		c := &lc.Constraints[i]
		c.Stale = c.FaceKey != "" && !liveFaces[c.FaceKey]
		if c.Stale {
			stale++
		}
	}
	for i := range lc.Loads {
		l := &lc.Loads[i]
		l.Stale = l.FaceKey != "" && !liveFaces[l.FaceKey]
		if l.Stale {
			stale++
		}
	}
	return stale
}
