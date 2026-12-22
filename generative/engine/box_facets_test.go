// SPDX-License-Identifier: Apache-2.0

package engine_test

import (
	"encoding/json"

	"oblikovati.org/api/wire"
)

// boxFacets returns the box of the plain fake host. The second body is 100 mm away.
func boxFacets(req []byte) wire.FacetSetResult {
	raw, err := (&fakeHostCaller{}).Call(wire.MethodBodyCalculateFacets, nil)
	if err != nil {
		panic(err)
	}
	var box wire.FacetSetResult
	if err := json.Unmarshal(raw, &box); err != nil {
		panic(err)
	}
	if parse[wire.CalculateFacetsArgs](req).BodyIndex == 1 {
		for i := range box.VertexCoordinates {
			box.VertexCoordinates[i] += 10
		}
	}
	return box
}
