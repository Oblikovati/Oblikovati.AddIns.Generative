// SPDX-License-Identifier: Apache-2.0

package engine_test

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"

	"oblikovati.org/api/wire"
)

// liveTools maps the document calls of the engine to MCPBridge tools.
var liveTools = map[string]string{
	wire.MethodDocumentsList: "list_documents", wire.MethodBodyList: "body_list", wire.MethodMaterialsGet: "get_material",
	wire.MethodBodyCalculateFacets: "body_calculate_facets", wire.MethodBodyFaceEvaluate: "body_face_evaluate",
	wire.MethodBrepCopy: "brep_copy", wire.MethodBrepBoolean: "brep_boolean", wire.MethodBrepDelete: "brep_delete",
	wire.MethodBodySetVisible: "body_set_visible",
}

// liveHost sends the document calls to a running host. The panels, the graphics, and the
// attributes stay in the fake: the desktop loses add-in UI state between calls
// (Oblikovati/Oblikovati#4387), and set_attribute of MCPBridge accepts no value.
type liveHost struct {
	*fakeDocumentHost
	endpoint, session string
	materials         []string
	used              map[string]int
}

func (h *liveHost) Call(method string, req []byte) ([]byte, error) {
	if method == wire.MethodMaterialsList {
		return h.listMaterials()
	}
	tool, ok := liveTools[method]
	if !ok {
		return h.fakeDocumentHost.Call(method, req)
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	h.used[tool]++
	return h.tool(tool, req)
}

// listMaterials limits the study to a few materials of the host.
func (h *liveHost) listMaterials() ([]byte, error) {
	var list wire.ListMaterialsResult
	for _, id := range h.materials {
		raw, err := h.Call(wire.MethodMaterialsGet, fmt.Appendf(nil, `{"id":%q}`, id))
		if err != nil {
			return nil, err
		}
		list.Materials = append(list.Materials, parse[wire.MaterialInfo](raw))
	}
	return json.Marshal(list)
}

type toolReply struct {
	Error  json.RawMessage `json:"error"`
	Result struct {
		IsError    bool            `json:"isError"`
		Structured json.RawMessage `json:"structuredContent"`
		Content    []struct {
			Text string `json:"text"`
		} `json:"content"`
	} `json:"result"`
}

func (h *liveHost) tool(name string, args []byte) ([]byte, error) {
	if len(args) == 0 || string(args) == "null" {
		args = []byte("{}")
	}
	raw, err := h.post(fmt.Sprintf(`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":%q,"arguments":%s}}`, name, args))
	if err != nil {
		return nil, err
	}
	var reply toolReply
	if err := json.Unmarshal(raw, &reply); err != nil {
		return nil, fmt.Errorf("tool %s: %w", name, err)
	}
	if reply.Error != nil || reply.Result.IsError || len(reply.Result.Content) == 0 {
		const enough = 400 // a B-rep has megabytes
		return nil, fmt.Errorf("tool %s refused %.*s: %.*s", name, enough, args, enough, raw)
	}
	if len(reply.Result.Structured) > 0 {
		return reply.Result.Structured, nil // the text is then only a sentence
	}
	return []byte(reply.Result.Content[0].Text), nil
}

// post sends one JSON-RPC message and returns the JSON of the plain or event-stream reply.
func (h *liveHost) post(message string) ([]byte, error) {
	req, err := http.NewRequest(http.MethodPost, h.endpoint, strings.NewReader(message))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json, text/event-stream")
	if h.session != "" {
		req.Header.Set("Mcp-Session-Id", h.session)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer func() { _ = resp.Body.Close() }()
	h.session = max(h.session, resp.Header.Get("Mcp-Session-Id"))
	body, err := io.ReadAll(resp.Body)
	lines := bufio.NewScanner(bytes.NewReader(body))
	lines.Buffer(nil, len(body)+1)
	for lines.Scan() {
		if data, ok := strings.CutPrefix(lines.Text(), "data:"); ok {
			return []byte(data), nil
		}
	}
	return body, errors.Join(err, lines.Err())
}

func connectLiveHost(t *testing.T, endpoint string) *liveHost {
	t.Helper()
	h := &liveHost{fakeDocumentHost: newFakeDocumentHost(), endpoint: endpoint, used: map[string]int{}, materials: []string{"aluminum-6061", "titanium-cp", "steel-4140"}}
	h.stored = map[uint64]string{}
	for _, message := range []string{
		`{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"generative-live","version":"0.1.0"}}}`,
		`{"jsonrpc":"2.0","method":"notifications/initialized"}`,
	} {
		if _, err := h.post(message); err != nil {
			t.Fatal(err)
		}
	}
	return h
}
