#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Minimal typed MCP streamable-HTTP client for Oblikovati.AddIns.MCPBridge live tests."""
import json
import urllib.request
from typing import TypeAlias

JSONScalar: TypeAlias = str | int | float | bool | None
JSONValue: TypeAlias = JSONScalar | list["JSONValue"] | dict[str, "JSONValue"]
JSONObject: TypeAlias = dict[str, JSONValue]


class MCPClient:
    """Stateful streamable-HTTP JSON-RPC client for Oblikovati.AddIns.MCPBridge.

    Example:
        client = MCPClient("http://127.0.0.1:7800/mcp")
        client.initialize()
    """

    def __init__(self, endpoint_url: str = "http://127.0.0.1:7800/mcp") -> None:
        self.endpoint_url: str = endpoint_url
        self.session_id: str | None = None

    def initialize(self) -> JSONObject | None:
        """Negotiate the MCP protocol session and emit notifications/initialized.

        Example:
            info = client.initialize()
        """
        params: JSONObject = {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "generative-m2-live", "version": "0.1.0"},
        }
        res: JSONObject | None = self._post({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": params})
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, want_body=False)
        return res

    def call(self, name: str, args: JSONObject | None = None, rid: int = 1) -> JSONObject:
        """Invoke one MCP tool and return its raw JSON-RPC envelope.

        Example:
            envelope = client.call("list_bodies", {})
        """
        arguments: JSONObject = args if args is not None else {}
        payload: JSONObject = {"jsonrpc": "2.0", "id": rid, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
        res: JSONObject | None = self._post(payload)
        if res is None:
            raise RuntimeError(f"MCP tool {name!r} returned None (expected JSON-RPC response object)")
        return res

    def call_ok(self, name: str, args: JSONObject | None = None) -> JSONObject:
        """Invoke an MCP tool, raise on error, and decode the text payload JSON.

        Example:
            bodies = client.call_ok("body_list")
        """
        res: JSONObject = self.call(name, args)
        text: str = _successful_text(name, res)
        result: JSONValue = res["result"]
        structured: JSONValue = result.get("structuredContent") if isinstance(result, dict) else None
        if isinstance(structured, dict):
            return structured  # the text is then only a sentence
        decoded: JSONObject = json.loads(text)
        return decoded

    def call_text(self, name: str, args: JSONObject | None = None) -> str:
        """Invoke an MCP tool that answers with a sentence, and raise on error.

        Example:
            client.call_text("set_camera", {"eye": [0, -100, 50], "target": [0, 0, 0]})
        """
        return _successful_text(name, self.call(name, args))

    def _post(self, payload: JSONObject, want_body: bool = True) -> JSONObject | None:
        encoded_payload: bytes = json.dumps(payload).encode("utf-8")
        req: urllib.request.Request = urllib.request.Request(self.endpoint_url, data=encoded_payload, headers=self._headers())
        raw: str = self._send_request(req)
        if not want_body:
            return None
        return _parse_sse_or_json(raw)

    def _headers(self) -> dict[str, str]:
        hdrs: dict[str, str] = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if self.session_id is not None:
            hdrs["Mcp-Session-Id"] = self.session_id
        return hdrs

    def _send_request(self, req: urllib.request.Request) -> str:
        with urllib.request.urlopen(req, timeout=120) as resp:
            sid: str | None = resp.headers.get("Mcp-Session-Id")
            if sid is not None:
                self.session_id = sid
            body_text: str = resp.read().decode("utf-8")
            return body_text


def _successful_text(name: str, res: JSONObject) -> str:
    if "error" in res:
        raise RuntimeError(f"MCP tool {name!r} failed with {res['error']!r} (expected JSON-RPC result)")
    text_payload: str = _extract_first_content_text(name, res)
    result: JSONValue = res["result"]
    if isinstance(result, dict) and result.get("isError"):
        raise RuntimeError(f"MCP tool {name!r} refused the call: {text_payload} (expected success)")
    return text_payload


def _parse_sse_or_json(raw: str) -> JSONObject | None:
    for line in raw.splitlines():
        stripped: str = line.strip()
        if stripped.startswith("data:"):
            parsed: JSONObject = json.loads(stripped[5:].strip())
            return parsed
    if raw.strip():
        fallback: JSONObject = json.loads(raw)
        return fallback
    return None


def _extract_first_content_text(tool_name: str, res: JSONObject) -> str:
    result_val: JSONValue = res.get("result")
    if not isinstance(result_val, dict):
        raise RuntimeError(f"MCP tool {tool_name!r} result={result_val!r} (expected dict with content list)")
    content_val: JSONValue = result_val.get("content")
    if not isinstance(content_val, list) or not content_val or not isinstance(content_val[0], dict):
        raise RuntimeError(f"MCP tool {tool_name!r} content={content_val!r} (expected non-empty content item list)")
    if content_val[0].get("type") == "image":
        return ""
    txt: JSONValue = content_val[0].get("text")
    if not isinstance(txt, str):
        raise RuntimeError(f"MCP tool {tool_name!r} text={txt!r} (expected JSON string)")
    return txt
