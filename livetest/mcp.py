#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Minimal MCP streamable-HTTP client for driving Oblikovati.AddIns.MCPBridge live tests."""
import json
import urllib.request
from typing import Any

URL: str = "http://127.0.0.1:7800/mcp"
SESSION: dict[str, str | None] = {"id": None}


def _post(payload: dict[str, Any], want_body: bool = True) -> dict[str, Any] | None:
    encoded_payload: bytes = json.dumps(payload).encode()
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if SESSION["id"]:
        headers["Mcp-Session-Id"] = SESSION["id"]
    req = urllib.request.Request(URL, data=encoded_payload, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        sid = resp.headers.get("Mcp-Session-Id")
        if sid:
            SESSION["id"] = sid
        raw: str = resp.read().decode()
    if not want_body:
        return None
    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("data:"):
            parsed: dict[str, Any] = json.loads(line[5:].strip())
            return parsed
    if raw.strip():
        fallback_parsed: dict[str, Any] = json.loads(raw)
        return fallback_parsed
    return None


def initialize() -> dict[str, Any] | None:
    res = _post({
        "jsonrpc": "2.0",
        "id": 0,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "generative-m2-live", "version": "0.1.0"},
        },
    })
    _post({"jsonrpc": "2.0", "method": "notifications/initialized"}, want_body=False)
    return res


def call(name: str, args: dict[str, Any] | None = None, rid: int = 1) -> dict[str, Any]:
    res = _post({
        "jsonrpc": "2.0",
        "id": rid,
        "method": "tools/call",
        "params": {"name": name, "arguments": args or {}},
    })
    if res is None:
        raise RuntimeError(f"MCP tool {name} returned empty response (expected JSON-RPC object)")
    return res


def call_ok(name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    res = call(name, args)
    if "error" in res:
        raise RuntimeError(f"{name} failed with {res['error']} (expected JSON-RPC result)")
    parsed_text: dict[str, Any] = json.loads(res["result"]["content"][0]["text"])
    return parsed_text
