#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Minimal MCP streamable-HTTP client for driving Oblikovati.AddIns.MCPBridge live tests."""
import json
import urllib.request

URL = "http://127.0.0.1:7800/mcp"
SESSION = {"id": None}


def _post(payload, want_body=True):
    data = json.dumps(payload).encode()
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if SESSION["id"]:
        headers["Mcp-Session-Id"] = SESSION["id"]
    req = urllib.request.Request(URL, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        sid = resp.headers.get("Mcp-Session-Id")
        if sid:
            SESSION["id"] = sid
        raw = resp.read().decode()
    if not want_body:
        return None
    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("data:"):
            return json.loads(line[5:].strip())
    if raw.strip():
        return json.loads(raw)
    return None


def initialize():
    res = _post({
        "jsonrpc": "2.0",
        "id": 0,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "generative-m2-live", "version": "0.2.0"},
        },
    })
    _post({"jsonrpc": "2.0", "method": "notifications/initialized"}, want_body=False)
    return res


def call(name, args=None, rid=1):
    return _post({
        "jsonrpc": "2.0",
        "id": rid,
        "method": "tools/call",
        "params": {"name": name, "arguments": args or {}},
    })


def call_ok(name, args=None):
    res = call(name, args)
    if "error" in res:
        raise RuntimeError(f"{name} failed: {res['error']}")
    return json.loads(res["result"]["content"][0]["text"])
