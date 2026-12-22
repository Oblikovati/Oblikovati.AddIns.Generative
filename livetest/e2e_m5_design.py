#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Live E2E verification for M5: native sketch and extrusion, solid B-rep, and mesh export.

Requires a running Rust host (API v0.171.0) with oblikovati-mcp-bridge.so and
oblikovati-generative.so. The solid is skipped until MCPBridge accepts B-rep definitions
(Oblikovati/Oblikovati.AddIns.MCPBridge#112). The script builds two bushings with pins and a start shape, and starts
the engine in a Go test that works on the document of the host. Then it shows each new body.

    python3 livetest/e2e_m5_design.py http://127.0.0.1:7800/mcp /tmp/generative-m5
"""
import os
import pathlib
import subprocess
import sys
import time

from mcp import JSONObject, JSONValue, MCPClient

REPOSITORY: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
BUSHINGS: list[str] = ["-40 mm", "40 mm"]
BORE, OUTSIDE = "5 mm", "10 mm"
INPUT_BODIES: int = 5


def _extrude_profile(client: MCPClient, sketch: JSONValue, holes: int) -> None:
    listed: JSONValue = client.call_ok("list_sketch_profiles", {"sketchIndex": sketch}).get("profiles", [])
    profiles: list[JSONValue] = listed if isinstance(listed, list) else []
    chosen: list[JSONValue] = [p["index"] for p in profiles if isinstance(p, dict) and p.get("holes", 0) == holes]
    if not chosen:
        raise RuntimeError(f"profiles are {profiles!r} (expected one with {holes} holes)")
    client.call_ok("add_feature", {"kind": "extrude", "args": {"sketchIndex": sketch, "profileIndex": chosen[0], "distance": "10 mm", "operation": "new"}})


def _extrude_circles(client: MCPClient, center_x: str, radii: list[str]) -> None:
    sketch: JSONValue = client.call_ok("create_sketch", {"plane": "XY"})["sketchIndex"]
    for radius in radii:
        circle: JSONObject = {"sketchIndex": sketch, "kind": "circle", "variant": "centerRadius", "pointExprs": [[center_x, "0 mm"]], "radius": radius}
        client.call_ok("add_sketch_entity", circle)
    _extrude_profile(client, sketch, len(radii) - 1)


def _build_part(client: MCPClient) -> None:
    client.call_ok("create_document", {"type": "part", "name": "generative-m5"})
    for radii in ([BORE, OUTSIDE], [BORE]):
        for center_x in BUSHINGS:
            _extrude_circles(client, center_x, radii)
    sketch: JSONValue = client.call_ok("create_sketch", {"plane": "XY"})["sketchIndex"]
    corners: list[JSONValue] = [["-50 mm", "-20 mm"], ["50 mm", "20 mm"]]
    client.call_ok("add_sketch_entity", {"sketchIndex": sketch, "kind": "rectangle", "pointExprs": corners})
    _extrude_profile(client, sketch, 0)


def _run_engine(endpoint_url: str, out: pathlib.Path) -> None:
    env: dict[str, str] = {**os.environ, "CGO_ENABLED": "1", "OBLIKOVATI_LIVE_MCP": endpoint_url, "OBLIKOVATI_LIVE_OUT": str(out)}
    command: list[str] = ["go", "test", "-count=1", "-v", "-timeout", "40m", "-run", "TestLiveDesignOnARunningHost", "./generative/engine"]
    subprocess.run(command, cwd=REPOSITORY, env=env, check=True)


def _when_ready(client: MCPClient, tool: str, args: JSONObject, limit_s: float = 180.0) -> str:
    """Repeat a call that the host cancels while it draws a new body."""
    start: float = time.monotonic()
    while True:
        try:
            return client.call_text(tool, args)
        except RuntimeError as refused:
            if "timed out" not in str(refused) or time.monotonic() - start > limit_s:
                raise


def _show_only(client: MCPClient, count: int, shown: int, picture: pathlib.Path) -> None:
    for index in range(count):
        _when_ready(client, "body_set_visible", {"bodyIndex": index, "visible": index == shown})
    _when_ready(client, "set_camera", {"eye": [-4, -13, 13], "target": [0, 0, 0.5], "up": [0, 0, 1], "fov": 0.6})
    _when_ready(client, "capture_viewport", {"path": str(picture)})


def run_e2e(endpoint_url: str, out: pathlib.Path) -> None:
    """Build the part, make a design from each outcome, and capture the new bodies.

    Example:
        run_e2e("http://127.0.0.1:7800/mcp", pathlib.Path("/tmp/generative-m5"))
    """
    out.mkdir(parents=True, exist_ok=True)
    client: MCPClient = MCPClient(endpoint_url)
    client.initialize()
    _build_part(client)
    _run_engine(endpoint_url, out)
    bodies: JSONValue = client.call_ok("body_list")["bodies"]
    count: int = len(bodies) if isinstance(bodies, list) else 0
    if count == INPUT_BODIES:
        raise RuntimeError(f"the part has {count} bodies (expected more than the {INPUT_BODIES} input bodies)")
    for index in range(INPUT_BODIES, count):
        _show_only(client, count, index, out / f"design_{index}.png")
    print(f"[ok] {count - INPUT_BODIES} new bodies, mesh files and pictures in {out}")


if __name__ == "__main__":
    run_e2e(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:7800/mcp", pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/generative-m5"))
