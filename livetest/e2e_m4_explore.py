#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Live E2E verification for M4: the cascade, the Explore data, and the study report.

Requires a running Rust host (API v0.171.0) with oblikovati-mcp-bridge.so and
oblikovati-generative.so. The host loses add-in panels and graphics between calls
(Oblikovati/Oblikovati#4387), so the script starts the engine in a Go test that uses the bodies
and materials of the host. Then it imports the generated surfaces to look at them.

    python3 livetest/e2e_m4_explore.py http://127.0.0.1:7800/mcp /tmp/generative-m4
"""
import os
import pathlib
import subprocess
import sys
import time

from mcp import JSONObject, JSONValue, MCPClient

ADD_IN_ID: str = "com.oblikovati.generative"
REPOSITORY: pathlib.Path = pathlib.Path(__file__).resolve().parent.parent
# Wall, lug, and start shape as x0, y0, x1, y1 in mm. The host reads sketch points as mm (#4387).
RECTANGLES_MM: list[tuple[int, int, int, int]] = [(0, 0, 6, 40), (112, 12, 120, 28), (0, 0, 120, 40)]


def _check_add_in(client: MCPClient) -> None:
    raw: JSONValue = client.call_ok("addins_list").get("addIns", [])
    active: list[JSONValue] = [a.get("id") for a in raw if isinstance(a, dict) and a.get("activated")] if isinstance(raw, list) else []
    if ADD_IN_ID not in active:
        raise RuntimeError(f"active add-ins are {active!r} (expected {ADD_IN_ID!r})")


def _build_part(client: MCPClient) -> None:
    client.call_ok("create_document", {"type": "part", "name": "generative-m4"})
    for x0, y0, x1, y1 in RECTANGLES_MM:
        index: JSONValue = client.call_ok("create_sketch", {"plane": "XY"})["sketchIndex"]
        client.call_ok("add_sketch_entity", {"sketchIndex": index, "kind": "rectangle", "points": [[x0, y0], [x1, y1]]})
        client.call_ok("add_feature", {"kind": "extrude", "args": {"sketchIndex": index, "profileIndex": 0, "distance": "60 mm", "operation": "new"}})


def _run_engine(endpoint_url: str, out: pathlib.Path) -> None:
    env: dict[str, str] = {**os.environ, "CGO_ENABLED": "1", "OBLIKOVATI_LIVE_MCP": endpoint_url, "OBLIKOVATI_LIVE_OUT": str(out)}
    command: list[str] = ["go", "test", "-count=1", "-v", "-run", "TestLiveStudyOnARunningHost", "./generative/engine"]
    subprocess.run(command, cwd=REPOSITORY, env=env, check=True)


def _when_ready(client: MCPClient, tool: str, args: JSONObject, limit_s: float = 180.0) -> None:
    """Repeat a call that the host cancels while it processes an imported body."""
    start: float = time.monotonic()
    while True:
        try:
            client.call_text(tool, args)
            return
        except RuntimeError as refused:
            if "timed out" not in str(refused) or time.monotonic() - start > limit_s:
                raise


def _show_outcome(client: MCPClient, stl: pathlib.Path) -> None:
    _when_ready(client, "create_document", {"type": "part", "name": stl.stem})
    client.call_text("import_file", {"path": str(stl), "format": "stl"})
    _when_ready(client, "set_camera", {"eye": [-60, -170, 130], "target": [60, 20, 30], "up": [0, 0, 1], "fov": 0.75})
    _when_ready(client, "capture_viewport", {"path": str(stl.with_suffix(".png"))})


def run_e2e(endpoint_url: str, out: pathlib.Path) -> None:
    """Build the part, compute 3 materials x 3 methods, and capture every outcome.

    Example:
        run_e2e("http://127.0.0.1:7800/mcp", pathlib.Path("/tmp/generative-m4"))
    """
    out.mkdir(parents=True, exist_ok=True)
    client: MCPClient = MCPClient(endpoint_url)
    client.initialize()
    _check_add_in(client)
    _build_part(client)
    _run_engine(endpoint_url, out)
    surfaces: list[pathlib.Path] = sorted(out.glob("OUT_*.stl"))
    for stl in surfaces:
        _show_outcome(client, stl)
    print(f"[ok] {len(surfaces)} outcomes, report and pictures in {out}")


if __name__ == "__main__":
    run_e2e(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:7800/mcp", pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/generative-m4"))
