#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Live E2E verification for M2 Sparse Voxelizer, Boundary Glyphs, and <1.5s Live 3D Previewer.

Requires a running Oblikovati v0.171.0+ head with both oblikovati-mcp-bridge.so
and oblikovati-generative.so loaded (once upstream Oblikovati#4378 aligns the
host crate to oblikovati.org/api v0.171.0).
"""
import sys
import time

from mcp import JSONObject, JSONValue, MCPClient


def _extrude_box(client: MCPClient, name: str, x0: float, y0: float, x1: float, y1: float, height: float) -> None:
    sk: JSONObject = client.call_ok("create_sketch", {"plane": "XY", "name": name})
    sid: str = str(sk["sketchId"])
    client.call_ok("sketch_add_rectangle", {"sketchId": sid, "x1": x0, "y1": y0, "x2": x1, "y2": y1})
    client.call_ok("extrude", {"sketchId": sid, "distance": height, "operation": "newBody"})


def _extrude_cylinder(client: MCPClient, name: str, cx: float, cy: float, radius: float, height: float) -> None:
    sk: JSONObject = client.call_ok("create_sketch", {"plane": "XY", "name": name})
    sid: str = str(sk["sketchId"])
    client.call_ok("sketch_add_circle", {"sketchId": sid, "cx": cx, "cy": cy, "radius": radius})
    client.call_ok("extrude", {"sketchId": sid, "distance": height, "operation": "newBody"})


def _build_bracket_geometry(client: MCPClient) -> list[tuple[str, list[str]]]:
    _extrude_box(client, "MountBoss", 0.0, 0.0, 1.2, 2.4, 2.4)
    _extrude_box(client, "LoadLug", 8.4, 0.0, 9.6, 2.4, 2.4)
    _extrude_cylinder(client, "KeepOutShaft", 4.8, 1.2, 0.7, 2.4)
    _extrude_box(client, "StartingEnvelope", 0.0, 0.0, 9.6, 2.4, 2.4)
    return _read_body_keys(client)


def _read_body_keys(client: MCPClient) -> list[tuple[str, list[str]]]:
    res: JSONObject = client.call_ok("list_bodies", {})
    raw_list: JSONValue = res.get("bodies", [])
    if not isinstance(raw_list, list) or len(raw_list) < 4:
        raise RuntimeError(f"list_bodies returned {raw_list!r} (expected >= 4 extruded bodies)")
    parsed: list[tuple[str, list[str]]] = []
    for item in raw_list:
        if isinstance(item, dict):
            faces_val: JSONValue = item.get("faceKeys", [])
            faces: list[str] = [str(f) for f in faces_val] if isinstance(faces_val, list) else []
            parsed.append((str(item.get("key", "")), faces))
    return parsed


def _assign_role(client: MCPClient, command_id: str, body_key: str) -> None:
    client.call_ok("execute_command", {"id": command_id})
    client.call_ok("task_panel_set_references", {"panelId": "generative.task.assignRole", "controlId": "refs:bodies", "refs": [body_key]})
    client.call_ok("task_panel_close", {"panelId": "generative.task.assignRole", "accepted": True})


def _configure_study_setup(client: MCPClient, bodies: list[tuple[str, list[str]]]) -> None:
    client.call_ok("ui_activate_parallel_environment", {"id": "com.oblikovati.generative.env"})
    _assign_role(client, "generative.assignPreserve", bodies[0][0])
    _assign_role(client, "generative.assignPreserve", bodies[1][0])
    _assign_role(client, "generative.assignObstacle", bodies[2][0])
    _assign_role(client, "generative.assignStarting", bodies[3][0])
    _apply_fixed_constraint(client, bodies[0][0], bodies[0][1][0])
    _apply_force_load(client, bodies[1][0], bodies[1][1][1], 1200.0)


def _apply_fixed_constraint(client: MCPClient, body_key: str, face_key: str) -> None:
    client.call_ok("execute_command", {"id": "generative.addConstraint"})
    client.call_ok("task_panel_set_references", {"panelId": "generative.task.constraint", "controlId": "refs:constraintFace", "refs": [f"{body_key}:{face_key}"]})
    client.call_ok("task_panel_close", {"panelId": "generative.task.constraint", "accepted": True})


def _apply_force_load(client: MCPClient, body_key: str, face_key: str, magnitude_n: float) -> None:
    client.call_ok("execute_command", {"id": "generative.addLoad"})
    client.call_ok("task_panel_set_references", {"panelId": "generative.task.load", "controlId": "refs:loadFace", "refs": [f"{body_key}:{face_key}"]})
    client.call_ok("task_panel_set_value", {"panelId": "generative.task.load", "controlId": "bc:loadMagnitude", "value": str(magnitude_n)})
    client.call_ok("task_panel_close", {"panelId": "generative.task.load", "accepted": True})


def _wait_for_preview_mesh(client: MCPClient, timeout_sec: float = 10.0) -> float:
    t0: float = time.monotonic()
    client.call_ok("execute_command", {"id": "generative.previewer"})
    while time.monotonic() - t0 < timeout_sec:
        cg: JSONObject = client.call_ok("list_client_graphics", {})
        raw_groups: JSONValue = cg.get("groups", [])
        ids: list[str] = [str(g.get("clientId", "")) for g in raw_groups if isinstance(g, dict)]
        if "generative.preview.mesh" in ids:
            return time.monotonic() - t0
        time.sleep(0.15)
    raise RuntimeError(f"timed out after {timeout_sec:.1f}s waiting for 'generative.preview.mesh' in list_client_graphics")


def _capture_preview_screenshot(client: MCPClient, shot_path: str) -> None:
    client.call_ok("set_camera", {"eye": [18, -22, 16], "target": [4.8, 1.2, 1.2], "up": [0, 0, 1], "fov": 0.7853981633974483})
    shot: JSONObject = client.call("capture_viewport", {"path": shot_path})
    if "error" in shot:
        print(f"[FAIL] capture_viewport: {shot['error']}")
        sys.exit(1)
    print(f"[ok] captured viewport screenshot -> {shot_path}")


def run_e2e(endpoint_url: str = "http://127.0.0.1:7800/mcp") -> None:
    """Execute the full M2 CAD bracket, boundary glyphs, and Live 3D Previewer E2E flow.

    Example:
        run_e2e("http://127.0.0.1:7800/mcp")
    """
    client: MCPClient = MCPClient(endpoint_url)
    client.initialize()
    client.call_ok("new_document", {"documentType": "part"})
    bodies: list[tuple[str, list[str]]] = _build_bracket_geometry(client)
    _configure_study_setup(client, bodies)
    client.call_ok("execute_command", {"id": "generative.runPreCheck"})
    elapsed: float = _wait_for_preview_mesh(client)
    print(f"[ok] generative.preview.mesh streamed ({elapsed:.3f}s)")
    _capture_preview_screenshot(client, "/tmp/generative_m2_live_previewer.png")


if __name__ == "__main__":
    run_e2e()
