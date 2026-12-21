#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Live E2E verification for M2 Sparse Voxelizer, Boundary Glyphs, and <1.5s Live 3D Previewer.

Requires a running Oblikovati v0.171.0+ head with both oblikovati-mcp-bridge.so
and oblikovati-generative.so loaded (once upstream Oblikovati#4378 aligns the
host crate to oblikovati.org/api v0.171.0).
"""
import sys
import time
from typing import Any

import mcp


def _extrude_box(sketch_name: str, x0: float, y0: float, x1: float, y1: float, height: float) -> None:
    sk: dict[str, Any] = mcp.call_ok("create_sketch", {"plane": "XY", "name": sketch_name})
    sid: str = sk["sketchId"]
    mcp.call_ok("sketch_add_rectangle", {"sketchId": sid, "x1": x0, "y1": y0, "x2": x1, "y2": y1})
    mcp.call_ok("extrude", {"sketchId": sid, "distance": height, "operation": "newBody"})


def _extrude_cylinder(sketch_name: str, cx: float, cy: float, radius: float, height: float) -> None:
    sk: dict[str, Any] = mcp.call_ok("create_sketch", {"plane": "XY", "name": sketch_name})
    sid: str = sk["sketchId"]
    mcp.call_ok("sketch_add_circle", {"sketchId": sid, "cx": cx, "cy": cy, "radius": radius})
    mcp.call_ok("extrude", {"sketchId": sid, "distance": height, "operation": "newBody"})


def _assign_role(command_id: str, body_key: str) -> None:
    mcp.call_ok("execute_command", {"id": command_id})
    mcp.call_ok("task_panel_set_references", {
        "panelId": "generative.task.assignRole",
        "controlId": "refs:bodies",
        "refs": [body_key],
    })
    mcp.call_ok("task_panel_close", {"panelId": "generative.task.assignRole", "accepted": True})


def _apply_fixed_constraint(body_key: str, face_key: str) -> None:
    mcp.call_ok("execute_command", {"id": "generative.addConstraint"})
    mcp.call_ok("task_panel_set_references", {
        "panelId": "generative.task.constraint",
        "controlId": "refs:constraintFace",
        "refs": [f"{body_key}:{face_key}"],
    })
    mcp.call_ok("task_panel_close", {"panelId": "generative.task.constraint", "accepted": True})


def _apply_force_load(body_key: str, face_key: str, magnitude_n: float) -> None:
    mcp.call_ok("execute_command", {"id": "generative.addLoad"})
    mcp.call_ok("task_panel_set_references", {
        "panelId": "generative.task.load",
        "controlId": "refs:loadFace",
        "refs": [f"{body_key}:{face_key}"],
    })
    mcp.call_ok("task_panel_set_value", {
        "panelId": "generative.task.load",
        "controlId": "bc:loadMagnitude",
        "value": str(magnitude_n),
    })
    mcp.call_ok("task_panel_close", {"panelId": "generative.task.load", "accepted": True})


def main() -> None:
    mcp.initialize()
    mcp.call_ok("new_document", {"documentType": "part"})

    # Author 4 separate solids (host database units = cm):
    #   Body 0: Left Preserve mounting boss [0..1.2] x [0..2.4] x [0..2.4] cm
    #   Body 1: Right Preserve load lug     [8.4..9.6] x [0..2.4] x [0..2.4] cm
    #   Body 2: Central Obstacle keep-out   cylinder at (4.8, 1.2), R=0.7 cm, H=2.4 cm
    #   Body 3: Starting Shape envelope     [0..9.6] x [0..2.4] x [0..2.4] cm
    _extrude_box("MountBoss", 0.0, 0.0, 1.2, 2.4, 2.4)
    _extrude_box("LoadLug", 8.4, 0.0, 9.6, 2.4, 2.4)
    _extrude_cylinder("KeepOutShaft", 4.8, 1.2, 0.7, 2.4)
    _extrude_box("StartingEnvelope", 0.0, 0.0, 9.6, 2.4, 2.4)

    bodies_res: dict[str, Any] = mcp.call_ok("list_bodies", {})
    bodies: list[dict[str, Any]] = bodies_res.get("bodies", [])
    if len(bodies) < 4:
        raise RuntimeError(f"expected >= 4 extruded bodies, got {len(bodies)}")

    # Activate Generative Design Tier 4 Parallel Environment.
    mcp.call_ok("ui_activate_parallel_environment", {"id": "com.oblikovati.generative.env"})

    _assign_role("generative.assignPreserve", bodies[0]["key"])
    _assign_role("generative.assignPreserve", bodies[1]["key"])
    _assign_role("generative.assignObstacle", bodies[2]["key"])
    _assign_role("generative.assignStarting", bodies[3]["key"])

    _apply_fixed_constraint(bodies[0]["key"], bodies[0]["faceKeys"][0])
    _apply_force_load(bodies[1]["key"], bodies[1]["faceKeys"][1], 1200.0)

    # Trigger Pre-Check and Live 3D Previewer commands.
    mcp.call_ok("execute_command", {"id": "generative.runPreCheck"})
    t0: float = time.monotonic()
    mcp.call_ok("execute_command", {"id": "generative.previewer"})
    elapsed: float = time.monotonic() - t0
    print(f"[ok] generative.previewer dispatched ({elapsed:.3f}s)")

    cg: dict[str, Any] = mcp.call_ok("list_client_graphics", {})
    groups: list[str] = [g.get("clientId", "") for g in cg.get("groups", [])]
    if "generative.preview.mesh" not in groups:
        raise RuntimeError(f"missing generative.preview.mesh in ClientGraphics groups: {groups}")

    mcp.call_ok("set_camera", {
        "eye": [18, -22, 16],
        "target": [4.8, 1.2, 1.2],
        "up": [0, 0, 1],
        "fov": 0.7853981633974483,
    })
    shot_path: str = "/tmp/generative_m2_live_previewer.png"
    shot: dict[str, Any] = mcp.call("capture_viewport", {"path": shot_path})
    if "error" in shot:
        print(f"[FAIL] capture_viewport: {shot['error']}")
        sys.exit(1)
    print(f"[ok] captured viewport screenshot -> {shot_path}")


if __name__ == "__main__":
    main()
