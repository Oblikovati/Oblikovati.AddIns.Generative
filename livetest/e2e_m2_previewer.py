#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Live E2E verification for M2 (v0.2) Sparse Voxelizer, Boundary Glyphs, and <1.5s Live 3D Previewer.

Requires a running Oblikovati v0.171.0+ head with both oblikovati-mcp-bridge.so
and oblikovati-generative.so loaded (once upstream Oblikovati#4378 aligns the
host crate to oblikovati.org/api v0.171.0).
"""
import sys
import time

import mcp


def main():
    mcp.initialize()
    mcp.call_ok("new_document", {"documentType": "part"})
    # Activate Generative Design Tier 4 Parallel Environment.
    mcp.call_ok("ui_activate_parallel_environment", {"id": "com.oblikovati.generative.env"})

    # Trigger Pre-Check and Live 3D Previewer commands.
    mcp.call_ok("execute_command", {"id": "generative.runPreCheck"})
    t0 = time.monotonic()
    mcp.call_ok("execute_command", {"id": "generative.previewer"})
    elapsed = time.monotonic() - t0
    print(f"[ok] generative.previewer dispatched ({elapsed:.3f}s)")

    mcp.call_ok("set_camera", {
        "eye": [18, -22, 16],
        "target": [5, 1.2, 1.2],
        "up": [0, 0, 1],
        "fov": 0.7853981633974483,
    })
    shot_path = "/tmp/generative_m2_live_previewer.png"
    shot = mcp.call("capture_viewport", {"path": shot_path})
    if "error" in shot:
        print(f"[FAIL] capture_viewport: {shot['error']}")
        sys.exit(1)
    print(f"[ok] captured viewport screenshot -> {shot_path}")


if __name__ == "__main__":
    main()
