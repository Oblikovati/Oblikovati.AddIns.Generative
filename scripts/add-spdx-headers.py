#!/usr/bin/env python3
"""Insert or verify Apache-2.0 SPDX headers on every Go file in this repo.

Usage: python3 scripts/add-spdx-headers.py [--check]
  --check exits non-zero if any file would change, without writing.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IDENTIFIER = "Apache-2.0"
SKIP_DIRS = {".git", "scripts", "include", "build", ".worktrees"}


def header(identifier: str) -> str:
    return f"// SPDX-License-Identifier: {identifier}\n"


def is_constraint(line: str) -> bool:
    s = line.lstrip()
    return s.startswith(("//go:build", "// +build"))


def insert_index(lines: list[str]) -> int:
    if lines and is_constraint(lines[0]):
        i = 0
        while i < len(lines) and (is_constraint(lines[i]) or lines[i].strip() == ""):
            i += 1
        return i
    return 0


def patched(text: str, identifier: str) -> str | None:
    if "SPDX-License-Identifier" in text:
        return None
    lines = text.splitlines(keepends=True)
    at = insert_index(lines)
    return "".join(lines[:at] + [header(identifier), "\n"] + lines[at:])


def go_files() -> list[Path]:
    return [
        p
        for p in sorted(ROOT.rglob("*.go"))
        if not any(part in SKIP_DIRS for part in p.relative_to(ROOT).parts)
    ]


def inside_root(path: Path) -> Path:
    real = os.path.realpath(path)
    root = os.path.realpath(ROOT)
    if os.path.commonpath((real, root)) != root:
        raise ValueError(f"refusing to touch {real}: outside repository root {root}")
    return Path(real)


def main() -> int:
    check = "--check" in sys.argv[1:]
    changed = []
    for path in go_files():
        path = inside_root(path)
        out = patched(path.read_text(), IDENTIFIER)
        if out is None:
            continue
        changed.append(path.relative_to(ROOT))
        if not check:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(out)
    if check and changed:
        print("missing SPDX header:")
        for p in changed:
            print(f"  {p}")
        return 1
    if not check:
        print(f"added SPDX headers to {len(changed)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
