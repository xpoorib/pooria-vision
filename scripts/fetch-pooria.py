#!/usr/bin/env python3
"""Fetch the pinned upstream pooria-language source tree (never vendored).

Usage:
  python3 scripts/fetch-pooria.py [--dest third_party/pooria-language] [--ref <commit>]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

DEFAULT_REPO = "https://github.com/xpoorib/pooria-language.git"
PINNED_COMMIT = "b52ee819d0db11346a1edef8ec707cb721896152"


def run(cmd: list[str], cwd: str | None = None) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch pinned pooria-language source")
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--ref", default=PINNED_COMMIT)
    parser.add_argument("--dest", default="third_party/pooria-language")
    args = parser.parse_args()

    dest = os.path.abspath(args.dest)
    env_home = os.environ.get("POORIA_HOME")
    if env_home and os.path.isdir(os.path.join(env_home, "src")):
        print(f"Using POORIA_HOME={env_home}")
        if os.path.abspath(env_home) != dest:
            if os.path.exists(dest):
                shutil.rmtree(dest)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.copytree(env_home, dest, ignore=shutil.ignore_patterns(".git", "build"))
        return 0

    if os.path.isdir(os.path.join(dest, "src")) and os.path.isdir(os.path.join(dest, "lib")):
        if os.path.isdir(os.path.join(dest, ".git")):
            head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
            if head == args.ref:
                print(f"pooria-language already at pinned commit {head}")
                return 0
        else:
            print(f"pooria-language sources already present at {dest}")
            return 0

    if os.path.exists(dest):
        shutil.rmtree(dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)

    print(f"Fetching {args.repo} @ {args.ref} -> {dest}")
    run(["git", "init", dest])
    run(["git", "remote", "add", "origin", args.repo], cwd=dest)
    run(["git", "fetch", "--depth", "1", "origin", args.ref], cwd=dest)
    run(["git", "checkout", "--detach", "FETCH_HEAD"], cwd=dest)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if head != args.ref:
        print(f"WARNING: fetched {head}, expected {args.ref}", file=sys.stderr)
    print(f"Fetched pooria-language at {head}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
