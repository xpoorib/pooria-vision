"""Persistent local stdin/stdout JSON-RPC worker for POORIA Vision.

Uses ONLY anonymous pipes (stdin/stdout) — zero network sockets are opened.
"""
from __future__ import annotations

import json
import sys

from .protocol import EngineState
from .server import handle_request


def main() -> int:
    state = EngineState()
    stdin = sys.stdin
    stdout = sys.stdout
    try:
        for line in stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                resp = {"id": 0, "ok": False, "error": {"kind": "json", "message": f"invalid request JSON: {exc}"}}
            else:
                if not isinstance(req, dict):
                    resp = {"id": 0, "ok": False, "error": {"kind": "arg", "message": "request must be a JSON object"}}
                else:
                    resp = handle_request(state, req)
            try:
                stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
                stdout.flush()
            except BrokenPipeError:
                break
            if isinstance(req, dict) and req.get("op") == "vision.shutdown":
                break
    finally:
        state.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
