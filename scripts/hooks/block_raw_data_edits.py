"""PreToolUse hook blocking direct edits to immutable files under data/raw/."""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, Iterable, Optional

_PATH_KEYS = ("Path", "path", "TargetFile", "target_file", "file_path")
_DENY_REASON = "Direct edits under data/raw/ are blocked (raw Volve datasets are immutable)."


def _extract_target_path(payload: Dict[str, Any]) -> Optional[str]:
    candidates: Iterable[Any] = (
        (payload.get("toolCall") or {}).get("args") if isinstance(payload.get("toolCall"), dict) else None,
        payload.get("args"),
        payload.get("tool_input"),
    )
    for mapping in candidates:
        if not isinstance(mapping, dict):
            continue
        for key in _PATH_KEYS:
            val = mapping.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return None


def _is_raw_data_path(raw_path: str, cwd: Optional[str] = None) -> bool:
    def _matches(path_str: str) -> bool:
        norm = path_str.replace("\\", "/").lower()
        while "//" in norm:
            norm = norm.replace("//", "/")
        if norm.startswith("./"):
            norm = norm[2:]
        return (
            norm == "data/raw"
            or norm.startswith("data/raw/")
            or "/data/raw/" in norm
            or norm.endswith("/data/raw")
        )

    if _matches(raw_path):
        return True
    if cwd and isinstance(cwd, str):
        try:
            resolved = os.path.normpath(os.path.join(cwd, raw_path))
            if _matches(resolved):
                return True
        except (TypeError, ValueError):
            pass
    return False


def main() -> int:
    try:
        raw_in = sys.stdin.read()
        payload = json.loads(raw_in) if raw_in.strip() else {}
        if not isinstance(payload, dict):
            payload = {}
    except json.JSONDecodeError:
        sys.stdout.write(json.dumps({"decision": "allow"}) + "\n")
        return 0

    target = _extract_target_path(payload)
    if target is not None and _is_raw_data_path(target, cwd=payload.get("cwd")):
        sys.stdout.write(json.dumps({"decision": "deny", "reason": _DENY_REASON}) + "\n")
    else:
        sys.stdout.write(json.dumps({"decision": "allow"}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
