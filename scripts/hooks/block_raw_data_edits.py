"""PreToolUse hook blocking direct edits to immutable files under data/raw/,
and under outputs/ or models/ when VOLVE_FREEZE_ARTIFACTS=1."""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, Iterable, Optional

_PATH_KEYS = ("Path", "path", "TargetFile", "target_file", "file_path")
_DENY_RAW_REASON = "Direct edits under data/raw/ are blocked (raw Volve datasets are immutable)."
_DENY_FROZEN_REASON = (
    "Direct edits under outputs/ or models/ are blocked while VOLVE_FREEZE_ARTIFACTS=1."
)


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


def _matches_dir(raw_path: str, prefix: str, cwd: Optional[str] = None) -> bool:
    target = prefix.strip("/").lower()

    def _matches(path_str: str) -> bool:
        norm = path_str.replace("\\", "/").lower()
        while "//" in norm:
            norm = norm.replace("//", "/")
        if norm.startswith("./"):
            norm = norm[2:]
        return (
            norm == target
            or norm.startswith(f"{target}/")
            or f"/{target}/" in norm
            or norm.endswith(f"/{target}")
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


def _is_raw_data_path(raw_path: str, cwd: Optional[str] = None) -> bool:
    return _matches_dir(raw_path, "data/raw", cwd=cwd)


def _is_frozen_artifact_path(raw_path: str, cwd: Optional[str] = None) -> bool:
    return _matches_dir(raw_path, "outputs", cwd=cwd) or _matches_dir(raw_path, "models", cwd=cwd)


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
    cwd = payload.get("cwd")
    if target is not None and _is_raw_data_path(target, cwd=cwd):
        sys.stdout.write(json.dumps({"decision": "deny", "reason": _DENY_RAW_REASON}) + "\n")
    elif (
        target is not None
        and os.environ.get("VOLVE_FREEZE_ARTIFACTS") == "1"
        and _is_frozen_artifact_path(target, cwd=cwd)
    ):
        sys.stdout.write(json.dumps({"decision": "deny", "reason": _DENY_FROZEN_REASON}) + "\n")
    else:
        sys.stdout.write(json.dumps({"decision": "allow"}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
