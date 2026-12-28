"""Quote-aware Eclipse ``.DATA`` / schedule parsing helpers and constants.

Pure stdlib + ``pandas`` utilities with zero internal ``volve.*`` imports and zero
dependencies on ``opm``, ``resdata``, or ``res2df``.
"""

from __future__ import annotations

import datetime as dt
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

POST_TCUT_FORECAST_MARKER = "-- === POST-TCUT FORECAST (ZERO-LEAKAGE BOUNDARY) ==="

FORBIDDEN_POST_TCUT_KEYWORDS: Tuple[str, ...] = (
    "WCONHIST",
    "WCONINJH",
    "WELOPEN",
    "WELSPECS",
    "COMPDAT",
    "WEFAC",
    "WELTARG",
    "WPIMULT",
    "TSTEP",
    "INCLUDE",
)

_SECTIONS = {
    "RUNSPEC",
    "GRID",
    "EDIT",
    "PROPS",
    "REGIONS",
    "SOLUTION",
    "SUMMARY",
    "SCHEDULE",
    "END",
}
_EXPAND_SECTIONS = {"PREAMBLE", "RUNSPEC", "SOLUTION", "SUMMARY", "SCHEDULE"}
_INCLUDE_NAME_HINTS = ("SCH", "HIST", "WEL", "DATE", "RST")
_SKIP_DATA_KEYWORDS = {
    "COORD",
    "ZCORN",
    "ACTNUM",
    "PORO",
    "PERMX",
    "PERMY",
    "PERMZ",
    "NTG",
    "MULTNUM",
    "EQLNUM",
    "SATNUM",
    "PVTNUM",
    "FIPNUM",
    "FLUXNUM",
    "SWATINIT",
    "SPECGRID",
    "FAULTS",
    "SWOF",
    "SGOF",
    "PVTO",
    "PVTG",
    "PVTW",
}
_MONTH_MAP = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "JLY": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}
_MONTH_FMT = {
    1: "JAN",
    2: "FEB",
    3: "MAR",
    4: "APR",
    5: "MAY",
    6: "JUN",
    7: "JUL",
    8: "AUG",
    9: "SEP",
    10: "OCT",
    11: "NOV",
    12: "DEC",
}


def _coerce_date(value: str | dt.date | pd.Timestamp) -> dt.date:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    return pd.Timestamp(value).date()


def format_eclipse_date(d: dt.date) -> str:
    """Format a Python date into Eclipse ``DATES`` syntax, e.g. ``1 'SEP' 2005 /``."""
    return f"{d.day:d} '{_MONTH_FMT[d.month]}' {d.year:d} /"


def strip_eclipse_comment(line: str) -> str:
    """Strip ``--`` comments outside single-quoted strings."""
    in_q = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "'":
            in_q = not in_q
        elif not in_q and ch == "-" and i + 1 < n and line[i + 1] == "-":
            return line[:i]
        i += 1
    return line


def find_unquoted_slash(line: str) -> int:
    """Return index of the first ``/`` outside single quotes, or ``-1``."""
    in_q = False
    for idx, ch in enumerate(line):
        if ch == "'":
            in_q = not in_q
        elif ch == "/" and not in_q:
            return idx
    return -1


def find_record_terminator(line: str, allow_unquoted_path: bool = False) -> int:
    """Return index of the record-terminating ``/`` or ``-1``.

    When ``allow_unquoted_path=True`` (for ``INCLUDE``), unquoted paths like
    ``INCLUDE/SCH/hist.inc /`` do not falsely terminate at internal directory slashes.
    """
    if not allow_unquoted_path or "'" in line:
        return find_unquoted_slash(line)
    m = re.search(r"(?:^|\s)(/)(?:\s|$)", line)
    if m:
        return m.start(1)
    rstripped = line.rstrip()
    if rstripped.endswith("/"):
        return len(rstripped) - 1
    return -1


def read_single_record(
    lines: Sequence[str],
    start_idx: int,
    inline_rest: str = "",
    allow_unquoted_path: bool = False,
) -> Tuple[str, int]:
    """Read exactly one slash-terminated Eclipse record and return ``(text, next_idx)``."""
    buf: List[str] = []
    if inline_rest:
        raw = strip_eclipse_comment(inline_rest).strip()
        if raw:
            slash_idx = find_record_terminator(raw, allow_unquoted_path=allow_unquoted_path)
            if slash_idx != -1:
                return raw[:slash_idx].strip(), start_idx
            buf.append(raw)
    i = start_idx
    n = len(lines)
    while i < n:
        raw = strip_eclipse_comment(lines[i]).strip()
        i += 1
        if not raw:
            continue
        slash_idx = find_record_terminator(raw, allow_unquoted_path=allow_unquoted_path)
        if slash_idx != -1:
            before = raw[:slash_idx].strip()
            if before:
                buf.append(before)
            return " ".join(buf).strip(), i
        buf.append(raw)
    return " ".join(buf).strip(), i


def iter_records(lines: Sequence[str], start_idx: int):
    """Yield quote-aware slash-terminated records until an empty ``/`` terminator."""
    buf: List[str] = []
    i = start_idx
    n = len(lines)
    while i < n:
        raw = strip_eclipse_comment(lines[i]).strip()
        i += 1
        if not raw:
            continue
        slash_idx = find_unquoted_slash(raw)
        while slash_idx != -1:
            before = raw[:slash_idx]
            after = raw[slash_idx + 1 :]
            chunk = (" ".join(buf) + " " + before).strip()
            buf = []
            if not chunk:
                return i
            yield chunk
            raw = after.strip()
            slash_idx = find_unquoted_slash(raw)
        if raw:
            buf.append(raw)
    return i


def tokenize_record(text: str) -> List[Optional[str]]:
    """Tokenize an Eclipse record preserving single-quoted strings and expanding ``N*`` defaults."""
    raw_tokens = re.findall(r"'[^']*'|\S+", text)
    out: List[Optional[str]] = []
    for tok in raw_tokens:
        if tok.startswith("'") and tok.endswith("'"):
            out.append(tok[1:-1].strip())
        else:
            m = re.fullmatch(r"(\d+)\*", tok)
            if m:
                out.extend([None] * int(m.group(1)))
            else:
                out.append(tok)
    return out


def _is_non_default_conn_token(tok: Optional[str]) -> bool:
    """Return True if a WELOPEN connection-index token (I, J, K, C1, C2) is explicitly non-defaulted."""
    if tok is None:
        return False
    s = str(tok).strip()
    if s in ("", "*"):
        return False
    try:
        return float(s) != 0.0
    except (ValueError, TypeError):
        return True


def parse_eclipse_date(tokens: Sequence[Optional[str]]) -> Optional[dt.date]:
    clean = [t for t in tokens if t is not None]
    if len(clean) < 3:
        return None
    try:
        day = int(float(clean[0]))
        mon_str = str(clean[1]).upper()[:3]
        mon = _MONTH_MAP.get(mon_str)
        year = int(float(clean[2]))
        if mon is None:
            return None
        return dt.date(year, mon, day)
    except (ValueError, TypeError):
        return None


def _safe_float(token: Optional[str]) -> Optional[float]:
    if token is None:
        return None
    try:
        val = float(token)
        return val if math.isfinite(val) else None
    except (ValueError, TypeError):
        return None


def expand_path_aliases(inc_path: str, path_aliases: Dict[str, str]) -> str:
    """Expand Eclipse ``PATHS`` aliases like ``$SCH/file.inc`` or ``${SCH}/file.inc``."""

    def _repl(match: re.Match[str]) -> str:
        key = (match.group(1) or match.group(2) or "").upper()
        return path_aliases.get(key, match.group(0))

    return re.sub(r"\$\{([A-Za-z0-9_]+)\}|\$([A-Za-z0-9_]+)", _repl, inc_path)


def resolve_include_path(
    raw_inc: str,
    current_file: Path,
    deck_root: Path,
    path_aliases: Optional[Dict[str, str]] = None,
) -> Optional[Path]:
    """Resolve an Eclipse ``INCLUDE`` path strictly to an existing file (never a directory)."""
    inc_clean = raw_inc.strip().strip("'").replace("\\", "/")
    if path_aliases:
        inc_clean = expand_path_aliases(inc_clean, path_aliases).replace("\\", "/")
    if not inc_clean or inc_clean in (".", "./", "..", "../"):
        return None
    candidates = [
        current_file.parent / inc_clean,
        deck_root / inc_clean,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    target_lower = inc_clean.lower().lstrip("./")
    if not target_lower:
        return None
    for base in (current_file.parent, deck_root):
        if not base.is_dir():
            continue
        for p in base.rglob("*"):
            if p.is_file() and str(p.relative_to(base)).replace("\\", "/").lower() == target_lower:
                return p.resolve()
    return None
