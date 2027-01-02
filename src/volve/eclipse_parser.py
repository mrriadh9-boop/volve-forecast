"""Quote-aware Eclipse ``.DATA`` / schedule parsing helpers and constants.

Pure stdlib + ``pandas`` utilities with zero internal ``volve.*`` imports and zero
dependencies on ``opm``, ``resdata``, or ``res2df``.
"""

from __future__ import annotations

import datetime as dt
import math
import re
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

POST_TCUT_FORECAST_MARKER = "-- === POST-TCUT FORECAST (ZERO-LEAKAGE BOUNDARY) ==="

FORBIDDEN_POST_TCUT_KEYWORDS: tuple[str, ...] = (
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


def split_keyword_line(line: str) -> tuple[str | None, str]:
    """Extract an Eclipse keyword and slash-aware ``inline_rest`` from ``line``.

    Returns ``(keyword, inline_rest)`` when the stripped leading token (ignoring any
    directly attached trailing ``/``) matches ``[A-Z][A-Z0-9_]*``, else ``(None, "")``.
    Directly attached trailing slashes (e.g. ``DATES/``) are preserved at the start of
    ``inline_rest`` so block readers terminate cleanly without consuming the next line.
    """
    clean = strip_eclipse_comment(line).strip()
    if not clean:
        return None, ""
    parts = clean.split(None, 1)
    head = parts[0]
    kw = head.upper().rstrip("/")
    if not re.fullmatch(r"[A-Z][A-Z0-9_]*", kw):
        return None, ""
    inline_rest = parts[1] if len(parts) > 1 else ""
    if head.endswith("/"):
        slashes = "/" * (len(head) - len(head.rstrip("/")))
        inline_rest = slashes + (" " + inline_rest if inline_rest else "")
    return kw, inline_rest


def read_single_record_with_trailing(
    lines: Sequence[str],
    start_idx: int,
    inline_rest: str = "",
    allow_unquoted_path: bool = False,
) -> tuple[str, int, bool, str]:
    """Read one slash-terminated Eclipse record, returning ``(text, next_idx, closed, trailing)``.

    Any non-comment text remaining on the same line after the terminating ``/`` is
    returned in ``trailing`` rather than discarded.
    """
    buf: list[str] = []
    i = start_idx
    n = len(lines)

    def _feed(raw_line: str) -> tuple[bool, str, str]:
        raw = strip_eclipse_comment(raw_line).strip()
        if not raw:
            return False, "", ""
        slash_idx = find_record_terminator(raw, allow_unquoted_path=allow_unquoted_path)
        if slash_idx != -1:
            before = raw[:slash_idx].strip()
            after = raw[slash_idx + 1 :].strip()
            if before:
                buf.append(before)
            return True, " ".join(buf).strip(), after
        buf.append(raw)
        return False, "", ""

    if inline_rest:
        closed, text, trailing = _feed(inline_rest)
        if closed:
            return text, i, True, trailing
    while i < n:
        line = lines[i]
        i += 1
        closed, text, trailing = _feed(line)
        if closed:
            return text, i, True, trailing
    return " ".join(buf).strip(), i, False, ""


def read_single_record(
    lines: Sequence[str],
    start_idx: int,
    inline_rest: str = "",
    allow_unquoted_path: bool = False,
) -> tuple[str, int]:
    """Read exactly one slash-terminated Eclipse record and return ``(text, next_idx)``."""
    text, next_i, _closed, _trailing = read_single_record_with_trailing(
        lines, start_idx, inline_rest=inline_rest, allow_unquoted_path=allow_unquoted_path
    )
    return text, next_i


def read_record_block(
    lines: Sequence[str],
    start_idx: int,
    inline_rest: str = "",
) -> tuple[list[str], int, bool, str]:
    """Read quote-aware slash-terminated records until an empty ``/`` block terminator.

    Returns ``(records, next_idx, closed, trailing_after_close)``. Any non-comment
    same-line text after the closing empty ``/`` is returned in ``trailing_after_close``
    so callers never silently discard same-line follow-on keywords or controls.
    """
    records: list[str] = []
    buf: list[str] = []
    i = start_idx
    n = len(lines)

    def _feed(raw_line: str) -> tuple[bool, str]:
        raw = strip_eclipse_comment(raw_line).strip()
        if not raw:
            return False, ""
        slash_idx = find_unquoted_slash(raw)
        while slash_idx != -1:
            before = raw[:slash_idx]
            after = raw[slash_idx + 1 :]
            chunk = (" ".join(buf) + " " + before).strip()
            buf.clear()
            if not chunk:
                return True, after.strip()
            records.append(chunk)
            raw = after.strip()
            slash_idx = find_unquoted_slash(raw)
        if raw:
            buf.append(raw)
        return False, ""

    if inline_rest:
        closed, trailing = _feed(inline_rest)
        if closed:
            return records, i, True, trailing
    while i < n:
        line = lines[i]
        i += 1
        closed, trailing = _feed(line)
        if closed:
            return records, i, True, trailing
    return records, i, False, ""


def iter_records(lines: Sequence[str], start_idx: int, inline_rest: str = ""):
    """Yield quote-aware slash-terminated records until an empty ``/`` terminator."""
    records, next_idx, _closed, _trailing = read_record_block(lines, start_idx, inline_rest=inline_rest)
    yield from records
    return next_idx


class EclipseLineScanner:
    """Line cursor over Eclipse deck lines that preserves same-line text trailing ``/``."""

    def __init__(self, lines: Sequence[str], line_offset: int = 1) -> None:
        self.lines = lines
        self.idx = 0
        self.line_offset = line_offset
        self._pending: list[tuple[str, int]] = []
        self.last_line_no = line_offset

    def next_line(self) -> tuple[str, int, bool] | None:
        """Return ``(raw_line, line_no, from_pending)`` or ``None`` at EOF."""
        if self._pending:
            raw, line_no = self._pending.pop()
            self.last_line_no = line_no
            return raw, line_no, True
        if self.idx >= len(self.lines):
            return None
        raw = self.lines[self.idx]
        line_no = self.line_offset + self.idx
        self.idx += 1
        self.last_line_no = line_no
        return raw, line_no, False

    def _queue_trailing(self, trailing: str, prev_idx: int) -> None:
        if trailing:
            line_no = self.last_line_no if self.idx == prev_idx else self.line_offset + self.idx - 1
            self._pending.append((trailing, line_no))

    def read_block(self, inline_rest: str = "") -> tuple[list[str], bool]:
        prev_idx = self.idx
        recs, self.idx, closed, trailing = read_record_block(self.lines, self.idx, inline_rest=inline_rest)
        self._queue_trailing(trailing, prev_idx)
        return recs, closed

    def read_single(self, inline_rest: str = "", allow_unquoted_path: bool = False) -> tuple[str, bool]:
        prev_idx = self.idx
        rec, self.idx, closed, trailing = read_single_record_with_trailing(
            self.lines, self.idx, inline_rest=inline_rest, allow_unquoted_path=allow_unquoted_path
        )
        self._queue_trailing(trailing, prev_idx)
        return rec, closed


def tokenize_record(text: str, *, expand_value_repeats: bool = False) -> list[str | None]:
    """Tokenize an Eclipse record preserving single-quoted strings and expanding defaults.

    Compatibility contract:
    - Single-argument calls (``expand_value_repeats=False``, default) always expand bare
      ``*`` -> ``None`` and ``N*`` -> ``N`` ``None`` entries while leaving ``N*val``
      tokens unexpanded (preserving the pinned public API contract and literal path
      handling for ``INCLUDE`` / ``PATHS``).
    - Passing ``expand_value_repeats=True`` additionally expands ``N*val`` (including
      single-quoted values such as ``2*'OPEN'`` or ``2*'WELL A'``) without expanding
      quoted literals like ``'2*10'`` or double-expanding nested values.
    """
    raw_tokens = re.findall(r"\d+\*'[^']*'|'[^']*'|\S+", text)
    out: list[str | None] = []
    for tok in raw_tokens:
        if len(tok) >= 2 and tok.startswith("'") and tok.endswith("'"):
            out.append(tok[1:-1].strip())
        elif tok == "*":
            out.append(None)
        else:
            m_def = re.fullmatch(r"(\d+)\*", tok)
            if m_def:
                out.extend([None] * int(m_def.group(1)))
                continue
            if expand_value_repeats:
                m_rep = re.fullmatch(r"(\d+)\*(.+)", tok)
                if m_rep:
                    cnt = int(m_rep.group(1))
                    val_raw = m_rep.group(2)
                    if len(val_raw) >= 2 and val_raw.startswith("'") and val_raw.endswith("'"):
                        val = val_raw[1:-1].strip()
                    else:
                        val = val_raw
                    out.extend([val] * cnt)
                    continue
            out.append(tok)
    return out


def _is_non_default_conn_token(tok: str | None) -> bool:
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


def parse_eclipse_date(tokens: Sequence[str | None]) -> dt.date | None:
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


def parse_eclipse_datetime(tokens: Sequence[str | None]) -> dt.datetime | None:
    """Parse Eclipse ``DATES`` tokens including optional 4th ``HH:MM:SS`` time-of-day."""
    d = parse_eclipse_date(tokens)
    if d is None:
        return None
    clean = [t for t in tokens if t is not None]
    if len(clean) >= 4:
        m = re.fullmatch(r"(\d{1,2}):(\d{2}):(\d{2})(?:\.(\d+))?", str(clean[3]).strip())
        if m is None:
            return None
        microsecond = int((m.group(4) or "0")[:6].ljust(6, "0"))
        try:
            return dt.datetime(d.year, d.month, d.day, int(m.group(1)), int(m.group(2)), int(m.group(3)), microsecond)
        except ValueError:
            return None
    return dt.datetime.combine(d, dt.time.min)


def _safe_float(token: str | None) -> float | None:
    if token is None:
        return None
    s = str(token).strip()
    if not s:
        return None
    if "d" in s or "D" in s:
        s = re.sub(r"(?<=\d|\.)[dD](?=[+-]?\d)", "e", s)
    try:
        val = float(s)
        return val if math.isfinite(val) else None
    except (ValueError, TypeError):
        return None


def expand_path_aliases(inc_path: str, path_aliases: dict[str, str]) -> str:
    """Expand Eclipse ``PATHS`` aliases like ``$SCH/file.inc`` or ``${SCH}/file.inc``."""

    def _repl(match: re.Match[str]) -> str:
        key = (match.group(1) or match.group(2) or "").upper()
        return path_aliases.get(key, match.group(0))

    return re.sub(r"\$\{([A-Za-z0-9_]+)\}|\$([A-Za-z0-9_]+)", _repl, inc_path)


def resolve_include_path(
    raw_inc: str,
    current_file: Path,
    deck_root: Path,
    path_aliases: dict[str, str] | None = None,
) -> Path | None:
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
    norm_inc = inc_clean
    while norm_inc.startswith("./"):
        norm_inc = norm_inc[2:]
    target_lower = norm_inc.lower()
    if not target_lower:
        return None
    for base in (current_file.parent, deck_root):
        if not base.is_dir():
            continue
        if norm_inc.startswith("../"):
            cur = base.resolve()
            matched = True
            for part in norm_inc.split("/"):
                if not part or part == ".":
                    continue
                if part == "..":
                    cur = cur.parent
                    continue
                exact = cur / part
                if exact.exists():
                    cur = exact
                    continue
                if not cur.is_dir():
                    matched = False
                    break
                part_low = part.lower()
                hit = next((c for c in sorted(cur.iterdir()) if c.name.lower() == part_low), None)
                if hit is None:
                    matched = False
                    break
                cur = hit
            if matched and cur.is_file():
                return cur.resolve()
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and str(p.relative_to(base)).replace("\\", "/").lower() == target_lower:
                return p.resolve()
    return None
