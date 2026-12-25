"""Pure-Python Norne OPM Flow blind-restart deck builder, aggregation, and scoreboard utilities.

This module intentionally has **no hard top-level imports** of ``resdata``, ``res2df``,
``opm``, or ``torch`` so it runs safely on Windows and CI environments without OPM binaries.
Summary extraction helpers perform lazy imports only when invoked on Linux/Colab.
"""

from __future__ import annotations

import collections
import datetime as dt
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Locked Norne Constants
# ---------------------------------------------------------------------------

NORNE_DEFAULT_TCUT = dt.date(2005, 9, 1)
NORNE_POST_ONLY_PRODUCERS: Tuple[str, ...] = ("B-1AH", "B-1BH", "K-3H", "D-3BH")
NORNE_DUAL_ROLE_WELLS: Tuple[str, ...] = (
    "C-1H",
    "C-3H",
    "C-4AH",
    "C-4H",
    "F-1H",
    "F-2H",
    "F-3H",
    "F-4H",
)
FLOWING_OIL_RATE_THRESHOLD_SM3D = 1.0
FLOWING_LOOKBACK_DAYS = 60
LRAT_BHP_FLOOR_FRAC = 0.90
MIN_BHP_FLOOR_BARA = 50.0
POST_TCUT_FORECAST_MARKER = "-- === POST-TCUT FORECAST (ZERO-LEAKAGE BOUNDARY) ==="

VALID_CASE_MODES: Tuple[str, ...] = (
    "bhp_frozen_inj",
    "lrat_frozen_inj",
    "oracle_inj_bhp",
)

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

REQUIRED_SUMMARY_VECTORS: Tuple[str, ...] = (
    "WOPR",
    "WWPR",
    "WGPR",
    "WWCT",
    "WOPT",
    "WWPT",
    "WOPTH",
    "WWPTH",
    "WOPRH",
    "WWPRH",
    "WWCTH",
    "WBHP",
    "WWIR",
    "WGIR",
    "WWIT",
    "WGIT",
    "WWIRH",
    "FOPR",
    "FWPR",
    "FWCT",
    "FOPT",
    "FWPT",
    "FOPTH",
    "FWPTH",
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


# ---------------------------------------------------------------------------
# Quote-Aware Eclipse Deck Parsing Helpers
# ---------------------------------------------------------------------------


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
        return val if np.isfinite(val) else None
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


# ---------------------------------------------------------------------------
# Schedule Parsing & Cohort / Dual-Role Freezing
# ---------------------------------------------------------------------------


def parse_norne_schedule_dates_and_wells(
    deck_path: Path | str,
    t_cut: str | dt.date = NORNE_DEFAULT_TCUT,
    summary_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Parse Norne Eclipse deck + schedule ``INCLUDE`` files and compute zero-leakage cohorts.

    Freezes dual-role wells strictly in their **last pre-``T_cut``** operational role
    (``producer`` vs. ``injector``) and separates shared active producers (requiring
    actual positive pre-``T_cut`` production, not just a zero-rate ``OPEN`` placeholder)
    from excluded post-``T_cut``-only producers (e.g., ``B-1AH``, ``B-1BH``, ``K-3H``, ``D-3BH``).
    """
    deck_file = Path(deck_path).resolve()
    if not deck_file.is_file():
        raise FileNotFoundError(f"Deck file not found: {deck_file}")
    deck_root = deck_file.parent
    t_cut_d = _coerce_date(t_cut)

    state: Dict[str, Any] = {
        "section": "PREAMBLE",
        "paths": {},
        "start_date": None,
        "current_date": None,
        "dates": [],
        "welspecs": set(),
        "wconhist_events": [],
        "wconprod_events": [],
        "wconinje_events": [],
        "wconinjh_events": [],
        "welopen_events": [],
        "restart_events": [],
        "seq_order": 0,
        "parsed_files": [],
        "missing_includes": [],
        "includes": [],
    }

    def _parse_file(fpath: Path, depth: int = 0) -> None:
        if depth > 10 or not fpath.is_file():
            return
        rel = str(fpath.relative_to(deck_root)) if fpath.is_relative_to(deck_root) else str(fpath)
        state["parsed_files"].append(rel)
        lines = fpath.read_text(encoding="utf-8", errors="replace").splitlines()
        i = 0
        n = len(lines)
        while i < n:
            clean = strip_eclipse_comment(lines[i]).strip()
            i += 1
            if not clean:
                continue
            parts = clean.split(None, 1)
            kw = parts[0].upper().rstrip("/")
            inline_rest = parts[1] if len(parts) > 1 else ""
            if not re.fullmatch(r"[A-Z][A-Z0-9_]*", kw):
                continue
            if kw in _SECTIONS:
                state["section"] = kw
                if kw == "END":
                    return
                continue
            if kw == "TITLE":
                while i < n:
                    if strip_eclipse_comment(lines[i]).strip():
                        i += 1
                        break
                    i += 1
                continue
            if kw in _SKIP_DATA_KEYWORDS:
                if find_unquoted_slash(inline_rest) == -1:
                    while i < n and find_unquoted_slash(strip_eclipse_comment(lines[i])) == -1:
                        i += 1
                    if i < n:
                        i += 1
                continue

            if kw == "PATHS":
                gen = iter_records(lines, i)
                try:
                    while True:
                        toks = tokenize_record(next(gen))
                        if len(toks) >= 2 and toks[0] and toks[1]:
                            state["paths"][str(toks[0]).upper()] = str(toks[1]).strip()
                except StopIteration as stop:
                    i = stop.value
                continue

            if kw == "INCLUDE":
                inc_rec, i = read_single_record(lines, i, inline_rest=inline_rest, allow_unquoted_path=True)
                if inc_rec:
                    inc_toks = tokenize_record(inc_rec)
                    raw_inc = str(inc_toks[0]).strip() if inc_toks and inc_toks[0] is not None else ""
                    if not raw_inc:
                        continue
                    resolved = resolve_include_path(raw_inc, fpath, deck_root, state["paths"])
                    upper_name = Path(raw_inc).name.upper()
                    should_expand = (
                        state["section"] in _EXPAND_SECTIONS
                        or any(h in upper_name for h in _INCLUDE_NAME_HINTS)
                    )
                    is_file = resolved is not None and resolved.is_file()
                    state["includes"].append(
                        {
                            "section": state["section"],
                            "raw": raw_inc,
                            "resolved": str(resolved) if is_file else None,
                            "expanded": bool(is_file and should_expand),
                        }
                    )
                    if not is_file:
                        state["missing_includes"].append(raw_inc)
                    elif should_expand and resolved is not None:
                        _parse_file(resolved, depth=depth + 1)
                continue

            if kw == "START":
                rec, i = read_single_record(lines, i, inline_rest=inline_rest)
                d = parse_eclipse_date(tokenize_record(rec)) if rec else None
                if d is not None:
                    state["start_date"] = d
                    state["current_date"] = d
                continue

            if kw == "DATES":
                gen = iter_records(lines, i)
                try:
                    while True:
                        rec = next(gen)
                        d = parse_eclipse_date(tokenize_record(rec))
                        if d is not None:
                            state["dates"].append(d)
                            state["current_date"] = d
                except StopIteration as stop:
                    i = stop.value
                continue

            if kw == "TSTEP":
                rec, i = read_single_record(lines, i, inline_rest=inline_rest)
                if rec and state["current_date"] is not None:
                    for tok in tokenize_record(rec):
                        if tok is None:
                            continue
                        m = re.fullmatch(r"(\d+)\*([0-9.eE+-]+)", str(tok))
                        if m:
                            cnt, days = int(m.group(1)), float(m.group(2))
                            for _ in range(cnt):
                                state["current_date"] = state["current_date"] + dt.timedelta(days=days)
                                state["dates"].append(state["current_date"])
                        else:
                            val = _safe_float(tok)
                            if val is not None:
                                state["current_date"] = state["current_date"] + dt.timedelta(days=val)
                                state["dates"].append(state["current_date"])
                continue

            if kw == "WELSPECS":
                gen = iter_records(lines, i)
                try:
                    while True:
                        toks = tokenize_record(next(gen))
                        if toks and toks[0]:
                            state["welspecs"].add(str(toks[0]))
                except StopIteration as stop:
                    i = stop.value
                continue

            if kw == "WCONHIST":
                gen = iter_records(lines, i)
                try:
                    while True:
                        toks = tokenize_record(next(gen))
                        if not toks or not toks[0]:
                            continue
                        well = str(toks[0])
                        status = str(toks[1]).upper() if len(toks) > 1 and toks[1] is not None else "OPEN"
                        mode = str(toks[2]).upper() if len(toks) > 2 and toks[2] is not None else "DEFAULT"
                        state["wconhist_events"].append(
                            {
                                "date": state["current_date"],
                                "seq_order": state["seq_order"],
                                "well": well,
                                "status": status,
                                "mode": mode,
                                "orat": _safe_float(toks[3]) if len(toks) > 3 else None,
                                "wrat": _safe_float(toks[4]) if len(toks) > 4 else None,
                                "grat": _safe_float(toks[5]) if len(toks) > 5 else None,
                                "vfp": int(float(toks[6])) if len(toks) > 6 and toks[6] is not None else 0,
                                "bhp": _safe_float(toks[9]) if len(toks) > 9 else None,
                            }
                        )
                        state["seq_order"] += 1
                except StopIteration as stop:
                    i = stop.value
                continue

            if kw == "WCONPROD":
                gen = iter_records(lines, i)
                try:
                    while True:
                        toks = tokenize_record(next(gen))
                        if not toks or not toks[0]:
                            continue
                        well = str(toks[0])
                        status = str(toks[1]).upper() if len(toks) > 1 and toks[1] is not None else "OPEN"
                        mode = str(toks[2]).upper() if len(toks) > 2 and toks[2] is not None else "DEFAULT"
                        state["wconprod_events"].append(
                            {
                                "date": state["current_date"],
                                "seq_order": state["seq_order"],
                                "well": well,
                                "status": status,
                                "mode": mode,
                                "bhp": _safe_float(toks[8]) if len(toks) > 8 else None,
                            }
                        )
                        state["seq_order"] += 1
                except StopIteration as stop:
                    i = stop.value
                continue

            if kw == "WCONINJE":
                gen = iter_records(lines, i)
                try:
                    while True:
                        toks = tokenize_record(next(gen))
                        if not toks or not toks[0]:
                            continue
                        well = str(toks[0])
                        fluid = str(toks[1]).upper() if len(toks) > 1 and toks[1] is not None else "WATER"
                        status = str(toks[2]).upper() if len(toks) > 2 and toks[2] is not None else "OPEN"
                        mode = str(toks[3]).upper() if len(toks) > 3 and toks[3] is not None else "RATE"
                        rate = _safe_float(toks[4]) if len(toks) > 4 else None
                        resv = _safe_float(toks[5]) if len(toks) > 5 else None
                        bhp = _safe_float(toks[6]) if len(toks) > 6 else None
                        state["wconinje_events"].append(
                            {
                                "date": state["current_date"],
                                "seq_order": state["seq_order"],
                                "well": well,
                                "fluid": fluid,
                                "status": status,
                                "mode": mode,
                                "rate": rate,
                                "resv": resv,
                                "bhp": bhp,
                                "raw_record": _format_wconinje_record(
                                    well=well,
                                    fluid=fluid,
                                    status=status,
                                    mode=mode,
                                    rate=rate,
                                    resv=resv,
                                    bhp=bhp,
                                ),
                            }
                        )
                        state["seq_order"] += 1
                except StopIteration as stop:
                    i = stop.value
                continue

            if kw == "WCONINJH":
                gen = iter_records(lines, i)
                try:
                    while True:
                        toks = tokenize_record(next(gen))
                        if not toks or not toks[0]:
                            continue
                        well = str(toks[0])
                        fluid = str(toks[1]).upper() if len(toks) > 1 and toks[1] is not None else "WATER"
                        status = str(toks[2]).upper() if len(toks) > 2 and toks[2] is not None else "OPEN"
                        rate = _safe_float(toks[3]) if len(toks) > 3 else None
                        bhp = _safe_float(toks[4]) if len(toks) > 4 else None
                        state["wconinjh_events"].append(
                            {
                                "date": state["current_date"],
                                "seq_order": state["seq_order"],
                                "well": well,
                                "fluid": fluid,
                                "status": status,
                                "rate": rate,
                                "bhp": bhp,
                            }
                        )
                        state["seq_order"] += 1
                except StopIteration as stop:
                    i = stop.value
                continue

            if kw == "WELOPEN":
                gen = iter_records(lines, i)
                try:
                    while True:
                        toks = tokenize_record(next(gen))
                        if not toks or not toks[0]:
                            continue
                        # Ignore connection-level records where any of (I, J, K, C1, C2) is explicitly non-defaulted
                        if any(_is_non_default_conn_token(t) for t in toks[2:7]):
                            continue
                        well = str(toks[0])
                        status = str(toks[1]).upper() if len(toks) > 1 and toks[1] is not None else "OPEN"
                        state["welopen_events"].append(
                            {
                                "date": state["current_date"],
                                "seq_order": state["seq_order"],
                                "well": well,
                                "status": status,
                            }
                        )
                        state["seq_order"] += 1
                except StopIteration as stop:
                    i = stop.value
                continue

            if kw in ("RPTRST", "RPTSCHED", "RESTART", "SAVE"):
                rec, i = read_single_record(lines, i, inline_rest=inline_rest)
                state["restart_events"].append(
                    {
                        "keyword": kw,
                        "section": state["section"],
                        "date": state["current_date"],
                        "raw": rec[:200],
                    }
                )
                continue

    _parse_file(deck_file)

    all_dates = sorted(set(state["dates"]))
    date_to_report_step = {d: idx + 1 for idx, d in enumerate(all_dates)}

    all_producers = sorted(
        {e["well"] for e in state["wconhist_events"]}
        | {e["well"] for e in state["wconprod_events"]}
    )
    all_injectors = sorted(
        {e["well"] for e in state["wconinje_events"]}
        | {e["well"] for e in state["wconinjh_events"]}
    )
    dual_role_wells = sorted(set(all_producers) & set(all_injectors))

    # Build chronological pre-T_cut operational state per well (strictly causal: date is None or date < t_cut)
    # In Eclipse/OPM semantics, keywords placed AFTER DATES T_cut govern post-T_cut Step 1.
    def _is_pre_tcut(ev_date: Optional[dt.date]) -> bool:
        return ev_date is None or ev_date < t_cut_d

    role_history: Dict[str, List[Tuple[Optional[dt.date], int, str, Dict[str, Any]]]] = collections.defaultdict(list)
    for ev in state["wconhist_events"]:
        if _is_pre_tcut(ev["date"]):
            role_history[ev["well"]].append((ev["date"], int(ev["seq_order"]), "producer", ev))
    for ev in state["wconprod_events"]:
        if _is_pre_tcut(ev["date"]):
            role_history[ev["well"]].append((ev["date"], int(ev["seq_order"]), "producer", ev))
    for ev in state["wconinje_events"]:
        if _is_pre_tcut(ev["date"]):
            role_history[ev["well"]].append((ev["date"], int(ev["seq_order"]), "injector", ev))
    for ev in state["wconinjh_events"]:
        if _is_pre_tcut(ev["date"]):
            role_history[ev["well"]].append((ev["date"], int(ev["seq_order"]), "injector", ev))
    for ev in state["welopen_events"]:
        if _is_pre_tcut(ev["date"]):
            role_history[ev["well"]].append((ev["date"], int(ev["seq_order"]), "status_only", ev))

    well_roles_at_tcut: Dict[str, Dict[str, Any]] = {}
    for well in sorted(state["welspecs"] | set(all_producers) | set(all_injectors)):
        events = sorted(
            role_history.get(well, []),
            key=lambda x: (x[0] if x[0] is not None else dt.date.min, x[1]),
        )
        last_role = "inactive"
        last_status = "UNKNOWN"
        last_fluid: Optional[str] = None
        last_inj_rate: Optional[float] = None
        last_inj_bhp: Optional[float] = None
        last_role_date: Optional[dt.date] = None
        for ev_date, _ord, kind, payload in events:
            if kind == "producer":
                last_role = "producer"
                last_status = str(payload.get("status", "OPEN")).upper()
                last_role_date = ev_date
            elif kind == "injector":
                last_role = "injector"
                last_status = str(payload.get("status", "OPEN")).upper()
                last_fluid = str(payload.get("fluid", "WATER")).upper()
                if payload.get("rate") is not None:
                    last_inj_rate = float(payload["rate"])
                if payload.get("bhp") is not None:
                    last_inj_bhp = float(payload["bhp"])
                last_role_date = ev_date
            elif kind == "status_only":
                if well == payload.get("well"):
                    last_status = str(payload.get("status", last_status)).upper()
        well_roles_at_tcut[well] = {
            "last_role": last_role,
            "last_status": last_status,
            "last_fluid": last_fluid,
            "last_wconinje_rate": last_inj_rate,
            "last_wconinje_bhp": last_inj_bhp,
            "last_role_date": last_role_date,
            "is_dual_role": well in dual_role_wells,
        }

    # Pre/post OPEN producer cohorts: require positive flow pre-T_cut (mirrors Volve F-5 rule)
    pre_open_producers = sorted(
        {
            ev["well"]
            for ev in state["wconhist_events"]
            if _is_pre_tcut(ev["date"])
            and ev["status"] == "OPEN"
            and (
                (ev.get("orat") or 0.0) > FLOWING_OIL_RATE_THRESHOLD_SM3D
                or (ev.get("wrat") or 0.0) > FLOWING_OIL_RATE_THRESHOLD_SM3D
                or (ev.get("grat") or 0.0) > FLOWING_OIL_RATE_THRESHOLD_SM3D
            )
        }
    )
    post_open_producers = sorted(
        {
            ev["well"]
            for ev in state["wconhist_events"]
            if ev["date"] is not None and ev["date"] >= t_cut_d and ev["status"] == "OPEN"
        }
    )
    shared_producers = sorted(set(pre_open_producers) & set(post_open_producers))
    post_only_producers = sorted(set(post_open_producers) - set(pre_open_producers))
    zero_pre_tcut_producers: List[str] = []
    if summary_df is not None:
        shared_producers, zero_pre_tcut_producers = qualify_pre_tcut_active_producers(
            shared_producers, summary_df=summary_df, t_cut=t_cut_d
        )
        post_only_producers = sorted(set(post_only_producers) | set(zero_pre_tcut_producers))

    frozen_producers_at_tcut = sorted(
        w for w, info in well_roles_at_tcut.items() if info["last_role"] == "producer"
    )
    frozen_injectors_at_tcut = sorted(
        w for w, info in well_roles_at_tcut.items() if info["last_role"] == "injector"
    )

    return {
        "deck_path": str(deck_file),
        "t_cut": t_cut_d,
        "start_date": state["start_date"],
        "report_dates": all_dates,
        "date_to_report_step": date_to_report_step,
        "welspecs": sorted(state["welspecs"]),
        "all_producers": all_producers,
        "all_injectors": all_injectors,
        "dual_role_wells": dual_role_wells,
        "pre_tcut_open_producers": pre_open_producers,
        "post_tcut_open_producers": post_open_producers,
        "shared_producers": shared_producers,
        "post_only_producers": post_only_producers,
        "excluded_post_only_producers": post_only_producers,
        "zero_pre_tcut_producers": zero_pre_tcut_producers,
        "frozen_producers_at_tcut": frozen_producers_at_tcut,
        "frozen_injectors_at_tcut": frozen_injectors_at_tcut,
        "well_roles_at_tcut": well_roles_at_tcut,
        "wconhist_events": state["wconhist_events"],
        "wconprod_events": state["wconprod_events"],
        "wconinje_events": state["wconinje_events"],
        "wconinjh_events": state["wconinjh_events"],
        "welopen_events": state["welopen_events"],
        "restart_events": state["restart_events"],
        "parsed_files": state["parsed_files"],
        "missing_includes": state["missing_includes"],
    }


# ---------------------------------------------------------------------------
# Pre-T_cut Flowing Control Extraction (Shut-In Static BHP Guard)
# ---------------------------------------------------------------------------


def _normalize_summary_index(summary_df: pd.DataFrame) -> pd.DataFrame:
    df = summary_df.copy()
    if "DATE" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
        df = df.set_index(pd.to_datetime(df["DATE"], format="mixed"))
    else:
        df.index = pd.to_datetime(df.index, format="mixed")
    df = df.sort_index()
    return df


def qualify_pre_tcut_active_producers(
    candidate_wells: Sequence[str],
    summary_df: pd.DataFrame,
    t_cut: str | dt.date | pd.Timestamp,
    min_cum_oil_sm3: float = 1.0,
    min_flowing_rate_sm3d: float = FLOWING_OIL_RATE_THRESHOLD_SM3D,
) -> Tuple[List[str], List[str]]:
    """Qualify producers strictly with positive observed pre-``T_cut`` production.

    Mirrors Volve's ``15/9-F-5`` rule: a well with only a zero-rate ``OPEN`` placeholder
    before ``T_cut`` (like Norne ``D-3BH``) is moved to the excluded list.
    """
    df = _normalize_summary_index(summary_df)
    t_cut_ts = pd.Timestamp(_coerce_date(t_cut))
    pre_df = df.loc[df.index <= t_cut_ts]
    if pre_df.empty:
        return [], sorted(set(candidate_wells))

    qualified: List[str] = []
    excluded: List[str] = []
    for well in sorted(set(candidate_wells)):
        wopth = _get_well_series(pre_df, "WOPTH", well).dropna()
        wopt = _get_well_series(pre_df, "WOPT", well).dropna()
        woprh = _get_well_series(pre_df, "WOPRH", well).fillna(0.0)
        wopr = _get_well_series(pre_df, "WOPR", well).fillna(0.0)

        cum_obs = float(wopth.iloc[-1] - wopth.iloc[0]) if len(wopth) >= 2 else (float(wopth.max()) if not wopth.empty else 0.0)
        if cum_obs <= 0.0 and not wopt.empty:
            cum_obs = float(wopt.iloc[-1] - wopt.iloc[0]) if len(wopt) >= 2 else float(wopt.max())
        n_flow_obs = int((woprh > min_flowing_rate_sm3d).sum())
        n_flow_sim = int((wopr > min_flowing_rate_sm3d).sum())

        if cum_obs > min_cum_oil_sm3 or n_flow_obs > 0 or (len(wopth) == 0 and int((woprh != 0).sum()) == 0 and n_flow_sim > 0):
            qualified.append(well)
        else:
            excluded.append(well)
    return qualified, excluded


def prepend_tcut_anchor_row(
    restart_df: pd.DataFrame,
    base_df: pd.DataFrame,
    t_cut: str | dt.date | pd.Timestamp,
) -> pd.DataFrame:
    """Prepend the exact ``T_cut`` anchor row from ``base_df`` to a restart summary if missing."""
    r_df = _normalize_summary_index(restart_df)
    b_df = _normalize_summary_index(base_df)
    t_cut_ts = pd.Timestamp(_coerce_date(t_cut))

    if r_df.index.min() <= t_cut_ts:
        return r_df

    if t_cut_ts in b_df.index:
        anchor_row = b_df.loc[[t_cut_ts]].iloc[[-1]].copy()
    else:
        pre = b_df.loc[b_df.index <= t_cut_ts]
        if pre.empty:
            raise ValueError(f"base_df has no row at or before t_cut={t_cut_ts.date()} to anchor restart summary.")
        anchor_row = pre.iloc[[-1]].copy()
        anchor_row.index = pd.DatetimeIndex([t_cut_ts])

    # Align anchor columns cleanly to restart_df columns (filling missing cols with NaN)
    anchor_aligned = anchor_row.reindex(columns=r_df.columns)
    combined = pd.concat([anchor_aligned, r_df], axis=0)
    combined = combined.sort_index()
    if combined.index.has_duplicates:
        combined = combined.groupby(level=0, sort=True).last()
    return combined


def get_common_schedule_dates(
    base_df: pd.DataFrame,
    case_dfs: Sequence[pd.DataFrame],
    t_cut: str | dt.date | pd.Timestamp,
    schedule_dates: Optional[Sequence[str | dt.date | pd.Timestamp]] = None,
) -> List[pd.Timestamp]:
    """Return sorted exact schedule dates ``[T_cut, d1, d2, ...]`` shared across runs.

    Filters out non-midnight internal Newton solver substeps when ``schedule_dates``
    is not supplied so every case aligns onto identical report-step timestamps.
    """
    t_cut_ts = pd.Timestamp(_coerce_date(t_cut))
    if schedule_dates is not None:
        post = sorted({pd.Timestamp(_coerce_date(d)) for d in schedule_dates if pd.Timestamp(_coerce_date(d)) > t_cut_ts})
        return [t_cut_ts] + post

    b_df = _normalize_summary_index(base_df)
    common = {ts for ts in b_df.index if ts > t_cut_ts and ts == ts.normalize()}
    for cdf in case_dfs:
        c_df = _normalize_summary_index(cdf)
        c_set = {ts for ts in c_df.index if ts > t_cut_ts and ts == ts.normalize()}
        common &= c_set
    return [t_cut_ts] + sorted(common)


def classify_norne_well_regimes(
    obs_monthly_df: pd.DataFrame,
    eval_wells: Sequence[str],
    t_cut: str | dt.date | pd.Timestamp,
    continuous_min_months: int = 12,
) -> Dict[str, str]:
    """Classify evaluated producers into ``continuous`` vs. ``intermittent`` blind regimes."""
    t_cut_ts = pd.Timestamp(_coerce_date(t_cut))
    df = obs_monthly_df.copy()
    df["month_start"] = pd.to_datetime(df["month_start"], format="mixed")
    blind = df.loc[df["month_start"] >= t_cut_ts]
    regimes: Dict[str, str] = {}
    for w in eval_wells:
        g = blind.loc[blind["well"] == w]
        active_m = int((pd.to_numeric(g["liq_rate_obs"], errors="coerce").fillna(0.0) > FLOWING_OIL_RATE_THRESHOLD_SM3D).sum())
        regimes[w] = "continuous" if active_m >= continuous_min_months else "intermittent"
    return regimes


def _get_well_series(df: pd.DataFrame, prefix: str, well: str) -> pd.Series:
    col = f"{prefix}:{well}"
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=np.float64)


def extract_pre_tcut_flowing_controls(
    summary_df: pd.DataFrame,
    t_cut: str | dt.date | pd.Timestamp,
    producer_wells: Sequence[str],
    injector_wells: Sequence[str],
    schedule_info: Optional[Dict[str, Any]] = None,
    oil_rate_thresh: float = FLOWING_OIL_RATE_THRESHOLD_SM3D,
    lookback_days: int = FLOWING_LOOKBACK_DAYS,
    bhp_floor_frac: float = LRAT_BHP_FLOOR_FRAC,
    min_bhp_floor: float = MIN_BHP_FLOOR_BARA,
) -> pd.DataFrame:
    """Extract strictly pre-``T_cut`` active flowing controls for OPM restart decks.

    Constraints enforced:
    1. Strictly slices ``summary_df.index <= t_cut`` first (zero future peeking).
    2. For producers, computes the **median** ``WBHP`` and ``WLPR = WOPR + WWPR`` across
       active flowing steps (``WOPR > oil_rate_thresh`` and ``WBHP > 0``) within the trailing
       ``lookback_days`` window; falls back to the last active flowing step if none exist
       in that window. Shut-in static reservoir pressure readings are **never** used.
    3. Dual-role wells are frozen strictly according to ``schedule_info['well_roles_at_tcut']``
       so a well never appears in both producer and injector control tables.
    """
    df = _normalize_summary_index(summary_df)
    t_cut_ts = pd.Timestamp(_coerce_date(t_cut))
    pre_df = df.loc[df.index <= t_cut_ts]
    if pre_df.empty:
        raise ValueError(f"No summary rows found at or before t_cut={t_cut_ts.date()}.")

    win_start_ts = t_cut_ts - pd.Timedelta(days=int(lookback_days))
    roles_map: Dict[str, Dict[str, Any]] = (
        schedule_info.get("well_roles_at_tcut", {}) if schedule_info else {}
    )
    dual_set = set(schedule_info.get("dual_role_wells", [])) if schedule_info else set()

    # Enforce disjoint producer/injector assignment using causal pre-T_cut role
    ordered_producers: List[str] = []
    ordered_injectors: List[str] = []
    seen_role: Dict[str, str] = {}

    for w in producer_wells:
        w_role = roles_map.get(w, {}).get("last_role", "producer")
        if w_role == "injector":
            continue
        if w not in seen_role:
            ordered_producers.append(w)
            seen_role[w] = "producer"

    for w in injector_wells:
        w_role = roles_map.get(w, {}).get("last_role", "injector")
        if w_role == "producer":
            continue
        if w not in seen_role:
            ordered_injectors.append(w)
            seen_role[w] = "injector"

    rows: List[Dict[str, Any]] = []

    # ---- Producers ----
    for well in ordered_producers:
        wopr = _get_well_series(pre_df, "WOPR", well).fillna(0.0)
        wwpr = _get_well_series(pre_df, "WWPR", well).fillna(0.0)
        wlpr = wopr + wwpr
        wbhp = _get_well_series(pre_df, "WBHP", well)

        last_wopr = float(wopr.iloc[-1])
        last_wbhp = float(wbhp.iloc[-1]) if pd.notna(wbhp.iloc[-1]) else np.nan
        last_flowing_mask = (wopr > oil_rate_thresh) & wbhp.notna() & (wbhp > 0.0)
        win_mask = last_flowing_mask & (pre_df.index > win_start_ts) & (pre_df.index <= t_cut_ts)

        n_flow_60d = int(win_mask.sum())
        role_info = roles_map.get(well, {})
        status_at_tcut = str(role_info.get("last_status", "OPEN" if last_wopr > oil_rate_thresh else "SHUT")).upper()
        is_dual = bool(role_info.get("is_dual_role", well in dual_set))

        if n_flow_60d > 0:
            sel = win_mask
            source_flag = f"lookback_{lookback_days}d_median"
        elif bool(last_flowing_mask.any()):
            last_idx = pre_df.index[last_flowing_mask][-1]
            sel = pre_df.index == last_idx
            source_flag = "fallback_last_flowing"
        else:
            sel = None
            source_flag = "no_flowing_history"

        if sel is not None:
            frozen_wbhp = float(wbhp.loc[sel].median())
            frozen_wlpr = float(wlpr.loc[sel].median())
            frozen_wopr = float(wopr.loc[sel].median())
            last_flow_date = str(pre_df.index[last_flowing_mask][-1].date())
            min_floor_eff = (
                float(max(1.0, min(min_bhp_floor, frozen_wbhp)))
                if (np.isfinite(frozen_wbhp) and frozen_wbhp > 0.0)
                else float(min_bhp_floor)
            )
            bhp_floor = float(max(min_floor_eff, bhp_floor_frac * frozen_wbhp))
            shutin_guard = bool(last_wopr <= oil_rate_thresh)
            if (
                n_flow_60d == 0
                and source_flag == "fallback_last_flowing"
                and shutin_guard
                and last_wopr <= 0.0
            ):
                status_at_tcut = "SHUT"
        else:
            frozen_wbhp = np.nan
            frozen_wlpr = 0.0
            frozen_wopr = 0.0
            last_flow_date = ""
            bhp_floor = float(min_bhp_floor)
            shutin_guard = False

        rows.append(
            {
                "well": well,
                "frozen_role": "producer",
                "is_dual_role": is_dual,
                "status_at_tcut": status_at_tcut,
                "inj_fluid": "",
                "frozen_wbhp_bara": frozen_wbhp,
                "lrat_bhp_floor_bara": bhp_floor,
                "frozen_wlpr_sm3d": frozen_wlpr,
                "frozen_wopr_sm3d": frozen_wopr,
                "frozen_inj_rate_sm3d": np.nan,
                "frozen_inj_bhp_limit_bara": np.nan,
                "last_step_wopr_sm3d": last_wopr,
                "last_step_wbhp_bara": last_wbhp,
                "n_flowing_60d": n_flow_60d,
                "last_flowing_date": last_flow_date,
                "shutin_guard_triggered": shutin_guard,
                "source_flag": source_flag,
            }
        )

    # ---- Injectors ----
    for well in ordered_injectors:
        wwir = _get_well_series(pre_df, "WWIR", well).fillna(0.0)
        wgir = _get_well_series(pre_df, "WGIR", well).fillna(0.0)
        wbhp = _get_well_series(pre_df, "WBHP", well)
        role_info = roles_map.get(well, {})
        fluid = str(role_info.get("last_fluid") or "").upper()
        if fluid not in ("WATER", "GAS"):
            fluid = "GAS" if float(wgir.max()) > float(wwir.max()) else "WATER"
        inj_rate = wgir if fluid == "GAS" else wwir

        flow_mask = (inj_rate > 1.0)
        win_mask = flow_mask & (pre_df.index > win_start_ts) & (pre_df.index <= t_cut_ts)
        n_flow_60d = int(win_mask.sum())
        status_at_tcut = str(role_info.get("last_status", "OPEN" if float(inj_rate.iloc[-1]) > 1.0 else "SHUT")).upper()
        is_dual = bool(role_info.get("is_dual_role", well in dual_set))

        if n_flow_60d > 0:
            sel = win_mask
            frozen_inj_rate = float(inj_rate.loc[sel].median())
            valid_bhp = wbhp.loc[sel].dropna()
            valid_bhp = valid_bhp[valid_bhp > 0.0]
            frozen_wbhp = float(valid_bhp.median()) if not valid_bhp.empty else np.nan
            last_flow_date = str(pre_df.index[flow_mask][-1].date())
            source_flag = f"lookback_{lookback_days}d_median"
        elif bool(flow_mask.any()):
            last_idx = pre_df.index[flow_mask][-1]
            frozen_inj_rate = float(inj_rate.loc[last_idx])
            v_bhp = float(wbhp.loc[last_idx]) if pd.notna(wbhp.loc[last_idx]) else np.nan
            frozen_wbhp = v_bhp if (np.isfinite(v_bhp) and v_bhp > 0.0) else np.nan
            last_flow_date = str(last_idx.date())
            source_flag = "fallback_last_flowing"
        elif role_info.get("last_wconinje_rate") is not None:
            frozen_inj_rate = float(role_info["last_wconinje_rate"])
            frozen_wbhp = np.nan
            last_flow_date = str(role_info.get("last_role_date") or "")
            source_flag = "schedule_wconinje_fallback"
        else:
            frozen_inj_rate = 0.0
            frozen_wbhp = np.nan
            last_flow_date = ""
            source_flag = "no_injection_history"

        sched_bhp = role_info.get("last_wconinje_bhp")
        if sched_bhp is not None and float(sched_bhp) > 0.0:
            bhp_lim = float(sched_bhp)
        elif np.isfinite(frozen_wbhp) and frozen_wbhp > 0.0:
            bhp_lim = float(max(frozen_wbhp * 1.15, frozen_wbhp + 25.0))
        else:
            bhp_lim = 400.0

        last_inj_val = float(inj_rate.iloc[-1])
        last_wbhp_val = float(wbhp.iloc[-1]) if pd.notna(wbhp.iloc[-1]) else np.nan
        shutin_guard = bool(last_inj_val <= 1.0 and frozen_inj_rate > 1.0)

        rows.append(
            {
                "well": well,
                "frozen_role": "injector",
                "is_dual_role": is_dual,
                "status_at_tcut": status_at_tcut,
                "inj_fluid": fluid,
                "frozen_wbhp_bara": frozen_wbhp,
                "lrat_bhp_floor_bara": np.nan,
                "frozen_wlpr_sm3d": np.nan,
                "frozen_wopr_sm3d": np.nan,
                "frozen_inj_rate_sm3d": frozen_inj_rate,
                "frozen_inj_bhp_limit_bara": bhp_lim,
                "last_step_wopr_sm3d": last_inj_val,
                "last_step_wbhp_bara": last_wbhp_val,
                "n_flowing_60d": n_flow_60d,
                "last_flowing_date": last_flow_date,
                "shutin_guard_triggered": shutin_guard,
                "source_flag": source_flag,
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Deck Generation & Strict Zero-Leakage Verifier
# ---------------------------------------------------------------------------


def _format_wconinje_record(
    well: str,
    fluid: str,
    status: str,
    mode: str = "RATE",
    rate: Optional[float] = None,
    resv: Optional[float] = None,
    bhp: Optional[float] = None,
) -> str:
    rate_tok = f"{rate:.2f}" if (rate is not None and np.isfinite(rate)) else "1*"
    resv_tok = f"{resv:.2f}" if (resv is not None and np.isfinite(resv)) else "1*"
    bhp_tok = f"{bhp:.2f}" if (bhp is not None and np.isfinite(bhp)) else "1*"
    return f"  '{well}' '{fluid}' '{status}' '{mode}' {rate_tok} {resv_tok} {bhp_tok} 1* 0 /"


def _split_deck_sections(deck_text: str) -> List[Tuple[str, List[str]]]:
    """Split an Eclipse ``.DATA`` text into ordered ``(section_name, lines)`` tuples."""
    sections: List[Tuple[str, List[str]]] = []
    cur_name = "PREAMBLE"
    cur_lines: List[str] = []
    for line in deck_text.splitlines():
        stripped = strip_eclipse_comment(line).strip()
        first = stripped.split(None, 1)[0].upper().rstrip("/") if stripped else ""
        if first in _SECTIONS and len(stripped.split()) == 1:
            sections.append((cur_name, cur_lines))
            cur_name = first
            cur_lines = [line]
        else:
            cur_lines.append(line)
    sections.append((cur_name, cur_lines))
    return sections


def _rewrite_include_lines_abs(
    lines: Sequence[str],
    source_dir: Path,
    deck_root: Path,
    path_aliases: Dict[str, str],
) -> List[str]:
    """Rewrite ``INCLUDE`` targets in non-``SCHEDULE`` sections to resolved absolute paths."""
    out: List[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = strip_eclipse_comment(line).strip()
        parts = stripped.split(None, 1) if stripped else []
        kw = parts[0].upper().rstrip("/") if parts else ""
        if kw == "INCLUDE":
            inline_rest = parts[1] if len(parts) > 1 else ""
            rec, next_i = read_single_record(lines, i + 1, inline_rest=inline_rest, allow_unquoted_path=True)
            toks = tokenize_record(rec) if rec else []
            raw_inc = str(toks[0]).strip() if toks and toks[0] is not None else ""
            resolved = resolve_include_path(raw_inc, source_dir / "__dummy__.DATA", deck_root, path_aliases)
            if resolved is not None and resolved.is_file():
                out.append("INCLUDE")
                out.append(f"  '{resolved.as_posix()}' /")
            else:
                out.extend(lines[i:next_i])
            i = next_i
        else:
            out.append(line)
            i += 1
    return out


def _ensure_summary_vectors_lines(summary_lines: Sequence[str]) -> List[str]:
    """Append required well/field summary vectors so history & blind runs share identical columns."""
    existing_upper = {
        strip_eclipse_comment(ln).strip().split(None, 1)[0].upper().rstrip("/")
        for ln in summary_lines
        if strip_eclipse_comment(ln).strip()
    }
    add_block: List[str] = []
    for vec in REQUIRED_SUMMARY_VECTORS:
        if vec not in existing_upper:
            add_block.append(vec)
            if vec.startswith("W"):
                add_block.append("/")
    if not add_block:
        return list(summary_lines)
    return list(summary_lines) + ["", "-- Required summary vectors"] + add_block + [""]


def _build_pre_tcut_schedule_lines(
    source_file: Path,
    deck_root: Path,
    path_aliases: Dict[str, str],
    t_cut_d: dt.date,
    inject_rptrst_from_date: Optional[dt.date] = None,
    truncate_at_tcut: bool = False,
) -> Tuple[List[str], bool]:
    """Flatten schedule ``INCLUDE``s cleanly, optionally injecting ``RPTRST`` or truncating at ``T_cut``."""
    out_lines: List[str] = []
    state: Dict[str, Any] = {
        "current_date": None,
        "rptrst_injected": False,
        "stopped": False,
    }

    # Walk only from SCHEDULE section lines if passing a full .DATA file
    full_lines = source_file.read_text(encoding="utf-8", errors="replace").splitlines()
    tmp_sched_lines: List[str] = []
    in_sched = False
    for ln in full_lines:
        stripped = strip_eclipse_comment(ln).strip()
        first = stripped.split(None, 1)[0].upper().rstrip("/") if stripped else ""
        if first == "SCHEDULE" and len(stripped.split()) == 1:
            in_sched = True
            continue
        if in_sched:
            if first == "END" and len(stripped.split()) == 1:
                break
            tmp_sched_lines.append(ln)

    # Parse tmp_sched_lines recursively using an inner helper
    def _walk_lines(lines: Sequence[str], cur_file: Path, depth: int = 0) -> None:
        if depth > 10 or state["stopped"]:
            return
        i = 0
        n = len(lines)
        while i < n and not state["stopped"]:
            raw_line = lines[i]
            clean = strip_eclipse_comment(raw_line).strip()
            if not clean:
                out_lines.append(raw_line)
                i += 1
                continue
            parts = clean.split(None, 1)
            kw = parts[0].upper().rstrip("/")
            inline_rest = parts[1] if len(parts) > 1 else ""
            if kw == "END":
                i += 1
                continue
            if kw == "INCLUDE":
                rec, next_i = read_single_record(lines, i + 1, inline_rest=inline_rest, allow_unquoted_path=True)
                toks = tokenize_record(rec) if rec else []
                raw_inc = str(toks[0]).strip() if toks and toks[0] is not None else ""
                resolved = resolve_include_path(raw_inc, cur_file, deck_root, path_aliases)
                if resolved is not None and resolved.is_file():
                    sub_lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
                    _walk_lines(sub_lines, resolved, depth=depth + 1)
                else:
                    out_lines.extend(lines[i:next_i])
                i = next_i
                continue
            if kw == "DATES":
                gen = iter_records(lines, i + 1)
                date_recs: List[Tuple[str, Optional[dt.date]]] = []
                try:
                    while True:
                        rec = next(gen)
                        date_recs.append((rec, parse_eclipse_date(tokenize_record(rec))))
                except StopIteration as stop:
                    next_i = stop.value

                kept_before: List[str] = []
                for rec_txt, d in date_recs:
                    if d is None:
                        continue
                    if (
                        inject_rptrst_from_date is not None
                        and not state["rptrst_injected"]
                        and d >= inject_rptrst_from_date
                    ):
                        if kept_before:
                            out_lines.append("DATES")
                            out_lines.extend([f"  {r} /" for r in kept_before])
                            out_lines.append("/")
                            kept_before = []
                        out_lines.extend(["", "RPTRST", "  BASIC=2 /", ""])
                        state["rptrst_injected"] = True
                    if truncate_at_tcut and d >= t_cut_d:
                        if d == t_cut_d:
                            kept_before.append(rec_txt)
                            state["current_date"] = d
                        if kept_before:
                            out_lines.append("DATES")
                            out_lines.extend([f"  {r} /" for r in kept_before])
                            out_lines.append("/")
                        state["stopped"] = True
                        return
                    kept_before.append(rec_txt)
                    state["current_date"] = d
                if kept_before:
                    out_lines.append("DATES")
                    out_lines.extend([f"  {r} /" for r in kept_before])
                    out_lines.append("/")
                i = next_i
                continue

            out_lines.append(raw_line)
            i += 1

    _walk_lines(tmp_sched_lines, source_file, depth=0)
    return out_lines, bool(state["rptrst_injected"])


def _extract_path_aliases_from_deck(deck_file: Path) -> Dict[str, str]:
    aliases: Dict[str, str] = {}
    lines = deck_file.read_text(encoding="utf-8", errors="replace").splitlines()
    i = 0
    n = len(lines)
    while i < n:
        clean = strip_eclipse_comment(lines[i]).strip()
        i += 1
        if not clean:
            continue
        kw = clean.split(None, 1)[0].upper().rstrip("/")
        if kw == "PATHS":
            gen = iter_records(lines, i)
            try:
                while True:
                    toks = tokenize_record(next(gen))
                    if len(toks) >= 2 and toks[0] and toks[1]:
                        aliases[str(toks[0]).upper()] = str(toks[1]).strip()
            except StopIteration as stop:
                i = stop.value
    return aliases


def build_norne_base_deck_with_rptrst(
    base_deck_path: Path | str,
    output_deck_path: Path | str,
    rptrst_from_date: str | dt.date = NORNE_DEFAULT_TCUT,
) -> Path:
    """Build Case 0 (``norne_history_ref``) with guaranteed ``RPTRST BASIC=2`` from ``T_cut`` onward."""
    base_file = Path(base_deck_path).resolve()
    out_file = Path(output_deck_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    deck_root = base_file.parent
    rptrst_d = _coerce_date(rptrst_from_date)
    aliases = _extract_path_aliases_from_deck(base_file)

    sections = _split_deck_sections(base_file.read_text(encoding="utf-8", errors="replace"))
    out_lines: List[str] = []
    for sec_name, sec_lines in sections:
        if sec_name == "SCHEDULE":
            sched_lines, _ = _build_pre_tcut_schedule_lines(
                base_file,
                deck_root,
                aliases,
                t_cut_d=rptrst_d,
                inject_rptrst_from_date=rptrst_d,
                truncate_at_tcut=False,
            )
            out_lines.append("SCHEDULE")
            out_lines.extend(sched_lines)
        elif sec_name == "SUMMARY":
            rewritten = _rewrite_include_lines_abs(sec_lines, deck_root, deck_root, aliases)
            out_lines.extend(_ensure_summary_vectors_lines(rewritten))
        elif sec_name == "END":
            out_lines.append("END")
        else:
            out_lines.extend(_rewrite_include_lines_abs(sec_lines, deck_root, deck_root, aliases))

    if not any(strip_eclipse_comment(ln).strip().upper() == "END" for ln in out_lines[-5:]):
        out_lines.append("END")
    out_file.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return out_file


def _build_wconprod_block(
    producers_df: pd.DataFrame,
    case_mode: str,
) -> List[str]:
    if producers_df.empty:
        return []
    lines = ["WCONPROD"]
    for _, row in producers_df.sort_values("well").iterrows():
        well = str(row["well"])
        status = str(row["status_at_tcut"]).upper()
        wbhp = float(row["frozen_wbhp_bara"]) if pd.notna(row["frozen_wbhp_bara"]) else np.nan
        wlpr = float(row["frozen_wlpr_sm3d"]) if pd.notna(row["frozen_wlpr_sm3d"]) else 0.0
        safe_bhp = wbhp if (np.isfinite(wbhp) and wbhp > 0.0) else MIN_BHP_FLOOR_BARA
        min_floor_eff = (
            max(1.0, min(MIN_BHP_FLOOR_BARA, wbhp))
            if (np.isfinite(wbhp) and wbhp > 0.0)
            else MIN_BHP_FLOOR_BARA
        )
        if pd.notna(row["lrat_bhp_floor_bara"]):
            raw_floor = float(row["lrat_bhp_floor_bara"])
            if np.isfinite(wbhp) and wbhp > 0.0 and wbhp < MIN_BHP_FLOOR_BARA:
                bhp_floor = min(raw_floor, min_floor_eff) if raw_floor > wbhp else max(min_floor_eff, raw_floor)
            else:
                bhp_floor = max(min_floor_eff, raw_floor)
        else:
            bhp_floor = (
                max(min_floor_eff, LRAT_BHP_FLOOR_FRAC * wbhp)
                if (np.isfinite(wbhp) and wbhp > 0.0)
                else MIN_BHP_FLOOR_BARA
            )

        if status != "OPEN" or not np.isfinite(wbhp) or wbhp <= 0.0:
            lines.append(f"  '{well}' 'SHUT' 'BHP' 5* {safe_bhp:.2f} 1* 0 /")
        elif case_mode == "lrat_frozen_inj":
            target_lrat = max(0.0, wlpr)
            lines.append(f"  '{well}' 'OPEN' 'LRAT' 3* {target_lrat:.2f} 1* {bhp_floor:.2f} 1* 0 /")
        else:
            lines.append(f"  '{well}' 'OPEN' 'BHP' 5* {wbhp:.2f} 1* 0 /")
    lines.append("/")
    return lines


def _build_wconinje_block(injectors_df: pd.DataFrame) -> List[str]:
    if injectors_df.empty:
        return []
    lines = ["WCONINJE"]
    for _, row in injectors_df.sort_values("well").iterrows():
        well = str(row["well"])
        fluid = str(row["inj_fluid"] or "WATER").upper()
        if fluid not in ("WATER", "GAS", "OIL"):
            fluid = "WATER"
        status = str(row["status_at_tcut"]).upper()
        rate = float(row["frozen_inj_rate_sm3d"]) if pd.notna(row["frozen_inj_rate_sm3d"]) else 0.0
        bhp_lim = float(row["frozen_inj_bhp_limit_bara"]) if pd.notna(row["frozen_inj_bhp_limit_bara"]) else 400.0
        if status == "OPEN" and rate > 0.0:
            lines.append(_format_wconinje_record(well, fluid, "OPEN", "RATE", rate=rate, resv=None, bhp=bhp_lim))
        else:
            lines.append(_format_wconinje_record(well, fluid, "SHUT", "RATE", rate=0.0, resv=None, bhp=bhp_lim))
    lines.append("/")
    return lines


def build_norne_restart_deck(
    base_deck_path: Path | str,
    output_deck_path: Path | str,
    restart_case_name: str,
    restart_step: int,
    t_cut: str | dt.date,
    frozen_controls_df: pd.DataFrame,
    case_mode: str,
    end_date: Optional[str | dt.date] = None,
    schedule_info: Optional[Dict[str, Any]] = None,
    pre_tcut_inc_name: Optional[str] = None,
) -> Path:
    """Build a zero-leakage OPM Flow ``RESTART`` deck for Cases 1, 2, or 3.

    - ``bhp_frozen_inj`` (Case 1): producers switched to ``WCONPROD`` frozen ``BHP``;
      injectors frozen at pre-``T_cut`` ``WCONINJE``; zero post-``T_cut`` schedule edits.
    - ``lrat_frozen_inj`` (Case 2): producers switched to ``WCONPROD`` frozen ``LRAT``
      with ``BHP`` floor ``max(50 bara, 0.90 * pre_tcut_wbhp)``; injectors frozen.
    - ``oracle_inj_bhp`` (Case 3): producers frozen ``BHP``; realized post-``T_cut``
      ``WCONINJE`` schedule kept ONLY for wells frozen in the injector role.
    """
    if case_mode not in VALID_CASE_MODES:
        raise ValueError(f"Invalid case_mode={case_mode!r}. Expected one of {VALID_CASE_MODES}.")
    base_file = Path(base_deck_path).resolve()
    out_file = Path(output_deck_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    deck_root = base_file.parent
    t_cut_d = _coerce_date(t_cut)
    aliases = _extract_path_aliases_from_deck(base_file)
    sched = schedule_info or parse_norne_schedule_dates_and_wells(base_file, t_cut=t_cut_d)
    end_d = _coerce_date(end_date) if end_date is not None else max(sched["report_dates"])

    # Companion pre-T_cut include (strictly <= t_cut, zero post-T_cut content)
    pre_sched_lines, _ = _build_pre_tcut_schedule_lines(
        base_file,
        deck_root,
        aliases,
        t_cut_d=t_cut_d,
        inject_rptrst_from_date=None,
        truncate_at_tcut=True,
    )
    inc_filename = pre_tcut_inc_name or f"{out_file.stem}_pre_tcut.inc"
    inc_path = out_file.parent / inc_filename
    inc_path.write_text("\n".join(pre_sched_lines) + "\n", encoding="utf-8")

    # Separate frozen producers & injectors cleanly
    producers_df = frozen_controls_df[frozen_controls_df["frozen_role"] == "producer"].copy()
    injectors_df = frozen_controls_df[frozen_controls_df["frozen_role"] == "injector"].copy()
    frozen_inj_set = set(injectors_df["well"].astype(str).tolist())

    # Assemble forecast block strictly AFTER POST_TCUT_FORECAST_MARKER
    post_dates = sorted(d for d in sched["report_dates"] if t_cut_d < d <= end_d)
    if not post_dates:
        raise ValueError(f"No post-T_cut report dates found in ({t_cut_d}, {end_d}].")

    inj_by_date: Dict[dt.date, List[Dict[str, Any]]] = collections.defaultdict(list)
    if case_mode == "oracle_inj_bhp":
        for ev in sched.get("wconinje_events", []):
            ev_d = ev.get("date")
            if ev_d is not None and t_cut_d <= ev_d <= end_d and ev["well"] in frozen_inj_set:
                inj_by_date[ev_d].append(ev)

    forecast_lines: List[str] = [
        POST_TCUT_FORECAST_MARKER,
        "RPTRST",
        "  BASIC=0 /",
        "",
    ]
    forecast_lines.extend(_build_wconprod_block(producers_df, case_mode=case_mode))
    forecast_lines.append("")
    forecast_lines.extend(_build_wconinje_block(injectors_df))
    forecast_lines.append("")

    if case_mode == "oracle_inj_bhp":
        step1_evs = inj_by_date.get(t_cut_d, [])
        if step1_evs:
            forecast_lines.append("WCONINJE")
            for ev in step1_evs:
                forecast_lines.append(ev["raw_record"])
            forecast_lines.append("/")
            forecast_lines.append("")
        for d in post_dates:
            forecast_lines.append("DATES")
            forecast_lines.append(f"  {format_eclipse_date(d)}")
            forecast_lines.append("/")
            evs = inj_by_date.get(d, [])
            if evs:
                forecast_lines.append("WCONINJE")
                for ev in evs:
                    forecast_lines.append(ev["raw_record"])
                forecast_lines.append("/")
    else:
        forecast_lines.append("DATES")
        for d in post_dates:
            forecast_lines.append(f"  {format_eclipse_date(d)}")
        forecast_lines.append("/")

    sections = _split_deck_sections(base_file.read_text(encoding="utf-8", errors="replace"))
    out_lines: List[str] = []
    for sec_name, sec_lines in sections:
        if sec_name == "SOLUTION":
            out_lines.extend(
                [
                    "SOLUTION",
                    "RESTART",
                    f"  '{restart_case_name}' {int(restart_step)} /",
                    "",
                ]
            )
        elif sec_name == "SCHEDULE":
            out_lines.extend(
                [
                    "SCHEDULE",
                    "SKIPREST",
                    "",
                    "INCLUDE",
                    f"  '{inc_filename}' /",
                    "",
                ]
            )
            out_lines.extend(forecast_lines)
            out_lines.append("")
        elif sec_name == "SUMMARY":
            rewritten = _rewrite_include_lines_abs(sec_lines, deck_root, deck_root, aliases)
            out_lines.extend(_ensure_summary_vectors_lines(rewritten))
        elif sec_name == "END":
            out_lines.append("END")
        else:
            out_lines.extend(_rewrite_include_lines_abs(sec_lines, deck_root, deck_root, aliases))

    if not any(strip_eclipse_comment(ln).strip().upper() == "END" for ln in out_lines[-5:]):
        out_lines.append("END")
    out_file.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    # Fail-fast zero-leakage assertion on every generated deck
    verify_deck_zero_leakage(out_file, case_mode=case_mode, frozen_controls_df=frozen_controls_df, t_cut=t_cut_d)
    return out_file


def _audit_pre_tcut_include(
    inc_path: Path,
    t_cut_d: Optional[dt.date],
    first_post_date: Optional[dt.date],
) -> None:
    """Audit a pre-T_cut SCHEDULE INCLUDE file for Eclipse T_cut boundary leakage."""
    if not inc_path.is_file():
        raise ValueError(f"Referenced pre-T_cut INCLUDE file not found: {inc_path}")

    trailing_forbidden = set(FORBIDDEN_POST_TCUT_KEYWORDS) | {"WCONPROD", "WCONINJE"}
    lines = inc_path.read_text(encoding="utf-8", errors="replace").splitlines()
    i = 0
    n = len(lines)
    reached_tcut = False
    seen_any_date = False
    trailing_kws_after_last_date: List[str] = []

    while i < n:
        clean = strip_eclipse_comment(lines[i]).strip()
        i += 1
        if not clean:
            continue
        parts = clean.split(None, 1)
        kw = parts[0].upper().rstrip("/")
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", kw):
            continue
        if kw == "END":
            continue
        if reached_tcut:
            raise ValueError(
                f"Post-T_cut keyword '{kw}' found after DATES T_cut ({t_cut_d}) in {inc_path}."
            )
        if kw == "DATES":
            seen_any_date = True
            trailing_kws_after_last_date = []
            gen = iter_records(lines, i)
            try:
                while True:
                    rec = next(gen)
                    d = parse_eclipse_date(tokenize_record(rec))
                    if d is None:
                        continue
                    if t_cut_d is not None:
                        if d > t_cut_d:
                            raise ValueError(
                                f"Post-T_cut date {d} (> {t_cut_d}) found in pre-T_cut include {inc_path}."
                            )
                        if d == t_cut_d:
                            reached_tcut = True
                    elif first_post_date is not None and d >= first_post_date:
                        raise ValueError(
                            f"Post-T_cut date {d} (>= {first_post_date}) found in pre-T_cut include {inc_path}."
                        )
            except StopIteration as stop:
                i = stop.value
            continue
        if seen_any_date and kw in trailing_forbidden:
            trailing_kws_after_last_date.append(kw)

    if t_cut_d is None and seen_any_date and trailing_kws_after_last_date:
        raise ValueError(
            f"Control/well keywords {trailing_kws_after_last_date} found after final DATES block "
            f"in pre-T_cut include {inc_path}."
        )


def verify_deck_zero_leakage(
    deck_path: Path | str,
    case_mode: str,
    frozen_controls_df: pd.DataFrame,
    t_cut: Optional[str | dt.date] = None,
) -> Dict[str, Any]:
    """Audit a generated restart deck AND its pre-T_cut INCLUDE files for zero leakage & role integrity."""
    deck_file = Path(deck_path).resolve()
    t_cut_d = _coerce_date(t_cut) if t_cut is not None else None
    text = deck_file.read_text(encoding="utf-8", errors="replace")
    if POST_TCUT_FORECAST_MARKER not in text:
        raise ValueError(f"Missing {POST_TCUT_FORECAST_MARKER!r} in {deck_path}.")

    # Structural RESTART / SKIPREST checks
    sections = dict(_split_deck_sections(text))
    sol_text = "\n".join(sections.get("SOLUTION", [])).upper()
    sched_text = "\n".join(sections.get("SCHEDULE", [])).upper()
    if "RESTART" not in sol_text:
        raise ValueError(f"SOLUTION section missing RESTART keyword in {deck_path}.")
    if "SKIPREST" not in sched_text:
        raise ValueError(f"SCHEDULE section missing SKIPREST keyword in {deck_path}.")

    post_text = text.split(POST_TCUT_FORECAST_MARKER, 1)[1]
    post_lines = post_text.splitlines()
    seen_dates = False
    first_post_date: Optional[dt.date] = None
    wconprod_wells: set[str] = set()
    wconinje_wells: set[str] = set()
    post_dates_wconinje_count = 0
    forbidden_hits: List[str] = []

    i = 0
    n = len(post_lines)
    while i < n:
        clean = strip_eclipse_comment(post_lines[i]).strip()
        i += 1
        if not clean:
            continue
        kw = clean.split(None, 1)[0].upper().rstrip("/")
        if kw in FORBIDDEN_POST_TCUT_KEYWORDS:
            forbidden_hits.append(kw)
            continue
        if kw == "DATES":
            seen_dates = True
            gen = iter_records(post_lines, i)
            try:
                while True:
                    rec = next(gen)
                    d = parse_eclipse_date(tokenize_record(rec))
                    if d is not None and (first_post_date is None or d < first_post_date):
                        first_post_date = d
            except StopIteration as stop:
                i = stop.value
            continue
        if kw == "WCONPROD":
            gen = iter_records(post_lines, i)
            try:
                while True:
                    toks = tokenize_record(next(gen))
                    if toks and toks[0]:
                        wconprod_wells.add(str(toks[0]))
            except StopIteration as stop:
                i = stop.value
            continue
        if kw == "WCONINJE":
            if seen_dates:
                post_dates_wconinje_count += 1
            gen = iter_records(post_lines, i)
            try:
                while True:
                    toks = tokenize_record(next(gen))
                    if toks and toks[0]:
                        wconinje_wells.add(str(toks[0]))
            except StopIteration as stop:
                i = stop.value
            continue

    if forbidden_hits:
        raise ValueError(f"Forbidden post-T_cut keywords {forbidden_hits} found in {deck_path}.")
    if case_mode in ("bhp_frozen_inj", "lrat_frozen_inj") and post_dates_wconinje_count > 0:
        raise ValueError(
            f"Strict zero-leakage case '{case_mode}' has {post_dates_wconinje_count} "
            f"WCONINJE edits after post-T_cut DATES in {deck_path}."
        )
    overlap = sorted(wconprod_wells & wconinje_wells)
    if overlap:
        raise ValueError(f"Wells appear in both WCONPROD and WCONINJE post-T_cut: {overlap}.")

    # Dual-role integrity against frozen_controls_df
    expected_prod = set(frozen_controls_df.loc[frozen_controls_df["frozen_role"] == "producer", "well"].astype(str))
    expected_inj = set(frozen_controls_df.loc[frozen_controls_df["frozen_role"] == "injector", "well"].astype(str))
    bad_prod = sorted(wconprod_wells - expected_prod)
    bad_inj = sorted(wconinje_wells - expected_inj)
    if bad_prod or bad_inj:
        raise ValueError(
            f"Role violation in {deck_path}: unexpected WCONPROD={bad_prod}, unexpected WCONINJE={bad_inj}."
        )

    # Audit every INCLUDE referenced in SCHEDULE before POST_TCUT_FORECAST_MARKER
    pre_sched_text = "\n".join(sections.get("SCHEDULE", []))
    pre_sched_lines = pre_sched_text.split(POST_TCUT_FORECAST_MARKER, 1)[0].splitlines()
    audited_includes: List[str] = []
    pi = 0
    pn = len(pre_sched_lines)
    while pi < pn:
        clean = strip_eclipse_comment(pre_sched_lines[pi]).strip()
        pi += 1
        if not clean:
            continue
        parts = clean.split(None, 1)
        kw = parts[0].upper().rstrip("/")
        if kw == "INCLUDE":
            inline_rest = parts[1] if len(parts) > 1 else ""
            rec, pi = read_single_record(pre_sched_lines, pi, inline_rest=inline_rest, allow_unquoted_path=True)
            toks = tokenize_record(rec) if rec else []
            raw_inc = str(toks[0]).strip().strip("'") if toks and toks[0] is not None else ""
            if raw_inc:
                inc_p = Path(raw_inc)
                resolved_inc = inc_p if inc_p.is_absolute() else (deck_file.parent / raw_inc)
                _audit_pre_tcut_include(resolved_inc, t_cut_d=t_cut_d, first_post_date=first_post_date)
                audited_includes.append(str(resolved_inc))

    return {
        "deck_path": str(deck_path),
        "case_mode": case_mode,
        "wconprod_wells": sorted(wconprod_wells),
        "wconinje_wells": sorted(wconinje_wells),
        "post_dates_wconinje_count": post_dates_wconinje_count,
        "forbidden_hits": forbidden_hits,
        "audited_pre_tcut_includes": audited_includes,
        "verified": True,
    }


# ---------------------------------------------------------------------------
# Volume-Weighted Monthly & Native-Step Aggregation
# ---------------------------------------------------------------------------


def _cumulative_from_vector_or_trapezoid(
    t_days: np.ndarray,
    df: pd.DataFrame,
    cum_col: str,
    rate_col: str,
) -> Tuple[np.ndarray, str]:
    """Return cumulative array aligned to ``t_days`` via exact vector or trapezoidal fallback."""
    if cum_col in df.columns:
        vals = pd.to_numeric(df[cum_col], errors="coerce").ffill().fillna(0.0).to_numpy(dtype=np.float64)
        return vals, "cumulative_vector"
    if rate_col in df.columns:
        r = pd.to_numeric(df[rate_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        r = np.clip(r, 0.0, None)
        dt_arr = np.diff(t_days)
        cum = np.zeros(len(t_days), dtype=np.float64)
        if len(dt_arr) > 0:
            cum[1:] = np.cumsum(0.5 * (r[:-1] + r[1:]) * dt_arr)
        return cum, "trapezoid_fallback"
    return np.zeros(len(t_days), dtype=np.float64), "missing_zero"


def aggregate_summary_to_monthly(
    summary_df: pd.DataFrame,
    wells: Sequence[str],
    include_history: bool = True,
    anchor_df: Optional[pd.DataFrame] = None,
    t_cut: Optional[str | dt.date | pd.Timestamp] = None,
) -> pd.DataFrame:
    """Compute exact **volume-weighted** monthly rates from irregular summary report steps.

    Uses piecewise-linear interpolation of cumulative vectors (``WOPT``/``WWPT``/``WOPTH``/``WWPTH``/
    ``WWIT``/``WGIT``) onto calendar month boundaries so ``sum(rate * days_in_month)`` equals
    ``C(t_end) - C(t_start)`` to floating-point precision. Falls back to trapezoidal rate
    integration when a cumulative vector is absent.

    When ``anchor_df`` and ``t_cut`` are provided, prepends the exact ``T_cut`` cumulative
    anchor row before aggregation so restart summaries preserve month-1 volume and date alignment.
    Sets ``wc_sim`` / ``wc_obs`` to ``NaN`` (never ``0.0``) when liquid rate is zero.
    """
    df = _normalize_summary_index(summary_df)
    if anchor_df is not None and t_cut is not None:
        df = prepend_tcut_anchor_row(df, anchor_df, t_cut)
    if len(df) < 2:
        raise ValueError("summary_df must contain at least 2 timestamps for monthly aggregation.")
    # Deduplicate identical timestamps keeping last value
    if df.index.has_duplicates:
        df = df.groupby(level=0, sort=True).last()

    t_start = df.index[0]
    t_end = df.index[-1]
    t_days = (df.index - t_start).total_seconds().to_numpy(dtype=np.float64) / 86400.0

    # Calendar month boundaries strictly covering [t_start, t_end]
    first_next_month = (t_start.to_period("M") + 1).to_timestamp()
    inner_bounds = pd.date_range(start=first_next_month, end=t_end, freq="MS")
    boundaries = [t_start] + [b for b in inner_bounds if t_start < b < t_end] + [t_end]
    b_days = np.array([(b - t_start).total_seconds() / 86400.0 for b in boundaries], dtype=np.float64)

    rows: List[Dict[str, Any]] = []
    for well in wells:
        c_o_sim, m_o_sim = _cumulative_from_vector_or_trapezoid(t_days, df, f"WOPT:{well}", f"WOPR:{well}")
        c_w_sim, m_w_sim = _cumulative_from_vector_or_trapezoid(t_days, df, f"WWPT:{well}", f"WWPR:{well}")
        c_wi_sim, _ = _cumulative_from_vector_or_trapezoid(t_days, df, f"WWIT:{well}", f"WWIR:{well}")
        c_gi_sim, _ = _cumulative_from_vector_or_trapezoid(t_days, df, f"WGIT:{well}", f"WGIR:{well}")

        o_b = np.interp(b_days, t_days, c_o_sim)
        w_b = np.interp(b_days, t_days, c_w_sim)
        wi_b = np.interp(b_days, t_days, c_wi_sim)
        gi_b = np.interp(b_days, t_days, c_gi_sim)

        if include_history:
            c_o_obs, m_o_obs = _cumulative_from_vector_or_trapezoid(t_days, df, f"WOPTH:{well}", f"WOPRH:{well}")
            c_w_obs, m_w_obs = _cumulative_from_vector_or_trapezoid(t_days, df, f"WWPTH:{well}", f"WWPRH:{well}")
            oh_b = np.interp(b_days, t_days, c_o_obs)
            wh_b = np.interp(b_days, t_days, c_w_obs)
        else:
            oh_b = wh_b = None
            m_o_obs = m_w_obs = ""

        for k in range(len(boundaries) - 1):
            days_m = float(b_days[k + 1] - b_days[k])
            if days_m <= 1e-12:
                continue
            b0 = boundaries[k]
            b1 = boundaries[k + 1]
            oil_vol = float(o_b[k + 1] - o_b[k])
            wat_vol = float(w_b[k + 1] - w_b[k])
            wi_vol = float(wi_b[k + 1] - wi_b[k])
            gi_vol = float(gi_b[k + 1] - gi_b[k])
            oil_rate = oil_vol / days_m
            wat_rate = wat_vol / days_m
            liq_rate = oil_rate + wat_rate
            wc_sim = float(np.clip(wat_rate / liq_rate, 0.0, 1.0)) if liq_rate > 1e-9 else np.nan

            rec: Dict[str, Any] = {
                "month_start": b0.normalize(),
                "period_start": b0,
                "period_end": b1,
                "days_in_period": days_m,
                "well": well,
                "oil_vol_sim": oil_vol,
                "water_vol_sim": wat_vol,
                "oil_rate_sim": oil_rate,
                "water_rate_sim": wat_rate,
                "liq_rate_sim": liq_rate,
                "wc_sim": wc_sim,
                "winj_vol_sim": wi_vol,
                "ginj_vol_sim": gi_vol,
                "oil_method_sim": m_o_sim,
                "water_method_sim": m_w_sim,
            }
            if include_history and oh_b is not None and wh_b is not None:
                o_h_vol = float(oh_b[k + 1] - oh_b[k])
                w_h_vol = float(wh_b[k + 1] - wh_b[k])
                o_h_rate = o_h_vol / days_m
                w_h_rate = w_h_vol / days_m
                l_h_rate = o_h_rate + w_h_rate
                rec.update(
                    {
                        "oil_vol_obs": o_h_vol,
                        "water_vol_obs": w_h_vol,
                        "oil_rate_obs": o_h_rate,
                        "water_rate_obs": w_h_rate,
                        "liq_rate_obs": l_h_rate,
                        "wc_obs": float(np.clip(w_h_rate / l_h_rate, 0.0, 1.0)) if l_h_rate > 1e-9 else np.nan,
                        "oil_method_obs": m_o_obs,
                        "water_method_obs": m_w_obs,
                    }
                )
            rows.append(rec)

    return pd.DataFrame(rows)


def extract_native_step_panel(
    summary_df: pd.DataFrame,
    wells: Sequence[str],
    include_history: bool = True,
    target_dates: Optional[Sequence[pd.Timestamp | dt.date | str]] = None,
    anchor_df: Optional[pd.DataFrame] = None,
    t_cut: Optional[str | dt.date | pd.Timestamp] = None,
) -> pd.DataFrame:
    """Extract per-well panel aligned to exact Eclipse/OPM schedule report dates.

    When ``target_dates`` is provided (sorted timestamps starting at ``T_cut``), interpolates
    cumulative vectors onto those exact dates and differences consecutive steps so mismatched
    internal Newton solver substeps never drop cumulative volume. Dead wells (``liq_rate <= 1e-9``)
    receive ``wc_sim = NaN`` / ``wc_obs = NaN`` (never ``0.0``).
    """
    df = _normalize_summary_index(summary_df)
    if anchor_df is not None and t_cut is not None:
        df = prepend_tcut_anchor_row(df, anchor_df, t_cut)
    if df.index.has_duplicates:
        df = df.groupby(level=0, sort=True).last()
    src_dates = df.index
    src_days = (src_dates - src_dates[0]).total_seconds().to_numpy(dtype=np.float64) / 86400.0

    use_target = target_dates is not None and len(target_dates) >= 2
    if target_dates is not None and len(target_dates) >= 2:
        out_dates = pd.DatetimeIndex(sorted({pd.Timestamp(d) for d in target_dates}))
        out_days = (out_dates - src_dates[0]).total_seconds().to_numpy(dtype=np.float64) / 86400.0
    else:
        out_dates = src_dates
        out_days = src_days

    dt_step = np.zeros(len(out_dates), dtype=np.float64)
    if len(out_dates) > 1:
        dt_step[1:] = np.diff(out_days)

    rows: List[Dict[str, Any]] = []
    for well in wells:
        c_o_sim, _ = _cumulative_from_vector_or_trapezoid(src_days, df, f"WOPT:{well}", f"WOPR:{well}")
        c_w_sim, _ = _cumulative_from_vector_or_trapezoid(src_days, df, f"WWPT:{well}", f"WWPR:{well}")
        wbhp_src = _get_well_series(df, "WBHP", well).to_numpy(dtype=np.float64)

        if use_target:
            co_t = np.interp(out_days, src_days, c_o_sim)
            cw_t = np.interp(out_days, src_days, c_w_sim)
            dv_o = np.zeros(len(out_dates), dtype=np.float64)
            dv_w = np.zeros(len(out_dates), dtype=np.float64)
            dv_o[1:] = np.diff(co_t)
            dv_w[1:] = np.diff(cw_t)
            wopr = np.where(dt_step > 1e-12, dv_o / np.where(dt_step > 1e-12, dt_step, 1.0), 0.0)
            wwpr = np.where(dt_step > 1e-12, dv_w / np.where(dt_step > 1e-12, dt_step, 1.0), 0.0)
            # Sample WBHP directly if timestamp matches, else interpolate finite values
            wbhp = np.interp(out_days, src_days, np.nan_to_num(wbhp_src, nan=0.0))
        else:
            wopr = _get_well_series(df, "WOPR", well).fillna(0.0).to_numpy(dtype=np.float64)
            wwpr = _get_well_series(df, "WWPR", well).fillna(0.0).to_numpy(dtype=np.float64)
            wbhp = wbhp_src
            dv_o = np.zeros(len(out_dates), dtype=np.float64)
            dv_w = np.zeros(len(out_dates), dtype=np.float64)
            if len(out_dates) > 1:
                dv_o[1:] = np.diff(c_o_sim)
                dv_w[1:] = np.diff(c_w_sim)

        woprh: Optional[np.ndarray] = None
        wwprh: Optional[np.ndarray] = None
        dv_oh: Optional[np.ndarray] = None
        dv_wh: Optional[np.ndarray] = None
        if include_history:
            c_o_obs, _ = _cumulative_from_vector_or_trapezoid(src_days, df, f"WOPTH:{well}", f"WOPRH:{well}")
            c_w_obs, _ = _cumulative_from_vector_or_trapezoid(src_days, df, f"WWPTH:{well}", f"WWPRH:{well}")
            if use_target:
                coh_t = np.interp(out_days, src_days, c_o_obs)
                cwh_t = np.interp(out_days, src_days, c_w_obs)
                dv_oh = np.zeros(len(out_dates), dtype=np.float64)
                dv_wh = np.zeros(len(out_dates), dtype=np.float64)
                dv_oh[1:] = np.diff(coh_t)
                dv_wh[1:] = np.diff(cwh_t)
                woprh = np.where(dt_step > 1e-12, dv_oh / np.where(dt_step > 1e-12, dt_step, 1.0), 0.0)
                wwprh = np.where(dt_step > 1e-12, dv_wh / np.where(dt_step > 1e-12, dt_step, 1.0), 0.0)
            else:
                woprh = _get_well_series(df, "WOPRH", well).fillna(0.0).to_numpy(dtype=np.float64)
                wwprh = _get_well_series(df, "WWPRH", well).fillna(0.0).to_numpy(dtype=np.float64)
                dv_oh = np.zeros(len(out_dates), dtype=np.float64)
                dv_wh = np.zeros(len(out_dates), dtype=np.float64)
                if len(out_dates) > 1:
                    dv_oh[1:] = np.diff(c_o_obs)
                    dv_wh[1:] = np.diff(c_w_obs)

        for idx in range(len(out_dates)):
            liq_s = wopr[idx] + wwpr[idx]
            wc_s = float(np.clip(wwpr[idx] / liq_s, 0.0, 1.0)) if liq_s > 1e-9 else np.nan
            rec: Dict[str, Any] = {
                "date": out_dates[idx],
                "days_in_period": float(dt_step[idx]),
                "well": well,
                "oil_rate_sim": float(wopr[idx]),
                "water_rate_sim": float(wwpr[idx]),
                "liq_rate_sim": float(liq_s),
                "wc_sim": wc_s,
                "oil_vol_sim": float(dv_o[idx]),
                "water_vol_sim": float(dv_w[idx]),
                "wbhp_sim": float(wbhp[idx]) if np.isfinite(wbhp[idx]) else np.nan,
            }
            if include_history and woprh is not None and wwprh is not None and dv_oh is not None and dv_wh is not None:
                liq_o = woprh[idx] + wwprh[idx]
                wc_o = float(np.clip(wwprh[idx] / liq_o, 0.0, 1.0)) if liq_o > 1e-9 else np.nan
                rec.update(
                    {
                        "oil_rate_obs": float(woprh[idx]),
                        "water_rate_obs": float(wwprh[idx]),
                        "liq_rate_obs": float(liq_o),
                        "wc_obs": wc_o,
                        "oil_vol_obs": float(dv_oh[idx]),
                        "water_vol_obs": float(dv_wh[idx]),
                    }
                )
            rows.append(rec)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Macro Scoreboard (Exact PROJECT_STATE.md Metric Parity) & Collapse Guard
# ---------------------------------------------------------------------------


def _safe_period_weights(frame: pd.DataFrame) -> np.ndarray:
    """Return clipped positive ``days_in_period`` weights, falling back to uniform 1.0."""
    n = len(frame)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if "days_in_period" not in frame.columns:
        return np.ones(n, dtype=np.float64)
    w = np.clip(
        pd.to_numeric(frame["days_in_period"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
        0.0,
        None,
    )
    if float(np.sum(w)) <= 0.0:
        return np.ones(n, dtype=np.float64)
    return w


def compute_norne_opm_scoreboard(
    pred_panel: pd.DataFrame,
    obs_panel: pd.DataFrame,
    eval_wells: Sequence[str],
    t_cut: str | dt.date | pd.Timestamp,
    case_name: str,
    excluded_wells: Sequence[str] = NORNE_POST_ONLY_PRODUCERS,
    cadence: str = "monthly",
    regime_map: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Compute exact macro well-mean Oil WAPE (%) and WC MAE (pts) across shared producers.

    Enforces:
    - Post-``T_cut``-only & zero-pre-cutoff-flow wells (``excluded_wells``) are never scored.
    - Exact ``PROJECT_STATE.md`` Section 2 formulas + Volve-parity regime stratification:
      * ``oil_mean_error_pct`` = unweighted macro mean of per-well Oil WAPE (%)
      * ``oil_wape_continuous_pct`` / ``wc_mae_continuous_pts`` = macro mean over continuous wells
      * ``oil_wape_intermittent_pct`` = macro mean over intermittent/abandoned wells
      * ``oil_wape_vol_weighted_pct`` = ``100 * sum |oil_vol_obs - oil_vol_sim| / sum oil_vol_obs``
      * ``oil_wape_median_well_pct`` = median per-well Oil WAPE (%)
      * ``active_only_oil_wape_all10_pct`` = macro mean of WAPE over active steps (``oil_rate_obs > 1``)
    - Dead simulated wells (``wc_sim = NaN``) are NEVER scored as ``wc_sim = 0.0``.
    - When ``case_name == "wconhist_oracle"``, Oil metrics are masked to ``NaN`` and
      ``blind_oil_eligible=False``.
    """
    time_col = "month_start" if cadence == "monthly" else "date"
    t_cut_ts = pd.Timestamp(_coerce_date(t_cut))
    excl_set = set(excluded_wells)
    scored_wells = [w for w in eval_wells if w not in excl_set]
    n_excluded = len(excl_set)

    pred_df = pred_panel.copy()
    obs_df = obs_panel.copy()
    pred_df[time_col] = pd.to_datetime(pred_df[time_col], format="mixed")
    obs_df[time_col] = pd.to_datetime(obs_df[time_col], format="mixed")

    if cadence == "monthly":
        pred_df = pred_df.loc[pred_df[time_col] >= t_cut_ts]
        obs_df = obs_df.loc[obs_df[time_col] >= t_cut_ts]
    else:
        pred_df = pred_df.loc[pred_df[time_col] > t_cut_ts]
        obs_df = obs_df.loc[obs_df[time_col] > t_cut_ts]

    is_oracle = case_name == "wconhist_oracle"

    obs_cols = [time_col, "well"]
    if "days_in_period" in obs_df.columns:
        obs_cols.append("days_in_period")
    obs_cols.extend(["oil_rate_obs", "water_rate_obs", "liq_rate_obs", "wc_obs", "oil_vol_obs"])
    merged = obs_df[obs_cols].merge(
        pred_df[[time_col, "well", "oil_rate_sim", "water_rate_sim", "liq_rate_sim", "wc_sim", "oil_vol_sim"]],
        on=[time_col, "well"],
        how="inner",
    )
    merged = merged.loc[merged["well"].isin(scored_wells)].copy()

    # Fallback regime inference from current obs panel when regime_map not provided
    eff_regimes: Dict[str, str] = {}
    if regime_map is not None:
        eff_regimes = dict(regime_map)
    else:
        for w in scored_wells:
            gw = merged.loc[merged["well"] == w]
            frac_act = float((gw["liq_rate_obs"] > FLOWING_OIL_RATE_THRESHOLD_SM3D).mean()) if not gw.empty else 0.0
            eff_regimes[w] = "continuous" if frac_act >= 0.8 else "intermittent"

    per_well_rows: List[Dict[str, Any]] = []
    for well in scored_wells:
        g = merged.loc[merged["well"] == well]
        if g.empty:
            continue
        y_obs = g["oil_rate_obs"].to_numpy(dtype=np.float64)
        y_pred = g["oil_rate_sim"].to_numpy(dtype=np.float64)
        w_days = _safe_period_weights(g)
        oil_denom = float(np.sum(w_days * y_obs))
        oil_wape = (
            float(np.sum(w_days * np.abs(y_obs - y_pred)) / oil_denom * 100.0)
            if (not is_oracle and oil_denom > 1e-9)
            else np.nan
        )

        # Active-only oil rate WAPE (strictly steps where obs oil rate > 1.0 Sm3/d, day-weighted)
        act_oil_mask = y_obs > FLOWING_OIL_RATE_THRESHOLD_SM3D
        if not is_oracle and bool(act_oil_mask.any()):
            w_act = _safe_period_weights(g.loc[act_oil_mask])
            act_denom = float(np.sum(w_act * y_obs[act_oil_mask]))
            if act_denom > 1e-9:
                act_oil_wape = float(
                    np.sum(w_act * np.abs(y_obs[act_oil_mask] - y_pred[act_oil_mask]))
                    / act_denom
                    * 100.0
                )
            else:
                act_oil_wape = np.nan
        else:
            act_oil_wape = np.nan

        obs_act_mask = g["liq_rate_obs"].to_numpy(dtype=np.float64) > FLOWING_OIL_RATE_THRESHOLD_SM3D
        pred_act_mask = g["liq_rate_sim"].to_numpy(dtype=np.float64) > FLOWING_OIL_RATE_THRESHOLD_SM3D
        g_wc_obs = g.loc[obs_act_mask] if bool(obs_act_mask.any()) else g
        valid_wc_mask = g_wc_obs["wc_obs"].notna() & g_wc_obs["wc_sim"].notna()
        g_wc = g_wc_obs.loc[valid_wc_mask]

        if not g_wc.empty:
            w_wc = _safe_period_weights(g_wc)
            w_wc_sum = float(np.sum(w_wc))
            wc_obs_arr = g_wc["wc_obs"].to_numpy(dtype=np.float64)
            wc_sim_arr = g_wc["wc_sim"].to_numpy(dtype=np.float64)
            wc_mae = float(np.sum(w_wc * np.abs(wc_obs_arr - wc_sim_arr)) / w_wc_sum * 100.0)
            pred_mean_wc = float(np.sum(w_wc * wc_sim_arr) / w_wc_sum * 100.0)
        else:
            wc_mae = np.nan
            pred_mean_wc = np.nan
        g_wc_obs_valid = g_wc_obs.loc[g_wc_obs["wc_obs"].notna()]
        if not g_wc_obs_valid.empty:
            w_obs_wc = _safe_period_weights(g_wc_obs_valid)
            obs_mean_wc = float(
                np.sum(w_obs_wc * g_wc_obs_valid["wc_obs"].to_numpy(dtype=np.float64))
                / float(np.sum(w_obs_wc))
                * 100.0
            )
        else:
            obs_mean_wc = np.nan

        cum_obs_k = float(np.sum(g["oil_vol_obs"].to_numpy(dtype=np.float64)) / 1000.0)
        cum_pred_k = float(np.sum(g["oil_vol_sim"].to_numpy(dtype=np.float64)) / 1000.0)
        cum_err_pct = (
            float((cum_pred_k - cum_obs_k) / cum_obs_k * 100.0)
            if (not is_oracle and abs(cum_obs_k) > 1e-9)
            else np.nan
        )

        per_well_rows.append(
            {
                "case_name": case_name,
                "cadence": cadence,
                "well": well,
                "regime": eff_regimes.get(well, "intermittent"),
                "n_periods": int(len(g)),
                "obs_active_steps": int(obs_act_mask.sum()),
                "pred_active_steps": int(pred_act_mask.sum()),
                "n_wc_periods": int(len(g_wc)),
                "obs_mean_wc_pct": obs_mean_wc,
                "pred_mean_wc_pct": pred_mean_wc,
                "oil_wape_pct": oil_wape,
                "active_only_oil_wape_pct": act_oil_wape,
                "wc_mae_pts": wc_mae,
                "cum_oil_obs_ksm3": cum_obs_k,
                "cum_oil_pred_ksm3": cum_pred_k if not is_oracle else np.nan,
                "cum_oil_err_pct": cum_err_pct,
                "blind_oil_eligible": not is_oracle,
            }
        )

    per_well_df = pd.DataFrame(per_well_rows)
    if per_well_df.empty:
        summary = {
            "case_name": case_name,
            "cadence": cadence,
            "n_scored_wells": 0,
            "n_wc_scored_wells": 0,
            "n_wc_cont_scored_wells": 0,
            "n_wc_periods_total": 0,
            "n_excluded_wells": n_excluded,
            "blind_oil_eligible": not is_oracle,
            "oil_mean_error_pct": np.nan,
            "oil_wape_continuous_pct": np.nan,
            "oil_wape_intermittent_pct": np.nan,
            "oil_wape_vol_weighted_pct": np.nan,
            "oil_wape_median_well_pct": np.nan,
            "active_only_oil_wape_all10_pct": np.nan,
            "wc_mean_error_pts": np.nan,
            "wc_mae_continuous_pts": np.nan,
            "mean_abs_well_cum_err_pct": np.nan,
            "field_cum_oil_obs_ksm3": np.nan,
            "field_cum_oil_pred_ksm3": np.nan,
            "field_cum_oil_err_pct": np.nan,
        }
        return summary, per_well_df

    field_obs = float(per_well_df["cum_oil_obs_ksm3"].sum())
    cont_df = per_well_df.loc[per_well_df["regime"] == "continuous"]
    inter_df = per_well_df.loc[per_well_df["regime"] == "intermittent"]
    wc_macro = float(per_well_df["wc_mae_pts"].mean()) if per_well_df["wc_mae_pts"].notna().any() else np.nan
    wc_cont = float(cont_df["wc_mae_pts"].mean()) if (not cont_df.empty and cont_df["wc_mae_pts"].notna().any()) else np.nan

    if is_oracle:
        oil_macro = np.nan
        oil_cont = np.nan
        oil_inter = np.nan
        oil_vol_w = np.nan
        oil_median = np.nan
        act_oil_macro = np.nan
        mean_abs_cum = np.nan
        field_pred = np.nan
        field_err = np.nan
    else:
        oil_macro = float(per_well_df["oil_wape_pct"].mean())
        oil_cont = float(cont_df["oil_wape_pct"].mean()) if not cont_df.empty else np.nan
        oil_inter = float(inter_df["oil_wape_pct"].mean()) if not inter_df.empty else np.nan
        obs_vol_total = float(merged["oil_vol_obs"].sum())
        oil_vol_w = (
            float(np.sum(np.abs(merged["oil_vol_obs"].to_numpy(float) - merged["oil_vol_sim"].to_numpy(float))) / obs_vol_total * 100.0)
            if obs_vol_total > 1e-9
            else np.nan
        )
        oil_median = float(per_well_df["oil_wape_pct"].median())
        act_oil_macro = float(per_well_df["active_only_oil_wape_pct"].mean()) if per_well_df["active_only_oil_wape_pct"].notna().any() else np.nan
        mean_abs_cum = float(per_well_df["cum_oil_err_pct"].abs().mean())
        field_pred = float(per_well_df["cum_oil_pred_ksm3"].sum())
        field_err = float((field_pred - field_obs) / field_obs * 100.0) if abs(field_obs) > 1e-9 else np.nan

    summary = {
        "case_name": case_name,
        "cadence": cadence,
        "n_scored_wells": int(len(per_well_df)),
        "n_wc_scored_wells": int(per_well_df["wc_mae_pts"].notna().sum()),
        "n_wc_cont_scored_wells": int(cont_df["wc_mae_pts"].notna().sum()) if not cont_df.empty else 0,
        "n_wc_periods_total": int(per_well_df["n_wc_periods"].sum()),
        "n_excluded_wells": n_excluded,
        "blind_oil_eligible": not is_oracle,
        "oil_mean_error_pct": oil_macro,
        "oil_wape_continuous_pct": oil_cont,
        "oil_wape_intermittent_pct": oil_inter,
        "oil_wape_vol_weighted_pct": oil_vol_w,
        "oil_wape_median_well_pct": oil_median,
        "active_only_oil_wape_all10_pct": act_oil_macro,
        "wc_mean_error_pts": wc_macro,
        "wc_mae_continuous_pts": wc_cont,
        "mean_abs_well_cum_err_pct": mean_abs_cum,
        "field_cum_oil_obs_ksm3": field_obs,
        "field_cum_oil_pred_ksm3": field_pred,
        "field_cum_oil_err_pct": field_err,
    }
    return summary, per_well_df


def verify_scoreboard_obs_conservation(
    scoreboard_df: pd.DataFrame,
    base_df: pd.DataFrame,
    eval_wells: Sequence[str],
    t_cut: str | dt.date | pd.Timestamp,
    end_date: Optional[str | dt.date | pd.Timestamp] = None,
    tol_ksm3: float = 1e-3,
) -> float:
    """Assert every scoreboard row shares the exact observed cumulative oil over ``[T_cut, end_date]``."""
    b_df = _normalize_summary_index(base_df)
    t_cut_ts = pd.Timestamp(_coerce_date(t_cut))
    end_ts = pd.Timestamp(_coerce_date(end_date)) if end_date is not None else b_df.index.max()

    expected_ksm3 = 0.0
    for w in eval_wells:
        col = f"WOPTH:{w}"
        if col not in b_df.columns:
            col = f"WOPT:{w}"
        if col not in b_df.columns:
            continue
        t_days = (b_df.index - b_df.index[0]).total_seconds().to_numpy(dtype=np.float64) / 86400.0
        vals = pd.to_numeric(b_df[col], errors="coerce").ffill().fillna(0.0).to_numpy(dtype=np.float64)
        d0 = (t_cut_ts - b_df.index[0]).total_seconds() / 86400.0
        d1 = (end_ts - b_df.index[0]).total_seconds() / 86400.0
        expected_ksm3 += (float(np.interp(d1, t_days, vals)) - float(np.interp(d0, t_days, vals))) / 1000.0

    for _, row in scoreboard_df.iterrows():
        got = float(row["field_cum_oil_obs_ksm3"])
        if not np.isfinite(got) or abs(got - expected_ksm3) > tol_ksm3:
            raise ValueError(
                f"Observed cumulative oil conservation FAILED for {row['case_name']} ({row['cadence']}): "
                f"got={got:.6f} kSm3 vs expected={expected_ksm3:.6f} kSm3 (tol={tol_ksm3})."
            )
    return expected_ksm3


def recompute_norne_opm_outputs(
    raw_dir: Path | str,
    out_dir: Path | str,
    t_cut: str | dt.date = NORNE_DEFAULT_TCUT,
    tol_ksm3: float = 1e-3,
) -> Dict[str, Any]:
    """Locally recompute clean Norne OPM outputs from already-exported Colab CSVs."""
    src = Path(raw_dir).resolve()
    dst = Path(out_dir).resolve()
    dst.mkdir(parents=True, exist_ok=True)
    t_cut_d = _coerce_date(t_cut)
    t_cut_ts = pd.Timestamp(t_cut_d)

    def _load_csv(name: str) -> pd.DataFrame:
        df = pd.read_csv(src / name, index_col=0)
        return _normalize_summary_index(df)

    df_hist = _load_csv("norne_history_summary.csv")
    case_files = {
        "opm_blind_bhp_frozen_inj": "opm_blind_bhp_frozen_inj_summary.csv",
        "opm_blind_lrat_frozen_inj": "opm_blind_lrat_frozen_inj_summary.csv",
        "opm_oracle_inj_bhp": "opm_oracle_inj_bhp_summary.csv",
    }
    case_dfs = {k: _load_csv(v) for k, v in case_files.items() if (src / v).is_file()}
    ctrl_df = pd.read_csv(src / "frozen_controls.csv")
    collapse_df = pd.read_csv(src / "opm_collapse_checks.csv", index_col=0) if (src / "opm_collapse_checks.csv").is_file() else pd.DataFrame()

    # Determine candidate producers from frozen controls / previous observed monthly
    if (src / "observed_monthly.csv").is_file():
        prev_obs = pd.read_csv(src / "observed_monthly.csv")
        candidates = sorted(prev_obs["well"].unique().tolist())
    else:
        candidates = sorted(ctrl_df.loc[ctrl_df["frozen_role"] == "producer", "well"].astype(str).tolist())

    eval_wells, zero_pre_excluded = qualify_pre_tcut_active_producers(candidates, df_hist, t_cut=t_cut_d)
    excluded_all = sorted(set(NORNE_POST_ONLY_PRODUCERS) | set(zero_pre_excluded))
    eval_wells = [w for w in eval_wells if w not in set(zero_pre_excluded)]

    # Common exact schedule dates (excludes mismatched Newton solver substeps)
    target_dates = get_common_schedule_dates(df_hist, list(case_dfs.values()), t_cut=t_cut_d)

    obs_monthly = aggregate_summary_to_monthly(df_hist, wells=eval_wells, include_history=True)
    obs_native = extract_native_step_panel(df_hist, wells=eval_wells, include_history=True, target_dates=target_dates)
    regime_map = classify_norne_well_regimes(obs_monthly, eval_wells=eval_wells, t_cut=t_cut_d, continuous_min_months=12)

    all_cases: Dict[str, pd.DataFrame] = {"wconhist_oracle": df_hist}
    all_cases.update(case_dfs)

    sb_rows: List[Dict[str, Any]] = []
    pw_parts: List[pd.DataFrame] = []
    for cname, cdf in all_cases.items():
        anc = None if cname == "wconhist_oracle" else df_hist
        pred_m = aggregate_summary_to_monthly(cdf, wells=eval_wells, include_history=False, anchor_df=anc, t_cut=t_cut_d)
        pred_n = extract_native_step_panel(cdf, wells=eval_wells, include_history=False, target_dates=target_dates, anchor_df=anc, t_cut=t_cut_d)
        sm, pwm = compute_norne_opm_scoreboard(pred_m, obs_monthly, eval_wells, t_cut_d, cname, excluded_wells=excluded_all, cadence="monthly", regime_map=regime_map)
        sn, pwn = compute_norne_opm_scoreboard(pred_n, obs_native, eval_wells, t_cut_d, cname, excluded_wells=excluded_all, cadence="native", regime_map=regime_map)
        sb_rows.extend([sm, sn])
        pw_parts.extend([pwm, pwn])

    scoreboard_df = pd.DataFrame(sb_rows)
    per_well_df = pd.concat(pw_parts, ignore_index=True)

    # Hard conservation check across every scoreboard row
    exact_obs_ksm3 = verify_scoreboard_obs_conservation(
        scoreboard_df,
        base_df=df_hist,
        eval_wells=eval_wells,
        t_cut=t_cut_d,
        end_date=target_dates[-1],
        tol_ksm3=tol_ksm3,
    )

    # Save lightweight clean deliverables (NO multi-MB raw summary copies)
    ctrl_df.to_csv(dst / "frozen_controls.csv", index=False)
    obs_monthly.to_csv(dst / "observed_monthly.csv", index=False)
    scoreboard_df.to_csv(dst / "opm_scoreboard.csv", index=False)
    per_well_df.to_csv(dst / "opm_per_well_metrics.csv", index=False)
    if not collapse_df.empty:
        collapse_df.to_csv(dst / "opm_collapse_checks.csv")

    # Check E-3CH deck BHP note
    e3_row = ctrl_df.loc[ctrl_df["well"] == "E-3CH"]
    e3_bhp = float(e3_row["frozen_wbhp_bara"].iloc[0]) if not e3_row.empty else np.nan

    # Diagnostic 2x2 figure (lazy matplotlib import)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax = axes[0, 0]
    obs_f = df_hist["FOPRH"] if "FOPRH" in df_hist.columns else df_hist["FOPR"]
    obs_f.loc[obs_f.index >= t_cut_ts - pd.Timedelta(days=365)].plot(ax=ax, color="black", lw=2, label="Observed (FOPRH)")
    for cname, cdf in case_dfs.items():
        if "FOPR" in cdf.columns:
            c_anc = prepend_tcut_anchor_row(cdf, df_hist, t_cut_d)
            c_anc["FOPR"].loc[c_anc.index >= t_cut_ts].plot(ax=ax, lw=1.6, label=cname)
    ax.axvline(t_cut_ts, color="red", ls="--", lw=1.2, label="T_cut")
    ax.set_title("Field Oil Production Rate (Sm3/d) — T_cut Anchored")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[0, 1]
    obs_wc = df_hist["FWCTH"] if "FWCTH" in df_hist.columns else df_hist["FWCT"]
    obs_wc.loc[obs_wc.index >= t_cut_ts - pd.Timedelta(days=365)].plot(ax=ax, color="black", lw=2, label="Observed")
    for cname in list(case_dfs.keys()) + ["wconhist_oracle"]:
        cdf = all_cases[cname]
        if "FWCT" in cdf.columns:
            c_anc = cdf if cname == "wconhist_oracle" else prepend_tcut_anchor_row(cdf, df_hist, t_cut_d)
            c_anc["FWCT"].loc[c_anc.index >= t_cut_ts].plot(
                ax=ax, lw=1.5, ls=("--" if cname == "wconhist_oracle" else "-"), label=cname
            )
    ax.axvline(t_cut_ts, color="red", ls="--", lw=1.2)
    ax.set_title("Field Water Cut (fraction)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1, 0]
    pw_m_oil = per_well_df[(per_well_df["cadence"] == "monthly") & (per_well_df["blind_oil_eligible"])]
    if not pw_m_oil.empty:
        pw_m_oil.pivot(index="well", columns="case_name", values="oil_wape_pct").plot(kind="bar", ax=ax)
    ax.set_yscale("log")
    ax.set_title("Per-Well Monthly Oil WAPE (%, log scale) — 10 Active Wells")
    ax.set_ylabel("WAPE (%)")
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1, 1]
    pw_m_wc = per_well_df[per_well_df["cadence"] == "monthly"]
    if not pw_m_wc.empty:
        pw_m_wc.pivot(index="well", columns="case_name", values="wc_mae_pts").plot(kind="bar", ax=ax)
    ax.set_title("Per-Well Monthly WC MAE (pts) — 10 Active Wells")
    ax.set_ylabel("MAE (pts)")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(dst / "opm_diagnostics.png", dpi=150)
    plt.close(fig)

    # Full 10-well breakdown for primary Case 1 (monthly)
    pw_c1_m = per_well_df[
        (per_well_df["case_name"] == "opm_blind_bhp_frozen_inj") & (per_well_df["cadence"] == "monthly")
    ].sort_values("oil_wape_pct", ascending=False)
    pw_cols = [
        "well", "regime", "obs_active_steps", "pred_active_steps",
        "cum_oil_obs_ksm3", "cum_oil_pred_ksm3", "cum_oil_err_pct",
        "oil_wape_pct", "active_only_oil_wape_pct", "obs_mean_wc_pct", "pred_mean_wc_pct", "wc_mae_pts",
    ]
    cont_wells = sorted(w for w, r in regime_map.items() if r == "continuous")
    inter_wells = sorted(w for w, r in regime_map.items() if r == "intermittent")

    blind_months_opm = sorted(
        pd.to_datetime(obs_monthly.loc[obs_monthly["month_start"] >= t_cut_ts, "month_start"], format="mixed").unique()
    )
    n_opm_months = len(blind_months_opm)
    opm_month_range = (
        f"{pd.Timestamp(blind_months_opm[0]).strftime('%Y-%m-%d')} .. {pd.Timestamp(blind_months_opm[-1]).strftime('%Y-%m-%d')}"
        if blind_months_opm
        else f"{t_cut_d}"
    )

    report_lines = [
        "# Norne OPM Flow Blind-Restart Report",
        f"- **Branch:** `main` | **T_cut:** `{t_cut_d}` (`{n_opm_months}` complete months `{opm_month_range}`; `{len(target_dates) - 1}` shared schedule dates)",
        f"- **Scored Producers ({len(eval_wells)}):** `{eval_wells}`",
        f"  - Continuous (`>=12/15` active mo, `{len(cont_wells)}`): `{cont_wells}`",
        f"  - Intermittent / Abandoned (`<12/15` active mo, `{len(inter_wells)}`): `{inter_wells}`",
        f"- **Excluded Zero-Pre-Cutoff-Flow / Post-Only Producers (`{len(excluded_all)}`):** `{excluded_all}` *(mirrors Volve `15/9-F-5` rule; `D-3BH` had `0.0 Sm3/d` oil before `2005-09-01`, first production `2006-03-01`)*",
        f"- **Exact Ground-Truth Conservation:** `field_cum_oil_obs_ksm3 = {exact_obs_ksm3:.4f} kSm3` **verified identical across ALL {len(scoreboard_df)} scoreboard rows** (tolerance `{tol_ksm3} kSm3`).",
        f"- **Notable Deck Control Note:** `E-3CH` carries a `frozen_wbhp_bara = {e3_bhp:.5f} bara` floor directly from `NORNE_ATW2013.DATA` (atmospheric BHP limit in the public deck).",
        "",
        "## Scoreboard (Macro Well-Mean + Regime-Stratified + Volume-Weighted)",
        "```text\n" + scoreboard_df.to_string(index=False) + "\n```",
        "",
        "## Primary Case 1 (`opm_blind_bhp_frozen_inj`) — Full 10-Well Monthly Breakdown",
        "```text\n" + pw_c1_m[pw_cols].round(2).to_string(index=False) + "\n```",
        "",
    ]
    if not collapse_df.empty:
        report_lines += [
            "## Step-1 Collapse Checks",
            "```text\n" + collapse_df.to_string() + "\n```",
            "",
        ]
    report_lines += [
        "## Artifact Policy Check",
        "- Lightweight CSV + PNG + Markdown report only (**zero sklearn pickles**, zero raw multi-MB summary copies in git).",
    ]
    report_path = dst / "opm_report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    return {
        "eval_wells": eval_wells,
        "excluded_wells": excluded_all,
        "regime_map": regime_map,
        "exact_obs_ksm3": exact_obs_ksm3,
        "n_schedule_dates": len(target_dates) - 1,
        "scoreboard_df": scoreboard_df,
        "per_well_df": per_well_df,
        "report_path": str(report_path),
    }


def check_step1_collapse(
    pre_summary_df: pd.DataFrame,
    post_summary_df: pd.DataFrame,
    t_cut: str | dt.date | pd.Timestamp,
    drop_threshold_pct: float = 50.0,
) -> Dict[str, Any]:
    """Flag instantaneous Step-1 post-``T_cut`` field oil rate collapse (>50% drop)."""
    pre_df = _normalize_summary_index(pre_summary_df)
    post_df = _normalize_summary_index(post_summary_df)
    t_cut_ts = pd.Timestamp(_coerce_date(t_cut))

    pre_slice = pre_df.loc[pre_df.index <= t_cut_ts]
    post_slice = post_df.loc[post_df.index > t_cut_ts]
    if "FOPR" not in pre_slice.columns or "FOPR" not in post_slice.columns:
        return {
            "pre_fopr": np.nan,
            "post_step1_fopr": np.nan,
            "rel_change_pct": np.nan,
            "collapse_detected": False,
            "status_msg": "FOPR column missing; collapse check skipped.",
        }
    pre_active = pre_slice["FOPR"][pre_slice["FOPR"] > 0.0]
    pre_fopr = float(pre_active.iloc[-1]) if not pre_active.empty else float(pre_slice["FOPR"].iloc[-1])
    post_step1_fopr = float(post_slice["FOPR"].iloc[0]) if not post_slice.empty else np.nan
    rel_change = (
        float((post_step1_fopr - pre_fopr) / pre_fopr * 100.0)
        if (np.isfinite(pre_fopr) and pre_fopr > 1e-9 and np.isfinite(post_step1_fopr))
        else np.nan
    )
    collapsed = bool(np.isfinite(rel_change) and rel_change < -abs(drop_threshold_pct))
    msg = (
        f"COLLAPSE ALERT: Step-1 FOPR dropped {rel_change:.1f}% ({pre_fopr:.1f} -> {post_step1_fopr:.1f} Sm3/d)"
        if collapsed
        else f"OK: Step-1 FOPR change {rel_change:+.1f}% ({pre_fopr:.1f} -> {post_step1_fopr:.1f} Sm3/d)"
    )
    return {
        "pre_fopr": pre_fopr,
        "post_step1_fopr": post_step1_fopr,
        "rel_change_pct": rel_change,
        "collapse_detected": collapsed,
        "status_msg": msg,
    }


# ---------------------------------------------------------------------------
# Lazy OPM / resdata Summary Readers (Only Imported on Linux/Colab)
# ---------------------------------------------------------------------------


def read_opm_summary_dataframe(deck_or_smspec_path: Path | str) -> Tuple[pd.DataFrame, str]:
    """Read an Eclipse/OPM ``.DATA`` / ``.SMSPEC`` case into a Pandas DataFrame via 3-tier fallback."""
    p = Path(deck_or_smspec_path).resolve()
    data_path = p if p.suffix.upper() == ".DATA" else p.with_suffix(".DATA")
    smspec_path = p if p.suffix.upper() == ".SMSPEC" else p.with_suffix(".SMSPEC")
    errors: List[str] = []

    if data_path.is_file():
        try:
            from res2df import ResdataFiles, summary as res2df_summary

            df = res2df_summary.df(ResdataFiles(str(data_path)), time_index="raw")
            return _normalize_summary_index(df), "res2df"
        except Exception as exc:
            errors.append(f"res2df: {type(exc).__name__}: {exc}")

    if smspec_path.is_file():
        try:
            from resdata.summary import Summary

            smry = Summary(str(smspec_path))
            try:
                df = smry.pandas_frame()
            except Exception:
                df = pd.DataFrame(
                    {k: smry.numpy_vector(k) for k in smry.keys()},
                    index=pd.to_datetime(smry.dates),
                )
            return _normalize_summary_index(df), "resdata"
        except Exception as exc:
            errors.append(f"resdata: {type(exc).__name__}: {exc}")

        try:
            from opm.io.ecl import ESmry

            esmry = ESmry(str(smspec_path))
            dates = esmry.dates() if callable(esmry.dates) else esmry.dates
            df = pd.DataFrame(
                {k: esmry[k] for k in esmry.keys()},
                index=pd.to_datetime(dates),
            )
            return _normalize_summary_index(df), "opm.io.ecl.ESmry"
        except Exception as exc:
            errors.append(f"opm: {type(exc).__name__}: {exc}")

    raise RuntimeError(f"Failed to read OPM summary at {p}. Errors: {errors}")


def list_unrst_report_steps(unrst_path: Path | str) -> List[Tuple[int, dt.date]]:
    """Inspect ``.UNRST`` restart snapshots and return sorted ``(report_step, date)`` pairs."""
    p = Path(unrst_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"UNRST file not found: {p}")
    errors: List[str] = []

    # Tier 1: opm.io.ecl.ERst (report_steps already lists valid saved steps; no has_report_step() in 2026.10)
    try:
        from opm.io.ecl import ERst

        rst = ERst(str(p))
        steps = [int(s) for s in rst.report_steps]
        out: List[Tuple[int, dt.date]] = []
        for s in steps:
            hdr = rst["INTEHEAD", s]
            day, mon, year = int(hdr[64]), int(hdr[65]), int(hdr[66])
            out.append((s, dt.date(year, mon, day)))
        if out:
            return sorted(out, key=lambda x: x[0])
    except Exception as exc:
        errors.append(f"opm: {type(exc).__name__}: {exc}")

    # Tier 2: resdata.resfile.ResdataFile (uses count()/iget_named_kw(), no get_report_steps() in 7.x)
    try:
        from resdata.resfile import ResdataFile

        rf = ResdataFile(str(p))
        n_ih = int(rf.count("INTEHEAD")) if hasattr(rf, "count") else 0
        if n_ih > 0:
            has_seq = hasattr(rf, "count") and int(rf.count("SEQNUM")) == n_ih
            rep_list = list(rf.report_steps) if hasattr(rf, "report_steps") else []
            out_rd: List[Tuple[int, dt.date]] = []
            for k in range(n_ih):
                hdr = rf.iget_named_kw("INTEHEAD", k)
                day, mon, year = int(hdr[64]), int(hdr[65]), int(hdr[66])
                if has_seq:
                    step_num = int(rf.iget_named_kw("SEQNUM", k)[0])
                elif k < len(rep_list):
                    step_num = int(rep_list[k])
                elif hasattr(rf, "iget_report_step"):
                    step_num = int(rf.iget_report_step(k))
                else:
                    step_num = k
                out_rd.append((step_num, dt.date(year, mon, day)))
            if out_rd:
                return sorted(out_rd, key=lambda x: x[0])
    except Exception as exc:
        errors.append(f"resdata: {type(exc).__name__}: {exc}")

    # Tier 3: pure-Python resfo streaming fallback (bundled with resdata 7.x)
    try:
        import resfo

        cur_step: Optional[int] = None
        out_rf: List[Tuple[int, dt.date]] = []
        for entry in resfo.lazy_read(str(p)):
            kw = str(entry.read_keyword()).strip().upper()
            if kw == "SEQNUM":
                arr = entry.read_array()
                cur_step = int(arr[0])
            elif kw == "INTEHEAD" and cur_step is not None:
                arr = entry.read_array()
                day, mon, year = int(arr[64]), int(arr[65]), int(arr[66])
                out_rf.append((cur_step, dt.date(year, mon, day)))
                cur_step = None
        if out_rf:
            return sorted(out_rf, key=lambda x: x[0])
    except Exception as exc:
        errors.append(f"resfo: {type(exc).__name__}: {exc}")

    raise RuntimeError(f"Could not inspect UNRST report steps in {p}. Errors: {errors}")
