"""Pure-Python Egg Model OPM Flow twin-experiment deck builders and causality verifiers.

Imports Eclipse helpers solely from ``volve.eclipse_parser`` and atomic IO from
``volve.io_utils`` (zero imports from ``opm_norne``, ``norne_deck``, ``norne_scoring``,
and zero top-level ``opm``/``resdata``/``res2df`` imports).
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from volve.eclipse_parser import (
    FORBIDDEN_POST_TCUT_KEYWORDS,
    POST_TCUT_FORECAST_MARKER,
    _safe_float,
    find_unquoted_slash,
    format_eclipse_date,
    iter_records,
    read_single_record,
    resolve_include_path,
    strip_eclipse_comment,
    tokenize_record,
)
from volve.io_utils import atomic_write_text

# ---------------------------------------------------------------------------
# Locked Egg Model Constants
# ---------------------------------------------------------------------------

EGG_PRODUCERS: tuple[str, ...] = ("PROD1", "PROD2", "PROD3", "PROD4")
EGG_INJECTORS: tuple[str, ...] = (
    "INJECT1",
    "INJECT2",
    "INJECT3",
    "INJECT4",
    "INJECT5",
    "INJECT6",
    "INJECT7",
    "INJECT8",
)
EGG_TRUTH_REALIZATION: int = 0
EGG_PRIOR_REALIZATIONS: tuple[int, ...] = tuple(range(1, 21))
EGG_START_DATE: dt.date = dt.date(2010, 1, 1)
EGG_TCUT_DAYS: int = 2160
EGG_END_DAYS: int = 3600
EGG_STEP_DAYS: int = 10
EGG_CASE_MODES: tuple[str, ...] = (
    "prior_frozen_inj",
    "posterior_frozen_inj",
    "oracle_geology_frozen_inj",
    "prior_oracle_inj",
)

EGG_FIELD_SUMMARY_VECTORS: tuple[str, ...] = (
    "FOPR",
    "FWPR",
    "FWIR",
    "FOPT",
    "FWPT",
    "FWIT",
    "FWCT",
)

EGG_WELL_SUMMARY_VECTORS: tuple[str, ...] = (
    "WOPR",
    "WWPR",
    "WLPR",
    "WWCT",
    "WOPT",
    "WWPT",
    "WBHP",
    "WWIR",
    "WWIT",
)

EGG_REQUIRED_SUMMARY_VECTORS: tuple[str, ...] = EGG_FIELD_SUMMARY_VECTORS + EGG_WELL_SUMMARY_VECTORS

_EGG_WELL_SUMMARY_SET = frozenset(EGG_WELL_SUMMARY_VECTORS)

_EGG_SECTIONS = {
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

_EGG_FORBIDDEN_POST_TCUT = tuple(sorted(set(FORBIDDEN_POST_TCUT_KEYWORDS) | {"WCONINJE", "WCONPROD"}))

_DEFAULT_WELSPECS: tuple[tuple[str, str, int, int, str], ...] = (
    ("INJECT1", "G1", 5, 57, "WATER"),
    ("INJECT2", "G1", 30, 53, "WATER"),
    ("INJECT3", "G1", 2, 35, "WATER"),
    ("INJECT4", "G1", 27, 29, "WATER"),
    ("INJECT5", "G1", 50, 35, "WATER"),
    ("INJECT6", "G1", 8, 9, "WATER"),
    ("INJECT7", "G1", 32, 2, "WATER"),
    ("INJECT8", "G1", 57, 6, "WATER"),
    ("PROD1", "G2", 16, 43, "OIL"),
    ("PROD2", "G2", 35, 40, "OIL"),
    ("PROD3", "G2", 23, 16, "OIL"),
    ("PROD4", "G2", 43, 18, "OIL"),
)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _coerce_date(value: str | dt.date | pd.Timestamp) -> dt.date:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    return pd.Timestamp(value).date()


def _as_dt64_ns(values: Any) -> pd.Series | pd.DatetimeIndex:
    """Normalize timestamps to ``datetime64[ns]`` safely on Pandas 2.2.x and 3.0.x."""
    if isinstance(values, pd.DatetimeIndex):
        return values.astype("datetime64[ns]")
    return pd.to_datetime(values).astype("datetime64[ns]")


def _extract_keyword(line: str) -> str | None:
    stripped = strip_eclipse_comment(line).strip()
    if not stripped:
        return None
    token = stripped.split()[0].upper().rstrip("/")
    if re.fullmatch(r"[A-Z][A-Z0-9_]*", token):
        return token
    return None


def _find_summary_col(df: pd.DataFrame, vector: str, well: str | None = None) -> str | None:
    """Find a matching column in an OPM summary DataFrame (supports ``VEC:WELL`` and ``VEC``)."""
    vec_u = vector.upper()
    if well is None:
        if vec_u in df.columns:
            return vec_u
        for c in df.columns:
            if str(c).strip().upper() == vec_u:
                return str(c)
        return None
    well_u = well.upper()
    candidates = (f"{vec_u}:{well_u}", f"{vec_u}_{well_u}", f"{vec_u} {well_u}")
    for cand in candidates:
        if cand in df.columns:
            return cand
    col_map = {str(c).strip().upper(): str(c) for c in df.columns}
    for cand in candidates:
        if cand in col_map:
            return col_map[cand]
    return None


def _summary_days_and_dates(
    summary_df: pd.DataFrame,
    start_date: dt.date = EGG_START_DATE,
) -> tuple[np.ndarray, pd.Series]:
    """Extract elapsed ``days`` and ``date`` series from an OPM summary DataFrame."""
    if "days" in summary_df.columns:
        days = pd.to_numeric(summary_df["days"], errors="coerce").to_numpy(dtype=np.float64)
        if "date" in summary_df.columns:
            dates = pd.Series(_as_dt64_ns(summary_df["date"])).reset_index(drop=True)
        else:
            start_ts = pd.Timestamp(_coerce_date(start_date))
            dates = pd.Series(
                pd.to_datetime([start_ts + pd.Timedelta(days=float(d)) for d in days]).astype("datetime64[ns]")
            )
        return days, dates.reset_index(drop=True)

    if "date" in summary_df.columns:
        dates = pd.Series(_as_dt64_ns(summary_df["date"])).reset_index(drop=True)
    elif isinstance(summary_df.index, pd.DatetimeIndex):
        dates = pd.Series(_as_dt64_ns(summary_df.index)).reset_index(drop=True)
    else:
        raise ValueError("Summary DataFrame must have a DatetimeIndex, 'date', or 'days' column.")

    d0 = pd.Timestamp(_coerce_date(start_date)) if start_date is not None else dates.iloc[0]
    if ("date" in summary_df.columns or isinstance(summary_df.index, pd.DatetimeIndex)) and (
        abs((dates.iloc[0] - d0).total_seconds()) > 86400.0 * 365.0
    ):
        d0 = dates.iloc[0]
    days = (dates - d0).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0
    return days, dates


def align_summary_to_schedule_days(
    summary_df: pd.DataFrame,
    schedule_days: Sequence[float],
    start_date: dt.date | str | None = EGG_START_DATE,
    tol_days: float = 1e-3,
) -> pd.DataFrame:
    """Filter and snap an OPM summary DataFrame strictly onto exact scheduled report days."""
    target_days = sorted({float(d) for d in schedule_days})
    if not target_days:
        raise ValueError("schedule_days must be non-empty.")
    if summary_df.empty:
        raise ValueError("summary_df is empty; cannot align to scheduled report days.")

    df = summary_df.copy()
    if isinstance(df.index, pd.DatetimeIndex) and "date" not in df.columns:
        df = df.reset_index().rename(columns={df.index.name or "index": "date"})
    else:
        df = df.reset_index(drop=True)

    if "days" in df.columns:
        raw_days = pd.to_numeric(df["days"], errors="coerce").to_numpy(dtype=np.float64)
    elif "date" in df.columns:
        dates = pd.Series(_as_dt64_ns(df["date"])).reset_index(drop=True)
        d0 = pd.Timestamp(_coerce_date(start_date)) if start_date is not None else dates.iloc[0]
        raw_days = (dates - d0).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0
    else:
        raise ValueError("summary_df must contain a DatetimeIndex, 'date', or 'days' column.")

    finite_mask = np.isfinite(raw_days)
    tol = float(tol_days)
    picked_indices: list[int] = []
    missing: list[float] = []

    for d_sched in target_days:
        diffs = np.abs(raw_days - d_sched)
        hit_idx = np.flatnonzero(finite_mask & (diffs <= tol))
        if hit_idx.size == 0:
            missing.append(d_sched)
            continue
        best_dist = float(np.min(diffs[hit_idx]))
        tied = hit_idx[diffs[hit_idx] <= best_dist + 1e-12]
        picked_indices.append(int(tied[-1]))

    if missing:
        raise ValueError(f"Summary missing {len(missing)} scheduled day(s) within tol={tol}d: {missing[:10]}")

    out = df.iloc[picked_indices].reset_index(drop=True).copy()
    out["days"] = np.array(target_days, dtype=np.float64)
    if start_date is not None:
        start_ts = pd.Timestamp(_coerce_date(start_date))
        out["date"] = pd.to_datetime([start_ts + pd.Timedelta(days=float(d)) for d in target_days]).astype(
            "datetime64[ns]"
        )
    elif "date" in out.columns:
        out["date"] = _as_dt64_ns(out["date"])
    return out


# ---------------------------------------------------------------------------
# Twin Isolation & Injection Schedule
# ---------------------------------------------------------------------------


def validate_twin_isolation(truth_id: int, prior_ids: Sequence[int]) -> None:
    """Validate that ``truth_id`` is strictly excluded from ``prior_ids`` and no duplicates exist."""
    prior_list = [int(p) for p in prior_ids]
    if not prior_list:
        raise ValueError("prior_ids must be non-empty.")
    if int(truth_id) in prior_list:
        raise ValueError(f"Twin-experiment isolation violation: truth_id={truth_id} appears in prior_ids={prior_list}.")
    if len(set(prior_list)) != len(prior_list):
        raise ValueError(f"Duplicate realization IDs found in prior_ids={prior_list}.")


def generate_egg_injection_schedule(
    start_date: dt.date | str = EGG_START_DATE,
    total_days: int = EGG_END_DAYS,
    step_days: int = EGG_STEP_DAYS,
    change_interval_days: int = 180,
    seed: int = 2026,
    min_rate_sm3d: float = 40.0,
    max_rate_sm3d: float = 120.0,
    injectors: Sequence[str] = EGG_INJECTORS,
) -> pd.DataFrame:
    """Generate a deterministic multi-step Egg Model water-injection schedule."""
    if total_days <= 0 or step_days <= 0 or change_interval_days <= 0:
        raise ValueError("total_days, step_days, and change_interval_days must be positive.")
    if min_rate_sm3d < 0.0 or max_rate_sm3d <= min_rate_sm3d:
        raise ValueError("Expected 0 <= min_rate_sm3d < max_rate_sm3d.")

    d0 = _coerce_date(start_date)
    rng = np.random.default_rng(int(seed))
    day_vals = list(range(0, int(total_days) + 1, int(step_days)))
    if day_vals[-1] != int(total_days):
        day_vals.append(int(total_days))

    block_indices = [0 if d == 0 else int((d - 1) // int(change_interval_days)) for d in day_vals]
    n_blocks = max(block_indices) + 1
    mid = 0.5 * (min_rate_sm3d + max_rate_sm3d)
    half = 0.5 * (max_rate_sm3d - min_rate_sm3d)

    rates_by_inj: dict[str, np.ndarray] = {}
    for j, inj in enumerate(injectors):
        phase = 2.0 * np.pi * j / max(len(injectors), 1)
        block_vals = np.empty(n_blocks, dtype=np.float64)
        for b in range(n_blocks):
            base = mid + 0.45 * half * np.sin(0.9 * b + phase)
            jitter = rng.uniform(-0.55 * half, 0.55 * half)
            block_vals[b] = float(np.clip(base + jitter, min_rate_sm3d, max_rate_sm3d))
        rates_by_inj[inj] = np.round(block_vals, 3)

    rows: list[dict[str, Any]] = []
    for s, (day, b_idx) in enumerate(zip(day_vals, block_indices, strict=True)):
        cur_date = d0 + dt.timedelta(days=day)
        row: dict[str, Any] = {
            "step": s,
            "days": day,
            "date": pd.Timestamp(cur_date),
        }
        for inj in injectors:
            row[inj] = float(rates_by_inj[inj][b_idx])
        rows.append(row)
    out = pd.DataFrame(rows)
    out["date"] = _as_dt64_ns(out["date"])
    return out


# ---------------------------------------------------------------------------
# Eclipse Deck Builder & Zero-Leakage Verifier
# ---------------------------------------------------------------------------


def _resolve_perm_posix(perm_include_path: Path | str, base_path: Path) -> str:
    """Resolve a permeability INCLUDE path to absolute POSIX when present on disk."""
    p = Path(perm_include_path)
    if p.is_file():
        return p.resolve().as_posix()
    rel = base_path.parent / p
    if rel.is_file():
        return rel.resolve().as_posix()
    return str(perm_include_path).replace("\\", "/")


def _format_perm_include_line(perm_include_path: Path | str, base_path: Path | None = None) -> str:
    p = (
        _resolve_perm_posix(perm_include_path, base_path)
        if base_path is not None
        else str(perm_include_path).replace("\\", "/")
    )
    return f"  '{p}' /"


def _extract_inline_rest(raw_line: str) -> str:
    cleaned = strip_eclipse_comment(raw_line).strip()
    parts = cleaned.split(None, 1)
    if not parts:
        return ""
    inline_rest = parts[1] if len(parts) > 1 else ""
    if parts[0].endswith("/"):
        inline_rest = "/" + (" " + inline_rest if inline_rest else "")
    return inline_rest


def _extract_existing_schedule_well_blocks(
    lines: Sequence[str],
    base_path: Path | None = None,
    path_aliases: dict[str, str] | None = None,
) -> tuple[list[str], list[str]]:
    """Extract the first complete WELSPECS and COMPDAT blocks (expanding SCHEDULE INCLUDEs)."""
    welspecs: list[str] = []
    compdat: list[str] = []
    welspecs_done = False
    compdat_done = False

    def _scan(src_lines: Sequence[str], cur_file: Path | None, in_sched_init: bool, depth: int) -> None:
        nonlocal welspecs_done, compdat_done
        if depth > 5 or (welspecs_done and compdat_done):
            return
        in_sched = in_sched_init
        active_kw: str | None = None
        i = 0
        n = len(src_lines)
        while i < n:
            raw_line = src_lines[i]
            i += 1
            kw = _extract_keyword(raw_line)
            if kw in _EGG_SECTIONS:
                in_sched = kw == "SCHEDULE"
                active_kw = None
                continue
            if not in_sched:
                continue
            if active_kw is None and kw == "INCLUDE" and cur_file is not None and base_path is not None:
                rec, i = read_single_record(
                    src_lines, i, inline_rest=_extract_inline_rest(raw_line), allow_unquoted_path=True
                )
                toks = tokenize_record(rec) if rec else []
                raw_inc = str(toks[0]).strip() if toks and toks[0] is not None else ""
                if raw_inc:
                    resolved = resolve_include_path(raw_inc, cur_file, base_path.parent, path_aliases)
                    if resolved is not None and resolved.is_file():
                        inc_lines = resolved.read_text(encoding="utf-8", errors="ignore").splitlines()
                        _scan(inc_lines, resolved, True, depth + 1)
                continue
            if active_kw is None and kw == "WELSPECS":
                active_kw = "WELSPECS" if not welspecs_done else "SKIP_WELSPECS"
                continue
            if active_kw is None and kw == "COMPDAT":
                active_kw = "COMPDAT" if not compdat_done else "SKIP_COMPDAT"
                continue
            if active_kw is not None:
                cleaned = strip_eclipse_comment(raw_line).strip()
                if cleaned == "/":
                    if active_kw == "WELSPECS":
                        welspecs_done = True
                    elif active_kw == "COMPDAT":
                        compdat_done = True
                    active_kw = None
                    continue
                if cleaned:
                    if active_kw == "WELSPECS":
                        welspecs.append(raw_line.rstrip("\n"))
                    elif active_kw == "COMPDAT":
                        compdat.append(raw_line.rstrip("\n"))

    _scan(lines, base_path, False, 0)
    return welspecs, compdat


def _default_welspecs_lines() -> list[str]:
    return [f"  '{name}' '{grp}' {i} {j} 1* '{phase}' /" for name, grp, i, j, phase in _DEFAULT_WELSPECS]


def _default_compdat_lines() -> list[str]:
    return [f"  '{name}' {i} {j} 1 7 'OPEN' 1* 1* 0.15 /" for name, _grp, i, j, _phase in _DEFAULT_WELSPECS]


def _format_summary_keyword_lines(keyword: str) -> list[str]:
    """Format an Eclipse SUMMARY vector (well vectors require a trailing ``/`` line)."""
    kw = keyword.strip().upper()
    if kw in _EGG_WELL_SUMMARY_SET:
        return [kw, "  /"]
    return [kw]


def _is_perm_include_target(line: str) -> bool:
    """Return True if a GRID INCLUDE target basename references ``PERM*`` or ``mDARCY*``."""
    cleaned = strip_eclipse_comment(line).strip()
    if not cleaned:
        return False
    toks = tokenize_record(cleaned.rstrip("/").strip())
    raw_target = str(toks[0]).strip() if toks and toks[0] is not None else cleaned
    raw_target = raw_target.strip().strip("'").rstrip("/\\")
    if not raw_target:
        return False
    basename = re.split(r"[/\\]", raw_target)[-1].upper()
    return ("PERM" in basename) or ("MDARCY" in basename)


def build_egg_realization_deck(
    base_deck_path: Path | str,
    perm_include_path: Path | str,
    output_deck_path: Path | str,
    schedule_df: pd.DataFrame,
    t_cut_days: int = EGG_TCUT_DAYS,
    frozen_post_tcut: bool = False,
    prod_bhp_bara: float = 395.0,
    inj_bhp_limit_bara: float = 500.0,
    write_rptrst: bool = False,
    injectors: Sequence[str] = EGG_INJECTORS,
    producers: Sequence[str] = EGG_PRODUCERS,
) -> Path:
    """Build a clean Egg Model Eclipse ``.DATA`` deck for one permeability realization."""
    base_path = Path(base_deck_path)
    out_path = Path(output_deck_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if base_path.is_file():
        raw_lines = base_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    else:
        raise FileNotFoundError(f"Base Egg deck not found: {base_path}")

    sched = schedule_df.copy().sort_values("days", kind="mergesort").reset_index(drop=True)
    if "days" not in sched.columns or "date" not in sched.columns:
        raise ValueError("schedule_df must contain 'days' and 'date' columns.")
    if sched.empty:
        raise ValueError("schedule_df must be non-empty.")
    for inj in injectors:
        if inj not in sched.columns:
            raise ValueError(f"Injector column {inj!r} missing from schedule_df.")

    deck_start_date = _coerce_date(sched["date"].iloc[0])
    deck_start_str = format_eclipse_date(deck_start_date)
    inj_bhp_str = f"{float(inj_bhp_limit_bara):.1f}"

    path_aliases: dict[str, str] = {}
    i_scan = 0
    n_raw = len(raw_lines)
    while i_scan < n_raw:
        raw_scan = raw_lines[i_scan]
        kw_s = _extract_keyword(raw_scan)
        i_scan += 1
        if kw_s == "SCHEDULE":
            break
        if kw_s == "PATHS":
            gen = iter_records(raw_lines, i_scan, inline_rest=_extract_inline_rest(raw_scan))
            try:
                while True:
                    toks = tokenize_record(next(gen))
                    if len(toks) >= 2 and toks[0] and toks[1]:
                        path_aliases[str(toks[0]).upper()] = str(toks[1]).strip()
            except StopIteration as stop:
                i_scan = stop.value

    welspecs_lines, compdat_lines = _extract_existing_schedule_well_blocks(
        raw_lines, base_path=base_path, path_aliases=path_aliases
    )
    if not welspecs_lines:
        welspecs_lines = _default_welspecs_lines()
    if not compdat_lines:
        compdat_lines = _default_compdat_lines()

    out_lines: list[str] = []
    cur_section = "PREAMBLE"
    start_rewritten = False
    perm_inserted = False
    summary_seen = False
    existing_summary_kws: set[str] = set()

    i = 0
    while i < n_raw:
        line = raw_lines[i]
        i += 1
        kw = _extract_keyword(line)
        inline_rest = _extract_inline_rest(line)

        if kw in _EGG_SECTIONS:
            if cur_section == "RUNSPEC" and not start_rewritten:
                out_lines.append("")
                out_lines.append("START")
                out_lines.append(f"  {deck_start_str}")
                out_lines.append("")
                start_rewritten = True
            if cur_section == "GRID" and not perm_inserted:
                out_lines.append("")
                out_lines.append("INCLUDE")
                out_lines.append(_format_perm_include_line(perm_include_path, base_path))
                out_lines.append("")
                perm_inserted = True
            if cur_section == "SUMMARY" and summary_seen:
                for req in EGG_REQUIRED_SUMMARY_VECTORS:
                    if req not in existing_summary_kws:
                        out_lines.extend(_format_summary_keyword_lines(req))
                out_lines.append("")
            cur_section = kw
            if cur_section == "SCHEDULE":
                break
            if cur_section == "SUMMARY":
                summary_seen = True
            out_lines.append(line)
            continue

        if cur_section == "RUNSPEC" and kw == "START":
            _, i = read_single_record(raw_lines, i, inline_rest=inline_rest)
            out_lines.append("START")
            out_lines.append(f"  {deck_start_str}")
            start_rewritten = True
            continue

        if cur_section == "SUMMARY" and kw is not None:
            existing_summary_kws.add(kw)

        if kw == "INCLUDE":
            rec, i = read_single_record(raw_lines, i, inline_rest=inline_rest, allow_unquoted_path=True)
            toks = tokenize_record(rec) if rec else []
            raw_inc = str(toks[0]).strip() if toks and toks[0] is not None else ""
            if not raw_inc:
                continue
            if cur_section == "GRID" and _is_perm_include_target(raw_inc):
                if not perm_inserted:
                    out_lines.append("INCLUDE")
                    out_lines.append(_format_perm_include_line(perm_include_path, base_path))
                    perm_inserted = True
                continue
            resolved = resolve_include_path(raw_inc, base_path, base_path.parent, path_aliases)
            if resolved is not None and resolved.is_file():
                target_str = resolved.resolve().as_posix()
            else:
                target_str = raw_inc.replace("\\", "/")
            out_lines.append("INCLUDE")
            out_lines.append(f"  '{target_str}' /")
            continue

        out_lines.append(line)

    if not start_rewritten:
        runspec_idx = next(
            (idx_r for idx_r, ln in enumerate(out_lines) if _extract_keyword(ln) == "RUNSPEC"),
            None,
        )
        start_block = ["START", f"  {deck_start_str}"]
        if runspec_idx is not None:
            out_lines[runspec_idx + 1 : runspec_idx + 1] = start_block
        else:
            out_lines = ["RUNSPEC", *start_block, ""] + out_lines

    if not perm_inserted:
        out_lines.append("")
        out_lines.append("GRID")
        out_lines.append("INCLUDE")
        out_lines.append(_format_perm_include_line(perm_include_path, base_path))
        out_lines.append("")

    if not summary_seen:
        out_lines.append("")
        out_lines.append("SUMMARY")
        for req in EGG_REQUIRED_SUMMARY_VECTORS:
            out_lines.extend(_format_summary_keyword_lines(req))
        out_lines.append("")
    elif cur_section == "SUMMARY":
        for req in EGG_REQUIRED_SUMMARY_VECTORS:
            if req not in existing_summary_kws:
                out_lines.extend(_format_summary_keyword_lines(req))
        out_lines.append("")

    out_lines.append("SCHEDULE")
    if write_rptrst:
        out_lines.append("RPTRST")
        out_lines.append("  'BASIC=2' /")
        out_lines.append("")

    out_lines.append("WELSPECS")
    out_lines.extend(welspecs_lines)
    out_lines.append("/")
    out_lines.append("")
    out_lines.append("COMPDAT")
    out_lines.extend(compdat_lines)
    out_lines.append("/")
    out_lines.append("")

    out_lines.append("WCONPROD")
    for prod in producers:
        out_lines.append(f"  '{prod}' 'OPEN' 'BHP' 5* {float(prod_bhp_bara):.3f} /")
    out_lines.append("/")
    out_lines.append("")

    pre_sched = sched.loc[sched["days"] <= t_cut_days].copy()
    post_sched = sched.loc[sched["days"] > t_cut_days].copy()
    if pre_sched.empty:
        raise ValueError(f"schedule_df has no rows with days <= t_cut_days={t_cut_days}.")

    prev_rates: dict[str, float] | None = None
    for _idx, row in pre_sched.iterrows():
        cur_date = _coerce_date(row["date"])
        cur_rates = {inj: float(row[inj]) for inj in injectors}
        if prev_rates is None or any(abs(cur_rates[inj] - prev_rates[inj]) > 1e-9 for inj in injectors):
            out_lines.append("WCONINJE")
            for inj in injectors:
                out_lines.append(f"  '{inj}' 'WATER' 'OPEN' 'RATE' {cur_rates[inj]:.3f} 1* {inj_bhp_str} /")
            out_lines.append("/")
            prev_rates = cur_rates
        if int(row["days"]) > 0:
            out_lines.append("DATES")
            out_lines.append(f"  {format_eclipse_date(cur_date)}")
            out_lines.append("/")

    if frozen_post_tcut:
        trail_start = float(t_cut_days) - 30.0
        trail = pre_sched.loc[(pre_sched["days"] > trail_start) & (pre_sched["days"] <= float(t_cut_days))]
        if trail.empty:
            trail = pre_sched.tail(1)
        frozen_rates = {inj: float(trail[inj].mean()) for inj in injectors}
        out_lines.append("")
        out_lines.append("WCONINJE")
        for inj in injectors:
            out_lines.append(f"  '{inj}' 'WATER' 'OPEN' 'RATE' {frozen_rates[inj]:.3f} 1* {inj_bhp_str} /")
        out_lines.append("/")

    out_lines.append("")
    out_lines.append(POST_TCUT_FORECAST_MARKER)
    out_lines.append("")

    for _, row in post_sched.iterrows():
        cur_date = _coerce_date(row["date"])
        if not frozen_post_tcut:
            cur_rates = {inj: float(row[inj]) for inj in injectors}
            if prev_rates is None or any(abs(cur_rates[inj] - prev_rates[inj]) > 1e-9 for inj in injectors):
                out_lines.append("WCONINJE")
                for inj in injectors:
                    out_lines.append(f"  '{inj}' 'WATER' 'OPEN' 'RATE' {cur_rates[inj]:.3f} 1* {inj_bhp_str} /")
                out_lines.append("/")
                prev_rates = cur_rates
        out_lines.append("DATES")
        out_lines.append(f"  {format_eclipse_date(cur_date)}")
        out_lines.append("/")

    out_lines.append("")
    out_lines.append("END")
    atomic_write_text("\n".join(out_lines) + "\n", out_path, encoding="utf-8")
    return out_path


def verify_egg_deck_zero_leakage(
    deck_path: Path | str,
    frozen_post_tcut: bool = True,
) -> dict[str, Any]:
    """Verify an Egg Model Eclipse deck contains ``POST_TCUT_FORECAST_MARKER`` and zero post-``T_cut`` leakage."""
    p = Path(deck_path)
    if not p.is_file():
        raise FileNotFoundError(f"Deck file not found: {p}")

    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    marker_idx: int | None = None
    for idx, line in enumerate(lines):
        if POST_TCUT_FORECAST_MARKER in line:
            marker_idx = idx
            break

    if marker_idx is None:
        raise AssertionError(f"Missing required POST_TCUT_FORECAST_MARKER in Egg deck: {p}")

    post_lines = lines[marker_idx + 1 :]
    forbidden_found: list[tuple[int, str]] = []
    n_post_dates = 0
    banned = set(_EGG_FORBIDDEN_POST_TCUT) if frozen_post_tcut else set(FORBIDDEN_POST_TCUT_KEYWORDS)

    i = 0
    n_post = len(post_lines)
    while i < n_post:
        raw = post_lines[i]
        line_no = marker_idx + 2 + i
        i += 1
        kw = _extract_keyword(raw)
        if kw == "DATES":
            inline_rest = _extract_inline_rest(raw)
            gen = iter_records(post_lines, i, inline_rest=inline_rest)
            try:
                while True:
                    next(gen)
                    n_post_dates += 1
            except StopIteration as stop:
                i = stop.value
            continue
        if kw in banned:
            forbidden_found.append((line_no, kw))

    if forbidden_found:
        details = ", ".join(f"line {ln}: {kw}" for ln, kw in forbidden_found[:10])
        raise AssertionError(f"Post-T_cut leakage detected in {p} (frozen_post_tcut={frozen_post_tcut}): {details}")

    return {
        "deck_path": str(p),
        "marker_line": marker_idx + 1,
        "frozen_post_tcut": bool(frozen_post_tcut),
        "n_post_tcut_dates": int(n_post_dates),
        "forbidden_hits": 0,
        "ok": True,
    }


_WCONINJE_VALID_FLUIDS = frozenset({"WATER", "GAS", "OIL", "STEAM", "SOLVENT", "WAT"})
_WCONINJE_VALID_STATUSES = frozenset({"OPEN", "STOP", "SHUT", "AUTO"})
_WCONINJE_VALID_MODES = frozenset({"RATE", "RESV", "BHP", "THP", "GRUP"})


def _is_valid_wconinje_record(chunk: str) -> bool:
    """Return True iff ``chunk`` is a demonstrably pure, quoted-well ``WCONINJE`` data record."""
    rec = chunk.strip()
    if not rec:
        return False
    # Require a properly closed non-empty single-quoted well name so unquoted keyword-led
    # records (e.g. ``WCONPROD 'P1' 'SHUT'``, ``WELOPEN ...``, ``INCLUDE ...``) never pass.
    if re.match(r"^'[^']+'(?:\s|$)", rec) is None:
        return False
    toks = tokenize_record(rec, expand_value_repeats=True)
    if len(toks) < 2 or not toks[0] or toks[1] is None:
        return False
    if str(toks[1]).upper() not in _WCONINJE_VALID_FLUIDS:
        return False
    if len(toks) > 2 and toks[2] is not None and str(toks[2]).upper() not in _WCONINJE_VALID_STATUSES:
        return False
    if len(toks) > 3 and toks[3] is not None and str(toks[3]).upper() not in _WCONINJE_VALID_MODES:
        return False
    return all(num_tok is None or _safe_float(num_tok) is not None for num_tok in toks[4:])


def _is_pure_wconinje_tail(tail: Sequence[str]) -> bool:
    """Return True iff ``tail`` contains solely a single closed ``WCONINJE`` block (plus blanks/comments)."""
    n = len(tail)
    i = 0
    while i < n and not strip_eclipse_comment(tail[i]).strip():
        i += 1
    if i >= n:
        return False
    first_raw = tail[i]
    if _extract_keyword(first_raw) != "WCONINJE":
        return False
    inline_rest = _extract_inline_rest(first_raw)

    buf: list[str] = []
    closed = False
    n_records = 0

    def _consume_segment(seg: str) -> tuple[bool, bool, str]:
        nonlocal buf, n_records
        raw_seg = strip_eclipse_comment(seg).strip()
        if not raw_seg:
            return True, False, ""
        slash_idx = find_unquoted_slash(raw_seg)
        if not buf and not raw_seg.startswith("'") and not raw_seg.startswith("/"):
            return False, False, ""
        while slash_idx != -1:
            before = raw_seg[:slash_idx]
            after = raw_seg[slash_idx + 1 :]
            chunk = (" ".join(buf) + " " + before).strip()
            buf = []
            if not chunk:
                return True, True, after.strip()
            if not _is_valid_wconinje_record(chunk):
                return False, False, ""
            n_records += 1
            raw_seg = after.strip()
            if raw_seg and not raw_seg.startswith("'") and not raw_seg.startswith("/"):
                return False, False, ""
            slash_idx = find_unquoted_slash(raw_seg)
        if raw_seg:
            buf.append(raw_seg)
        return True, False, ""

    i += 1
    if inline_rest:
        ok, closed, leftover = _consume_segment(inline_rest)
        if not ok or (closed and leftover):
            return False
    while not closed and i < n:
        ok, closed, leftover = _consume_segment(tail[i])
        i += 1
        if not ok or (closed and leftover):
            return False
    if not closed or n_records == 0:
        return False
    while i < n:
        if strip_eclipse_comment(tail[i]).strip():
            return False
        i += 1
    return True


def _strip_trailing_pre_marker_freeze(pre_lines: Sequence[str]) -> list[str]:
    """Drop trailing pure ``WCONINJE`` block emitted after the last ``DATES`` block before marker."""
    lines = [ln.rstrip() for ln in pre_lines]
    while lines and not lines[-1].strip():
        lines.pop()
    last_dates_end = -1
    idx = 0
    n_lines = len(lines)
    while idx < n_lines:
        raw = lines[idx]
        idx += 1
        if _extract_keyword(raw) == "DATES":
            gen = iter_records(lines, idx, inline_rest=_extract_inline_rest(raw))
            try:
                while True:
                    next(gen)
            except StopIteration as stop:
                idx = stop.value
            last_dates_end = idx
    if last_dates_end >= 0 and last_dates_end < len(lines) and _is_pure_wconinje_tail(lines[last_dates_end:]):
        lines = lines[:last_dates_end]
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def build_egg_counterfactual_deck(
    base_deck_path: Path | str,
    perm_include_path: Path | str,
    output_deck_path: Path | str,
    pre_tcut_schedule_df: pd.DataFrame,
    post_tcut_rates_df: pd.DataFrame,
    t_cut_days: int = EGG_TCUT_DAYS,
    prod_bhp_bara: float = 395.0,
    inj_bhp_limit_bara: float = 500.0,
    injectors: Sequence[str] = EGG_INJECTORS,
    producers: Sequence[str] = EGG_PRODUCERS,
) -> Path:
    """Build an Eclipse ``.DATA`` deck with identical pre-``T_cut`` history and counterfactual post-``T_cut`` rates."""
    pre_sched = pre_tcut_schedule_df.loc[pre_tcut_schedule_df["days"] <= float(t_cut_days)].copy()
    pre_sched = pre_sched.sort_values("days", kind="mergesort").reset_index(drop=True)
    if pre_sched.empty:
        raise ValueError(f"pre_tcut_schedule_df has no rows with days <= t_cut_days={t_cut_days}.")

    post_sched = post_tcut_rates_df.loc[post_tcut_rates_df["days"] > float(t_cut_days)].copy()
    post_sched = post_sched.sort_values("days", kind="mergesort").reset_index(drop=True)
    if post_sched.empty:
        raise ValueError(f"post_tcut_rates_df has no rows with days > t_cut_days={t_cut_days}.")
    for inj in injectors:
        if inj not in post_sched.columns:
            raise ValueError(f"Injector column {inj!r} missing from post_tcut_rates_df.")

    out_path = Path(output_deck_path)
    build_egg_realization_deck(
        base_deck_path=base_deck_path,
        perm_include_path=perm_include_path,
        output_deck_path=out_path,
        schedule_df=pre_sched,
        t_cut_days=t_cut_days,
        frozen_post_tcut=False,
        prod_bhp_bara=prod_bhp_bara,
        inj_bhp_limit_bara=inj_bhp_limit_bara,
        injectors=injectors,
        producers=producers,
    )

    lines = out_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    marker_idx = next(i for i, ln in enumerate(lines) if POST_TCUT_FORECAST_MARKER in ln)
    prefix = lines[: marker_idx + 1]
    inj_bhp_str = f"{float(inj_bhp_limit_bara):.1f}"

    post_lines: list[str] = [""]
    prev_rates: dict[str, float] | None = None
    for _, row in post_sched.iterrows():
        cur_date = _coerce_date(row["date"])
        cur_rates = {inj: float(row[inj]) for inj in injectors}
        if prev_rates is None or any(abs(cur_rates[inj] - prev_rates[inj]) > 1e-9 for inj in injectors):
            post_lines.append("WCONINJE")
            for inj in injectors:
                post_lines.append(f"  '{inj}' 'WATER' 'OPEN' 'RATE' {cur_rates[inj]:.3f} 1* {inj_bhp_str} /")
            post_lines.append("/")
            prev_rates = cur_rates
        post_lines.append("DATES")
        post_lines.append(f"  {format_eclipse_date(cur_date)}")
        post_lines.append("/")
    post_lines.extend(["", "END"])
    atomic_write_text("\n".join(prefix + post_lines) + "\n", out_path, encoding="utf-8")
    return out_path


def verify_counterfactual_deck_causality(
    deck_path: Path | str,
    ref_pre_tcut_deck_path: Path | str,
    total_inj_cap_sm3d: float,
    inj_min_sm3d: float = 40.0,
    inj_max_sm3d: float = 120.0,
    injectors: Sequence[str] = EGG_INJECTORS,
    tol: float = 1e-3,
    equality_total_inj: bool = False,
) -> dict[str, Any]:
    """Verify counterfactual deck preserves pre-``T_cut`` schedule and obeys post-``T_cut`` constraints."""
    p = Path(deck_path)
    ref_p = Path(ref_pre_tcut_deck_path)
    if not p.is_file():
        raise FileNotFoundError(f"Counterfactual deck not found: {p}")
    if not ref_p.is_file():
        raise FileNotFoundError(f"Reference pre-T_cut deck not found: {ref_p}")

    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    ref_lines = ref_p.read_text(encoding="utf-8", errors="ignore").splitlines()

    m_idx = next((i for i, ln in enumerate(lines) if POST_TCUT_FORECAST_MARKER in ln), None)
    r_idx = next((i for i, ln in enumerate(ref_lines) if POST_TCUT_FORECAST_MARKER in ln), None)
    if m_idx is None:
        raise AssertionError(f"Missing POST_TCUT_FORECAST_MARKER in counterfactual deck: {p}")
    if r_idx is None:
        raise AssertionError(f"Missing POST_TCUT_FORECAST_MARKER in reference deck: {ref_p}")

    pre_cmp = _strip_trailing_pre_marker_freeze(lines[:m_idx])
    ref_cmp = _strip_trailing_pre_marker_freeze(ref_lines[:r_idx])
    if pre_cmp != ref_cmp:
        first_diff = next(
            (idx for idx, (a, b) in enumerate(zip(pre_cmp, ref_cmp, strict=False)) if a != b),
            min(len(pre_cmp), len(ref_cmp)),
        )
        raise AssertionError(f"Pre-T_cut deck mismatch at line {first_diff + 1} between {p.name} and {ref_p.name}.")

    post_lines = lines[m_idx + 1 :]
    forbidden_kws = {"WCONHIST", "GCONHIST", "INCLUDE"}
    inj_set = {w.upper() for w in injectors}
    active_rates: dict[str, float] = {}
    pre_lines = lines[:m_idx]
    j = 0
    n_pre = len(pre_lines)
    while j < n_pre:
        raw_pre = pre_lines[j]
        kw_pre = _extract_keyword(raw_pre)
        j += 1
        if kw_pre == "WCONINJE":
            gen = iter_records(pre_lines, j, inline_rest=_extract_inline_rest(raw_pre))
            try:
                while True:
                    toks = tokenize_record(next(gen), expand_value_repeats=True)
                    if len(toks) >= 5 and toks[0] is not None:
                        w_name = str(toks[0]).strip().upper()
                        if w_name in inj_set and toks[4] is not None:
                            rate_val = _safe_float(toks[4])
                            if rate_val is None:
                                raise AssertionError(
                                    f"Invalid or non-finite pre-T_cut WCONINJE rate {toks[4]!r} "
                                    f"for injector {w_name} in {p}."
                                )
                            active_rates[w_name] = rate_val
            except StopIteration as stop:
                j = stop.value
    n_blocks = 0
    max_block_total = 0.0
    min_rate_seen = float("inf")
    max_rate_seen = float("-inf")

    i = 0
    n_post = len(post_lines)
    while i < n_post:
        raw = post_lines[i]
        i += 1
        kw = _extract_keyword(raw)
        if kw in forbidden_kws:
            raise AssertionError(f"Forbidden post-T_cut keyword {kw!r} found at line {m_idx + 1 + i} in {p}.")
        if kw == "WCONINJE":
            n_blocks += 1
            block_rates: dict[str, float] = {}
            gen = iter_records(post_lines, i, inline_rest=_extract_inline_rest(raw))
            try:
                while True:
                    toks = tokenize_record(next(gen), expand_value_repeats=True)
                    if len(toks) >= 5 and toks[0] is not None:
                        w_name = str(toks[0]).strip().upper()
                        if w_name in inj_set and toks[4] is not None:
                            rate = _safe_float(toks[4])
                            if rate is None:
                                raise AssertionError(
                                    f"Invalid or non-finite post-T_cut WCONINJE rate {toks[4]!r} "
                                    f"for injector {w_name} in {p}."
                                )
                            if rate < float(inj_min_sm3d) - float(tol) or rate > float(inj_max_sm3d) + float(tol):
                                raise AssertionError(
                                    f"Post-T_cut injector {w_name} rate {rate:.3f} outside bounds "
                                    f"[{inj_min_sm3d}, {inj_max_sm3d}] (tol={tol})."
                                )
                            block_rates[w_name] = rate
                            active_rates[w_name] = rate
                            min_rate_seen = min(min_rate_seen, rate)
                            max_rate_seen = max(max_rate_seen, rate)
            except StopIteration as stop:
                i = stop.value
            if block_rates:
                tot_rate = float(sum(active_rates.values()))
                max_block_total = max(max_block_total, tot_rate)
                if tot_rate > float(total_inj_cap_sm3d) + float(tol):
                    raise AssertionError(
                        f"Post-T_cut total injection {tot_rate:.3f} exceeds capacity "
                        f"{total_inj_cap_sm3d:.3f} (tol={tol})."
                    )
                if equality_total_inj:
                    if len(active_rates) != len(inj_set):
                        missing = sorted(inj_set - set(active_rates))
                        raise AssertionError(
                            f"Post-T_cut equality check incomplete; missing active injector rates for: {missing}."
                        )
                    if abs(tot_rate - float(total_inj_cap_sm3d)) > float(tol):
                        raise AssertionError(
                            f"Post-T_cut total injection {tot_rate:.3f} violates equality cap "
                            f"{total_inj_cap_sm3d:.3f} (tol={tol})."
                        )

    return {
        "deck_path": str(p),
        "marker_line": m_idx + 1,
        "n_post_wconinje_blocks": int(n_blocks),
        "max_block_total_sm3d": float(max_block_total),
        "min_rate_sm3d": float(min_rate_seen) if n_blocks > 0 else float("nan"),
        "max_rate_sm3d": float(max_rate_seen) if n_blocks > 0 else float("nan"),
        "ok": True,
    }


def evaluate_egg_counterfactual_policies(
    policy_summaries: dict[str, pd.DataFrame],
    baseline_key: str,
    t_cut_days: int = EGG_TCUT_DAYS,
    water_cost_ratio: float = 0.05,
    surrogate_preds: dict[str, dict[str, float]] | None = None,
    runtime_secs: dict[str, float] | None = None,
    producers: Sequence[str] = EGG_PRODUCERS,
    injectors: Sequence[str] = EGG_INJECTORS,
) -> pd.DataFrame:
    """Evaluate counterfactual OPM policies with exact pre-``T_cut`` cumulative oil conservation checks."""
    if baseline_key not in policy_summaries:
        raise KeyError(f"baseline_key={baseline_key!r} not found in policy_summaries.")

    def _compute_totals(df: pd.DataFrame) -> dict[str, float]:
        days, _ = _summary_days_and_dates(df)
        order = np.argsort(days, kind="mergesort")
        d = days[order]
        dt_arr = np.zeros_like(d, dtype=np.float64)
        if len(d) > 1:
            dt_arr[1:] = np.maximum(np.diff(d), 0.0)
            dt_arr[0] = 0.0 if abs(float(d[0])) <= 1e-9 else dt_arr[1]
        elif len(d) == 1:
            dt_arr[0] = 0.0 if abs(float(d[0])) <= 1e-9 else float(EGG_STEP_DAYS)

        fopr = np.zeros_like(d, dtype=np.float64)
        fwpr = np.zeros_like(d, dtype=np.float64)
        fwir = np.zeros_like(d, dtype=np.float64)
        for p in producers:
            co = _find_summary_col(df, "WOPR", p)
            cw = _find_summary_col(df, "WWPR", p)
            if co is not None:
                fopr += np.maximum(
                    pd.to_numeric(df[co], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)[order], 0.0
                )
            if cw is not None:
                fwpr += np.maximum(
                    pd.to_numeric(df[cw], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)[order], 0.0
                )
        for iw in injectors:
            ci = _find_summary_col(df, "WWIR", iw)
            if ci is not None:
                fwir += np.maximum(
                    pd.to_numeric(df[ci], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)[order], 0.0
                )

        pre_m = (d > 0.0) & (d <= float(t_cut_days))
        post_m = d > float(t_cut_days)
        if not np.any(post_m):
            raise ValueError(f"Summary contains zero post-T_cut rows for t_cut_days={t_cut_days}.")

        pre_oil_k = float(np.sum(fopr[pre_m] * dt_arr[pre_m])) / 1000.0
        post_oil_k = float(np.sum(fopr[post_m] * dt_arr[post_m])) / 1000.0
        post_wat_k = float(np.sum(fwpr[post_m] * dt_arr[post_m])) / 1000.0
        post_inj_k = float(np.sum(fwir[post_m] * dt_arr[post_m])) / 1000.0
        last_o = float(fopr[post_m][-1])
        last_w = float(fwpr[post_m][-1])
        final_wc_pct = 100.0 * last_w / max(last_o + last_w, 1e-9)
        cum_wor = post_wat_k / max(post_oil_k, 1e-9)
        npv_k = post_oil_k - float(water_cost_ratio) * post_wat_k
        return {
            "pre_oil_ksm3": pre_oil_k,
            "cum_oil_ksm3": post_oil_k,
            "cum_wat_ksm3": post_wat_k,
            "cum_inj_ksm3": post_inj_k,
            "final_field_wc_pct": final_wc_pct,
            "cum_wor": cum_wor,
            "npv_proxy_ksm3": npv_k,
        }

    base_t = _compute_totals(policy_summaries[baseline_key])
    rows: list[dict[str, Any]] = []
    for name, df in policy_summaries.items():
        cur = _compute_totals(df)
        if not np.isfinite(cur["pre_oil_ksm3"]) or not np.isfinite(base_t["pre_oil_ksm3"]):
            raise AssertionError(
                f"Pre-T_cut cumulative oil conservation violated for policy {name!r}: "
                f"non-finite pre-T_cut cumulative oil (policy={cur['pre_oil_ksm3']}, baseline={base_t['pre_oil_ksm3']})."
            )
        drift = abs(cur["pre_oil_ksm3"] - base_t["pre_oil_ksm3"])
        if not np.isfinite(drift) or drift > 1e-3:
            raise AssertionError(
                f"Pre-T_cut cumulative oil conservation violated for policy {name!r}: "
                f"drift={drift:.6f} kSm3 > 1e-3 kSm3."
            )
        row: dict[str, Any] = {
            "policy": name,
            "pre_tcut_oil_ksm3": cur["pre_oil_ksm3"],
            "pre_tcut_drift_ksm3": drift,
            "cum_oil_ksm3": cur["cum_oil_ksm3"],
            "cum_wat_ksm3": cur["cum_wat_ksm3"],
            "cum_inj_ksm3": cur["cum_inj_ksm3"],
            "delta_oil_ksm3": cur["cum_oil_ksm3"] - base_t["cum_oil_ksm3"],
            "delta_oil_pct": 100.0 * (cur["cum_oil_ksm3"] - base_t["cum_oil_ksm3"]) / max(base_t["cum_oil_ksm3"], 1e-9),
            "delta_wat_ksm3": cur["cum_wat_ksm3"] - base_t["cum_wat_ksm3"],
            "delta_wat_pct": 100.0 * (cur["cum_wat_ksm3"] - base_t["cum_wat_ksm3"]) / max(base_t["cum_wat_ksm3"], 1e-9),
            "final_field_wc_pct": cur["final_field_wc_pct"],
            "cum_wor": cur["cum_wor"],
            "npv_proxy_ksm3": cur["npv_proxy_ksm3"],
            "delta_npv_ksm3": cur["npv_proxy_ksm3"] - base_t["npv_proxy_ksm3"],
        }
        if surrogate_preds and name in surrogate_preds:
            sp = surrogate_preds[name]
            row["surrogate_oil_mean_ksm3"] = float(sp.get("optimized_oil_mean_ksm3", np.nan))
            row["surrogate_delta_oil_ksm3"] = float(sp.get("delta_oil_mean_ksm3", np.nan))
            row["surrogate_p90_oil_ksm3"] = float(sp.get("optimized_oil_p90_ksm3", np.nan))
        if runtime_secs and name in runtime_secs:
            row["runtime_sec"] = float(runtime_secs[name])
        rows.append(row)
    return pd.DataFrame(rows)
