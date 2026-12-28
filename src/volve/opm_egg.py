"""Pure-Python Egg Model OPM Flow twin-experiment deck builder, posterior weighting, and scoreboard utilities.

This module intentionally has **no hard top-level imports** of ``resdata``, ``res2df``,
``opm``, or ``torch`` so it runs safely on Windows and CI environments without OPM binaries.
Quote-aware Eclipse helpers and lazy summary readers are reused directly from
``volve.opm_norne``.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from volve.metrics import compute_well_mase, winkler_interval_score
from volve.opm_norne import (
    FORBIDDEN_POST_TCUT_KEYWORDS,
    POST_TCUT_FORECAST_MARKER,
    find_unquoted_slash,
    format_eclipse_date,
    iter_records,
    list_unrst_report_steps,
    read_opm_summary_dataframe,
    read_single_record,
    resolve_include_path,
    strip_eclipse_comment,
    tokenize_record,
)

__all__ = [
    "EGG_PRODUCERS",
    "EGG_INJECTORS",
    "EGG_TRUTH_REALIZATION",
    "EGG_PRIOR_REALIZATIONS",
    "EGG_START_DATE",
    "EGG_TCUT_DAYS",
    "EGG_END_DAYS",
    "EGG_STEP_DAYS",
    "EGG_CASE_MODES",
    "EGG_FIELD_SUMMARY_VECTORS",
    "EGG_WELL_SUMMARY_VECTORS",
    "EGG_REQUIRED_SUMMARY_VECTORS",
    "POST_TCUT_FORECAST_MARKER",
    "FORBIDDEN_POST_TCUT_KEYWORDS",
    "read_opm_summary_dataframe",
    "list_unrst_report_steps",
    "validate_twin_isolation",
    "generate_egg_injection_schedule",
    "align_summary_to_schedule_days",
    "build_egg_realization_deck",
    "build_egg_counterfactual_deck",
    "verify_egg_deck_zero_leakage",
    "verify_counterfactual_deck_causality",
    "evaluate_egg_counterfactual_policies",
    "synthesize_observed_egg_panel",
    "compute_pre_tcut_posterior_weights",
    "aggregate_ensemble_forecast",
    "compute_egg_scoreboard",
    "verify_egg_obs_conservation",
]

# ---------------------------------------------------------------------------
# Locked Egg Model Constants
# ---------------------------------------------------------------------------

EGG_PRODUCERS: Tuple[str, ...] = ("PROD1", "PROD2", "PROD3", "PROD4")
EGG_INJECTORS: Tuple[str, ...] = (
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
EGG_PRIOR_REALIZATIONS: Tuple[int, ...] = tuple(range(1, 21))
EGG_START_DATE: dt.date = dt.date(2010, 1, 1)
EGG_TCUT_DAYS: int = 2160
EGG_END_DAYS: int = 3600
EGG_STEP_DAYS: int = 10
EGG_CASE_MODES: Tuple[str, ...] = (
    "prior_frozen_inj",
    "posterior_frozen_inj",
    "oracle_geology_frozen_inj",
    "prior_oracle_inj",
)

EGG_FIELD_SUMMARY_VECTORS: Tuple[str, ...] = (
    "FOPR",
    "FWPR",
    "FWIR",
    "FOPT",
    "FWPT",
    "FWIT",
    "FWCT",
)

EGG_WELL_SUMMARY_VECTORS: Tuple[str, ...] = (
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

EGG_REQUIRED_SUMMARY_VECTORS: Tuple[str, ...] = (
    EGG_FIELD_SUMMARY_VECTORS + EGG_WELL_SUMMARY_VECTORS
)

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

_EGG_FORBIDDEN_POST_TCUT = tuple(
    sorted(set(FORBIDDEN_POST_TCUT_KEYWORDS) | {"WCONINJE", "WCONPROD"})
)

_DEFAULT_WELSPECS: Tuple[Tuple[str, str, int, int, str], ...] = (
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


def _extract_keyword(line: str) -> Optional[str]:
    stripped = strip_eclipse_comment(line).strip()
    if not stripped:
        return None
    token = stripped.split()[0].upper().rstrip("/")
    if re.fullmatch(r"[A-Z][A-Z0-9_]*", token):
        return token
    return None


def _is_well_line_in_section(line: str) -> bool:
    stripped = strip_eclipse_comment(line).strip()
    return bool(stripped) and stripped != "/"


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Compute weighted quantile ``q`` in ``[0, 1]`` for 1-D finite arrays."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not np.any(mask):
        return float("nan")
    v = v[mask]
    w = w[mask]
    order = np.argsort(v, kind="mergesort")
    v_s = v[order]
    w_s = w[order]
    cdf = np.cumsum(w_s) / np.sum(w_s)
    # Mid-point interpolation keeps degenerate ensembles exact and monotonic.
    cdf_mid = (np.cumsum(w_s) - 0.5 * w_s) / np.sum(w_s)
    return float(np.interp(q, cdf_mid, v_s, left=v_s[0], right=v_s[-1]))


def _find_summary_col(df: pd.DataFrame, vector: str, well: Optional[str] = None) -> Optional[str]:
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
) -> Tuple[np.ndarray, pd.Series]:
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
    if "date" in summary_df.columns or isinstance(summary_df.index, pd.DatetimeIndex):
        # Preserve relative day-0 offset if input starts before/after default start_date.
        if abs((dates.iloc[0] - d0).total_seconds()) > 86400.0 * 365.0:
            d0 = dates.iloc[0]
    days = (dates - d0).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0
    return days, dates


def align_summary_to_schedule_days(
    summary_df: pd.DataFrame,
    schedule_days: Sequence[float],
    start_date: Optional[dt.date | str] = EGG_START_DATE,
    tol_days: float = 1e-3,
) -> pd.DataFrame:
    """Filter and snap an OPM summary DataFrame strictly onto exact scheduled report days.

    Drops adaptive solver mini-steps and raises ``ValueError`` if any scheduled report day
    is missing beyond ``tol_days``. When multiple records fall within ``tol_days``, selects
    the nearest (tie-breaking to the last record at that report step).
    """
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
    picked_indices: List[int] = []
    missing: List[float] = []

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
        raise ValueError(
            f"Summary missing {len(missing)} scheduled day(s) within tol={tol}d: {missing[:10]}"
        )

    out = df.iloc[picked_indices].reset_index(drop=True).copy()
    out["days"] = np.array(target_days, dtype=np.float64)
    if start_date is not None:
        start_ts = pd.Timestamp(_coerce_date(start_date))
        out["date"] = pd.to_datetime(
            [start_ts + pd.Timedelta(days=float(d)) for d in target_days]
        ).astype("datetime64[ns]")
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
        raise ValueError(
            f"Twin-experiment isolation violation: truth_id={truth_id} appears in prior_ids={prior_list}."
        )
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
    """Generate a deterministic multi-step Egg Model water-injection schedule.

    Each injector receives independent random-step excitation bounded in
    ``[min_rate_sm3d, max_rate_sm3d]`` every ``change_interval_days`` so CRMP/Koval
    and data-driven models receive identifiable cross-injector signal.
    """
    if total_days <= 0 or step_days <= 0 or change_interval_days <= 0:
        raise ValueError("total_days, step_days, and change_interval_days must be positive.")
    if min_rate_sm3d < 0.0 or max_rate_sm3d <= min_rate_sm3d:
        raise ValueError("Expected 0 <= min_rate_sm3d < max_rate_sm3d.")

    d0 = _coerce_date(start_date)
    rng = np.random.default_rng(int(seed))
    day_vals = list(range(0, int(total_days) + 1, int(step_days)))
    if day_vals[-1] != int(total_days):
        day_vals.append(int(total_days))

    # Eclipse semantics: WCONINJE placed before DATES d governs (d - step, d].
    # Assigning block = 0 for day 0 and (day - 1) // change_interval_days for day > 0
    # maps exact blocks (b * interval, (b + 1) * interval] with zero post-T_cut bleed
    # at day=T_cut and no spurious 1-step final block at day=total_days.
    block_indices = [0 if d == 0 else int((d - 1) // int(change_interval_days)) for d in day_vals]
    n_blocks = max(block_indices) + 1
    mid = 0.5 * (min_rate_sm3d + max_rate_sm3d)
    half = 0.5 * (max_rate_sm3d - min_rate_sm3d)

    # Independent cross-injector rate levels with mild anti-correlated phase shifts.
    rates_by_inj: Dict[str, np.ndarray] = {}
    for j, inj in enumerate(injectors):
        phase = 2.0 * np.pi * j / max(len(injectors), 1)
        block_vals = np.empty(n_blocks, dtype=np.float64)
        for b in range(n_blocks):
            base = mid + 0.45 * half * np.sin(0.9 * b + phase)
            jitter = rng.uniform(-0.55 * half, 0.55 * half)
            block_vals[b] = float(np.clip(base + jitter, min_rate_sm3d, max_rate_sm3d))
        rates_by_inj[inj] = np.round(block_vals, 3)

    rows: List[Dict[str, Any]] = []
    for s, (day, b_idx) in enumerate(zip(day_vals, block_indices)):
        cur_date = d0 + dt.timedelta(days=day)
        row: Dict[str, Any] = {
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


def _format_perm_include_line(perm_include_path: Path | str, base_path: Optional[Path] = None) -> str:
    p = _resolve_perm_posix(perm_include_path, base_path) if base_path is not None else str(perm_include_path).replace("\\", "/")
    return f"  '{p}' /"


def _extract_inline_rest(raw_line: str) -> str:
    cleaned = strip_eclipse_comment(raw_line).strip()
    parts = cleaned.split(None, 1)
    return parts[1] if len(parts) > 1 else ""


def _extract_existing_schedule_well_blocks(
    lines: Sequence[str],
    base_path: Optional[Path] = None,
    path_aliases: Optional[Dict[str, str]] = None,
) -> Tuple[List[str], List[str]]:
    """Extract the first complete WELSPECS and COMPDAT blocks (expanding SCHEDULE INCLUDEs)."""
    welspecs: List[str] = []
    compdat: List[str] = []
    welspecs_done = False
    compdat_done = False

    def _scan(src_lines: Sequence[str], cur_file: Optional[Path], in_sched_init: bool, depth: int) -> None:
        nonlocal welspecs_done, compdat_done
        if depth > 5 or (welspecs_done and compdat_done):
            return
        in_sched = in_sched_init
        active_kw: Optional[str] = None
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


def _default_welspecs_lines() -> List[str]:
    return [
        f"  '{name}' '{grp}' {i} {j} 1* '{phase}' /"
        for name, grp, i, j, phase in _DEFAULT_WELSPECS
    ]


def _default_compdat_lines() -> List[str]:
    return [
        f"  '{name}' {i} {j} 1 7 'OPEN' 1* 1* 0.15 /"
        for name, _grp, i, j, _phase in _DEFAULT_WELSPECS
    ]


def _format_summary_keyword_lines(keyword: str) -> List[str]:
    """Format an Eclipse SUMMARY vector (well vectors require a trailing ``/`` line)."""
    kw = keyword.strip().upper()
    if kw in _EGG_WELL_SUMMARY_SET:
        return [kw, "  /"]
    return [kw]


def _is_perm_include_target(line: str) -> bool:
    """Return True if a GRID INCLUDE body line references a ``PERM*`` or ``mDARCY*`` file."""
    cleaned = strip_eclipse_comment(line).strip().upper()
    return ("PERM" in cleaned) or ("MDARCY" in cleaned)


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
    """Build a clean Egg Model Eclipse ``.DATA`` deck for one permeability realization.

    Preserves non-schedule preamble/sections from ``base_deck_path``, rewrites or inserts
    ``START`` in ``RUNSPEC`` to match ``schedule_df["date"].iloc[0]``, replaces any
    ``PERM*`` / ``mDARCY*`` ``INCLUDE`` in ``GRID`` with ``perm_include_path``, guarantees
    ``EGG_FIELD_SUMMARY_VECTORS`` (bare) and ``EGG_WELL_SUMMARY_VECTORS`` (terminated with
    ``/``) in ``SUMMARY``, and writes a deterministic ``SCHEDULE`` with
    ``POST_TCUT_FORECAST_MARKER`` at ``t_cut_days``.

    When ``frozen_post_tcut=True``, every injector is frozen strictly at its trailing
    30-day (``<= t_cut_days``) pre-cutoff mean rate, and zero ``WCONINJE`` / ``WCONPROD``
    or forbidden control keywords are emitted after ``POST_TCUT_FORECAST_MARKER``.
    """
    base_path = Path(base_deck_path)
    out_path = Path(output_deck_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if base_path.is_file():
        raw_lines = base_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    else:
        raise FileNotFoundError(f"Base Egg deck not found: {base_path}")

    sched = schedule_df.copy().sort_values("days").reset_index(drop=True)
    if "days" not in sched.columns or "date" not in sched.columns:
        raise ValueError("schedule_df must contain 'days' and 'date' columns.")
    if sched.empty:
        raise ValueError("schedule_df must be non-empty.")
    for inj in injectors:
        if inj not in sched.columns:
            raise ValueError(f"Injector column {inj!r} missing from schedule_df.")

    deck_start_date = _coerce_date(sched["date"].iloc[0])
    # format_eclipse_date() already appends a terminating ' /'.
    deck_start_str = format_eclipse_date(deck_start_date)
    inj_bhp_str = f"{float(inj_bhp_limit_bara):.1f}"

    # Pre-scan RUNSPEC PATHS aliases so INCLUDE resolution works across all sections.
    path_aliases: Dict[str, str] = {}
    i_scan = 0
    n_raw = len(raw_lines)
    while i_scan < n_raw:
        kw_s = _extract_keyword(raw_lines[i_scan])
        i_scan += 1
        if kw_s == "SCHEDULE":
            break
        if kw_s == "PATHS":
            gen = iter_records(raw_lines, i_scan)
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

    # Copy all sections up to SUMMARY/SCHEDULE, syncing START in RUNSPEC, resolving
    # relative INCLUDE paths across all pre-SCHEDULE sections atomically (swapping
    # PERM*/mDARCY* in GRID to perm_include_path), and ensuring required SUMMARY vectors.
    out_lines: List[str] = []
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
        # Insert START right after RUNSPEC if present, otherwise prepend a RUNSPEC header.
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
        # Fallback if base deck lacked an explicit GRID section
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

    # Build clean SCHEDULE section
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

    # Pre-T_cut producer control (fixed BHP)
    out_lines.append("WCONPROD")
    for prod in producers:
        out_lines.append(f"  '{prod}' 'OPEN' 'BHP' 5* {float(prod_bhp_bara):.3f} /")
    out_lines.append("/")
    out_lines.append("")

    pre_sched = sched.loc[sched["days"] <= t_cut_days].copy()
    post_sched = sched.loc[sched["days"] > t_cut_days].copy()
    if pre_sched.empty:
        raise ValueError(f"schedule_df has no rows with days <= t_cut_days={t_cut_days}.")

    prev_rates: Optional[Dict[str, float]] = None
    for idx, row in pre_sched.iterrows():
        cur_date = _coerce_date(row["date"])
        cur_rates = {inj: float(row[inj]) for inj in injectors}
        if prev_rates is None or any(
            abs(cur_rates[inj] - prev_rates[inj]) > 1e-9 for inj in injectors
        ):
            out_lines.append("WCONINJE")
            for inj in injectors:
                out_lines.append(
                    f"  '{inj}' 'WATER' 'OPEN' 'RATE' {cur_rates[inj]:.3f} 1* {inj_bhp_str} /"
                )
            out_lines.append("/")
            prev_rates = cur_rates
        if int(row["days"]) > 0:
            out_lines.append("DATES")
            out_lines.append(f"  {format_eclipse_date(cur_date)}")
            out_lines.append("/")

    # If frozen_post_tcut=True, freeze injectors strictly at trailing 30-day pre-cutoff mean
    # over (t_cut_days - 30, t_cut_days] BEFORE emitting POST_TCUT_FORECAST_MARKER.
    if frozen_post_tcut:
        trail_start = float(t_cut_days) - 30.0
        trail = pre_sched.loc[
            (pre_sched["days"] > trail_start) & (pre_sched["days"] <= float(t_cut_days))
        ]
        if trail.empty:
            trail = pre_sched.tail(1)
        frozen_rates = {inj: float(trail[inj].mean()) for inj in injectors}
        out_lines.append("")
        out_lines.append("WCONINJE")
        for inj in injectors:
            out_lines.append(
                f"  '{inj}' 'WATER' 'OPEN' 'RATE' {frozen_rates[inj]:.3f} 1* {inj_bhp_str} /"
            )
        out_lines.append("/")

    out_lines.append("")
    out_lines.append(POST_TCUT_FORECAST_MARKER)
    out_lines.append("")

    for _, row in post_sched.iterrows():
        cur_date = _coerce_date(row["date"])
        if not frozen_post_tcut:
            cur_rates = {inj: float(row[inj]) for inj in injectors}
            if prev_rates is None or any(
                abs(cur_rates[inj] - prev_rates[inj]) > 1e-9 for inj in injectors
            ):
                out_lines.append("WCONINJE")
                for inj in injectors:
                    out_lines.append(
                        f"  '{inj}' 'WATER' 'OPEN' 'RATE' {cur_rates[inj]:.3f} 1* {inj_bhp_str} /"
                    )
                out_lines.append("/")
                prev_rates = cur_rates
        out_lines.append("DATES")
        out_lines.append(f"  {format_eclipse_date(cur_date)}")
        out_lines.append("/")

    out_lines.append("")
    out_lines.append("END")
    out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return out_path


def verify_egg_deck_zero_leakage(
    deck_path: Path | str,
    frozen_post_tcut: bool = True,
) -> Dict[str, Any]:
    """Verify an Egg Model Eclipse deck contains ``POST_TCUT_FORECAST_MARKER`` and zero post-``T_cut`` leakage."""
    p = Path(deck_path)
    if not p.is_file():
        raise FileNotFoundError(f"Deck file not found: {p}")

    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    marker_idx: Optional[int] = None
    for idx, line in enumerate(lines):
        if POST_TCUT_FORECAST_MARKER in line:
            marker_idx = idx
            break

    if marker_idx is None:
        raise AssertionError(
            f"Missing required POST_TCUT_FORECAST_MARKER in Egg deck: {p}"
        )

    post_lines = lines[marker_idx + 1 :]
    forbidden_found: List[Tuple[int, str]] = []
    n_post_dates = 0
    in_dates = False
    banned = set(_EGG_FORBIDDEN_POST_TCUT) if frozen_post_tcut else set(FORBIDDEN_POST_TCUT_KEYWORDS)

    for rel_i, raw in enumerate(post_lines):
        kw = _extract_keyword(raw)
        if kw == "DATES":
            in_dates = True
            continue
        if in_dates:
            stripped = strip_eclipse_comment(raw).strip()
            if stripped == "/":
                in_dates = False
            elif stripped:
                n_post_dates += 1
            continue
        if kw in banned:
            forbidden_found.append((marker_idx + 2 + rel_i, kw))

    if forbidden_found:
        details = ", ".join(f"line {ln}: {kw}" for ln, kw in forbidden_found[:10])
        raise AssertionError(
            f"Post-T_cut leakage detected in {p} (frozen_post_tcut={frozen_post_tcut}): {details}"
        )

    return {
        "deck_path": str(p),
        "marker_line": marker_idx + 1,
        "frozen_post_tcut": bool(frozen_post_tcut),
        "n_post_tcut_dates": int(n_post_dates),
        "forbidden_hits": 0,
        "ok": True,
    }


def _strip_trailing_pre_marker_freeze(pre_lines: Sequence[str]) -> List[str]:
    """Drop trailing WCONINJE block emitted after the last DATES block before POST_TCUT_FORECAST_MARKER."""
    lines = [ln.rstrip() for ln in pre_lines]
    while lines and not lines[-1].strip():
        lines.pop()
    last_dates_slash = -1
    in_dates = False
    for idx, raw in enumerate(lines):
        kw = _extract_keyword(raw)
        if kw == "DATES":
            in_dates = True
        elif in_dates and strip_eclipse_comment(raw).strip() == "/":
            last_dates_slash = idx
            in_dates = False
    if last_dates_slash >= 0 and last_dates_slash + 1 < len(lines):
        tail = lines[last_dates_slash + 1 :]
        if any(_extract_keyword(ln) == "WCONINJE" for ln in tail):
            lines = lines[: last_dates_slash + 1]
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
    pre_sched = pre_sched.sort_values("days").reset_index(drop=True)
    if pre_sched.empty:
        raise ValueError(f"pre_tcut_schedule_df has no rows with days <= t_cut_days={t_cut_days}.")

    post_sched = post_tcut_rates_df.loc[post_tcut_rates_df["days"] > float(t_cut_days)].copy()
    post_sched = post_sched.sort_values("days").reset_index(drop=True)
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

    post_lines: List[str] = [""]
    prev_rates: Optional[Dict[str, float]] = None
    for _, row in post_sched.iterrows():
        cur_date = _coerce_date(row["date"])
        cur_rates = {inj: float(row[inj]) for inj in injectors}
        if prev_rates is None or any(abs(cur_rates[inj] - prev_rates[inj]) > 1e-9 for inj in injectors):
            post_lines.append("WCONINJE")
            for inj in injectors:
                post_lines.append(
                    f"  '{inj}' 'WATER' 'OPEN' 'RATE' {cur_rates[inj]:.3f} 1* {inj_bhp_str} /"
                )
            post_lines.append("/")
            prev_rates = cur_rates
        post_lines.append("DATES")
        post_lines.append(f"  {format_eclipse_date(cur_date)}")
        post_lines.append("/")
    post_lines.extend(["", "END"])
    out_path.write_text("\n".join(prefix + post_lines) + "\n", encoding="utf-8")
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
) -> Dict[str, Any]:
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
            (idx for idx, (a, b) in enumerate(zip(pre_cmp, ref_cmp)) if a != b),
            min(len(pre_cmp), len(ref_cmp)),
        )
        raise AssertionError(
            f"Pre-T_cut deck mismatch at line {first_diff + 1} between {p.name} and {ref_p.name}."
        )

    post_lines = lines[m_idx + 1 :]
    forbidden_kws = {"WCONHIST", "GCONHIST", "INCLUDE"}
    inj_set = {w.upper() for w in injectors}
    active_rates: Dict[str, float] = {}
    pre_lines = lines[:m_idx]
    j = 0
    n_pre = len(pre_lines)
    while j < n_pre:
        kw_pre = _extract_keyword(pre_lines[j])
        j += 1
        if kw_pre == "WCONINJE":
            while j < n_pre:
                ln = pre_lines[j]
                j += 1
                cleaned = strip_eclipse_comment(ln).strip()
                if not cleaned:
                    continue
                if cleaned == "/":
                    break
                toks = tokenize_record(cleaned)
                if len(toks) >= 5 and toks[0] is not None and toks[4] is not None:
                    w_name = str(toks[0]).strip().upper()
                    if w_name in inj_set:
                        active_rates[w_name] = float(toks[4])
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
            raise AssertionError(
                f"Forbidden post-T_cut keyword {kw!r} found at line {m_idx + 1 + i} in {p}."
            )
        if kw == "WCONINJE":
            n_blocks += 1
            block_rates: Dict[str, float] = {}
            while i < n_post:
                ln = post_lines[i]
                i += 1
                cleaned = strip_eclipse_comment(ln).strip()
                if not cleaned:
                    continue
                if cleaned == "/":
                    break
                toks = tokenize_record(cleaned)
                if len(toks) >= 5 and toks[0] is not None and toks[4] is not None:
                    w_name = str(toks[0]).strip().upper()
                    rate = float(toks[4])
                    if w_name in inj_set:
                        if rate < float(inj_min_sm3d) - float(tol) or rate > float(inj_max_sm3d) + float(tol):
                            raise AssertionError(
                                f"Post-T_cut injector {w_name} rate {rate:.3f} outside bounds "
                                f"[{inj_min_sm3d}, {inj_max_sm3d}] (tol={tol})."
                            )
                        block_rates[w_name] = rate
                        active_rates[w_name] = rate
                        min_rate_seen = min(min_rate_seen, rate)
                        max_rate_seen = max(max_rate_seen, rate)
            # Check total capacity across the active injector map (and full block when present).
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
                        missing = sorted(inj_set - set(active_rates.keys()))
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
    policy_summaries: Dict[str, pd.DataFrame],
    baseline_key: str,
    t_cut_days: int = EGG_TCUT_DAYS,
    water_cost_ratio: float = 0.05,
    surrogate_preds: Optional[Dict[str, Dict[str, float]]] = None,
    runtime_secs: Optional[Dict[str, float]] = None,
    producers: Sequence[str] = EGG_PRODUCERS,
    injectors: Sequence[str] = EGG_INJECTORS,
) -> pd.DataFrame:
    """Evaluate counterfactual OPM policies with exact pre-``T_cut`` cumulative oil conservation checks."""
    if baseline_key not in policy_summaries:
        raise KeyError(f"baseline_key={baseline_key!r} not found in policy_summaries.")

    def _compute_totals(df: pd.DataFrame) -> Dict[str, float]:
        days, _ = _summary_days_and_dates(df)
        order = np.argsort(days)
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
                fopr += np.maximum(pd.to_numeric(df[co], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)[order], 0.0)
            if cw is not None:
                fwpr += np.maximum(pd.to_numeric(df[cw], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)[order], 0.0)
        for iw in injectors:
            ci = _find_summary_col(df, "WWIR", iw)
            if ci is not None:
                fwir += np.maximum(pd.to_numeric(df[ci], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)[order], 0.0)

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
    rows: List[Dict[str, Any]] = []
    for name, df in policy_summaries.items():
        cur = _compute_totals(df)
        drift = abs(cur["pre_oil_ksm3"] - base_t["pre_oil_ksm3"])
        if drift > 1e-3:
            raise AssertionError(
                f"Pre-T_cut cumulative oil conservation violated for policy {name!r}: "
                f"drift={drift:.6f} kSm3 > 1e-3 kSm3."
            )
        row: Dict[str, Any] = {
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


# ---------------------------------------------------------------------------
# Synthetic Observation Synthesis & Pre-T_cut Posterior Weighting
# ---------------------------------------------------------------------------


def synthesize_observed_egg_panel(
    truth_summary_df: pd.DataFrame,
    seed: int = 2026,
    oil_noise_rel: float = 0.02,
    wc_noise_abs: float = 0.01,
    producers: Sequence[str] = EGG_PRODUCERS,
    injectors: Sequence[str] = EGG_INJECTORS,
    start_date: dt.date = EGG_START_DATE,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Extract noisy observed producer and injector panels from Realization 0 summary output.

    Preserves clean ``oil_rate_true_sm3d`` and ``wc_true_frac`` columns for auditability.
    """
    days, dates = _summary_days_and_dates(truth_summary_df, start_date=start_date)
    dt_days = np.zeros_like(days, dtype=np.float64)
    if len(days) > 1:
        dt_days[1:] = np.maximum(np.diff(days), 0.0)
        dt_days[0] = 0.0 if abs(float(days[0])) <= 1e-9 else dt_days[1]
    elif len(days) == 1:
        dt_days[0] = 0.0 if abs(float(days[0])) <= 1e-9 else float(EGG_STEP_DAYS)

    rng = np.random.default_rng(int(seed))
    obs_rows: List[Dict[str, Any]] = []
    for prod in producers:
        c_oil = _find_summary_col(truth_summary_df, "WOPR", prod)
        c_wat = _find_summary_col(truth_summary_df, "WWPR", prod)
        c_liq = _find_summary_col(truth_summary_df, "WLPR", prod)
        c_wc = _find_summary_col(truth_summary_df, "WWCT", prod)
        c_bhp = _find_summary_col(truth_summary_df, "WBHP", prod)
        if c_oil is None:
            raise KeyError(f"Missing WOPR column for producer {prod!r} in truth summary.")

        q_oil_true = np.maximum(
            pd.to_numeric(truth_summary_df[c_oil], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
            0.0,
        )
        if c_wat is not None:
            q_wat_true = np.maximum(
                pd.to_numeric(truth_summary_df[c_wat], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
                0.0,
            )
        else:
            q_wat_true = np.zeros_like(q_oil_true)

        if c_liq is not None:
            q_liq_true = np.maximum(
                pd.to_numeric(truth_summary_df[c_liq], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
                q_oil_true + q_wat_true,
            )
        else:
            q_liq_true = q_oil_true + q_wat_true

        if c_wc is not None:
            wc_true = np.clip(
                pd.to_numeric(truth_summary_df[c_wc], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
                0.0,
                1.0,
            )
        else:
            wc_true = np.where(q_liq_true > 1e-9, q_wat_true / np.maximum(q_liq_true, 1e-9), 0.0)
            wc_true = np.clip(wc_true, 0.0, 1.0)

        bhp = (
            pd.to_numeric(truth_summary_df[c_bhp], errors="coerce").fillna(395.0).to_numpy(dtype=np.float64)
            if c_bhp is not None
            else np.full_like(q_oil_true, 395.0)
        )

        # Deterministic metering noise clipped to physical bounds; zero-flow steps stay exact 0.
        flowing = q_liq_true > 1e-9
        oil_eps = rng.normal(0.0, max(float(oil_noise_rel), 0.0), size=len(q_oil_true))
        wc_eps = rng.normal(0.0, max(float(wc_noise_abs), 0.0), size=len(wc_true))
        q_oil_obs = np.where(flowing, np.maximum(q_oil_true * (1.0 + oil_eps), 0.0), 0.0)
        wc_obs = np.where(flowing, np.clip(wc_true + wc_eps, 0.0, 1.0), 0.0)
        # Keep observed liquid/water rates consistent for wc <= 0.98 and avoid 1/(1-wc) blowup above 0.98.
        q_wat_obs = np.where(
            ~flowing,
            0.0,
            np.where(
                wc_obs <= 0.98,
                q_oil_obs * wc_obs / np.maximum(1.0 - wc_obs, 0.02),
                np.maximum(q_wat_true * (1.0 + oil_eps), 0.0),
            ),
        )
        q_wat_obs = np.maximum(q_wat_obs, 0.0)
        q_liq_obs = q_oil_obs + q_wat_obs
        oil_vol = np.maximum(q_oil_obs * dt_days, 0.0)

        for i in range(len(days)):
            obs_rows.append(
                {
                    "well": prod,
                    "date": pd.Timestamp(dates.iloc[i]),
                    "days": float(days[i]),
                    "dt_days": float(dt_days[i]),
                    "oil_rate_sm3d": float(q_oil_obs[i]),
                    "wat_rate_sm3d": float(q_wat_obs[i]),
                    "liq_rate_sm3d": float(q_liq_obs[i]),
                    "wc_frac": float(wc_obs[i]),
                    "bhp_bara": float(bhp[i]),
                    "oil_vol_sm3": float(oil_vol[i]),
                    "oil_rate_true_sm3d": float(q_oil_true[i]),
                    "wc_true_frac": float(wc_true[i]),
                }
            )

    inj_rows: List[Dict[str, Any]] = []
    for inj in injectors:
        c_winj = _find_summary_col(truth_summary_df, "WWIR", inj)
        q_inj = (
            np.maximum(
                pd.to_numeric(truth_summary_df[c_winj], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
                0.0,
            )
            if c_winj is not None
            else np.zeros_like(days)
        )
        for i in range(len(days)):
            inj_rows.append(
                {
                    "well": inj,
                    "date": pd.Timestamp(dates.iloc[i]),
                    "days": float(days[i]),
                    "dt_days": float(dt_days[i]),
                    "winj_rate_sm3d": float(q_inj[i]),
                }
            )

    obs_df = pd.DataFrame(obs_rows).sort_values(["well", "days"]).reset_index(drop=True)
    inj_df = pd.DataFrame(inj_rows).sort_values(["well", "days"]).reset_index(drop=True)
    obs_df["date"] = _as_dt64_ns(obs_df["date"])
    inj_df["date"] = _as_dt64_ns(inj_df["date"])
    return obs_df, inj_df


def _summary_to_producer_panel(
    summary_df: pd.DataFrame,
    producers: Sequence[str] = EGG_PRODUCERS,
    start_date: dt.date = EGG_START_DATE,
) -> pd.DataFrame:
    """Convert an OPM summary DataFrame (or pre-extracted panel) into canonical producer schema."""
    if {"well", "days", "oil_rate_sm3d", "wc_frac"}.issubset(summary_df.columns):
        out = summary_df.copy()
        if "date" not in out.columns:
            start_ts = pd.Timestamp(_coerce_date(start_date))
            out["date"] = pd.to_datetime(
                [start_ts + pd.Timedelta(days=float(d)) for d in out["days"]]
            ).astype("datetime64[ns]")
        else:
            out["date"] = _as_dt64_ns(out["date"])
        return out[["well", "date", "days", "oil_rate_sm3d", "wc_frac"]].sort_values(
            ["well", "days"]
        ).reset_index(drop=True)

    days, dates = _summary_days_and_dates(summary_df, start_date=start_date)
    rows: List[Dict[str, Any]] = []
    for prod in producers:
        c_oil = _find_summary_col(summary_df, "WOPR", prod)
        c_wc = _find_summary_col(summary_df, "WWCT", prod)
        c_wat = _find_summary_col(summary_df, "WWPR", prod)
        if c_oil is None:
            raise KeyError(f"Missing WOPR column for producer {prod!r}.")
        q_oil = np.maximum(
            pd.to_numeric(summary_df[c_oil], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
            0.0,
        )
        if c_wc is not None:
            wc = np.clip(
                pd.to_numeric(summary_df[c_wc], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
                0.0,
                1.0,
            )
        elif c_wat is not None:
            q_wat = np.maximum(
                pd.to_numeric(summary_df[c_wat], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
                0.0,
            )
            wc = np.where((q_oil + q_wat) > 1e-9, q_wat / np.maximum(q_oil + q_wat, 1e-9), 0.0)
            wc = np.clip(wc, 0.0, 1.0)
        else:
            wc = np.zeros_like(q_oil)
        for i in range(len(days)):
            rows.append(
                {
                    "well": prod,
                    "date": pd.Timestamp(dates.iloc[i]),
                    "days": float(days[i]),
                    "oil_rate_sm3d": float(q_oil[i]),
                    "wc_frac": float(wc[i]),
                }
            )
    return pd.DataFrame(rows).sort_values(["well", "days"]).reset_index(drop=True)


def compute_pre_tcut_posterior_weights(
    obs_df: pd.DataFrame,
    prior_summaries: Dict[int, pd.DataFrame],
    t_cut_days: int = EGG_TCUT_DAYS,
    temperature: float = 1.0,
    oil_sigma_rel: float = 0.10,
    wc_sigma_abs: float = 0.05,
    producers: Sequence[str] = EGG_PRODUCERS,
) -> pd.DataFrame:
    """Compute normalized importance/GLUE weights strictly over ``days <= t_cut_days``.

    Any post-``T_cut`` rows are strictly excluded prior to likelihood evaluation.
    """
    if not prior_summaries:
        raise ValueError("prior_summaries must be non-empty.")
    temp = max(float(temperature), 1e-6)
    obs_pre = obs_df.loc[
        (obs_df["days"] <= float(t_cut_days)) & (obs_df["well"].isin(producers))
    ].copy()
    if obs_pre.empty:
        raise ValueError(f"No observed rows found with days <= t_cut_days={t_cut_days}.")
    # Hard causality assertion.
    assert float(obs_pre["days"].max()) <= float(t_cut_days)

    obs_key = obs_pre[["well", "days", "oil_rate_sm3d", "wc_frac"]].rename(
        columns={"oil_rate_sm3d": "oil_obs", "wc_frac": "wc_obs"}
    )
    if not (
        np.isfinite(obs_key["oil_obs"].to_numpy(dtype=np.float64)).all()
        and np.isfinite(obs_key["wc_obs"].to_numpy(dtype=np.float64)).all()
    ):
        raise ValueError("obs_df contains non-finite oil_rate_sm3d or wc_frac values in pre-T_cut rows.")
    sigma_oil_floor = max(float(obs_key["oil_obs"].median()) * float(oil_sigma_rel), 1.0)

    records: List[Dict[str, Any]] = []
    for rid in sorted(prior_summaries.keys()):
        sim_panel = _summary_to_producer_panel(prior_summaries[rid], producers=producers)
        sim_pre = sim_panel.loc[sim_panel["days"] <= float(t_cut_days)].copy()
        assert sim_pre.empty or float(sim_pre["days"].max()) <= float(t_cut_days)

        merged = obs_key.merge(
            sim_pre[["well", "days", "oil_rate_sm3d", "wc_frac"]].rename(
                columns={"oil_rate_sm3d": "oil_sim", "wc_frac": "wc_sim"}
            ),
            on=["well", "days"],
            how="inner",
        )
        if merged.empty:
            raise ValueError(f"Realization {rid} has zero overlapping pre-T_cut rows with obs_df.")
        if len(merged) != len(obs_key):
            raise ValueError(
                f"Realization {rid} is missing pre-T_cut steps: matched {len(merged)} of {len(obs_key)} rows."
            )

        oil_obs = merged["oil_obs"].to_numpy(dtype=np.float64)
        oil_sim = merged["oil_sim"].to_numpy(dtype=np.float64)
        wc_obs = merged["wc_obs"].to_numpy(dtype=np.float64)
        wc_sim = merged["wc_sim"].to_numpy(dtype=np.float64)

        if not (np.isfinite(oil_sim).all() and np.isfinite(wc_sim).all()):
            oil_wape = float("inf")
            wc_mae_pts = float("inf")
            nll = float("inf")
        else:
            oil_denom = max(float(np.sum(np.abs(oil_obs))), 1e-9)
            oil_wape = 100.0 * float(np.sum(np.abs(oil_sim - oil_obs)) / oil_denom)
            wc_mae_pts = 100.0 * float(np.mean(np.abs(wc_sim - wc_obs)))

            sig_oil = np.maximum(np.abs(oil_obs) * float(oil_sigma_rel), sigma_oil_floor)
            sig_wc = max(float(wc_sigma_abs), 1e-4)
            z_oil = (oil_sim - oil_obs) / sig_oil
            z_wc = (wc_sim - wc_obs) / sig_wc
            nll = 0.5 * float(np.mean(z_oil * z_oil + z_wc * z_wc))

        records.append(
            {
                "realization_id": int(rid),
                "pre_tcut_oil_wape_pct": oil_wape,
                "pre_tcut_wc_mae_pts": wc_mae_pts,
                "neg_log_lik": nll,
            }
        )

    out = pd.DataFrame(records)
    nll_arr = out["neg_log_lik"].to_numpy(dtype=np.float64)
    finite_mask = np.isfinite(nll_arr)
    if not np.any(finite_mask):
        raise ValueError("Zero finite prior realizations remain for posterior weighting.")
    w = np.zeros(len(nll_arr), dtype=np.float64)
    nll_fin = nll_arr[finite_mask]
    logits = -(nll_fin - np.min(nll_fin)) / temp
    w_fin = np.exp(np.clip(logits, -700.0, 0.0))
    w[finite_mask] = w_fin / np.sum(w_fin)
    out["weight"] = w
    ess = float(1.0 / np.sum(w * w))
    out["effective_sample_size"] = ess
    return out.sort_values("realization_id").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Ensemble Aggregation, Scoreboard & Conservation Verification
# ---------------------------------------------------------------------------


def aggregate_ensemble_forecast(
    prior_panels: Dict[int, pd.DataFrame],
    weights: Optional[Dict[int, float]] = None,
    producers: Sequence[str] = EGG_PRODUCERS,
) -> pd.DataFrame:
    """Compute weighted P90 (10th), P50 (50th), and P10 (90th) quantiles across realizations.

    Enforces non-crossing physical bounds: ``0 <= oil_P90 <= oil_P50 <= oil_P10`` and
    ``0 <= wc_P90 <= wc_P50 <= wc_P10 <= 1``.
    """
    if not prior_panels:
        raise ValueError("prior_panels must be non-empty.")

    rids = sorted(prior_panels.keys())
    if weights is None:
        w_vec = np.full(len(rids), 1.0 / len(rids), dtype=np.float64)
    else:
        w_vec = np.array([max(float(weights.get(r, 0.0)), 0.0) for r in rids], dtype=np.float64)
        total_w = float(np.sum(w_vec))
        if total_w <= 0.0:
            raise ValueError("Sum of positive ensemble weights must be > 0.")
        w_vec = w_vec / total_w

    frames: List[pd.DataFrame] = []
    for rid in rids:
        panel = _summary_to_producer_panel(prior_panels[rid], producers=producers).copy()
        panel["realization_id"] = int(rid)
        frames.append(panel)
    stacked = pd.concat(frames, ignore_index=True)
    stacked["_day_key"] = np.round(pd.to_numeric(stacked["days"], errors="raise").to_numpy(dtype=np.float64), 3)

    weight_map = {int(r): float(w) for r, w in zip(rids, w_vec)}
    n_expected = len(rids)
    out_rows: List[Dict[str, Any]] = []
    for (well, day_key), grp in stacked.groupby(["well", "_day_key"], sort=True):
        if len(grp) != n_expected:
            raise ValueError(
                f"Ensemble alignment mismatch at well={well!r}, days={day_key}: "
                f"expected {n_expected} realizations, got {len(grp)}."
            )
        w_arr = grp["realization_id"].map(weight_map).to_numpy(dtype=np.float64)
        oil_vals = np.maximum(grp["oil_rate_sm3d"].to_numpy(dtype=np.float64), 0.0)
        wc_vals = np.clip(grp["wc_frac"].to_numpy(dtype=np.float64), 0.0, 1.0)

        o90 = max(_weighted_quantile(oil_vals, w_arr, 0.10), 0.0)
        o50 = max(_weighted_quantile(oil_vals, w_arr, 0.50), o90)
        o10 = max(_weighted_quantile(oil_vals, w_arr, 0.90), o50)

        w90 = float(np.clip(_weighted_quantile(wc_vals, w_arr, 0.10), 0.0, 1.0))
        w50 = float(np.clip(_weighted_quantile(wc_vals, w_arr, 0.50), w90, 1.0))
        w10 = float(np.clip(_weighted_quantile(wc_vals, w_arr, 0.90), w50, 1.0))

        out_rows.append(
            {
                "well": str(well),
                "date": pd.Timestamp(grp["date"].iloc[0]),
                "days": float(grp["days"].iloc[0]),
                "oil_P90": o90,
                "oil_P50": o50,
                "oil_P10": o10,
                "wc_P90": w90,
                "wc_P50": w50,
                "wc_P10": w10,
            }
        )
    out = pd.DataFrame(out_rows).sort_values(["well", "days"]).reset_index(drop=True)
    out["date"] = _as_dt64_ns(out["date"])
    return out


def compute_egg_scoreboard(
    pred_df: pd.DataFrame,
    obs_df: pd.DataFrame,
    case_name: str,
    t_cut_days: int = EGG_TCUT_DAYS,
    runtime_sec: float = 0.0,
    wells: Sequence[str] = EGG_PRODUCERS,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Score a blind-window forecast panel against observed truth data.

    Returns ``(summary_row_dict, per_well_df)``.
    """
    obs_all = obs_df.loc[obs_df["well"].isin(wells)].sort_values(["well", "days"]).copy()
    if "dt_days" not in obs_all.columns:
        # Compute fallback dt_days before slicing so custom step_days is preserved.
        obs_all["dt_days"] = obs_all.groupby("well")["days"].diff().clip(lower=0.0)
        obs_all["dt_days"] = np.where(
            obs_all["dt_days"].isna(),
            np.where(np.abs(obs_all["days"].to_numpy(dtype=np.float64)) <= 1e-9, 0.0, float(EGG_STEP_DAYS)),
            obs_all["dt_days"].to_numpy(dtype=np.float64),
        )

    obs_blind = obs_all.loc[obs_all["days"] > float(t_cut_days)].copy()
    obs_pre = obs_all.loc[obs_all["days"] <= float(t_cut_days)].copy()
    if obs_blind.empty:
        raise ValueError(f"No blind-window observed rows found for days > t_cut_days={t_cut_days}.")

    pred = pred_df.copy()
    if "oil_P50" not in pred.columns and "oil_rate_sm3d" in pred.columns:
        pred = pred.rename(columns={"oil_rate_sm3d": "oil_P50"})
    if "wc_P50" not in pred.columns and "wc_frac" in pred.columns:
        pred = pred.rename(columns={"wc_frac": "wc_P50"})
    oil_col = "oil_P50"
    wc_col = "wc_P50"
    if oil_col not in pred.columns or wc_col not in pred.columns:
        raise KeyError(
            f"Case {case_name!r} predictions must contain oil_P50/oil_rate_sm3d and wc_P50/wc_frac."
        )
    has_oil_bands = {"oil_P90", "oil_P10"}.issubset(pred.columns)
    has_wc_bands = {"wc_P90", "wc_P10"}.issubset(pred.columns)

    merge_cols = ["well", "days"]
    if "days" not in pred.columns and "date" in pred.columns:
        obs_blind["date"] = _as_dt64_ns(obs_blind["date"])
        pred["date"] = _as_dt64_ns(pred["date"])
        merge_cols = ["well", "date"]

    drop_conflicts = [c for c in ("oil_rate_sm3d", "wc_frac", "dt_days") if c in pred.columns and c not in merge_cols]
    if drop_conflicts:
        pred = pred.drop(columns=drop_conflicts)

    if pred.duplicated(subset=merge_cols).any():
        n_dup = int(pred.duplicated(subset=merge_cols).sum())
        raise ValueError(f"Case {case_name!r} has {n_dup} duplicate {merge_cols} prediction rows.")

    merged = obs_blind.merge(pred, on=merge_cols, how="inner", suffixes=("_obs", "_pred"))
    if merged.empty:
        raise ValueError(f"Case {case_name!r} produced zero matching rows with blind observations.")

    well_rows: List[Dict[str, Any]] = []
    tot_obs_vol = 0.0
    tot_pred_vol = 0.0
    tot_abs_oil_err = 0.0
    tot_abs_oil_obs = 0.0

    for w in wells:
        gw = merged.loc[merged["well"] == w].sort_values("days")
        if gw.empty:
            continue
        y_oil = gw["oil_rate_sm3d"].to_numpy(dtype=np.float64)
        p_oil_raw = pd.to_numeric(gw[oil_col], errors="coerce").to_numpy(dtype=np.float64)
        y_wc = gw["wc_frac"].to_numpy(dtype=np.float64)
        p_wc_raw = pd.to_numeric(gw[wc_col], errors="coerce").to_numpy(dtype=np.float64)
        if not (np.isfinite(p_oil_raw).all() and np.isfinite(p_wc_raw).all()):
            raise ValueError(f"Case {case_name!r} contains non-finite predictions for well {w!r}.")
        p_oil = np.maximum(p_oil_raw, 0.0)
        p_wc = np.clip(p_wc_raw, 0.0, 1.0)
        dt_arr = gw["dt_days"].to_numpy(dtype=np.float64)

        wape = 100.0 * float(np.sum(np.abs(p_oil - y_oil)) / max(float(np.sum(np.abs(y_oil))), 1e-9))
        in_sample_df = obs_pre.loc[(obs_pre["well"] == w) & (obs_pre["days"] > 0.0)].sort_values("days")
        if len(in_sample_df) <= 1:
            in_sample_df = obs_pre.loc[obs_pre["well"] == w].sort_values("days")
        in_sample = in_sample_df["oil_rate_sm3d"].to_numpy(dtype=np.float64)
        mase = compute_well_mase(y_oil, p_oil, in_sample, seasonal_lag=1)
        wc_mae_pts = 100.0 * float(np.mean(np.abs(p_wc - y_wc)))
        cum_obs_k = float(np.sum(y_oil * dt_arr)) / 1000.0
        cum_pred_k = float(np.sum(p_oil * dt_arr)) / 1000.0

        row: Dict[str, Any] = {
            "case": case_name,
            "well": w,
            "oil_wape_pct": wape,
            "oil_mase": mase,
            "wc_mae_pts": wc_mae_pts,
            "cum_oil_obs_ksm3": cum_obs_k,
            "cum_oil_pred_ksm3": cum_pred_k,
        }
        if has_oil_bands:
            o90 = gw["oil_P90"].to_numpy(dtype=np.float64)
            o10 = gw["oil_P10"].to_numpy(dtype=np.float64)
            row["oil_cov_80_pct"] = 100.0 * float(np.mean((y_oil >= o90) & (y_oil <= o10)))
            row["oil_winkler_80"] = winkler_interval_score(y_oil, o90, o10, alpha=0.20)
        if has_wc_bands:
            w90 = gw["wc_P90"].to_numpy(dtype=np.float64)
            w10 = gw["wc_P10"].to_numpy(dtype=np.float64)
            row["wc_cov_80_pct"] = 100.0 * float(np.mean((y_wc >= w90) & (y_wc <= w10)))
            row["wc_winkler_80"] = winkler_interval_score(y_wc, w90, w10, alpha=0.20)
        well_rows.append(row)

        tot_obs_vol += cum_obs_k
        tot_pred_vol += cum_pred_k
        tot_abs_oil_err += float(np.sum(np.abs(p_oil - y_oil)))
        tot_abs_oil_obs += float(np.sum(np.abs(y_oil)))

    per_well_df = pd.DataFrame(well_rows)
    cum_err_pct = 100.0 * (tot_pred_vol - tot_obs_vol) / max(tot_obs_vol, 1e-9)
    summary: Dict[str, Any] = {
        "case": case_name,
        "oil_wape_pct": float(per_well_df["oil_wape_pct"].mean()),
        "oil_mase": float(per_well_df["oil_mase"].mean()),
        "oil_wape_vol_weighted_pct": 100.0 * tot_abs_oil_err / max(tot_abs_oil_obs, 1e-9),
        "wc_mae_pts": float(per_well_df["wc_mae_pts"].mean()),
        "field_cum_oil_obs_ksm3": float(tot_obs_vol),
        "field_cum_oil_pred_ksm3": float(tot_pred_vol),
        "field_cum_oil_err_pct": float(cum_err_pct),
        "total_runtime_sec": float(runtime_sec),
    }
    if has_oil_bands:
        summary["oil_cov_80_pct"] = float(per_well_df["oil_cov_80_pct"].mean())
        summary["oil_winkler_80"] = float(per_well_df["oil_winkler_80"].mean())
    if has_wc_bands:
        summary["wc_cov_80_pct"] = float(per_well_df["wc_cov_80_pct"].mean())
        summary["wc_winkler_80"] = float(per_well_df["wc_winkler_80"].mean())
    return summary, per_well_df


def verify_egg_obs_conservation(
    scoreboard_df: pd.DataFrame,
    expected_obs_ksm3: float,
    tol_ksm3: float = 1e-3,
) -> float:
    """Assert every scoreboard row conserves ``expected_obs_ksm3`` within ``tol_ksm3``."""
    if scoreboard_df.empty or "field_cum_oil_obs_ksm3" not in scoreboard_df.columns:
        raise ValueError("scoreboard_df must be non-empty and contain 'field_cum_oil_obs_ksm3'.")
    vals = pd.to_numeric(scoreboard_df["field_cum_oil_obs_ksm3"], errors="raise").to_numpy(
        dtype=np.float64
    )
    max_drift = float(np.max(np.abs(vals - float(expected_obs_ksm3))))
    if max_drift > float(tol_ksm3):
        raise AssertionError(
            f"Egg cumulative oil conservation violated: max_drift={max_drift:.6f} kSm3 > "
            f"tol={tol_ksm3:.6f} kSm3 (expected={expected_obs_ksm3:.6f} kSm3)."
        )
    return max_drift
