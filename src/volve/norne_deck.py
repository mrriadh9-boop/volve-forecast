"""Norne OPM Flow schedule parsing, pre-``T_cut`` control freezing, and deck builders.

Imports only from ``volve.eclipse_parser``, ``volve.io_utils``, ``volve.norne_scoring``,
and ``volve.opm_io`` (strictly one-way, zero ``opm``/``resdata`` top-level imports).
"""

from __future__ import annotations

import collections
import datetime as dt
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from volve.eclipse_parser import (
    _EXPAND_SECTIONS,
    _INCLUDE_NAME_HINTS,
    _SECTIONS,
    _SKIP_DATA_KEYWORDS,
    FORBIDDEN_POST_TCUT_KEYWORDS,
    POST_TCUT_FORECAST_MARKER,
    _coerce_date,
    _is_non_default_conn_token,
    _safe_float,
    find_unquoted_slash,
    format_eclipse_date,
    iter_records,
    parse_eclipse_date,
    read_single_record,
    resolve_include_path,
    strip_eclipse_comment,
    tokenize_record,
)
from volve.io_utils import atomic_write_text
from volve.norne_scoring import (
    FLOWING_LOOKBACK_DAYS,
    FLOWING_OIL_RATE_THRESHOLD_SM3D,
    LRAT_BHP_FLOOR_FRAC,
    MIN_BHP_FLOOR_BARA,
    NORNE_DEFAULT_TCUT,
    REQUIRED_SUMMARY_VECTORS,
    VALID_CASE_MODES,
    qualify_pre_tcut_active_producers,
)
from volve.opm_io import _get_well_series, _normalize_summary_index


def parse_norne_schedule_dates_and_wells(
    deck_path: Path | str,
    t_cut: str | dt.date = NORNE_DEFAULT_TCUT,
    summary_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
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

    state: dict[str, Any] = {
        "section": "PREAMBLE",
        "paths": {},
        "start_date": None,
        "current_date": None,
        "current_dt": None,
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
            if parts[0].endswith("/"):
                inline_rest = "/" + (" " + inline_rest if inline_rest else "")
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
                gen = iter_records(lines, i, inline_rest=inline_rest)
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
                    should_expand = state["section"] in _EXPAND_SECTIONS or any(
                        h in upper_name for h in _INCLUDE_NAME_HINTS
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
                d = parse_eclipse_date(tokenize_record(rec, expand_value_repeats=True)) if rec else None
                if d is not None:
                    state["start_date"] = d
                    state["current_date"] = d
                    state["current_dt"] = dt.datetime.combine(d, dt.time.min)
                continue

            if kw == "DATES":
                gen = iter_records(lines, i, inline_rest=inline_rest)
                try:
                    while True:
                        rec = next(gen)
                        d = parse_eclipse_date(tokenize_record(rec, expand_value_repeats=True))
                        if d is not None:
                            state["dates"].append(d)
                            state["current_date"] = d
                            state["current_dt"] = dt.datetime.combine(d, dt.time.min)
                except StopIteration as stop:
                    i = stop.value
                continue

            if kw == "TSTEP":
                rec, i = read_single_record(lines, i, inline_rest=inline_rest)
                if rec and state["current_dt"] is not None:
                    for tok in tokenize_record(rec, expand_value_repeats=True):
                        val = _safe_float(tok)
                        if val is not None:
                            state["current_dt"] = state["current_dt"] + dt.timedelta(days=val)
                            state["current_date"] = state["current_dt"].date()
                            state["dates"].append(state["current_date"])
                continue

            if kw == "WELSPECS":
                gen = iter_records(lines, i, inline_rest=inline_rest)
                try:
                    while True:
                        toks = tokenize_record(next(gen), expand_value_repeats=True)
                        if toks and toks[0]:
                            state["welspecs"].add(str(toks[0]))
                except StopIteration as stop:
                    i = stop.value
                continue

            if kw == "WCONHIST":
                gen = iter_records(lines, i, inline_rest=inline_rest)
                try:
                    while True:
                        toks = tokenize_record(next(gen), expand_value_repeats=True)
                        if not toks or not toks[0]:
                            continue
                        well = str(toks[0])
                        status = str(toks[1]).upper() if len(toks) > 1 and toks[1] is not None else "OPEN"
                        mode = str(toks[2]).upper() if len(toks) > 2 and toks[2] is not None else "DEFAULT"
                        vfp_val = _safe_float(toks[6]) if len(toks) > 6 else None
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
                                "vfp": int(vfp_val) if vfp_val is not None else 0,
                                "bhp": _safe_float(toks[9]) if len(toks) > 9 else None,
                            }
                        )
                        state["seq_order"] += 1
                except StopIteration as stop:
                    i = stop.value
                continue

            if kw == "WCONPROD":
                gen = iter_records(lines, i, inline_rest=inline_rest)
                try:
                    while True:
                        toks = tokenize_record(next(gen), expand_value_repeats=True)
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
                gen = iter_records(lines, i, inline_rest=inline_rest)
                try:
                    while True:
                        toks = tokenize_record(next(gen), expand_value_repeats=True)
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
                gen = iter_records(lines, i, inline_rest=inline_rest)
                try:
                    while True:
                        toks = tokenize_record(next(gen), expand_value_repeats=True)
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
                gen = iter_records(lines, i, inline_rest=inline_rest)
                try:
                    while True:
                        toks = tokenize_record(next(gen), expand_value_repeats=True)
                        if not toks or not toks[0]:
                            continue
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
        {e["well"] for e in state["wconhist_events"]} | {e["well"] for e in state["wconprod_events"]}
    )
    all_injectors = sorted(
        {e["well"] for e in state["wconinje_events"]} | {e["well"] for e in state["wconinjh_events"]}
    )
    dual_role_wells = sorted(set(all_producers) & set(all_injectors))

    def _is_pre_tcut(ev_date: dt.date | None) -> bool:
        return ev_date is None or ev_date < t_cut_d

    role_history: dict[str, list[tuple[dt.date | None, int, str, dict[str, Any]]]] = collections.defaultdict(list)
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

    well_roles_at_tcut: dict[str, dict[str, Any]] = {}
    for well in sorted(state["welspecs"] | set(all_producers) | set(all_injectors)):
        events = sorted(
            role_history.get(well, []),
            key=lambda x: (x[0] if x[0] is not None else dt.date.min, x[1]),
        )
        last_role = "inactive"
        last_status = "UNKNOWN"
        last_fluid: str | None = None
        last_inj_rate: float | None = None
        last_inj_bhp: float | None = None
        last_role_date: dt.date | None = None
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
            elif kind == "status_only" and well == payload.get("well"):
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
    zero_pre_tcut_producers: list[str] = []
    if summary_df is not None:
        shared_producers, zero_pre_tcut_producers = qualify_pre_tcut_active_producers(
            shared_producers, summary_df=summary_df, t_cut=t_cut_d
        )
        post_only_producers = sorted(set(post_only_producers) | set(zero_pre_tcut_producers))

    frozen_producers_at_tcut = sorted(w for w, info in well_roles_at_tcut.items() if info["last_role"] == "producer")
    frozen_injectors_at_tcut = sorted(w for w, info in well_roles_at_tcut.items() if info["last_role"] == "injector")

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


def extract_pre_tcut_flowing_controls(
    summary_df: pd.DataFrame,
    t_cut: str | dt.date | pd.Timestamp,
    producer_wells: Sequence[str],
    injector_wells: Sequence[str],
    schedule_info: dict[str, Any] | None = None,
    oil_rate_thresh: float = FLOWING_OIL_RATE_THRESHOLD_SM3D,
    lookback_days: int = FLOWING_LOOKBACK_DAYS,
    bhp_floor_frac: float = LRAT_BHP_FLOOR_FRAC,
    min_bhp_floor: float = MIN_BHP_FLOOR_BARA,
) -> pd.DataFrame:
    """Extract strictly pre-``T_cut`` active flowing controls for OPM restart decks."""
    df = _normalize_summary_index(summary_df)
    t_cut_ts = pd.Timestamp(_coerce_date(t_cut))
    if (
        schedule_info is not None
        and schedule_info.get("t_cut") is not None
        and _coerce_date(schedule_info["t_cut"]) != t_cut_ts.date()
    ):
        raise ValueError(
            f"schedule_info['t_cut']={_coerce_date(schedule_info['t_cut'])} does not match t_cut={t_cut_ts.date()}."
        )
    pre_df = df.loc[df.index <= t_cut_ts]
    if pre_df.empty:
        raise ValueError(f"No summary rows found at or before t_cut={t_cut_ts.date()}.")

    win_start_ts = t_cut_ts - pd.Timedelta(days=int(lookback_days))
    roles_map: dict[str, dict[str, Any]] = schedule_info.get("well_roles_at_tcut", {}) if schedule_info else {}
    dual_set = set(schedule_info.get("dual_role_wells", [])) if schedule_info else set()

    ordered_producers: list[str] = []
    ordered_injectors: list[str] = []
    seen_role: dict[str, str] = {}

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

    rows: list[dict[str, Any]] = []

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
            if n_flow_60d == 0 and source_flag == "fallback_last_flowing" and shutin_guard and last_wopr <= 0.0:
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

    for well in ordered_injectors:
        wwir = _get_well_series(pre_df, "WWIR", well).fillna(0.0)
        wgir = _get_well_series(pre_df, "WGIR", well).fillna(0.0)
        wbhp = _get_well_series(pre_df, "WBHP", well)
        role_info = roles_map.get(well, {})
        fluid = str(role_info.get("last_fluid") or "").upper()
        if fluid not in ("WATER", "GAS"):
            fluid = "GAS" if float(wgir.max()) > float(wwir.max()) else "WATER"
        inj_rate = wgir if fluid == "GAS" else wwir

        flow_mask = inj_rate > 1.0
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


def _format_wconinje_record(
    well: str,
    fluid: str,
    status: str,
    mode: str = "RATE",
    rate: float | None = None,
    resv: float | None = None,
    bhp: float | None = None,
) -> str:
    rate_tok = f"{rate:.2f}" if (rate is not None and np.isfinite(rate)) else "1*"
    resv_tok = f"{resv:.2f}" if (resv is not None and np.isfinite(resv)) else "1*"
    bhp_tok = f"{bhp:.2f}" if (bhp is not None and np.isfinite(bhp)) else "1*"
    return f"  '{well}' '{fluid}' '{status}' '{mode}' {rate_tok} {resv_tok} {bhp_tok} 1* 0 /"


def _split_deck_sections(deck_text: str) -> list[tuple[str, list[str]]]:
    """Split an Eclipse ``.DATA`` text into ordered ``(section_name, lines)`` tuples."""
    sections: list[tuple[str, list[str]]] = []
    cur_name = "PREAMBLE"
    cur_lines: list[str] = []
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
    path_aliases: dict[str, str],
) -> list[str]:
    """Rewrite ``INCLUDE`` targets in non-``SCHEDULE`` sections to resolved absolute paths."""
    out: list[str] = []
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


def _ensure_summary_vectors_lines(summary_lines: Sequence[str]) -> list[str]:
    """Append required well/field summary vectors so history & blind runs share identical columns."""
    existing_upper = {
        strip_eclipse_comment(ln).strip().split(None, 1)[0].upper().rstrip("/")
        for ln in summary_lines
        if strip_eclipse_comment(ln).strip()
    }
    add_block: list[str] = []
    for vec in REQUIRED_SUMMARY_VECTORS:
        if vec not in existing_upper:
            add_block.append(vec)
            if vec.startswith("W"):
                add_block.append("/")
    if not add_block:
        return list(summary_lines)
    return list(summary_lines) + ["", "-- Required summary vectors"] + add_block + [""]


def _extract_start_date_from_lines(
    lines: Sequence[str],
    source_file: Path | None = None,
    deck_root: Path | None = None,
    path_aliases: dict[str, str] | None = None,
    depth: int = 0,
) -> dt.date | None:
    """Extract the Eclipse ``START`` date prior to ``SCHEDULE`` (expanding ``RUNSPEC`` includes)."""
    if depth > 10:
        return None
    i = 0
    n = len(lines)
    section = "PREAMBLE"
    while i < n:
        clean = strip_eclipse_comment(lines[i]).strip()
        i += 1
        if not clean:
            continue
        parts = clean.split(None, 1)
        kw = parts[0].upper().rstrip("/")
        inline_rest = parts[1] if len(parts) > 1 else ""
        if parts[0].endswith("/"):
            inline_rest = "/" + (" " + inline_rest if inline_rest else "")
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", kw):
            continue
        if kw in _SECTIONS:
            section = kw
            if kw in ("SCHEDULE", "END"):
                return None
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
        if kw == "START":
            rec, i = read_single_record(lines, i, inline_rest=inline_rest)
            d = parse_eclipse_date(tokenize_record(rec, expand_value_repeats=True)) if rec else None
            if d is not None:
                return d
            continue
        if kw == "INCLUDE" and section in ("PREAMBLE", "RUNSPEC") and source_file is not None and deck_root is not None:
            inc_rec, i = read_single_record(lines, i, inline_rest=inline_rest, allow_unquoted_path=True)
            inc_toks = tokenize_record(inc_rec) if inc_rec else []
            raw_inc = str(inc_toks[0]).strip() if inc_toks and inc_toks[0] is not None else ""
            if raw_inc:
                resolved = resolve_include_path(raw_inc, source_file, deck_root, path_aliases)
                if resolved is not None and resolved.is_file():
                    sub_lines = resolved.read_text(encoding="utf-8", errors="replace").splitlines()
                    found = _extract_start_date_from_lines(
                        sub_lines,
                        source_file=resolved,
                        deck_root=deck_root,
                        path_aliases=path_aliases,
                        depth=depth + 1,
                    )
                    if found is not None:
                        return found
            continue
    return None


def _build_pre_tcut_schedule_lines(
    source_file: Path,
    deck_root: Path,
    path_aliases: dict[str, str],
    t_cut_d: dt.date,
    inject_rptrst_from_date: dt.date | None = None,
    truncate_at_tcut: bool = False,
) -> tuple[list[str], bool]:
    """Flatten schedule ``INCLUDE``s cleanly, optionally injecting ``RPTRST`` or truncating at ``T_cut``."""
    out_lines: list[str] = []
    full_lines = source_file.read_text(encoding="utf-8", errors="replace").splitlines()
    start_date = _extract_start_date_from_lines(
        full_lines, source_file=source_file, deck_root=deck_root, path_aliases=path_aliases
    )
    t_cut_dt = dt.datetime.combine(t_cut_d, dt.time.min)
    rptrst_dt = (
        dt.datetime.combine(inject_rptrst_from_date, dt.time.min) if inject_rptrst_from_date is not None else None
    )
    state: dict[str, Any] = {
        "current_date": start_date,
        "current_dt": dt.datetime.combine(start_date, dt.time.min) if start_date is not None else None,
        "rptrst_injected": False,
        "stopped": False,
    }

    tmp_sched_lines: list[str] = []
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
            if parts[0].endswith("/"):
                inline_rest = "/" + (" " + inline_rest if inline_rest else "")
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
                gen = iter_records(lines, i + 1, inline_rest=inline_rest)
                date_recs: list[tuple[str, dt.date | None]] = []
                try:
                    while True:
                        rec = next(gen)
                        date_recs.append((rec, parse_eclipse_date(tokenize_record(rec, expand_value_repeats=True))))
                except StopIteration as stop:
                    next_i = stop.value

                kept_before: list[str] = []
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
                            state["current_dt"] = dt.datetime.combine(d, dt.time.min)
                        if kept_before:
                            out_lines.append("DATES")
                            out_lines.extend([f"  {r} /" for r in kept_before])
                            out_lines.append("/")
                        state["stopped"] = True
                        return
                    kept_before.append(rec_txt)
                    state["current_date"] = d
                    state["current_dt"] = dt.datetime.combine(d, dt.time.min)
                if kept_before:
                    out_lines.append("DATES")
                    out_lines.extend([f"  {r} /" for r in kept_before])
                    out_lines.append("/")
                i = next_i
                continue

            if kw == "TSTEP":
                rec, next_i = read_single_record(lines, i + 1, inline_rest=inline_rest)
                enforce_timing = truncate_at_tcut or (rptrst_dt is not None)
                if state["current_dt"] is None:
                    if enforce_timing:
                        raise ValueError(f"Ambiguous TSTEP timing in {cur_file}: no preceding START or DATES anchor.")
                    out_lines.extend(lines[i:next_i])
                    i = next_i
                    continue
                step_tokens = tokenize_record(rec, expand_value_repeats=True) if rec else []
                if not step_tokens:
                    if enforce_timing:
                        raise ValueError(f"Ambiguous empty TSTEP record in {cur_file}.")
                    out_lines.extend(lines[i:next_i])
                    i = next_i
                    continue
                kept_steps: list[str] = []
                for tok in step_tokens:
                    val = _safe_float(tok)
                    if val is None or val <= 0.0:
                        if enforce_timing:
                            raise ValueError(f"Ambiguous or invalid TSTEP step token {tok!r} in {cur_file}.")
                        continue
                    next_dt = state["current_dt"] + dt.timedelta(days=val)
                    if rptrst_dt is not None and not state["rptrst_injected"] and next_dt >= rptrst_dt:
                        if kept_steps:
                            out_lines.append("TSTEP")
                            out_lines.append(f"  {' '.join(kept_steps)} /")
                            kept_steps = []
                        out_lines.extend(["", "RPTRST", "  BASIC=2 /", ""])
                        state["rptrst_injected"] = True
                    if truncate_at_tcut and next_dt >= t_cut_dt:
                        if next_dt == t_cut_dt:
                            kept_steps.append(str(tok))
                            state["current_dt"] = next_dt
                            state["current_date"] = next_dt.date()
                        if kept_steps:
                            out_lines.append("TSTEP")
                            out_lines.append(f"  {' '.join(kept_steps)} /")
                        state["stopped"] = True
                        return
                    kept_steps.append(str(tok))
                    state["current_dt"] = next_dt
                    state["current_date"] = next_dt.date()
                if kept_steps:
                    out_lines.append("TSTEP")
                    out_lines.append(f"  {' '.join(kept_steps)} /")
                i = next_i
                continue

            out_lines.append(raw_line)
            i += 1

    _walk_lines(tmp_sched_lines, source_file, depth=0)
    return out_lines, bool(state["rptrst_injected"])


def _extract_path_aliases_from_deck(deck_file: Path) -> dict[str, str]:
    aliases: dict[str, str] = {}
    lines = deck_file.read_text(encoding="utf-8", errors="replace").splitlines()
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
        if parts[0].endswith("/"):
            inline_rest = "/" + (" " + inline_rest if inline_rest else "")
        if kw == "PATHS":
            gen = iter_records(lines, i, inline_rest=inline_rest)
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
    out_lines: list[str] = []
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
    atomic_write_text("\n".join(out_lines) + "\n", out_file, encoding="utf-8")
    return out_file


def _build_wconprod_block(
    producers_df: pd.DataFrame,
    case_mode: str,
) -> list[str]:
    if producers_df.empty:
        return []
    lines = ["WCONPROD"]
    for _, row in producers_df.sort_values("well").iterrows():
        well = str(row["well"])
        status = str(row["status_at_tcut"]).upper()
        wbhp = float(row["frozen_wbhp_bara"]) if pd.notna(row["frozen_wbhp_bara"]) else np.nan
        raw_wlpr = float(row["frozen_wlpr_sm3d"]) if pd.notna(row["frozen_wlpr_sm3d"]) else 0.0
        wlpr = raw_wlpr if np.isfinite(raw_wlpr) else 0.0
        safe_bhp = wbhp if (np.isfinite(wbhp) and wbhp > 0.0) else MIN_BHP_FLOOR_BARA
        min_floor_eff = (
            max(1.0, min(MIN_BHP_FLOOR_BARA, wbhp)) if (np.isfinite(wbhp) and wbhp > 0.0) else MIN_BHP_FLOOR_BARA
        )
        raw_floor = float(row["lrat_bhp_floor_bara"]) if pd.notna(row["lrat_bhp_floor_bara"]) else np.nan
        if np.isfinite(raw_floor):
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


def _build_wconinje_block(injectors_df: pd.DataFrame) -> list[str]:
    if injectors_df.empty:
        return []
    lines = ["WCONINJE"]
    for _, row in injectors_df.sort_values("well").iterrows():
        well = str(row["well"])
        fluid = str(row["inj_fluid"] or "WATER").upper()
        if fluid not in ("WATER", "GAS", "OIL"):
            fluid = "WATER"
        status = str(row["status_at_tcut"]).upper()
        raw_rate = float(row["frozen_inj_rate_sm3d"]) if pd.notna(row["frozen_inj_rate_sm3d"]) else 0.0
        rate = raw_rate if np.isfinite(raw_rate) else 0.0
        raw_bhp_lim = float(row["frozen_inj_bhp_limit_bara"]) if pd.notna(row["frozen_inj_bhp_limit_bara"]) else 400.0
        bhp_lim = raw_bhp_lim if (np.isfinite(raw_bhp_lim) and raw_bhp_lim > 0.0) else 400.0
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
    end_date: str | dt.date | None = None,
    schedule_info: dict[str, Any] | None = None,
    pre_tcut_inc_name: str | None = None,
) -> Path:
    """Build a zero-leakage OPM Flow ``RESTART`` deck for Cases 1, 2, or 3."""
    if case_mode not in VALID_CASE_MODES:
        raise ValueError(f"Invalid case_mode={case_mode!r}. Expected one of {VALID_CASE_MODES}.")
    base_file = Path(base_deck_path).resolve()
    out_file = Path(output_deck_path).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    deck_root = base_file.parent
    t_cut_d = _coerce_date(t_cut)
    aliases = _extract_path_aliases_from_deck(base_file)
    if (
        schedule_info is not None
        and schedule_info.get("t_cut") is not None
        and _coerce_date(schedule_info["t_cut"]) == t_cut_d
    ):
        sched = schedule_info
    else:
        sched = parse_norne_schedule_dates_and_wells(base_file, t_cut=t_cut_d)
    end_d = _coerce_date(end_date) if end_date is not None else max(sched["report_dates"])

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
    atomic_write_text("\n".join(pre_sched_lines) + "\n", inc_path, encoding="utf-8")

    producers_df = frozen_controls_df[frozen_controls_df["frozen_role"] == "producer"].copy()
    injectors_df = frozen_controls_df[frozen_controls_df["frozen_role"] == "injector"].copy()
    frozen_inj_set = set(injectors_df["well"].astype(str).tolist())

    post_dates = sorted(d for d in sched["report_dates"] if t_cut_d < d <= end_d)
    if not post_dates:
        raise ValueError(f"No post-T_cut report dates found in ({t_cut_d}, {end_d}].")

    inj_by_date: dict[dt.date, list[dict[str, Any]]] = collections.defaultdict(list)
    if case_mode == "oracle_inj_bhp":
        for ev in sched.get("wconinje_events", []):
            ev_d = ev.get("date")
            if ev_d is not None and t_cut_d <= ev_d <= end_d and ev["well"] in frozen_inj_set:
                inj_by_date[ev_d].append(ev)

    forecast_lines: list[str] = [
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
    out_lines: list[str] = []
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
    atomic_write_text("\n".join(out_lines) + "\n", out_file, encoding="utf-8")

    verify_deck_zero_leakage(out_file, case_mode=case_mode, frozen_controls_df=frozen_controls_df, t_cut=t_cut_d)
    return out_file


def _audit_pre_tcut_include(
    inc_path: Path,
    t_cut_d: dt.date | None,
    first_post_date: dt.date | None,
    start_date: dt.date | None = None,
) -> None:
    """Audit a pre-T_cut SCHEDULE INCLUDE file for Eclipse T_cut boundary leakage."""
    if not inc_path.is_file():
        raise ValueError(f"Referenced pre-T_cut INCLUDE file not found: {inc_path}")

    trailing_forbidden = set(FORBIDDEN_POST_TCUT_KEYWORDS) | {"WCONPROD", "WCONINJE"}
    lines = inc_path.read_text(encoding="utf-8", errors="replace").splitlines()
    t_cut_dt = dt.datetime.combine(t_cut_d, dt.time.min) if t_cut_d is not None else None
    current_dt: dt.datetime | None = dt.datetime.combine(start_date, dt.time.min) if start_date is not None else None
    i = 0
    n = len(lines)
    reached_tcut = False
    seen_any_date = False
    trailing_kws_after_last_date: list[str] = []

    while i < n:
        clean = strip_eclipse_comment(lines[i]).strip()
        i += 1
        if not clean:
            continue
        parts = clean.split(None, 1)
        kw = parts[0].upper().rstrip("/")
        inline_rest = parts[1] if len(parts) > 1 else ""
        if parts[0].endswith("/"):
            inline_rest = "/" + (" " + inline_rest if inline_rest else "")
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", kw):
            continue
        if kw == "END":
            continue
        if reached_tcut:
            raise ValueError(f"Post-T_cut keyword '{kw}' found after DATES/TSTEP T_cut ({t_cut_d}) in {inc_path}.")
        if kw == "DATES":
            seen_any_date = True
            trailing_kws_after_last_date = []
            gen = iter_records(lines, i, inline_rest=inline_rest)
            try:
                while True:
                    rec = next(gen)
                    d = parse_eclipse_date(tokenize_record(rec, expand_value_repeats=True))
                    if d is None:
                        continue
                    current_dt = dt.datetime.combine(d, dt.time.min)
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
        if kw == "TSTEP":
            rec, i = read_single_record(lines, i, inline_rest=inline_rest)
            if t_cut_dt is None:
                raise ValueError(
                    f"Ambiguous TSTEP timing in pre-T_cut include {inc_path}: explicit t_cut is required to audit TSTEP."
                )
            if current_dt is None:
                raise ValueError(
                    f"Ambiguous TSTEP timing in pre-T_cut include {inc_path}: no preceding START or DATES anchor."
                )
            step_tokens = tokenize_record(rec, expand_value_repeats=True) if rec else []
            if not step_tokens:
                raise ValueError(f"Ambiguous empty TSTEP record in pre-T_cut include {inc_path}.")
            seen_any_date = True
            trailing_kws_after_last_date = []
            for tok in step_tokens:
                if reached_tcut:
                    raise ValueError(
                        f"Post-T_cut TSTEP step {tok!r} found after reaching T_cut ({t_cut_d}) in {inc_path}."
                    )
                val = _safe_float(tok)
                if val is None or val <= 0.0:
                    raise ValueError(f"Ambiguous or invalid TSTEP step token {tok!r} in pre-T_cut include {inc_path}.")
                current_dt = current_dt + dt.timedelta(days=val)
                if current_dt > t_cut_dt:
                    raise ValueError(
                        f"Post-T_cut TSTEP date {current_dt.date()} (> {t_cut_d}) found in pre-T_cut include {inc_path}."
                    )
                if current_dt == t_cut_dt:
                    reached_tcut = True
            continue
        if seen_any_date and kw in trailing_forbidden:
            trailing_kws_after_last_date.append(kw)

    if seen_any_date and trailing_kws_after_last_date:
        raise ValueError(
            f"Control/well keywords {trailing_kws_after_last_date} found after final DATES/TSTEP block "
            f"in pre-T_cut include {inc_path}."
        )


def verify_deck_zero_leakage(
    deck_path: Path | str,
    case_mode: str,
    frozen_controls_df: pd.DataFrame,
    t_cut: str | dt.date | None = None,
) -> dict[str, Any]:
    """Audit a generated restart deck AND its pre-T_cut INCLUDE files for zero leakage & role integrity."""
    deck_file = Path(deck_path).resolve()
    t_cut_d = _coerce_date(t_cut) if t_cut is not None else None
    text = deck_file.read_text(encoding="utf-8", errors="replace")
    if POST_TCUT_FORECAST_MARKER not in text:
        raise ValueError(f"Missing {POST_TCUT_FORECAST_MARKER!r} in {deck_path}.")

    sections = dict(_split_deck_sections(text))
    sol_text = "\n".join(sections.get("SOLUTION", [])).upper()
    sched_text = "\n".join(sections.get("SCHEDULE", [])).upper()
    if "RESTART" not in sol_text:
        raise ValueError(f"SOLUTION section missing RESTART keyword in {deck_path}.")
    if "SKIPREST" not in sched_text:
        raise ValueError(f"SCHEDULE section missing SKIPREST keyword in {deck_path}.")

    deck_aliases = _extract_path_aliases_from_deck(deck_file)
    deck_start_date = _extract_start_date_from_lines(
        text.splitlines(), source_file=deck_file, deck_root=deck_file.parent, path_aliases=deck_aliases
    )

    post_text = text.split(POST_TCUT_FORECAST_MARKER, 1)[1]
    post_lines = post_text.splitlines()
    seen_dates = False
    first_post_date: dt.date | None = None
    wconprod_wells: set[str] = set()
    wconinje_wells: set[str] = set()
    post_dates_wconprod_count = 0
    post_dates_wconinje_count = 0
    forbidden_hits: list[str] = []

    i = 0
    n = len(post_lines)
    while i < n:
        clean = strip_eclipse_comment(post_lines[i]).strip()
        i += 1
        if not clean:
            continue
        parts = clean.split(None, 1)
        kw = parts[0].upper().rstrip("/")
        inline_rest = parts[1] if len(parts) > 1 else ""
        if parts[0].endswith("/"):
            inline_rest = "/" + (" " + inline_rest if inline_rest else "")
        if kw in FORBIDDEN_POST_TCUT_KEYWORDS:
            forbidden_hits.append(kw)
            continue
        if kw == "DATES":
            seen_dates = True
            gen = iter_records(post_lines, i, inline_rest=inline_rest)
            try:
                while True:
                    rec = next(gen)
                    d = parse_eclipse_date(tokenize_record(rec, expand_value_repeats=True))
                    if d is not None and (first_post_date is None or d < first_post_date):
                        first_post_date = d
            except StopIteration as stop:
                i = stop.value
            continue
        if kw == "WCONPROD":
            if seen_dates:
                post_dates_wconprod_count += 1
            gen = iter_records(post_lines, i, inline_rest=inline_rest)
            try:
                while True:
                    toks = tokenize_record(next(gen), expand_value_repeats=True)
                    if toks and toks[0]:
                        wconprod_wells.add(str(toks[0]))
            except StopIteration as stop:
                i = stop.value
            continue
        if kw == "WCONINJE":
            if seen_dates:
                post_dates_wconinje_count += 1
            gen = iter_records(post_lines, i, inline_rest=inline_rest)
            try:
                while True:
                    toks = tokenize_record(next(gen), expand_value_repeats=True)
                    if toks and toks[0]:
                        wconinje_wells.add(str(toks[0]))
            except StopIteration as stop:
                i = stop.value
            continue

    if forbidden_hits:
        raise ValueError(f"Forbidden post-T_cut keywords {forbidden_hits} found in {deck_path}.")
    if post_dates_wconprod_count > 0:
        raise ValueError(
            f"Case '{case_mode}' has {post_dates_wconprod_count} WCONPROD edits after post-T_cut DATES in {deck_path}."
        )
    if case_mode in ("bhp_frozen_inj", "lrat_frozen_inj") and post_dates_wconinje_count > 0:
        raise ValueError(
            f"Strict zero-leakage case '{case_mode}' has {post_dates_wconinje_count} "
            f"WCONINJE edits after post-T_cut DATES in {deck_path}."
        )
    overlap = sorted(wconprod_wells & wconinje_wells)
    if overlap:
        raise ValueError(f"Wells appear in both WCONPROD and WCONINJE post-T_cut: {overlap}.")

    expected_prod = set(frozen_controls_df.loc[frozen_controls_df["frozen_role"] == "producer", "well"].astype(str))
    expected_inj = set(frozen_controls_df.loc[frozen_controls_df["frozen_role"] == "injector", "well"].astype(str))
    bad_prod = sorted(wconprod_wells - expected_prod)
    bad_inj = sorted(wconinje_wells - expected_inj)
    if bad_prod or bad_inj:
        raise ValueError(
            f"Role violation in {deck_path}: unexpected WCONPROD={bad_prod}, unexpected WCONINJE={bad_inj}."
        )

    pre_sched_text = "\n".join(sections.get("SCHEDULE", []))
    pre_sched_lines = pre_sched_text.split(POST_TCUT_FORECAST_MARKER, 1)[0].splitlines()
    audited_includes: list[str] = []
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
                _audit_pre_tcut_include(
                    resolved_inc,
                    t_cut_d=t_cut_d,
                    first_post_date=first_post_date,
                    start_date=deck_start_date,
                )
                audited_includes.append(str(resolved_inc))

    return {
        "deck_path": str(deck_path),
        "case_mode": case_mode,
        "wconprod_wells": sorted(wconprod_wells),
        "wconinje_wells": sorted(wconinje_wells),
        "post_dates_wconprod_count": post_dates_wconprod_count,
        "post_dates_wconinje_count": post_dates_wconinje_count,
        "forbidden_hits": forbidden_hits,
        "audited_pre_tcut_includes": audited_includes,
        "verified": True,
    }
