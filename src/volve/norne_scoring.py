"""Norne OPM Flow well qualification, monthly/native aggregation, scoreboard, and conservation helpers.

Imports only from ``volve.eclipse_parser``, ``volve.io_utils``, and ``volve.opm_io``
(strictly one-way, zero ``opm``/``resdata`` top-level imports).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from volve.eclipse_parser import _coerce_date
from volve.io_utils import atomic_savefig, atomic_write_csv, atomic_write_text
from volve.opm_io import _get_well_series, _normalize_summary_index

# ---------------------------------------------------------------------------
# Locked Norne Constants
# ---------------------------------------------------------------------------

NORNE_DEFAULT_TCUT = dt.date(2005, 9, 1)
NORNE_POST_ONLY_PRODUCERS: tuple[str, ...] = ("B-1AH", "B-1BH", "K-3H", "D-3BH")
NORNE_DUAL_ROLE_WELLS: tuple[str, ...] = (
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

VALID_CASE_MODES: tuple[str, ...] = (
    "bhp_frozen_inj",
    "lrat_frozen_inj",
    "oracle_inj_bhp",
)

REQUIRED_SUMMARY_VECTORS: tuple[str, ...] = (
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


def qualify_pre_tcut_active_producers(
    candidate_wells: Sequence[str],
    summary_df: pd.DataFrame,
    t_cut: str | dt.date | pd.Timestamp,
    min_cum_oil_sm3: float = 1.0,
    min_flowing_rate_sm3d: float = FLOWING_OIL_RATE_THRESHOLD_SM3D,
) -> tuple[list[str], list[str]]:
    """Qualify producers strictly with positive observed pre-``T_cut`` production.

    Mirrors Volve's ``15/9-F-5`` rule: a well with only a zero-rate ``OPEN`` placeholder
    before ``T_cut`` (like Norne ``D-3BH``) is moved to the excluded list.
    """
    df = _normalize_summary_index(summary_df)
    t_cut_ts = pd.Timestamp(_coerce_date(t_cut))
    pre_df = df.loc[df.index <= t_cut_ts]
    if pre_df.empty:
        return [], sorted(set(candidate_wells))

    qualified: list[str] = []
    excluded: list[str] = []
    for well in sorted(set(candidate_wells)):
        wopth = _get_well_series(pre_df, "WOPTH", well).dropna()
        wopt = _get_well_series(pre_df, "WOPT", well).dropna()
        woprh = _get_well_series(pre_df, "WOPRH", well).fillna(0.0)
        wopr = _get_well_series(pre_df, "WOPR", well).fillna(0.0)

        cum_obs = (
            float(wopth.iloc[-1] - wopth.iloc[0])
            if len(wopth) >= 2
            else (float(wopth.max()) if not wopth.empty else 0.0)
        )
        if cum_obs <= 0.0 and not wopt.empty:
            cum_obs = float(wopt.iloc[-1] - wopt.iloc[0]) if len(wopt) >= 2 else float(wopt.max())
        n_flow_obs = int((woprh > min_flowing_rate_sm3d).sum())
        n_flow_sim = int((wopr > min_flowing_rate_sm3d).sum())

        if (
            cum_obs > min_cum_oil_sm3
            or n_flow_obs > 0
            or (len(wopth) == 0 and int((woprh != 0).sum()) == 0 and n_flow_sim > 0)
        ):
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
    schedule_dates: Sequence[str | dt.date | pd.Timestamp] | None = None,
) -> list[pd.Timestamp]:
    """Return sorted exact schedule dates ``[T_cut, d1, d2, ...]`` shared across runs.

    Filters out non-midnight internal Newton solver substeps when ``schedule_dates``
    is not supplied so every case aligns onto identical report-step timestamps.
    """
    t_cut_ts = pd.Timestamp(_coerce_date(t_cut))
    if schedule_dates is not None:
        post = sorted(
            {pd.Timestamp(_coerce_date(d)) for d in schedule_dates if pd.Timestamp(_coerce_date(d)) > t_cut_ts}
        )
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
) -> dict[str, str]:
    """Classify evaluated producers into ``continuous`` vs. ``intermittent`` blind regimes."""
    t_cut_ts = pd.Timestamp(_coerce_date(t_cut))
    df = obs_monthly_df.copy()
    df["month_start"] = pd.to_datetime(df["month_start"], format="mixed")
    blind = df.loc[df["month_start"] >= t_cut_ts]
    regimes: dict[str, str] = {}
    for w in eval_wells:
        g = blind.loc[blind["well"] == w]
        active_m = int(
            (pd.to_numeric(g["liq_rate_obs"], errors="coerce").fillna(0.0) > FLOWING_OIL_RATE_THRESHOLD_SM3D).sum()
        )
        regimes[w] = "continuous" if active_m >= continuous_min_months else "intermittent"
    return regimes


def _cumulative_from_vector_or_trapezoid(
    t_days: np.ndarray,
    df: pd.DataFrame,
    cum_col: str,
    rate_col: str,
) -> tuple[np.ndarray, str]:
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
    anchor_df: pd.DataFrame | None = None,
    t_cut: str | dt.date | pd.Timestamp | None = None,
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
    if df.index.has_duplicates:
        df = df.groupby(level=0, sort=True).last()

    t_start = df.index[0]
    t_end = df.index[-1]
    t_days = (df.index - t_start).total_seconds().to_numpy(dtype=np.float64) / 86400.0

    first_next_month = (t_start.to_period("M") + 1).to_timestamp()
    inner_bounds = pd.date_range(start=first_next_month, end=t_end, freq="MS")
    boundaries = [t_start] + [b for b in inner_bounds if t_start < b < t_end] + [t_end]
    b_days = np.array([(b - t_start).total_seconds() / 86400.0 for b in boundaries], dtype=np.float64)

    rows: list[dict[str, Any]] = []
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

            rec: dict[str, Any] = {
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
    target_dates: Sequence[pd.Timestamp | dt.date | str] | None = None,
    anchor_df: pd.DataFrame | None = None,
    t_cut: str | dt.date | pd.Timestamp | None = None,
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

    rows: list[dict[str, Any]] = []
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

        woprh: np.ndarray | None = None
        wwprh: np.ndarray | None = None
        dv_oh: np.ndarray | None = None
        dv_wh: np.ndarray | None = None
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
            rec: dict[str, Any] = {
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
    regime_map: dict[str, str] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute exact macro well-mean Oil WAPE (%) and WC MAE (pts) across shared producers."""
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

    eff_regimes: dict[str, str] = {}
    if regime_map is not None:
        eff_regimes = dict(regime_map)
    else:
        for w in scored_wells:
            gw = merged.loc[merged["well"] == w]
            frac_act = float((gw["liq_rate_obs"] > FLOWING_OIL_RATE_THRESHOLD_SM3D).mean()) if not gw.empty else 0.0
            eff_regimes[w] = "continuous" if frac_act >= 0.8 else "intermittent"

    per_well_rows: list[dict[str, Any]] = []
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

        act_oil_mask = y_obs > FLOWING_OIL_RATE_THRESHOLD_SM3D
        if not is_oracle and bool(act_oil_mask.any()):
            w_act = _safe_period_weights(g.loc[act_oil_mask])
            act_denom = float(np.sum(w_act * y_obs[act_oil_mask]))
            if act_denom > 1e-9:
                act_oil_wape = float(
                    np.sum(w_act * np.abs(y_obs[act_oil_mask] - y_pred[act_oil_mask])) / act_denom * 100.0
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
                np.sum(w_obs_wc * g_wc_obs_valid["wc_obs"].to_numpy(dtype=np.float64)) / float(np.sum(w_obs_wc)) * 100.0
            )
        else:
            obs_mean_wc = np.nan

        cum_obs_k = float(np.sum(g["oil_vol_obs"].to_numpy(dtype=np.float64)) / 1000.0)
        cum_pred_k = float(np.sum(g["oil_vol_sim"].to_numpy(dtype=np.float64)) / 1000.0)
        cum_err_pct = (
            float((cum_pred_k - cum_obs_k) / cum_obs_k * 100.0) if (not is_oracle and abs(cum_obs_k) > 1e-9) else np.nan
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
    wc_cont = (
        float(cont_df["wc_mae_pts"].mean()) if (not cont_df.empty and cont_df["wc_mae_pts"].notna().any()) else np.nan
    )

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
            float(
                np.sum(np.abs(merged["oil_vol_obs"].to_numpy(float) - merged["oil_vol_sim"].to_numpy(float)))
                / obs_vol_total
                * 100.0
            )
            if obs_vol_total > 1e-9
            else np.nan
        )
        oil_median = float(per_well_df["oil_wape_pct"].median())
        act_oil_macro = (
            float(per_well_df["active_only_oil_wape_pct"].mean())
            if per_well_df["active_only_oil_wape_pct"].notna().any()
            else np.nan
        )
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
    end_date: str | dt.date | pd.Timestamp | None = None,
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
) -> dict[str, Any]:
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
    collapse_df = (
        pd.read_csv(src / "opm_collapse_checks.csv", index_col=0)
        if (src / "opm_collapse_checks.csv").is_file()
        else pd.DataFrame()
    )

    if (src / "observed_monthly.csv").is_file():
        prev_obs = pd.read_csv(src / "observed_monthly.csv")
        candidates = sorted(prev_obs["well"].unique().tolist())
    else:
        candidates = sorted(ctrl_df.loc[ctrl_df["frozen_role"] == "producer", "well"].astype(str).tolist())

    eval_wells, zero_pre_excluded = qualify_pre_tcut_active_producers(candidates, df_hist, t_cut=t_cut_d)
    excluded_all = sorted(set(NORNE_POST_ONLY_PRODUCERS) | set(zero_pre_excluded))
    eval_wells = [w for w in eval_wells if w not in set(zero_pre_excluded)]

    target_dates = get_common_schedule_dates(df_hist, list(case_dfs.values()), t_cut=t_cut_d)

    obs_monthly = aggregate_summary_to_monthly(df_hist, wells=eval_wells, include_history=True)
    obs_native = extract_native_step_panel(df_hist, wells=eval_wells, include_history=True, target_dates=target_dates)
    regime_map = classify_norne_well_regimes(
        obs_monthly, eval_wells=eval_wells, t_cut=t_cut_d, continuous_min_months=12
    )

    all_cases: dict[str, pd.DataFrame] = {"wconhist_oracle": df_hist}
    all_cases.update(case_dfs)

    sb_rows: list[dict[str, Any]] = []
    pw_parts: list[pd.DataFrame] = []
    for cname, cdf in all_cases.items():
        anc = None if cname == "wconhist_oracle" else df_hist
        pred_m = aggregate_summary_to_monthly(
            cdf, wells=eval_wells, include_history=False, anchor_df=anc, t_cut=t_cut_d
        )
        pred_n = extract_native_step_panel(
            cdf, wells=eval_wells, include_history=False, target_dates=target_dates, anchor_df=anc, t_cut=t_cut_d
        )
        sm, pwm = compute_norne_opm_scoreboard(
            pred_m,
            obs_monthly,
            eval_wells,
            t_cut_d,
            cname,
            excluded_wells=excluded_all,
            cadence="monthly",
            regime_map=regime_map,
        )
        sn, pwn = compute_norne_opm_scoreboard(
            pred_n,
            obs_native,
            eval_wells,
            t_cut_d,
            cname,
            excluded_wells=excluded_all,
            cadence="native",
            regime_map=regime_map,
        )
        sb_rows.extend([sm, sn])
        pw_parts.extend([pwm, pwn])

    scoreboard_df = pd.DataFrame(sb_rows)
    per_well_df = pd.concat(pw_parts, ignore_index=True)

    exact_obs_ksm3 = verify_scoreboard_obs_conservation(
        scoreboard_df,
        base_df=df_hist,
        eval_wells=eval_wells,
        t_cut=t_cut_d,
        end_date=target_dates[-1],
        tol_ksm3=tol_ksm3,
    )

    atomic_write_csv(ctrl_df, dst / "frozen_controls.csv", index=False)
    atomic_write_csv(obs_monthly, dst / "observed_monthly.csv", index=False)
    atomic_write_csv(scoreboard_df, dst / "opm_scoreboard.csv", index=False)
    atomic_write_csv(per_well_df, dst / "opm_per_well_metrics.csv", index=False)
    if not collapse_df.empty:
        atomic_write_csv(collapse_df, dst / "opm_collapse_checks.csv", index=True)

    e3_row = ctrl_df.loc[ctrl_df["well"] == "E-3CH"]
    e3_bhp = float(e3_row["frozen_wbhp_bara"].iloc[0]) if not e3_row.empty else np.nan

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax = axes[0, 0]
    obs_f = df_hist["FOPRH"] if "FOPRH" in df_hist.columns else df_hist["FOPR"]
    obs_f.loc[obs_f.index >= t_cut_ts - pd.Timedelta(days=365)].plot(
        ax=ax, color="black", lw=2, label="Observed (FOPRH)"
    )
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
    for cname in list(case_dfs) + ["wconhist_oracle"]:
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
    atomic_savefig(fig, dst / "opm_diagnostics.png", dpi=150)
    plt.close(fig)

    pw_c1_m = per_well_df[
        (per_well_df["case_name"] == "opm_blind_bhp_frozen_inj") & (per_well_df["cadence"] == "monthly")
    ].sort_values("oil_wape_pct", ascending=False)
    pw_cols = [
        "well",
        "regime",
        "obs_active_steps",
        "pred_active_steps",
        "cum_oil_obs_ksm3",
        "cum_oil_pred_ksm3",
        "cum_oil_err_pct",
        "oil_wape_pct",
        "active_only_oil_wape_pct",
        "obs_mean_wc_pct",
        "pred_mean_wc_pct",
        "wc_mae_pts",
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
    atomic_write_text("\n".join(report_lines) + "\n", report_path, encoding="utf-8")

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
) -> dict[str, Any]:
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
