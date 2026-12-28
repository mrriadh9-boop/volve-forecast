"""Egg Model synthetic observation synthesis, pre-``T_cut`` posterior weighting, and scoring.

Imports strictly one-way from ``volve.egg_decks`` and ``volve.metrics``.
"""

from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from volve.egg_decks import (
    EGG_INJECTORS,
    EGG_PRODUCERS,
    EGG_START_DATE,
    EGG_STEP_DAYS,
    EGG_TCUT_DAYS,
    _as_dt64_ns,
    _coerce_date,
    _find_summary_col,
    _summary_days_and_dates,
)
from volve.metrics import compute_well_mase, winkler_interval_score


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
    # Mid-point interpolation keeps degenerate ensembles exact and monotonic.
    cdf_mid = (np.cumsum(w_s) - 0.5 * w_s) / np.sum(w_s)
    return float(np.interp(q, cdf_mid, v_s, left=v_s[0], right=v_s[-1]))


def synthesize_observed_egg_panel(
    truth_summary_df: pd.DataFrame,
    seed: int = 2026,
    oil_noise_rel: float = 0.02,
    wc_noise_abs: float = 0.01,
    producers: Sequence[str] = EGG_PRODUCERS,
    injectors: Sequence[str] = EGG_INJECTORS,
    start_date: dt.date = EGG_START_DATE,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Extract noisy observed producer and injector panels from Realization 0 summary output."""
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

        flowing = q_liq_true > 1e-9
        oil_eps = rng.normal(0.0, max(float(oil_noise_rel), 0.0), size=len(q_oil_true))
        wc_eps = rng.normal(0.0, max(float(wc_noise_abs), 0.0), size=len(wc_true))
        q_oil_obs = np.where(flowing, np.maximum(q_oil_true * (1.0 + oil_eps), 0.0), 0.0)
        wc_obs = np.where(flowing, np.clip(wc_true + wc_eps, 0.0, 1.0), 0.0)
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
    """Compute normalized importance/GLUE weights strictly over ``days <= t_cut_days``."""
    if not prior_summaries:
        raise ValueError("prior_summaries must be non-empty.")
    temp = max(float(temperature), 1e-6)
    obs_pre = obs_df.loc[
        (obs_df["days"] <= float(t_cut_days)) & (obs_df["well"].isin(producers))
    ].copy()
    if obs_pre.empty:
        raise ValueError(f"No observed rows found with days <= t_cut_days={t_cut_days}.")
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
    for rid in sorted(prior_summaries):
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


def aggregate_ensemble_forecast(
    prior_panels: Dict[int, pd.DataFrame],
    weights: Optional[Dict[int, float]] = None,
    producers: Sequence[str] = EGG_PRODUCERS,
) -> pd.DataFrame:
    """Compute weighted P90 (10th), P50 (50th), and P10 (90th) quantiles across realizations."""
    if not prior_panels:
        raise ValueError("prior_panels must be non-empty.")

    rids = sorted(prior_panels)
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
    """Score a blind-window forecast panel against observed truth data."""
    obs_all = obs_df.loc[obs_df["well"].isin(wells)].sort_values(["well", "days"]).copy()
    if "dt_days" not in obs_all.columns:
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
