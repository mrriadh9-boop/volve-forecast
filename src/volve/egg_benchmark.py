"""Egg Model twin-experiment benchmark orchestrator (Mode 1 open-loop & Mode 2 rolling causal).

Reuses core ``volve`` physics, DCA, sequence models (GRU/TCN), HistGBR, causal CQR+ACI,
and scoring primitives. Strictly enforces pre-``T_cut`` causality, observed-only inputs
for ML/physics baselines, and exact ``field_cum_oil_obs_ksm3`` conservation.
"""

from __future__ import annotations

import argparse
import datetime as dt
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from volve.calibration import apply_causal_cqr_aci
from volve.config import seed_everything
from volve.models import (
    RollingCausalDCABaseline,
    SingleTargetQuantileGRU,
    SingleTargetQuantileTCN,
    pinball_loss,
)
from volve.norne_open_loop import MonthlyCRMPKovalModel
from volve.opm_egg import (
    EGG_END_DAYS,
    EGG_INJECTORS,
    EGG_PRIOR_REALIZATIONS,
    EGG_PRODUCERS,
    EGG_START_DATE,
    EGG_STEP_DAYS,
    EGG_TCUT_DAYS,
    EGG_TRUTH_REALIZATION,
    aggregate_ensemble_forecast,
    compute_egg_scoreboard,
    compute_pre_tcut_posterior_weights,
    generate_egg_injection_schedule,
    synthesize_observed_egg_panel,
    validate_twin_isolation,
    verify_egg_obs_conservation,
)

__all__ = [
    "generate_synthetic_egg_dataset",
    "run_egg_mode1_open_loop",
    "run_egg_mode2_rolling",
    "main",
]


# ---------------------------------------------------------------------------
# Internal Helpers: Synthetic Egg Dataset (for --smoke & CI)
# ---------------------------------------------------------------------------


def _simulate_toy_egg_summary(
    schedule_df: pd.DataFrame,
    perm_scale: float,
    conn_matrix: np.ndarray,
    tau_days: float,
    wc_speed: float,
    koval_k: float,
    producers: Sequence[str] = EGG_PRODUCERS,
    injectors: Sequence[str] = EGG_INJECTORS,
) -> pd.DataFrame:
    """Fast deterministic RC + Koval proxy Egg summary for CI and ``--smoke`` testing."""
    days = schedule_df["days"].to_numpy(dtype=np.float64)
    dates = pd.to_datetime(schedule_df["date"]).to_numpy()
    n_steps = len(days)
    dt_step = float(np.median(np.diff(days))) if n_steps > 1 else float(EGG_STEP_DAYS)
    inj_mat = schedule_df[list(injectors)].to_numpy(dtype=np.float64)
    alpha = float(np.exp(-dt_step / max(tau_days, 10.0)))

    data: Dict[str, Any] = {"days": days, "date": dates}
    fopr = np.zeros(n_steps, dtype=np.float64)
    fwpr = np.zeros(n_steps, dtype=np.float64)
    fwir = np.sum(inj_mat, axis=1)

    for j, inj in enumerate(injectors):
        data[f"WWIR:{inj}"] = inj_mat[:, j]
        data[f"WWIT:{inj}"] = np.cumsum(inj_mat[:, j] * dt_step)

    for p_idx, prod in enumerate(producers):
        q_liq = np.zeros(n_steps, dtype=np.float64)
        q_state = 180.0 * perm_scale * (1.0 - 0.08 * p_idx)
        cum_inj_alloc = 0.0
        q_oil = np.zeros(n_steps, dtype=np.float64)
        q_wat = np.zeros(n_steps, dtype=np.float64)
        wc = np.zeros(n_steps, dtype=np.float64)
        pore_vol = (180000.0 + 25000.0 * p_idx) / max(perm_scale, 0.5)

        for s in range(n_steps):
            drive = float(np.dot(conn_matrix[p_idx], inj_mat[s])) * perm_scale
            q_state = alpha * q_state + (1.0 - alpha) * drive
            q_liq[s] = max(q_state, 20.0)
            cum_inj_alloc += drive * dt_step
            pv_i = cum_inj_alloc / max(pore_vol, 1.0)
            # Koval-like breakthrough curve
            x = max(pv_i * wc_speed - 0.12 * (p_idx + 1), 0.0)
            if x <= 0.0:
                wc_s = 0.01
            else:
                k_eff = max(koval_k, 1.1)
                num = k_eff * np.sqrt(x)
                wc_s = float(np.clip(num / (1.0 + num), 0.01, 0.98))
            wc[s] = wc_s
            q_wat[s] = q_liq[s] * wc_s
            q_oil[s] = q_liq[s] * (1.0 - wc_s)

        data[f"WOPR:{prod}"] = q_oil
        data[f"WWPR:{prod}"] = q_wat
        data[f"WLPR:{prod}"] = q_liq
        data[f"WWCT:{prod}"] = wc
        data[f"WOPT:{prod}"] = np.cumsum(q_oil * dt_step)
        data[f"WWPT:{prod}"] = np.cumsum(q_wat * dt_step)
        data[f"WBHP:{prod}"] = np.full(n_steps, 395.0, dtype=np.float64)
        fopr += q_oil
        fwpr += q_wat

    flpr = fopr + fwpr
    data["FOPR"] = fopr
    data["FWPR"] = fwpr
    data["FWIR"] = fwir
    data["FWCT"] = np.where(flpr > 1e-9, fwpr / np.maximum(flpr, 1e-9), 0.0)
    data["FOPT"] = np.cumsum(fopr * dt_step)
    data["FWPT"] = np.cumsum(fwpr * dt_step)
    data["FWIT"] = np.cumsum(fwir * dt_step)
    return pd.DataFrame(data)


def generate_synthetic_egg_dataset(
    n_prior: int = 20,
    total_days: int = EGG_END_DAYS,
    step_days: int = EGG_STEP_DAYS,
    t_cut_days: int = EGG_TCUT_DAYS,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Generate a complete synthetic Egg Model twin dataset for CI/smoke verification."""
    rng = np.random.default_rng(int(seed))
    schedule_oracle = generate_egg_injection_schedule(
        start_date=EGG_START_DATE,
        total_days=total_days,
        step_days=step_days,
        seed=seed,
    )
    schedule_frozen = schedule_oracle.copy()
    pre = schedule_oracle.loc[schedule_oracle["days"] <= t_cut_days]
    trail = pre.loc[pre["days"] >= t_cut_days - 30.0]
    if trail.empty:
        trail = pre.tail(1)
    for inj in EGG_INJECTORS:
        mean_rate = float(trail[inj].mean())
        schedule_frozen.loc[schedule_frozen["days"] > t_cut_days, inj] = mean_rate

    def _rand_conn() -> np.ndarray:
        raw = rng.uniform(0.15, 1.0, size=(len(EGG_PRODUCERS), len(EGG_INJECTORS)))
        raw /= np.sum(raw, axis=0, keepdims=True)
        return raw * 1.1

    truth_conn = _rand_conn()
    truth_summary = _simulate_toy_egg_summary(
        schedule_oracle, perm_scale=1.0, conn_matrix=truth_conn, tau_days=140.0, wc_speed=1.25, koval_k=2.8
    )
    oracle_geo_frozen = _simulate_toy_egg_summary(
        schedule_frozen, perm_scale=1.0, conn_matrix=truth_conn, tau_days=140.0, wc_speed=1.25, koval_k=2.8
    )
    obs_df, inj_df = synthesize_observed_egg_panel(truth_summary, seed=seed)

    prior_ids = tuple(range(1, int(n_prior) + 1))
    validate_twin_isolation(EGG_TRUTH_REALIZATION, prior_ids)
    prior_frozen: Dict[int, pd.DataFrame] = {}
    prior_oracle_inj: Dict[int, pd.DataFrame] = {}
    for rid in prior_ids:
        p_scale = float(np.clip(rng.normal(1.0, 0.22), 0.6, 1.5))
        p_conn = _rand_conn()
        p_tau = float(np.clip(rng.normal(145.0, 45.0), 50.0, 280.0))
        p_wc = float(np.clip(rng.normal(1.25, 0.35), 0.5, 2.2))
        p_k = float(np.clip(rng.normal(2.8, 0.9), 1.2, 6.0))
        prior_frozen[rid] = _simulate_toy_egg_summary(
            schedule_frozen, perm_scale=p_scale, conn_matrix=p_conn, tau_days=p_tau, wc_speed=p_wc, koval_k=p_k
        )
        prior_oracle_inj[rid] = _simulate_toy_egg_summary(
            schedule_oracle, perm_scale=p_scale, conn_matrix=p_conn, tau_days=p_tau, wc_speed=p_wc, koval_k=p_k
        )

    return {
        "obs_df": obs_df,
        "inj_df": inj_df,
        "truth_summary": truth_summary,
        "prior_frozen": prior_frozen,
        "prior_oracle_inj": prior_oracle_inj,
        "oracle_geo_frozen": oracle_geo_frozen,
        "t_cut_days": int(t_cut_days),
        "total_days": int(total_days),
        "step_days": int(step_days),
    }


# ---------------------------------------------------------------------------
# Internal Helpers: Causal Panel Adaptation for CRMP+Koval, DCA & ML
# ---------------------------------------------------------------------------


def _panel_to_monthly_crmp_inputs(
    obs_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    cutoff_days: float,
    period_days: float = 30.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, Dict[int, pd.Timestamp]]:
    """Map Egg step panels onto pseudo-monthly bins for ``MonthlyCRMPKovalModel``."""
    obs_pre = obs_df.loc[obs_df["days"] <= cutoff_days].copy()
    inj_pre = inj_df.loc[inj_df["days"] <= cutoff_days].copy()
    obs_pre["bin_id"] = (obs_pre["days"] // period_days).astype(int)
    inj_pre["bin_id"] = (inj_pre["days"] // period_days).astype(int)

    all_bins = sorted(set(obs_pre["bin_id"].unique()) | set(inj_pre["bin_id"].unique()))
    base_ts = pd.Timestamp(EGG_START_DATE)
    bin_to_ts = {b: base_ts + pd.DateOffset(months=int(b)) for b in all_bins}
    cutoff_ts = bin_to_ts[max(all_bins)] + pd.DateOffset(months=1)

    obs_m = (
        obs_pre.groupby(["well", "bin_id"], as_index=False)
        .agg(
            liq_rate_obs=("liq_rate_sm3d", "mean"),
            oil_rate_obs=("oil_rate_sm3d", "mean"),
            water_rate_obs=("wat_rate_sm3d", "mean"),
            wc_obs=("wc_frac", "mean"),
            days_in_period=("dt_days", "sum"),
        )
    )
    obs_m["month_start"] = obs_m["bin_id"].map(bin_to_ts)

    inj_piv = inj_pre.pivot_table(
        index="bin_id", columns="well", values="winj_rate_sm3d", aggfunc="mean"
    ).fillna(0.0)
    inj_piv.columns = [f"tot_inj_rate::{c}" for c in inj_piv.columns]
    inj_m = inj_piv.reset_index()
    inj_m["month_start"] = inj_m["bin_id"].map(bin_to_ts)
    return obs_m, inj_m, cutoff_ts, bin_to_ts


def _fit_predict_crmp_koval_open_loop(
    obs_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    t_cut_days: float,
    blind_days: np.ndarray,
    wells: Sequence[str] = EGG_PRODUCERS,
) -> pd.DataFrame:
    """Fit ``MonthlyCRMPKovalModel`` strictly ``<= t_cut_days`` and forecast with frozen trailing-30d injection."""
    obs_m, inj_m, cutoff_ts, bin_to_ts = _panel_to_monthly_crmp_inputs(obs_df, inj_df, t_cut_days)
    model = MonthlyCRMPKovalModel(min_crm_active_months=4, min_koval_active_months=3)
    model.fit(obs_m, inj_m, eval_wells=wells, fit_cutoff=cutoff_ts)

    # Freeze injector rates strictly at trailing 30-day pre-cutoff mean.
    inj_pre = inj_df.loc[inj_df["days"] <= t_cut_days]
    trail = inj_pre.loc[inj_pre["days"] >= t_cut_days - 30.0]
    if trail.empty:
        trail = inj_pre
    frozen_inj_vals = {
        w: float(trail.loc[trail["well"] == w, "winj_rate_sm3d"].mean())
        for w in sorted(inj_df["well"].unique())
    }

    last_bin = max(bin_to_ts.keys())
    max_fut_bin = int(np.max(blind_days) // 30.0)
    fut_bins = list(range(last_bin + 1, max(max_fut_bin + 1, last_bin + 2)))
    fut_inj_rows: List[Dict[str, Any]] = []
    fut_obs_rows: List[Dict[str, Any]] = []
    for b in fut_bins:
        ts_b = bin_to_ts[last_bin] + pd.DateOffset(months=int(b - last_bin))
        row: Dict[str, Any] = {"bin_id": b, "month_start": ts_b}
        for w, val in frozen_inj_vals.items():
            row[f"tot_inj_rate::{w}"] = val
        fut_inj_rows.append(row)
        for w in wells:
            # Placeholder future rows carrying only calendar metadata (NaN observed targets).
            fut_obs_rows.append(
                {
                    "well": w,
                    "bin_id": b,
                    "month_start": ts_b,
                    "days_in_period": 30.0,
                    "liq_rate_obs": np.nan,
                    "oil_rate_obs": np.nan,
                    "water_rate_obs": np.nan,
                    "wc_obs": np.nan,
                }
            )
    inj_all_df = pd.concat([inj_m, pd.DataFrame(fut_inj_rows)], ignore_index=True)
    obs_all_df = pd.concat([obs_m, pd.DataFrame(fut_obs_rows)], ignore_index=True)

    fc = model.predict_open_loop(
        obs_all_df,
        inj_all_df,
        eval_wells=wells,
        t_cut=cutoff_ts,
        frozen_inj=True,
    )
    date_map = (
        obs_df.loc[obs_df["days"].isin(blind_days), ["days", "date"]]
        .drop_duplicates("days")
        .set_index("days")["date"]
        .to_dict()
    )
    out_rows: List[Dict[str, Any]] = []
    for w in wells:
        fw = fc.loc[fc["well"] == w].sort_values("month_start").copy()
        if fw.empty:
            last_obs = obs_df.loc[(obs_df["well"] == w) & (obs_df["days"] <= t_cut_days)].tail(1)
            o_val = float(last_obs["oil_rate_sm3d"].iloc[0]) if not last_obs.empty else 0.0
            wc_val = float(last_obs["wc_frac"].iloc[0]) if not last_obs.empty else 0.0
            for d in blind_days:
                out_rows.append(
                    {"well": w, "days": float(d), "date": date_map[d], "oil_P50": o_val, "wc_P50": wc_val}
                )
            continue
        fw_days = np.array([float(b * 30.0 + 15.0) for b in fut_bins[: len(fw)]], dtype=np.float64)
        o_interp = np.maximum(
            np.interp(blind_days, fw_days, fw["oil_rate_sim"].fillna(0.0).to_numpy(dtype=np.float64)), 0.0
        )
        wc_interp = np.clip(
            np.interp(blind_days, fw_days, fw["wc_sim"].fillna(0.0).to_numpy(dtype=np.float64)), 0.0, 1.0
        )
        for d, o_v, wc_v in zip(blind_days, o_interp, wc_interp):
            out_rows.append(
                {"well": w, "days": float(d), "date": date_map[d], "oil_P50": float(o_v), "wc_P50": float(wc_v)}
            )
    return pd.DataFrame(out_rows).sort_values(["well", "days"]).reset_index(drop=True)


def _fit_predict_crmp_koval_rolling_origin(
    obs_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    t_cut_days: float,
    te_df: pd.DataFrame,
    wells: Sequence[str] = EGG_PRODUCERS,
) -> pd.DataFrame:
    """Fit ``MonthlyCRMPKovalModel`` strictly ``<= t_cut_days`` and forecast per origin ``d_orig``.

    For each unique ``origin_days`` in ``te_df``, forecasts ``H`` days ahead holding
    injection frozen at its trailing 30-day (``<= d_orig``) mean (zero post-origin lookahead).
    """
    obs_m, inj_m, cutoff_ts, bin_to_ts = _panel_to_monthly_crmp_inputs(obs_df, inj_df, t_cut_days)
    model = MonthlyCRMPKovalModel(min_crm_active_months=4, min_koval_active_months=3)
    model.fit(obs_m, inj_m, eval_wells=wells, fit_cutoff=cutoff_ts)

    inj_wells = sorted(inj_df["well"].unique())
    last_fit_bin = max(bin_to_ts.keys())
    base_ts = pd.Timestamp(EGG_START_DATE)
    pred_rows: List[Dict[str, Any]] = []

    for d_orig, grp in te_df.groupby("origin_days", sort=True):
        d_orig_f = float(d_orig)
        target_days = np.sort(grp["days"].unique().astype(np.float64))
        if target_days.size == 0:
            continue

        # Build strictly causal history up to d_orig_f
        obs_h = obs_df.loc[obs_df["days"] <= d_orig_f].copy()
        inj_h = inj_df.loc[inj_df["days"] <= d_orig_f].copy()
        obs_h["bin_id"] = (obs_h["days"] // 30.0).astype(int)
        inj_h["bin_id"] = (inj_h["days"] // 30.0).astype(int)
        hist_bins = sorted(set(obs_h["bin_id"].unique()) | set(inj_h["bin_id"].unique()))
        if not hist_bins:
            continue
        cur_bin = max(hist_bins)
        origin_ts = base_ts + pd.DateOffset(months=int(cur_bin + 1))

        # Freeze injection at trailing 30-day mean (<= d_orig_f)
        trail = inj_h.loc[inj_h["days"] >= d_orig_f - 30.0]
        if trail.empty:
            trail = inj_h
        frozen_inj_vals = {
            w: float(trail.loc[trail["well"] == w, "winj_rate_sm3d"].mean())
            for w in inj_wells
        }

        obs_m_h = (
            obs_h.groupby(["well", "bin_id"], as_index=False)
            .agg(
                liq_rate_obs=("liq_rate_sm3d", "mean"),
                oil_rate_obs=("oil_rate_sm3d", "mean"),
                water_rate_obs=("wat_rate_sm3d", "mean"),
                wc_obs=("wc_frac", "mean"),
                days_in_period=("dt_days", "sum"),
            )
        )
        obs_m_h["month_start"] = [base_ts + pd.DateOffset(months=int(b)) for b in obs_m_h["bin_id"]]

        inj_piv_h = inj_h.pivot_table(
            index="bin_id", columns="well", values="winj_rate_sm3d", aggfunc="mean"
        ).fillna(0.0)
        inj_piv_h.columns = [f"tot_inj_rate::{c}" for c in inj_piv_h.columns]
        inj_m_h = inj_piv_h.reset_index()
        inj_m_h["month_start"] = [base_ts + pd.DateOffset(months=int(b)) for b in inj_m_h["bin_id"]]

        max_fut_bin = int(np.max(target_days) // 30.0)
        fut_bins = list(range(cur_bin + 1, max(max_fut_bin + 1, cur_bin + 2)))
        fut_inj_rows: List[Dict[str, Any]] = []
        fut_obs_rows: List[Dict[str, Any]] = []
        for b in fut_bins:
            ts_b = base_ts + pd.DateOffset(months=int(b))
            i_row: Dict[str, Any] = {"bin_id": b, "month_start": ts_b}
            for w in inj_wells:
                i_row[f"tot_inj_rate::{w}"] = frozen_inj_vals[w]
            fut_inj_rows.append(i_row)
            for w in wells:
                fut_obs_rows.append(
                    {
                        "well": w,
                        "bin_id": b,
                        "month_start": ts_b,
                        "days_in_period": 30.0,
                        "liq_rate_obs": np.nan,
                        "oil_rate_obs": np.nan,
                        "water_rate_obs": np.nan,
                        "wc_obs": np.nan,
                    }
                )
        inj_all_h = pd.concat([inj_m_h, pd.DataFrame(fut_inj_rows)], ignore_index=True)
        obs_all_h = pd.concat([obs_m_h, pd.DataFrame(fut_obs_rows)], ignore_index=True)

        fc = model.predict_open_loop(
            obs_all_h,
            inj_all_h,
            eval_wells=wells,
            t_cut=origin_ts,
            frozen_inj=True,
        )
        # Ensure anchor bin at last_fit_bin exists via fallback to latest obs if empty
        for w in wells:
            fw = fc.loc[fc["well"] == w].sort_values("month_start")
            if fw.empty:
                last_obs = obs_h.loc[obs_h["well"] == w].tail(1)
                o_val = float(last_obs["oil_rate_sm3d"].iloc[0]) if not last_obs.empty else 0.0
                wc_val = float(last_obs["wc_frac"].iloc[0]) if not last_obs.empty else 0.0
                for d_t in target_days:
                    pred_rows.append(
                        {"well": w, "origin_days": d_orig_f, "days": float(d_t), "oil_P50": o_val, "wc_P50": wc_val}
                    )
                continue
            fw_days = np.array([float(b * 30.0 + 15.0) for b in fut_bins[: len(fw)]], dtype=np.float64)
            o_interp = np.maximum(
                np.interp(target_days, fw_days, fw["oil_rate_sim"].fillna(0.0).to_numpy(dtype=np.float64)), 0.0
            )
            wc_interp = np.clip(
                np.interp(target_days, fw_days, fw["wc_sim"].fillna(0.0).to_numpy(dtype=np.float64)), 0.0, 1.0
            )
            for d_t, o_v, wc_v in zip(target_days, o_interp, wc_interp):
                pred_rows.append(
                    {"well": w, "origin_days": d_orig_f, "days": float(d_t), "oil_P50": float(o_v), "wc_P50": float(wc_v)}
                )
    del last_fit_bin
    return pd.DataFrame(pred_rows)


def _fit_predict_arps_dca(
    obs_df: pd.DataFrame,
    origin_days: float,
    target_days: np.ndarray,
    wells: Sequence[str] = EGG_PRODUCERS,
) -> pd.DataFrame:
    """Strictly causal log-linear exponential Arps DCA fit on ``days <= origin_days``."""
    date_map = (
        obs_df.loc[obs_df["days"].isin(target_days), ["days", "date"]]
        .drop_duplicates("days")
        .set_index("days")["date"]
        .to_dict()
    )
    rows: List[Dict[str, Any]] = []
    for w in wells:
        hist = obs_df.loc[(obs_df["well"] == w) & (obs_df["days"] <= origin_days)].sort_values("days")
        trail = hist.tail(min(len(hist), 36))
        t = trail["days"].to_numpy(dtype=np.float64)
        q = np.maximum(trail["oil_rate_sm3d"].to_numpy(dtype=np.float64), 1e-3)
        wc = np.clip(trail["wc_frac"].to_numpy(dtype=np.float64), 0.0, 1.0)

        if len(t) >= 4:
            dt_rel = t - t[0]
            log_q = np.log(q)
            slope, intercept = np.polyfit(dt_rel, log_q, 1)
            # Physically constrain oil decline rate to non-positive (no unphysical runaway growth).
            slope = float(np.clip(slope, -0.02, 0.0))
            o_pred = np.maximum(np.exp(intercept + slope * (target_days - t[0])), 0.0)
            wc_slope, wc_int = np.polyfit(dt_rel, wc, 1)
            wc_slope = float(np.clip(wc_slope, 0.0, 0.005))
            wc_pred = np.clip(wc_int + wc_slope * (target_days - t[0]), 0.0, 1.0)
        else:
            o_pred = np.full_like(target_days, float(np.median(q)), dtype=np.float64)
            wc_pred = np.full_like(target_days, float(np.median(wc)), dtype=np.float64)

        for d, o_v, wc_v in zip(target_days, o_pred, wc_pred):
            rows.append(
                {"well": w, "days": float(d), "date": date_map[d], "oil_P50": float(o_v), "wc_P50": float(wc_v)}
            )
    return pd.DataFrame(rows).sort_values(["well", "days"]).reset_index(drop=True)


def _predict_last30d_median(
    obs_df: pd.DataFrame,
    origin_days: float,
    target_days: np.ndarray,
    wells: Sequence[str] = EGG_PRODUCERS,
) -> pd.DataFrame:
    """Flat persistence baseline equal to trailing 30-day (``<= origin_days``) median."""
    date_map = (
        obs_df.loc[obs_df["days"].isin(target_days), ["days", "date"]]
        .drop_duplicates("days")
        .set_index("days")["date"]
        .to_dict()
    )
    rows: List[Dict[str, Any]] = []
    for w in wells:
        hist = obs_df.loc[(obs_df["well"] == w) & (obs_df["days"] <= origin_days)]
        trail = hist.loc[hist["days"] >= origin_days - 30.0]
        if trail.empty:
            trail = hist.tail(1)
        o_med = float(np.maximum(trail["oil_rate_sm3d"].median(), 0.0)) if not trail.empty else 0.0
        wc_med = float(np.clip(trail["wc_frac"].median(), 0.0, 1.0)) if not trail.empty else 0.0
        for d in target_days:
            rows.append(
                {"well": w, "days": float(d), "date": date_map[d], "oil_P50": o_med, "wc_P50": wc_med}
            )
    return pd.DataFrame(rows).sort_values(["well", "days"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Mode 1: Open-Loop Blind Forecast Comparison
# ---------------------------------------------------------------------------


def run_egg_mode1_open_loop(
    obs_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    prior_frozen_summaries: Dict[int, pd.DataFrame],
    t_cut_days: int = EGG_TCUT_DAYS,
    oracle_geology_summary: Optional[pd.DataFrame] = None,
    prior_oracle_inj_summaries: Optional[Dict[int, pd.DataFrame]] = None,
    truth_id: int = EGG_TRUTH_REALIZATION,
    temperature: float = 1.0,
    wells: Sequence[str] = EGG_PRODUCERS,
) -> Dict[str, Any]:
    """Run Egg Model Mode 1 open-loop blind comparison over ``(t_cut_days, end_days]``."""
    validate_twin_isolation(truth_id, sorted(prior_frozen_summaries.keys()))
    if prior_oracle_inj_summaries is not None:
        validate_twin_isolation(truth_id, sorted(prior_oracle_inj_summaries.keys()))

    obs_blind = obs_df.loc[(obs_df["days"] > float(t_cut_days)) & (obs_df["well"].isin(wells))].copy()
    if obs_blind.empty:
        raise ValueError(f"No blind observations found after t_cut_days={t_cut_days}.")
    blind_days = np.array(sorted(obs_blind["days"].unique()), dtype=np.float64)
    expected_obs_ksm3 = float(
        np.sum(obs_blind["oil_rate_sm3d"].to_numpy(dtype=np.float64) * obs_blind["dt_days"].to_numpy(dtype=np.float64))
    ) / 1000.0

    scoreboard_rows: List[Dict[str, Any]] = []
    per_well_frames: List[pd.DataFrame] = []
    predictions: Dict[str, pd.DataFrame] = {}

    def _record(name: str, pred: pd.DataFrame, rt: float) -> None:
        predictions[name] = pred
        row, pw = compute_egg_scoreboard(
            pred, obs_df, case_name=name, t_cut_days=t_cut_days, runtime_sec=rt, wells=wells
        )
        scoreboard_rows.append(row)
        per_well_frames.append(pw)

    # 1. OPM Prior (equal weights)
    n_prior = len(prior_frozen_summaries)
    t0 = time.perf_counter()
    prior_agg = aggregate_ensemble_forecast(prior_frozen_summaries, weights=None, producers=wells)
    prior_agg = prior_agg.loc[prior_agg["days"] > float(t_cut_days)].reset_index(drop=True)
    _record(f"OPM Prior (N={n_prior})", prior_agg, time.perf_counter() - t0)

    # 2. OPM Pre-T_cut Posterior (strictly pre-T_cut weights)
    t0 = time.perf_counter()
    weights_df = compute_pre_tcut_posterior_weights(
        obs_df, prior_frozen_summaries, t_cut_days=t_cut_days, temperature=temperature, producers=wells
    )
    w_map = dict(zip(weights_df["realization_id"].astype(int), weights_df["weight"].astype(float)))
    post_agg = aggregate_ensemble_forecast(prior_frozen_summaries, weights=w_map, producers=wells)
    post_agg = post_agg.loc[post_agg["days"] > float(t_cut_days)].reset_index(drop=True)
    _record(f"OPM Pre-T_cut Posterior (N={n_prior})", post_agg, time.perf_counter() - t0)

    # 3. Optional OPM Oracle-Geology (diagnostic ceiling)
    if oracle_geology_summary is not None:
        t0 = time.perf_counter()
        og_agg = aggregate_ensemble_forecast({0: oracle_geology_summary}, weights=None, producers=wells)
        og_agg = og_agg.loc[og_agg["days"] > float(t_cut_days)].reset_index(drop=True)
        _record("OPM Oracle-Geology", og_agg, time.perf_counter() - t0)

    # 4. Optional OPM Prior + Oracle Injection (diagnostic ceiling)
    if prior_oracle_inj_summaries is not None:
        t0 = time.perf_counter()
        poi_agg = aggregate_ensemble_forecast(prior_oracle_inj_summaries, weights=None, producers=wells)
        poi_agg = poi_agg.loc[poi_agg["days"] > float(t_cut_days)].reset_index(drop=True)
        _record("OPM Prior + Oracle Inj", poi_agg, time.perf_counter() - t0)

    # 5. CRMP + Koval (strictly < T_cut, frozen trailing-30d injection)
    t0 = time.perf_counter()
    crmp_pred = _fit_predict_crmp_koval_open_loop(obs_df, inj_df, float(t_cut_days), blind_days, wells=wells)
    _record("CRMP + Koval", crmp_pred, time.perf_counter() - t0)

    # 6. Arps DCA (strictly <= T_cut)
    t0 = time.perf_counter()
    dca_pred = _fit_predict_arps_dca(obs_df, float(t_cut_days), blind_days, wells=wells)
    _record("Arps DCA", dca_pred, time.perf_counter() - t0)

    # 7. Last-30d Median
    t0 = time.perf_counter()
    med_pred = _predict_last30d_median(obs_df, float(t_cut_days), blind_days, wells=wells)
    _record("Last-30d Median", med_pred, time.perf_counter() - t0)

    scoreboard_df = pd.DataFrame(scoreboard_rows)
    per_well_df = pd.concat(per_well_frames, ignore_index=True)
    max_drift = verify_egg_obs_conservation(scoreboard_df, expected_obs_ksm3, tol_ksm3=1e-3)

    return {
        "scoreboard": scoreboard_df,
        "per_well": per_well_df,
        "posterior_weights": weights_df,
        "predictions": predictions,
        "expected_obs_ksm3": expected_obs_ksm3,
        "max_conservation_drift_ksm3": max_drift,
    }


# ---------------------------------------------------------------------------
# Mode 2: Rolling Causal Benchmark (H=30d & H=90d)
# ---------------------------------------------------------------------------


def _build_rolling_features(
    obs_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    horizon_steps: int,
    lookback_steps: int = 12,
    wells: Sequence[str] = EGG_PRODUCERS,
) -> pd.DataFrame:
    """Build strictly causal step-level features and ``H``-step targets from observed panels only."""
    inj_wide = (
        inj_df.pivot_table(index="days", columns="well", values="winj_rate_sm3d", aggfunc="mean")
        .fillna(0.0)
        .sort_index()
    )
    inj_total = inj_wide.sum(axis=1)
    inj_roll3 = inj_total.rolling(3, min_periods=1).mean()
    inj_roll6 = inj_total.rolling(6, min_periods=1).mean()

    rows: List[Dict[str, Any]] = []
    for wi, w in enumerate(wells):
        gw = obs_df.loc[obs_df["well"] == w].sort_values("days").reset_index(drop=True)
        n = len(gw)
        days = gw["days"].to_numpy(dtype=np.float64)
        dates = pd.to_datetime(gw["date"]).to_numpy()
        oil = np.maximum(gw["oil_rate_sm3d"].to_numpy(dtype=np.float64), 0.0)
        wc = np.clip(gw["wc_frac"].to_numpy(dtype=np.float64), 0.0, 1.0)
        liq = np.maximum(gw["liq_rate_sm3d"].to_numpy(dtype=np.float64), 0.0)
        dt_arr = gw["dt_days"].to_numpy(dtype=np.float64)

        for i in range(n - horizon_steps):
            d_orig = float(days[i])
            d_targ = float(days[i + horizon_steps])
            s0 = max(0, i - 3 + 1)
            s1 = max(0, i - 6 + 1)
            s2 = max(0, i - lookback_steps + 1)
            oil_r3 = float(np.mean(oil[s0 : i + 1]))
            oil_r6 = float(np.mean(oil[s1 : i + 1]))
            oil_r12 = float(np.mean(oil[s2 : i + 1]))
            wc_r3 = float(np.mean(wc[s0 : i + 1]))
            wc_r6 = float(np.mean(wc[s1 : i + 1]))
            liq_r3 = float(np.mean(liq[s0 : i + 1]))
            oil_trend = float(oil[i] - oil[s0])
            wc_trend = float(wc[i] - wc[s0])

            rows.append(
                {
                    "well": w,
                    "well_idx": float(wi),
                    "origin_days": d_orig,
                    "origin_date": pd.Timestamp(dates[i]),
                    "days": d_targ,
                    "date": pd.Timestamp(dates[i + horizon_steps]),
                    "dt_days": float(dt_arr[i + horizon_steps]),
                    "f_oil_cur": float(oil[i]),
                    "f_oil_r3": oil_r3,
                    "f_oil_r6": oil_r6,
                    "f_oil_r12": oil_r12,
                    "f_oil_trend": oil_trend,
                    "f_wc_cur": float(wc[i]),
                    "f_wc_r3": wc_r3,
                    "f_wc_r6": wc_r6,
                    "f_wc_trend": wc_trend,
                    "f_liq_r3": liq_r3,
                    "f_inj_cur": float(inj_total.get(d_orig, 0.0)),
                    "f_inj_r3": float(inj_roll3.get(d_orig, 0.0)),
                    "f_inj_r6": float(inj_roll6.get(d_orig, 0.0)),
                    "f_days": d_orig,
                    "y_oil": float(oil[i + horizon_steps]),
                    "y_wc": float(wc[i + horizon_steps]),
                }
            )
    return pd.DataFrame(rows).sort_values(["well", "days"]).reset_index(drop=True)


def _build_causal_3d_sequences(
    obs_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    seq_len: int = 12,
    wells: Sequence[str] = EGG_PRODUCERS,
) -> np.ndarray:
    """Build strictly causal 3D sequences ``(N, seq_len, n_seq_feats)`` per ``(well, origin_days)``.

    For each row in ``meta_df`` with ``(well, origin_days)``, extracts the lookback window
    ending at ``origin_days`` (inclusive), left-padded with step 0 when fewer than
    ``seq_len`` history steps exist. Zero future values are ever read.
    """
    inj_total = (
        inj_df.pivot_table(index="days", columns="well", values="winj_rate_sm3d", aggfunc="mean")
        .fillna(0.0)
        .sum(axis=1)
        .sort_index()
    )
    # Pre-index each producer's strictly ordered feature matrix by days.
    per_well_mat: Dict[str, np.ndarray] = {}
    per_well_idx: Dict[str, Dict[float, int]] = {}
    for wi, w in enumerate(wells):
        gw = obs_df.loc[obs_df["well"] == w].sort_values("days").reset_index(drop=True)
        d_arr = gw["days"].to_numpy(dtype=np.float64)
        oil = np.maximum(gw["oil_rate_sm3d"].to_numpy(dtype=np.float64), 0.0)
        wc = np.clip(gw["wc_frac"].to_numpy(dtype=np.float64), 0.0, 1.0)
        liq = np.maximum(gw["liq_rate_sm3d"].to_numpy(dtype=np.float64), 0.0)
        inj = np.array([float(inj_total.get(d, 0.0)) for d in d_arr], dtype=np.float64)
        w_col = np.full(len(d_arr), float(wi), dtype=np.float64)
        per_well_mat[w] = np.column_stack([oil, wc, liq, inj, d_arr, w_col])
        per_well_idx[w] = {float(d): i for i, d in enumerate(d_arr)}

    n_rows = len(meta_df)
    n_feats = 6
    out = np.zeros((n_rows, int(seq_len), n_feats), dtype=np.float64)
    w_arr = meta_df["well"].to_numpy()
    orig_arr = meta_df["origin_days"].to_numpy(dtype=np.float64)

    for r_i in range(n_rows):
        w = str(w_arr[r_i])
        d_orig = float(orig_arr[r_i])
        mat = per_well_mat[w]
        end_i = per_well_idx[w][d_orig]
        start_i = end_i - int(seq_len) + 1
        if start_i >= 0:
            out[r_i] = mat[start_i : end_i + 1]
        else:
            pad_n = -start_i
            out[r_i, :pad_n] = mat[0]
            out[r_i, pad_n:] = mat[0 : end_i + 1]
    return out


def _train_predict_torch_quantile(
    model_cls: Any,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int,
    max_epochs: int,
    seq_len: int = 1,
    wc_residual_bound: Optional[float] = None,
) -> np.ndarray:
    """Deterministic torch quantile trainer for Egg rolling 3D sequence (or 2D tabular) windows."""
    import torch

    seed_everything(seed, deterministic=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _to_seq(arr: np.ndarray) -> torch.Tensor:
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 3:
            return torch.tensor(a, dtype=torch.float32, device=device)
        if seq_len <= 1:
            return torch.tensor(a, dtype=torch.float32, device=device).unsqueeze(1)
        return torch.tensor(a, dtype=torch.float32, device=device).reshape(a.shape[0], seq_len, -1)

    xs_tr = _to_seq(X_tr)
    stat_tr = torch.zeros((xs_tr.shape[0], 1), dtype=torch.float32, device=device)
    yt = torch.tensor(np.asarray(y_tr, dtype=np.float32).reshape(-1), dtype=torch.float32, device=device)
    xs_te = _to_seq(X_te)
    stat_te = torch.zeros((xs_te.shape[0], 1), dtype=torch.float32, device=device)

    kwargs: Dict[str, Any] = {
        "n_seq_feats": xs_tr.shape[-1],
        "n_static_feats": 1,
        "hidden": 24,
        "n_q": 3,
        "monotonic_quantiles": True,
    }
    if wc_residual_bound is not None:
        kwargs["wc_residual_bound"] = float(wc_residual_bound)
    if model_cls is SingleTargetQuantileTCN:
        kwargs["dilations"] = (1, 2)
    else:
        kwargs["num_layers"] = 1

    model = model_cls(**kwargs).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-4)
    qs = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float32, device=device)

    model.train()
    for _ in range(max(int(max_epochs), 1)):
        opt.zero_grad()
        pred = model(xs_tr, stat_tr)
        loss = pinball_loss(pred, yt, qs).mean()
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        out = model(xs_te, stat_te).cpu().numpy()
    return out


def _enforce_non_crossing(pred: pd.DataFrame) -> pd.DataFrame:
    out = pred.copy()
    o90 = np.maximum(out["oil_P90"].to_numpy(dtype=np.float64), 0.0)
    o50 = np.maximum(out["oil_P50"].to_numpy(dtype=np.float64), o90)
    o10 = np.maximum(out["oil_P10"].to_numpy(dtype=np.float64), o50)
    w90 = np.clip(out["wc_P90"].to_numpy(dtype=np.float64), 0.0, 1.0)
    w50 = np.clip(out["wc_P50"].to_numpy(dtype=np.float64), w90, 1.0)
    w10 = np.clip(out["wc_P10"].to_numpy(dtype=np.float64), w50, 1.0)
    out["oil_P90"], out["oil_P50"], out["oil_P10"] = o90, o50, o10
    out["wc_P90"], out["wc_P50"], out["wc_P10"] = w90, w50, w10
    return out


def _estimate_pre_cutoff_well_corr(
    wells: Sequence[str],
    pre_obs_df: Optional[pd.DataFrame],
    fallback_rho: float = 0.35,
    min_overlap: int = 10,
) -> np.ndarray:
    """Estimate PSD cross-well correlation strictly from pre-cutoff oil rate changes/residuals."""
    n_w = len(wells)
    if pre_obs_df is None or pre_obs_df.empty or n_w < 2:
        corr = np.full((n_w, n_w), float(fallback_rho), dtype=np.float64)
        np.fill_diagonal(corr, 1.0)
        return corr

    val_col = "residual" if "residual" in pre_obs_df.columns else "oil_rate_sm3d"
    piv = (
        pre_obs_df.pivot_table(index="days", columns="well", values=val_col, aggfunc="mean")
        .reindex(columns=list(wells))
        .sort_index()
    )
    if val_col == "oil_rate_sm3d":
        piv = piv.diff()
    piv = piv.dropna(how="any")
    if len(piv) < int(min_overlap):
        corr = np.full((n_w, n_w), float(fallback_rho), dtype=np.float64)
        np.fill_diagonal(corr, 1.0)
        return corr

    corr = piv.corr().fillna(0.0).to_numpy(dtype=np.float64)
    corr = 0.5 * (corr + corr.T)
    eigvals, eigvecs = np.linalg.eigh(corr)
    eigvals = np.maximum(eigvals, 1e-4)
    corr_psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d = np.sqrt(np.maximum(np.diag(corr_psd), 1e-12))
    corr_psd = corr_psd / np.outer(d, d)
    np.fill_diagonal(corr_psd, 1.0)
    return corr_psd


def _portfolio_mc_bands(
    pred_cal: pd.DataFrame,
    n_paths: int = 2000,
    seed: int = 2026,
    pre_cutoff_obs: Optional[pd.DataFrame] = None,
) -> Dict[str, float]:
    """Compute correlated Portfolio MC P90/P50/P10 cumulative oil summary (kSm3)."""
    rng = np.random.default_rng(int(seed))
    wells = sorted(pred_cal["well"].unique())
    if not wells:
        return {"mc_cum_oil_p90_ksm3": float("nan"), "mc_cum_oil_p50_ksm3": float("nan"), "mc_cum_oil_p10_ksm3": float("nan")}

    # Build simple well-level total oil mean & spread from calibrated quantiles.
    p50_w = []
    sd_w = []
    for w in wells:
        gw = pred_cal.loc[pred_cal["well"] == w]
        dt_a = gw["dt_days"].to_numpy(dtype=np.float64) if "dt_days" in gw.columns else np.full(len(gw), float(EGG_STEP_DAYS))
        med = float(np.sum(gw["oil_P50"].to_numpy(dtype=np.float64) * dt_a)) / 1000.0
        lo = float(np.sum(gw["oil_P90"].to_numpy(dtype=np.float64) * dt_a)) / 1000.0
        hi = float(np.sum(gw["oil_P10"].to_numpy(dtype=np.float64) * dt_a)) / 1000.0
        p50_w.append(med)
        sd_w.append(max((hi - lo) / (2.0 * 1.28155), 1e-6))

    corr = _estimate_pre_cutoff_well_corr(wells, pre_cutoff_obs, fallback_rho=0.35, min_overlap=10)
    L = np.linalg.cholesky(corr)
    z = rng.standard_normal((n_paths, len(wells))) @ L.T
    samples = np.maximum(np.array(p50_w)[None, :] + z * np.array(sd_w)[None, :], 0.0)
    tot = np.sum(samples, axis=1)
    return {
        "mc_cum_oil_p90_ksm3": float(np.quantile(tot, 0.10)),
        "mc_cum_oil_p50_ksm3": float(np.quantile(tot, 0.50)),
        "mc_cum_oil_p10_ksm3": float(np.quantile(tot, 0.90)),
    }


def run_egg_mode2_rolling(
    obs_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    t_cut_days: int = EGG_TCUT_DAYS,
    horizons_days: Sequence[int] = (30, 90),
    step_days: int = EGG_STEP_DAYS,
    seeds: Sequence[int] = (42,),
    max_epochs: int = 20,
    n_mc_paths: int = 2000,
    wells: Sequence[str] = EGG_PRODUCERS,
    opm_rolling_90d_panel: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Run Mode 2 rolling causal benchmark at ``H=30d`` and ``H=90d`` with CQR+ACI calibration."""
    feat_cols = [
        "well_idx",
        "f_oil_cur",
        "f_oil_r3",
        "f_oil_r6",
        "f_oil_r12",
        "f_oil_trend",
        "f_wc_cur",
        "f_wc_r3",
        "f_wc_r6",
        "f_wc_trend",
        "f_liq_r3",
        "f_inj_cur",
        "f_inj_r3",
        "f_inj_r6",
        "f_days",
    ]
    all_scoreboard_rows: List[Dict[str, Any]] = []
    all_per_well: List[pd.DataFrame] = []
    cv_rows: List[Dict[str, Any]] = []
    mc_summary: Dict[str, Dict[str, float]] = {}
    predictions_by_h: Dict[int, Dict[str, pd.DataFrame]] = {}
    obs_blind_total = obs_df.loc[(obs_df["days"] > float(t_cut_days)) & (obs_df["well"].isin(wells))].copy()
    expected_obs_ksm3 = float(
        np.sum(
            obs_blind_total["oil_rate_sm3d"].to_numpy(dtype=np.float64)
            * obs_blind_total["dt_days"].to_numpy(dtype=np.float64)
        )
    ) / 1000.0

    for h_days in horizons_days:
        h_steps = max(1, int(round(h_days / max(step_days, 1))))
        ds = _build_rolling_features(obs_df, inj_df, horizon_steps=h_steps, wells=wells)
        # Strictly split by target day so zero post-T_cut targets leak into training or CV.
        pre_mask = ds["days"] <= float(t_cut_days)
        blind_mask = ds["days"] > float(t_cut_days)
        tr_full = ds.loc[pre_mask].copy().reset_index(drop=True)
        te_df = ds.loc[blind_mask].copy().reset_index(drop=True)
        if tr_full.empty or te_df.empty:
            raise ValueError(f"Insufficient rows for H={h_days}d rolling benchmark.")

        # 3-fold expanding pre-cutoff CV summary (strictly < T_cut)
        pre_days_sorted = sorted(tr_full["days"].unique())
        fold_cuts = [
            pre_days_sorted[int(len(pre_days_sorted) * frac)]
            for frac in (0.50, 0.67, 0.83)
        ]
        for fi, fcut in enumerate(fold_cuts, start=1):
            f_tr = tr_full.loc[tr_full["days"] <= fcut]
            f_va = tr_full.loc[tr_full["days"] > fcut]
            if f_tr.empty or f_va.empty:
                continue
            y_va = f_va["y_oil"].to_numpy(dtype=np.float64)
            p_va = f_va["f_oil_r3"].to_numpy(dtype=np.float64)
            wape_va = 100.0 * float(np.sum(np.abs(p_va - y_va)) / max(np.sum(np.abs(y_va)), 1e-9))
            cv_rows.append({"horizon_days": int(h_days), "fold": fi, "cutoff_days": float(fcut), "oil_wape_pct": wape_va})

        # Strictly pre-cutoff scaler (mean/std)
        X_tr_raw = tr_full[feat_cols].to_numpy(dtype=np.float64)
        X_te_raw = te_df[feat_cols].to_numpy(dtype=np.float64)
        mu = np.mean(X_tr_raw, axis=0, keepdims=True)
        sd = np.maximum(np.std(X_tr_raw, axis=0, keepdims=True), 1e-6)
        X_tr = (X_tr_raw - mu) / sd
        X_te = (X_te_raw - mu) / sd

        y_oil_tr = tr_full["y_oil"].to_numpy(dtype=np.float64)
        y_wc_tr = tr_full["y_wc"].to_numpy(dtype=np.float64)
        oil_base_tr = tr_full["f_oil_cur"].to_numpy(dtype=np.float64)
        oil_base_te = te_df["f_oil_cur"].to_numpy(dtype=np.float64)
        wc_base_tr = tr_full["f_wc_cur"].to_numpy(dtype=np.float64)
        wc_base_te = te_df["f_wc_cur"].to_numpy(dtype=np.float64)

        def _make_pred_frame(
            o_q: np.ndarray, wc_q: np.ndarray
        ) -> pd.DataFrame:
            out = pd.DataFrame(
                {
                    "well": te_df["well"].to_numpy(),
                    "date": te_df["date"].to_numpy(),
                    "days": te_df["days"].to_numpy(dtype=np.float64),
                    "dt_days": te_df["dt_days"].to_numpy(dtype=np.float64),
                    "oil_actual": te_df["y_oil"].to_numpy(dtype=np.float64),
                    "wc_actual": te_df["y_wc"].to_numpy(dtype=np.float64),
                    "oil_P90": o_q[:, 0],
                    "oil_P50": o_q[:, 1],
                    "oil_P10": o_q[:, 2],
                    "wc_P90": wc_q[:, 0],
                    "wc_P50": wc_q[:, 1],
                    "wc_P10": wc_q[:, 2],
                }
            )
            return _enforce_non_crossing(out)

        h_preds: Dict[str, pd.DataFrame] = {}

        # Baseline 1: Last-30d Median
        t0 = time.perf_counter()
        med_o = te_df["f_oil_r3"].to_numpy(dtype=np.float64)
        med_wc = te_df["f_wc_r3"].to_numpy(dtype=np.float64)
        p_med = _make_pred_frame(
            np.column_stack([med_o * 0.9, med_o, med_o * 1.1]),
            np.column_stack([med_wc - 0.05, med_wc, med_wc + 0.05]),
        )
        h_preds["Last-30d Median"] = p_med
        rt_med = time.perf_counter() - t0

        # Baseline 2: Rolling DCA (genuine per-origin causal exponential Arps decline fit <= origin_days)
        t0 = time.perf_counter()
        dca_rows: List[pd.DataFrame] = []
        for d_orig, grp in te_df.groupby("origin_days", sort=True):
            t_days = np.sort(grp["days"].unique().astype(np.float64))
            sub = _fit_predict_arps_dca(obs_df, float(d_orig), t_days, wells=wells)
            sub["origin_days"] = float(d_orig)
            dca_rows.append(sub[["well", "origin_days", "days", "oil_P50", "wc_P50"]])
        dca_all = pd.concat(dca_rows, ignore_index=True) if dca_rows else pd.DataFrame(columns=["well", "origin_days", "days", "oil_P50", "wc_P50"])
        dca_m = te_df[["well", "origin_days", "days"]].merge(
            dca_all, on=["well", "origin_days", "days"], how="left"
        )
        dca_o = dca_m["oil_P50"].fillna(te_df["f_oil_r3"]).to_numpy(dtype=np.float64)
        dca_wc = dca_m["wc_P50"].fillna(te_df["f_wc_r3"]).to_numpy(dtype=np.float64)
        p_dca = _make_pred_frame(
            np.column_stack([dca_o * 0.9, dca_o, dca_o * 1.1]),
            np.column_stack([dca_wc - 0.05, dca_wc, dca_wc + 0.05]),
        )
        h_preds["Rolling DCA"] = p_dca
        rt_dca = time.perf_counter() - t0

        # Baseline 3: Rolling CRMP+Koval (fit strictly <= t_cut_days, rolling origin forecast with frozen 30d inj)
        t0 = time.perf_counter()
        crmp_roll = _fit_predict_crmp_koval_rolling_origin(
            obs_df, inj_df, float(t_cut_days), te_df, wells=wells
        )
        crmp_m = te_df[["well", "origin_days", "days"]].merge(
            crmp_roll[["well", "origin_days", "days", "oil_P50", "wc_P50"]],
            on=["well", "origin_days", "days"],
            how="left",
        )
        co = crmp_m["oil_P50"].fillna(te_df["f_oil_r3"]).to_numpy(dtype=np.float64)
        cw = crmp_m["wc_P50"].fillna(te_df["f_wc_r3"]).to_numpy(dtype=np.float64)
        p_crmp = _make_pred_frame(
            np.column_stack([co * 0.85, co, co * 1.15]),
            np.column_stack([cw - 0.06, cw, cw + 0.06]),
        )
        h_preds["Rolling CRMP+Koval"] = p_crmp
        rt_crmp = time.perf_counter() - t0

        # Model 4: Q-HistGBR (target residual wrt persistence for stability)
        t0 = time.perf_counter()
        o_gbr_q = np.zeros((len(te_df), 3), dtype=np.float64)
        wc_gbr_q = np.zeros((len(te_df), 3), dtype=np.float64)
        wc_bound = 0.15 if int(h_days) >= 90 else None
        for qi, q_lvl in enumerate((0.1, 0.5, 0.9)):
            m_o = HistGradientBoostingRegressor(
                loss="quantile", quantile=q_lvl, max_iter=60, max_depth=4, random_state=int(seeds[0]) + qi
            )
            m_o.fit(X_tr, y_oil_tr - oil_base_tr)
            o_gbr_q[:, qi] = np.maximum(oil_base_te + m_o.predict(X_te), 0.0)

            m_w = HistGradientBoostingRegressor(
                loss="quantile", quantile=q_lvl, max_iter=60, max_depth=4, random_state=int(seeds[0]) + 10 + qi
            )
            m_w.fit(X_tr, y_wc_tr - wc_base_tr)
            dw = m_w.predict(X_te)
            if wc_bound is not None:
                dw = np.clip(dw, -wc_bound, wc_bound)
            wc_gbr_q[:, qi] = np.clip(wc_base_te + dw, 0.0, 1.0)
        p_gbr = _make_pred_frame(o_gbr_q, wc_gbr_q)
        h_preds["Q-HistGBR"] = p_gbr
        rt_gbr = time.perf_counter() - t0

        # Model 5 & 6: Q-GRU & Q-TCN (multi-seed averaged, true 3D causal sequences seq_len=12)
        t0 = time.perf_counter()
        X_seq_tr_raw = _build_causal_3d_sequences(obs_df, inj_df, tr_full, seq_len=12, wells=wells)
        X_seq_te_raw = _build_causal_3d_sequences(obs_df, inj_df, te_df, seq_len=12, wells=wells)
        seq_mu = np.mean(X_seq_tr_raw, axis=(0, 1), keepdims=True)
        seq_sd = np.maximum(np.std(X_seq_tr_raw, axis=(0, 1), keepdims=True), 1e-6)
        X_seq_tr = (X_seq_tr_raw - seq_mu) / seq_sd
        X_seq_te = (X_seq_te_raw - seq_mu) / seq_sd

        gru_o_list, gru_w_list = [], []
        tcn_o_list, tcn_w_list = [], []
        oil_scale = max(float(np.std(y_oil_tr - oil_base_tr)), 1.0)
        y_oil_res_tr = ((y_oil_tr - oil_base_tr) / oil_scale)[:, None]
        y_wc_res_tr = (y_wc_tr - wc_base_tr)[:, None]

        for s in seeds:
            go = _train_predict_torch_quantile(
                SingleTargetQuantileGRU, X_seq_tr, y_oil_res_tr, X_seq_te, seed=int(s), max_epochs=max_epochs
            )
            gw = _train_predict_torch_quantile(
                SingleTargetQuantileGRU,
                X_seq_tr,
                y_wc_res_tr,
                X_seq_te,
                seed=int(s) + 100,
                max_epochs=max_epochs,
                wc_residual_bound=wc_bound,
            )
            gru_o_list.append(oil_base_te[:, None] + go * oil_scale)
            gru_w_list.append(wc_base_te[:, None] + gw)

            to = _train_predict_torch_quantile(
                SingleTargetQuantileTCN, X_seq_tr, y_oil_res_tr, X_seq_te, seed=int(s) + 200, max_epochs=max_epochs
            )
            tw = _train_predict_torch_quantile(
                SingleTargetQuantileTCN,
                X_seq_tr,
                y_wc_res_tr,
                X_seq_te,
                seed=int(s) + 300,
                max_epochs=max_epochs,
                wc_residual_bound=wc_bound,
            )
            tcn_o_list.append(oil_base_te[:, None] + to * oil_scale)
            tcn_w_list.append(wc_base_te[:, None] + tw)

        o_gru = np.mean(gru_o_list, axis=0)
        w_gru = np.mean(gru_w_list, axis=0)
        o_tcn = np.mean(tcn_o_list, axis=0)
        w_tcn = np.mean(tcn_w_list, axis=0)
        p_gru = _make_pred_frame(o_gru, w_gru)
        p_tcn = _make_pred_frame(o_tcn, w_tcn)
        h_preds["Q-GRU"] = p_gru
        h_preds["Q-TCN"] = p_tcn
        rt_nn = time.perf_counter() - t0

        # Model 7: Ensemble aligned with volve-forecast weights (GRU / TCN / HistGBR)
        # Oil (H=30d, 90d) and H=30d WC: 50% GRU / 25% TCN / 25% HistGBR
        # H=90d WC: 25% GRU / 25% TCN / 50% HistGBR + bounded +/-0.15 residual
        o_ens = 0.50 * o_gru + 0.25 * o_tcn + 0.25 * o_gbr_q
        if int(h_days) >= 90:
            w_ens = 0.25 * w_gru + 0.25 * w_tcn + 0.50 * wc_gbr_q
            wc_blend_label = "GRU/TCN/HistGBR=0.25/0.25/0.50"
        else:
            w_ens = 0.50 * w_gru + 0.25 * w_tcn + 0.25 * wc_gbr_q
            wc_blend_label = "GRU/TCN/HistGBR=0.50/0.25/0.25"
        p_ens_raw = _make_pred_frame(o_ens, w_ens)
        # Strictly causal H-day CQR + ACI calibration
        cqr_in = p_ens_raw.rename(
            columns={
                "date": "target_date",
                "oil_P90": "oil_P90_low",
                "oil_P50": "oil_P50_mid",
                "oil_P10": "oil_P10_high",
                "wc_P90": "wc_P90_low",
                "wc_P50": "wc_P50_mid",
                "wc_P10": "wc_P10_high",
            }
        ).copy()
        cqr_in["target_date"] = pd.to_datetime(cqr_in["target_date"])
        cal = apply_causal_cqr_aci(cqr_in, horizon_days=int(h_days), alpha=0.20, min_hist=6, max_hist=60, use_aci=True)
        p_ens_cal = _enforce_non_crossing(
            pd.DataFrame(
                {
                    "well": cal["well"].to_numpy(),
                    "date": pd.to_datetime(cal["target_date"]).to_numpy(),
                    "days": cal["days"].to_numpy(dtype=np.float64),
                    "dt_days": cal["dt_days"].to_numpy(dtype=np.float64),
                    "oil_P90": cal["oil_P90_cal"].to_numpy(dtype=np.float64),
                    "oil_P50": cal["oil_P50_mid"].to_numpy(dtype=np.float64),
                    "oil_P10": cal["oil_P10_cal"].to_numpy(dtype=np.float64),
                    "wc_P90": cal["wc_P90_cal"].to_numpy(dtype=np.float64),
                    "wc_P50": cal["wc_P50_mid"].to_numpy(dtype=np.float64),
                    "wc_P10": cal["wc_P10_cal"].to_numpy(dtype=np.float64),
                }
            )
        )
        h_preds["Ensemble (50/25/25) CQR+ACI"] = p_ens_cal
        pre_obs_for_corr = obs_df.loc[(obs_df["days"] <= float(t_cut_days)) & (obs_df["well"].isin(wells))].copy()
        mc_summary[f"H={int(h_days)}d"] = _portfolio_mc_bands(
            p_ens_cal, n_paths=n_mc_paths, seed=int(seeds[0]) + int(h_days), pre_cutoff_obs=pre_obs_for_corr
        )

        # Optional pre-computed OPM Rolling 90d Posterior panel
        if opm_rolling_90d_panel is not None and int(h_days) == 90:
            h_preds["OPM Rolling 90d Posterior"] = _enforce_non_crossing(opm_rolling_90d_panel.copy())

        runtimes = {
            "Last-30d Median": rt_med,
            "Rolling DCA": rt_dca,
            "Rolling CRMP+Koval": rt_crmp,
            "Q-HistGBR": rt_gbr,
            "Q-GRU": rt_nn * 0.5,
            "Q-TCN": rt_nn * 0.5,
            "Ensemble (50/25/25) CQR+ACI": rt_gbr + rt_nn,
            "OPM Rolling 90d Posterior": 0.0,
        }
        for name, pdf in h_preds.items():
            row, pw = compute_egg_scoreboard(
                pdf, obs_df, case_name=f"H={int(h_days)}d | {name}", t_cut_days=t_cut_days, runtime_sec=runtimes.get(name, 0.0), wells=wells
            )
            row["horizon_days"] = int(h_days)
            row["model"] = name
            if name == "Ensemble (50/25/25) CQR+ACI":
                row["oil_blend_weights"] = "GRU/TCN/HistGBR=0.50/0.25/0.25"
                row["wc_blend_weights"] = wc_blend_label
            all_scoreboard_rows.append(row)
            pw["horizon_days"] = int(h_days)
            pw["model"] = name
            all_per_well.append(pw)

        predictions_by_h[int(h_days)] = h_preds

    scoreboard_df = pd.DataFrame(all_scoreboard_rows)
    per_well_df = pd.concat(all_per_well, ignore_index=True)
    max_drift = verify_egg_obs_conservation(scoreboard_df, expected_obs_ksm3, tol_ksm3=1e-3)

    return {
        "scoreboard": scoreboard_df,
        "per_well": per_well_df,
        "cv_summary": pd.DataFrame(cv_rows),
        "portfolio_mc": mc_summary,
        "predictions": predictions_by_h,
        "expected_obs_ksm3": expected_obs_ksm3,
        "max_conservation_drift_ksm3": max_drift,
    }


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def _load_realization_csvs(summary_dir: Path, pattern: str) -> Dict[int, pd.DataFrame]:
    """Load realization summary CSVs matching ``pattern`` (e.g. ``prior_frozen_r*.csv``)."""
    import re

    out: Dict[int, pd.DataFrame] = {}
    for p in sorted(summary_dir.glob(pattern)):
        m = re.search(r"_r(\d+)\.csv$", p.name)
        if not m:
            continue
        rid = int(m.group(1))
        out[rid] = pd.read_csv(p)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Egg Model OPM Twin-Experiment Mode 1 & Mode 2 benchmarks."
    )
    parser.add_argument("--egg-dir", type=Path, default=Path("outputs/egg"))
    parser.add_argument(
        "--from-summaries",
        type=Path,
        default=None,
        help="Load pre-computed plain CSV summaries (egg_observed_panel.csv, egg_injector_panel.csv, prior_frozen_r*.csv, etc.).",
    )
    parser.add_argument("--t-cut-days", type=int, default=EGG_TCUT_DAYS)
    parser.add_argument("--step-days", type=int, default=EGG_STEP_DAYS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--max-epochs", type=int, default=60)
    parser.add_argument("--smoke", action="store_true", help="Run fast synthetic smoke benchmark (<10s).")
    args = parser.parse_args(argv)

    out_dir = Path(args.egg_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        ds = generate_synthetic_egg_dataset(n_prior=6, total_days=900, step_days=10, t_cut_days=600, seed=2026)
        m1 = run_egg_mode1_open_loop(
            ds["obs_df"],
            ds["inj_df"],
            ds["prior_frozen"],
            t_cut_days=ds["t_cut_days"],
            oracle_geology_summary=ds["oracle_geo_frozen"],
            prior_oracle_inj_summaries=ds["prior_oracle_inj"],
        )
        m2 = run_egg_mode2_rolling(
            ds["obs_df"],
            ds["inj_df"],
            t_cut_days=ds["t_cut_days"],
            horizons_days=(30, 90),
            step_days=ds["step_days"],
            seeds=(int(args.seeds[0]),),
            max_epochs=min(int(args.max_epochs), 3),
            n_mc_paths=500,
        )
        m1["scoreboard"].to_csv(out_dir / "egg_mode1_scoreboard.csv", index=False)
        m1["per_well"].to_csv(out_dir / "egg_mode1_per_well.csv", index=False)
        m1["posterior_weights"].to_csv(out_dir / "egg_posterior_weights.csv", index=False)
        m2["scoreboard"].to_csv(out_dir / "egg_mode2_scoreboard.csv", index=False)
        m2["per_well"].to_csv(out_dir / "egg_mode2_per_well.csv", index=False)
        m2["cv_summary"].to_csv(out_dir / "egg_mode2_cv.csv", index=False)
        pd.DataFrame.from_dict(m2["portfolio_mc"], orient="index").reset_index().rename(
            columns={"index": "horizon"}
        ).to_csv(out_dir / "egg_portfolio_mc.csv", index=False)
        print(
            f"[SMOKE OK] Mode 1 drift={m1['max_conservation_drift_ksm3']:.6f} kSm3 | "
            f"Mode 2 drift={m2['max_conservation_drift_ksm3']:.6f} kSm3 | "
            f"outputs -> {out_dir}"
        )
        return 0

    if args.from_summaries is not None:
        sdir = Path(args.from_summaries)
        obs_path = sdir / "egg_observed_panel.csv"
        inj_path = sdir / "egg_injector_panel.csv"
        if not obs_path.is_file() or not inj_path.is_file():
            raise FileNotFoundError(
                f"Expected egg_observed_panel.csv and egg_injector_panel.csv in {sdir}"
            )
        obs_df = pd.read_csv(obs_path)
        inj_df = pd.read_csv(inj_path)
        prior_frozen = _load_realization_csvs(sdir, "prior_frozen_r*.csv")
        if not prior_frozen:
            raise FileNotFoundError(f"No prior_frozen_r*.csv files found in {sdir}")
        oracle_geo_path = sdir / "oracle_geology_frozen.csv"
        oracle_geo = pd.read_csv(oracle_geo_path) if oracle_geo_path.is_file() else None
        prior_oracle_inj = _load_realization_csvs(sdir, "prior_oracle_inj_r*.csv") or None
        roll90_path = sdir / "opm_rolling_90d_posterior.csv"
        roll90_df = pd.read_csv(roll90_path) if roll90_path.is_file() else None

        m1 = run_egg_mode1_open_loop(
            obs_df,
            inj_df,
            prior_frozen,
            t_cut_days=int(args.t_cut_days),
            oracle_geology_summary=oracle_geo,
            prior_oracle_inj_summaries=prior_oracle_inj,
        )
        m2 = run_egg_mode2_rolling(
            obs_df,
            inj_df,
            t_cut_days=int(args.t_cut_days),
            horizons_days=(30, 90),
            step_days=int(args.step_days),
            seeds=tuple(int(s) for s in args.seeds),
            max_epochs=int(args.max_epochs),
            opm_rolling_90d_panel=roll90_df,
        )
        m1["scoreboard"].to_csv(out_dir / "egg_mode1_scoreboard.csv", index=False)
        m1["per_well"].to_csv(out_dir / "egg_mode1_per_well.csv", index=False)
        m1["posterior_weights"].to_csv(out_dir / "egg_posterior_weights.csv", index=False)
        m2["scoreboard"].to_csv(out_dir / "egg_mode2_scoreboard.csv", index=False)
        m2["per_well"].to_csv(out_dir / "egg_mode2_per_well.csv", index=False)
        m2["cv_summary"].to_csv(out_dir / "egg_mode2_cv.csv", index=False)
        pd.DataFrame.from_dict(m2["portfolio_mc"], orient="index").reset_index().rename(
            columns={"index": "horizon"}
        ).to_csv(out_dir / "egg_portfolio_mc.csv", index=False)
        print(
            f"[FROM-SUMMARIES OK] Mode 1 drift={m1['max_conservation_drift_ksm3']:.6f} kSm3 | "
            f"Mode 2 drift={m2['max_conservation_drift_ksm3']:.6f} kSm3 | "
            f"outputs -> {out_dir}"
        )
        return 0

    raise SystemExit(
        "Full Egg OPM benchmark requires pre-computed OPM summary CSVs from Colab. "
        "Pass --from-summaries <dir> or --smoke for local synthetic verification."
    )


if __name__ == "__main__":
    raise SystemExit(main())
