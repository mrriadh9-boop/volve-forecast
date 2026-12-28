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

from volve.calibration import (
    MC_LOG_CLIP_HI,
    MC_LOG_CLIP_LO,
    Z_90,
    _cap_mc_log_scales,
    _clipped_split_lognormal_log_shift,
    _project_psd_corr,
    _project_psd_cov,
    apply_causal_cqr_aci,
)
from volve.config import seed_everything
from volve.models import (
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
    _as_dt64_ns,
    aggregate_ensemble_forecast,
    compute_egg_scoreboard,
    compute_pre_tcut_posterior_weights,
    generate_egg_injection_schedule,
    synthesize_observed_egg_panel,
    validate_twin_isolation,
    verify_egg_obs_conservation,
)
from volve.physics import KovalFractionalFlowModel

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
    dates = _as_dt64_ns(schedule_df["date"]).to_numpy()
    n_steps = len(days)
    dt_arr = np.zeros(n_steps, dtype=np.float64)
    if n_steps > 1:
        dt_arr[1:] = np.maximum(np.diff(days), 0.0)
        dt_arr[0] = 0.0 if abs(float(days[0])) <= 1e-9 else dt_arr[1]
    elif n_steps == 1:
        dt_arr[0] = 0.0 if abs(float(days[0])) <= 1e-9 else float(EGG_STEP_DAYS)
    dt_step = float(np.median(dt_arr[1:])) if n_steps > 1 else float(EGG_STEP_DAYS)
    inj_mat = schedule_df[list(injectors)].to_numpy(dtype=np.float64)
    alpha = float(np.exp(-dt_step / max(tau_days, 10.0)))

    data: Dict[str, Any] = {"days": days, "date": dates}
    fopr = np.zeros(n_steps, dtype=np.float64)
    fwpr = np.zeros(n_steps, dtype=np.float64)
    fwir = np.sum(inj_mat, axis=1)

    for j, inj in enumerate(injectors):
        data[f"WWIR:{inj}"] = inj_mat[:, j]
        data[f"WWIT:{inj}"] = np.cumsum(inj_mat[:, j] * dt_arr)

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
            cum_inj_alloc += drive * dt_arr[s]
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
        data[f"WOPT:{prod}"] = np.cumsum(q_oil * dt_arr)
        data[f"WWPT:{prod}"] = np.cumsum(q_wat * dt_arr)
        data[f"WBHP:{prod}"] = np.full(n_steps, 395.0, dtype=np.float64)
        fopr += q_oil
        fwpr += q_wat

    flpr = fopr + fwpr
    data["FOPR"] = fopr
    data["FWPR"] = fwpr
    data["FWIR"] = fwir
    data["FWCT"] = np.where(flpr > 1e-9, fwpr / np.maximum(flpr, 1e-9), 0.0)
    data["FOPT"] = np.cumsum(fopr * dt_arr)
    data["FWPT"] = np.cumsum(fwpr * dt_arr)
    data["FWIT"] = np.cumsum(fwir * dt_arr)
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
    trail = pre.loc[(pre["days"] > t_cut_days - 30.0) & (pre["days"] <= t_cut_days)]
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


def _infer_step_days(days_arr: np.ndarray, fallback: float = float(EGG_STEP_DAYS)) -> float:
    uniq = np.sort(np.unique(np.asarray(days_arr, dtype=np.float64)))
    diffs = np.diff(uniq)
    pos = diffs[diffs > 1e-9]
    return float(np.median(pos)) if pos.size > 0 else float(fallback)


def _panel_to_monthly_crmp_inputs(
    obs_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    cutoff_days: float,
    period_days: float = 30.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, Dict[int, pd.Timestamp], float]:
    """Map Egg step panels onto complete 30-day blocks for ``MonthlyCRMPKovalModel``.

    Excludes ``days <= 0`` and assigns ``bin_id = floor((days - step_d) / period_days)``
    so e.g. ``10, 20, 30 -> bin 0`` and ``2140, 2150, 2160 -> bin 71`` with zero partial
    boundary bin at ``T_cut = 2160``.
    """
    obs_pre = obs_df.loc[(obs_df["days"] > 0.0) & (obs_df["days"] <= cutoff_days)].copy()
    inj_pre = inj_df.loc[(inj_df["days"] > 0.0) & (inj_df["days"] <= cutoff_days)].copy()
    step_d = _infer_step_days(obs_pre["days"].to_numpy(dtype=np.float64))

    obs_pre["bin_id"] = np.maximum(
        np.floor((obs_pre["days"].to_numpy(dtype=np.float64) - step_d + 1e-9) / float(period_days)).astype(int),
        0,
    )
    inj_pre["bin_id"] = np.maximum(
        np.floor((inj_pre["days"].to_numpy(dtype=np.float64) - step_d + 1e-9) / float(period_days)).astype(int),
        0,
    )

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
    obs_m["month_start"] = _as_dt64_ns(obs_m["bin_id"].map(bin_to_ts))

    inj_piv = inj_pre.pivot_table(
        index="bin_id", columns="well", values="winj_rate_sm3d", aggfunc="mean"
    ).fillna(0.0)
    inj_piv.columns = [f"tot_inj_rate::{c}" for c in inj_piv.columns]
    inj_m = inj_piv.reset_index()
    inj_m["month_start"] = _as_dt64_ns(inj_m["bin_id"].map(bin_to_ts))
    return obs_m, inj_m, cutoff_ts, bin_to_ts, step_d


def _fit_predict_crmp_koval_open_loop(
    obs_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    t_cut_days: float,
    blind_days: np.ndarray,
    wells: Sequence[str] = EGG_PRODUCERS,
) -> pd.DataFrame:
    """Fit ``MonthlyCRMPKovalModel`` strictly ``<= t_cut_days`` and forecast with frozen trailing-30d injection."""
    obs_m, inj_m, cutoff_ts, bin_to_ts, step_d = _panel_to_monthly_crmp_inputs(obs_df, inj_df, t_cut_days)
    model = MonthlyCRMPKovalModel(min_crm_active_months=4, min_koval_active_months=3)
    model.fit(obs_m, inj_m, eval_wells=wells, fit_cutoff=cutoff_ts)

    # Freeze injector rates strictly at trailing 30-day pre-cutoff mean over (t_cut - 30, t_cut].
    inj_pre = inj_df.loc[(inj_df["days"] > 0.0) & (inj_df["days"] <= t_cut_days)]
    trail = inj_pre.loc[(inj_pre["days"] > t_cut_days - 30.0) & (inj_pre["days"] <= t_cut_days)]
    if trail.empty:
        trail = inj_pre
    frozen_inj_vals = {
        w: float(trail.loc[trail["well"] == w, "winj_rate_sm3d"].mean())
        for w in sorted(inj_df["well"].unique())
    }

    last_bin = max(bin_to_ts.keys())
    max_fut_bin = int(np.floor((float(np.max(blind_days)) - step_d + 1e-9) / 30.0))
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
    inj_all_df["month_start"] = _as_dt64_ns(inj_all_df["month_start"])
    obs_all_df["month_start"] = _as_dt64_ns(obs_all_df["month_start"])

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
    base_ts = pd.Timestamp(EGG_START_DATE)
    out_rows: List[Dict[str, Any]] = []
    for w in wells:
        fw = fc.loc[fc["well"] == w].sort_values("month_start").copy()
        w_pre = obs_df.loc[(obs_df["well"] == w) & (obs_df["days"] > 0.0) & (obs_df["days"] <= t_cut_days)].sort_values("days")
        w_trail = w_pre.loc[w_pre["days"] > t_cut_days - 30.0]
        if w_trail.empty:
            w_trail = w_pre.tail(1)
        anc_oil = float(w_trail["oil_rate_sm3d"].mean()) if not w_trail.empty else 0.0
        anc_wc = float(w_trail["wc_frac"].mean()) if not w_trail.empty else 0.0

        if fw.empty:
            for d in blind_days:
                d_ts = date_map.get(d, base_ts + pd.Timedelta(days=float(d)))
                out_rows.append(
                    {"well": w, "days": float(d), "date": pd.Timestamp(d_ts), "oil_P50": anc_oil, "wc_P50": anc_wc}
                )
            continue

        # Prepend trailing-30d pre-cutoff anchor so early blind steps interpolate smoothly.
        fw_days = np.concatenate(
            [[float(t_cut_days)], np.array([float(b * 30.0 + 15.0) for b in fut_bins[: len(fw)]], dtype=np.float64)]
        )
        o_vals = np.concatenate([[anc_oil], fw["oil_rate_sim"].fillna(0.0).to_numpy(dtype=np.float64)])
        wc_vals = np.concatenate([[anc_wc], fw["wc_sim"].fillna(0.0).to_numpy(dtype=np.float64)])
        o_interp = np.maximum(np.interp(blind_days, fw_days, o_vals), 0.0)
        wc_interp = np.clip(np.interp(blind_days, fw_days, wc_vals), 0.0, 1.0)
        for d, o_v, wc_v in zip(blind_days, o_interp, wc_interp):
            d_ts = date_map.get(d, base_ts + pd.Timedelta(days=float(d)))
            out_rows.append(
                {"well": w, "days": float(d), "date": pd.Timestamp(d_ts), "oil_P50": float(o_v), "wc_P50": float(wc_v)}
            )
    out = pd.DataFrame(out_rows).sort_values(["well", "days"]).reset_index(drop=True)
    out["date"] = _as_dt64_ns(out["date"])
    return out


def _fit_predict_crmp_koval_rolling_origin(
    obs_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    t_cut_days: float,
    te_df: pd.DataFrame,
    wells: Sequence[str] = EGG_PRODUCERS,
) -> pd.DataFrame:
    """Fit ``MonthlyCRMPKovalModel`` strictly ``<= t_cut_days`` and step natively per origin ``d_orig``.

    For each unique ``origin_days`` in ``te_df``, anchors producer liquid rate/WC and frozen
    injector rates strictly on the trailing 30-day window ``(d_orig - 30, d_orig]`` and steps
    the CRMP+Koval recurrence at native ``step_d`` resolution (zero partial boundary distortion).
    """
    obs_m, inj_m, cutoff_ts, _bin_to_ts, step_d = _panel_to_monthly_crmp_inputs(obs_df, inj_df, t_cut_days)
    model = MonthlyCRMPKovalModel(min_crm_active_months=4, min_koval_active_months=3)
    model.fit(obs_m, inj_m, eval_wells=wells, fit_cutoff=cutoff_ts)

    inj_wells = list(model.injector_wells)
    obs_pos = obs_df.loc[obs_df["days"] > 0.0].copy()
    inj_pos = inj_df.loc[inj_df["days"] > 0.0].copy()
    pred_rows: List[Dict[str, Any]] = []

    for d_orig, grp in te_df.groupby("origin_days", sort=True):
        d_orig_f = float(d_orig)
        target_days = np.sort(grp["days"].unique().astype(np.float64))
        if target_days.size == 0:
            continue

        # Strictly causal trailing 30-day window (d_orig - 30, d_orig].
        inj_h = inj_pos.loc[inj_pos["days"] <= d_orig_f]
        inj_trail = inj_h.loc[inj_h["days"] > d_orig_f - 30.0]
        if inj_trail.empty:
            inj_trail = inj_h
        i_frozen = np.array(
            [
                float(inj_trail.loc[inj_trail["well"] == iw, "winj_rate_sm3d"].mean())
                if not inj_trail.empty
                else 0.0
                for iw in inj_wells
            ],
            dtype=np.float64,
        )
        i_frozen = np.nan_to_num(i_frozen, nan=0.0, posinf=0.0, neginf=0.0)

        for w in wells:
            p = model.params[w]
            w_h = obs_pos.loc[(obs_pos["well"] == w) & (obs_pos["days"] <= d_orig_f)].sort_values("days")
            w_trail = w_h.loc[w_h["days"] > d_orig_f - 30.0]
            if w_trail.empty:
                w_trail = w_h.tail(1)
            if w_trail.empty:
                for d_t in target_days:
                    pred_rows.append(
                        {"well": w, "origin_days": d_orig_f, "days": float(d_t), "oil_P50": 0.0, "wc_P50": 0.0}
                    )
                continue

            q_liq = max(float(w_trail["liq_rate_sm3d"].mean()), 0.0)
            wc_cur = float(np.clip(w_trail["wc_frac"].mean(), 0.0, 1.0))
            td_cur = float(KovalFractionalFlowModel.koval_invert_td(wc_cur, p.K_val))
            f_vec = np.array([p.f_weights.get(iw, 0.0) for iw in inj_wells], dtype=np.float64)
            tau_days = max(30.0 * float(p.tau_months), 1e-6)
            inj_drive = float(np.dot(f_vec, i_frozen)) if len(inj_wells) > 0 else 0.0

            cur_d = d_orig_f
            for d_t in target_days:
                dt_gap = float(d_t) - cur_d
                if dt_gap > 1e-9:
                    n_sub = max(1, int(round(dt_gap / max(step_d, 1e-6))))
                    sub_dt = dt_gap / float(n_sub)
                    a_sub = float(np.exp(-sub_dt / tau_days))
                    for _ in range(n_sub):
                        if not p.crm_fallback and len(inj_wells) > 0:
                            q_liq = max(0.0, q_liq * a_sub + (1.0 - a_sub) * inj_drive)
                        td_cur = td_cur + (q_liq * sub_dt) / max(float(p.V_p), 1.0)
                    cur_d = float(d_t)
                wc_step = (
                    wc_cur
                    if p.koval_fallback
                    else float(np.clip(KovalFractionalFlowModel.koval_fw(td_cur, p.K_val), 0.0, 1.0))
                )
                oil_step = max(0.0, q_liq * (1.0 - wc_step))
                pred_rows.append(
                    {
                        "well": w,
                        "origin_days": d_orig_f,
                        "days": float(d_t),
                        "oil_P50": float(oil_step),
                        "wc_P50": float(wc_step),
                    }
                )
    return pd.DataFrame(pred_rows)


def _fit_predict_arps_dca(
    obs_df: pd.DataFrame,
    origin_days: float,
    target_days: np.ndarray,
    wells: Sequence[str] = EGG_PRODUCERS,
) -> pd.DataFrame:
    """Strictly causal log-linear exponential Arps DCA fit on ``0 < days <= origin_days``."""
    base_ts = pd.Timestamp(EGG_START_DATE)
    date_map = (
        obs_df.loc[obs_df["days"].isin(target_days), ["days", "date"]]
        .drop_duplicates("days")
        .set_index("days")["date"]
        .to_dict()
    )
    rows: List[Dict[str, Any]] = []
    for w in wells:
        hist = obs_df.loc[
            (obs_df["well"] == w) & (obs_df["days"] > 0.0) & (obs_df["days"] <= origin_days)
        ].sort_values("days")
        trail = hist.tail(min(len(hist), 36))
        pos_oil = trail.loc[trail["oil_rate_sm3d"] > 1e-3]
        t_all = trail["days"].to_numpy(dtype=np.float64)
        wc_all = np.clip(trail["wc_frac"].to_numpy(dtype=np.float64), 0.0, 1.0)

        if len(pos_oil) >= 4:
            t_o = pos_oil["days"].to_numpy(dtype=np.float64)
            log_q = np.log(pos_oil["oil_rate_sm3d"].to_numpy(dtype=np.float64))
            dt_o = t_o - t_o[0]
            slope, intercept = np.polyfit(dt_o, log_q, 1)
            # Physically constrain oil decline rate to non-positive (no unphysical runaway growth).
            slope = float(np.clip(slope, -0.02, 0.0))
            o_pred = np.maximum(np.exp(intercept + slope * (target_days - t_o[0])), 0.0)
        elif not trail.empty:
            o_pred = np.full_like(target_days, float(max(trail["oil_rate_sm3d"].median(), 0.0)), dtype=np.float64)
        else:
            o_pred = np.zeros_like(target_days, dtype=np.float64)

        if len(t_all) >= 4:
            dt_w = t_all - t_all[0]
            wc_slope, wc_int = np.polyfit(dt_w, wc_all, 1)
            wc_slope = float(np.clip(wc_slope, 0.0, 0.005))
            wc_pred = np.clip(wc_int + wc_slope * (target_days - t_all[0]), 0.0, 1.0)
        elif not trail.empty:
            wc_pred = np.full_like(target_days, float(np.median(wc_all)), dtype=np.float64)
        else:
            wc_pred = np.zeros_like(target_days, dtype=np.float64)

        for d, o_v, wc_v in zip(target_days, o_pred, wc_pred):
            d_ts = date_map.get(d, base_ts + pd.Timedelta(days=float(d)))
            rows.append(
                {"well": w, "days": float(d), "date": pd.Timestamp(d_ts), "oil_P50": float(o_v), "wc_P50": float(wc_v)}
            )
    out = pd.DataFrame(rows).sort_values(["well", "days"]).reset_index(drop=True)
    out["date"] = _as_dt64_ns(out["date"])
    return out


def _predict_last30d_median(
    obs_df: pd.DataFrame,
    origin_days: float,
    target_days: np.ndarray,
    wells: Sequence[str] = EGG_PRODUCERS,
) -> pd.DataFrame:
    """Flat persistence baseline equal to trailing 30-day (``0 < days <= origin_days``) median."""
    base_ts = pd.Timestamp(EGG_START_DATE)
    date_map = (
        obs_df.loc[obs_df["days"].isin(target_days), ["days", "date"]]
        .drop_duplicates("days")
        .set_index("days")["date"]
        .to_dict()
    )
    rows: List[Dict[str, Any]] = []
    for w in wells:
        hist = obs_df.loc[(obs_df["well"] == w) & (obs_df["days"] > 0.0) & (obs_df["days"] <= origin_days)]
        trail = hist.loc[hist["days"] > origin_days - 30.0]
        if trail.empty:
            trail = hist.tail(1)
        o_med = float(np.maximum(trail["oil_rate_sm3d"].median(), 0.0)) if not trail.empty else 0.0
        wc_med = float(np.clip(trail["wc_frac"].median(), 0.0, 1.0)) if not trail.empty else 0.0
        for d in target_days:
            d_ts = date_map.get(d, base_ts + pd.Timedelta(days=float(d)))
            rows.append(
                {"well": w, "days": float(d), "date": pd.Timestamp(d_ts), "oil_P50": o_med, "wc_P50": wc_med}
            )
    out = pd.DataFrame(rows).sort_values(["well", "days"]).reset_index(drop=True)
    out["date"] = _as_dt64_ns(out["date"])
    return out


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
    """Build strictly causal step-level features and ``H``-step targets from observed panels only.

    Excludes ``days <= 0`` so zero-rate startup rows do not inject outlier jumps.
    """
    inj_pos = inj_df.loc[inj_df["days"] > 0.0]
    inj_wide = (
        inj_pos.pivot_table(index="days", columns="well", values="winj_rate_sm3d", aggfunc="mean")
        .fillna(0.0)
        .sort_index()
    )
    inj_total = inj_wide.sum(axis=1)
    inj_roll3 = inj_total.rolling(3, min_periods=1).mean()
    inj_roll6 = inj_total.rolling(6, min_periods=1).mean()

    rows: List[Dict[str, Any]] = []
    for wi, w in enumerate(wells):
        gw = obs_df.loc[(obs_df["well"] == w) & (obs_df["days"] > 0.0)].sort_values("days").reset_index(drop=True)
        n = len(gw)
        days = gw["days"].to_numpy(dtype=np.float64)
        dates = _as_dt64_ns(gw["date"]).to_numpy()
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
            oil_med3 = float(np.median(oil[s0 : i + 1]))
            oil_r6 = float(np.mean(oil[s1 : i + 1]))
            oil_r12 = float(np.mean(oil[s2 : i + 1]))
            wc_r3 = float(np.mean(wc[s0 : i + 1]))
            wc_med3 = float(np.median(wc[s0 : i + 1]))
            wc_r6 = float(np.mean(wc[s1 : i + 1]))
            liq_r3 = float(np.mean(liq[s0 : i + 1]))
            oil_trend = float(oil[i] - oil[s0])
            wc_trend = float(wc[i] - wc[s0])

            rows.append(
                {
                    "well": w,
                    "well_idx": int(wi),
                    "origin_days": d_orig,
                    "origin_date": pd.Timestamp(dates[i]),
                    "days": d_targ,
                    "date": pd.Timestamp(dates[i + horizon_steps]),
                    "dt_days": float(dt_arr[i + horizon_steps]),
                    "f_oil_cur": float(oil[i]),
                    "f_oil_r3": oil_r3,
                    "f_oil_med3": oil_med3,
                    "f_oil_r6": oil_r6,
                    "f_oil_r12": oil_r12,
                    "f_oil_trend": oil_trend,
                    "f_wc_cur": float(wc[i]),
                    "f_wc_r3": wc_r3,
                    "f_wc_med3": wc_med3,
                    "f_wc_r6": wc_r6,
                    "f_wc_trend": wc_trend,
                    "f_liq_r3": liq_r3,
                    "f_inj_cur": float(inj_total.get(d_orig, 0.0)),
                    "f_inj_r3": float(inj_roll3.get(d_orig, 0.0)),
                    "f_inj_r6": float(inj_roll6.get(d_orig, 0.0)),
                    "f_log_age": float(np.log1p(max(d_orig, 0.0) / 365.0)),
                    "y_oil": float(oil[i + horizon_steps]),
                    "y_wc": float(wc[i + horizon_steps]),
                }
            )
    out = pd.DataFrame(rows).sort_values(["well", "days"]).reset_index(drop=True)
    out["origin_date"] = _as_dt64_ns(out["origin_date"])
    out["date"] = _as_dt64_ns(out["date"])
    return out


def _build_causal_3d_sequences(
    obs_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    seq_len: int = 12,
    wells: Sequence[str] = EGG_PRODUCERS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build strictly causal 3D sequences ``(N, seq_len, 5)`` and static ``(N, W + 4)``.

    Sequence channels: ``[oil, wc, liq, inj, log1p(days / 365.0)]`` (no ordinal well id,
    no unbounded linear time). Static features: one-hot well indicator concatenated with
    ``[oil_cur, wc_cur, liq_r3, inj_r3]`` strictly at ``origin_days``.
    """
    inj_pos = inj_df.loc[inj_df["days"] > 0.0]
    inj_total = (
        inj_pos.pivot_table(index="days", columns="well", values="winj_rate_sm3d", aggfunc="mean")
        .fillna(0.0)
        .sum(axis=1)
        .sort_index()
    )
    n_wells = len(wells)
    well_to_oh = {w: i for i, w in enumerate(wells)}
    per_well_mat: Dict[str, np.ndarray] = {}
    per_well_idx: Dict[str, Dict[float, int]] = {}
    for w in wells:
        gw = obs_df.loc[(obs_df["well"] == w) & (obs_df["days"] > 0.0)].sort_values("days").reset_index(drop=True)
        d_arr = gw["days"].to_numpy(dtype=np.float64)
        oil = np.maximum(gw["oil_rate_sm3d"].to_numpy(dtype=np.float64), 0.0)
        wc = np.clip(gw["wc_frac"].to_numpy(dtype=np.float64), 0.0, 1.0)
        liq = np.maximum(gw["liq_rate_sm3d"].to_numpy(dtype=np.float64), 0.0)
        inj = np.array([float(inj_total.get(d, 0.0)) for d in d_arr], dtype=np.float64)
        log_age = np.log1p(np.maximum(d_arr, 0.0) / 365.0)
        per_well_mat[w] = np.column_stack([oil, wc, liq, inj, log_age])
        per_well_idx[w] = {float(d): i for i, d in enumerate(d_arr)}

    n_rows = len(meta_df)
    n_seq_feats = 5
    x_seq = np.zeros((n_rows, int(seq_len), n_seq_feats), dtype=np.float64)
    x_stat = np.zeros((n_rows, n_wells + 4), dtype=np.float64)
    w_arr = meta_df["well"].to_numpy()
    orig_arr = meta_df["origin_days"].to_numpy(dtype=np.float64)

    for r_i in range(n_rows):
        w = str(w_arr[r_i])
        d_orig = float(orig_arr[r_i])
        mat = per_well_mat[w]
        end_i = per_well_idx[w][d_orig]
        start_i = end_i - int(seq_len) + 1
        if start_i >= 0:
            x_seq[r_i] = mat[start_i : end_i + 1]
        else:
            pad_n = -start_i
            x_seq[r_i, :pad_n] = mat[0]
            x_seq[r_i, pad_n:] = mat[0 : end_i + 1]
        s0 = max(0, end_i - 3 + 1)
        x_stat[r_i, well_to_oh[w]] = 1.0
        x_stat[r_i, n_wells] = mat[end_i, 0]  # oil_cur
        x_stat[r_i, n_wells + 1] = mat[end_i, 1]  # wc_cur
        x_stat[r_i, n_wells + 2] = float(np.mean(mat[s0 : end_i + 1, 2]))  # liq_r3
        x_stat[r_i, n_wells + 3] = float(np.mean(mat[s0 : end_i + 1, 3]))  # inj_r3
    return x_seq, x_stat


def _train_predict_torch_quantile(
    model_cls: Any,
    X_seq_tr: np.ndarray,
    X_stat_tr: np.ndarray,
    y_tr: np.ndarray,
    days_tr: np.ndarray,
    X_seq_te: np.ndarray,
    X_stat_te: np.ndarray,
    n_wells_oh: int,
    seed: int,
    max_epochs: int,
    batch_size: int = 64,
    val_frac: float = 0.15,
    patience: int = 10,
    grad_clip: float = 1.0,
    wc_residual_bound: Optional[float] = None,
) -> np.ndarray:
    """Deterministic torch quantile trainer with chronological val split, early stopping, and grad clipping."""
    import torch
    import torch.nn as nn

    is_conv = model_cls is SingleTargetQuantileTCN
    seed_everything(int(seed), deterministic=not is_conv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_all = len(X_seq_tr)
    d_arr = np.asarray(days_tr, dtype=np.float64)
    uniq_d = np.sort(np.unique(d_arr))
    if len(uniq_d) >= 6:
        cut_idx = max(1, min(len(uniq_d) - 1, int(len(uniq_d) * (1.0 - float(val_frac)))))
        val_cut = float(uniq_d[cut_idx])
        tr_m = d_arr < val_cut
        va_m = d_arr >= val_cut
    else:
        split_i = max(1, int(n_all * (1.0 - float(val_frac))))
        tr_m = np.zeros(n_all, dtype=bool)
        tr_m[:split_i] = True
        va_m = ~tr_m
    if not np.any(tr_m) or not np.any(va_m):
        tr_m = np.ones(n_all, dtype=bool)
        va_m = np.ones(n_all, dtype=bool)

    # Fit sequence and continuous static scalers strictly on internal train split.
    seq_tr_raw = np.asarray(X_seq_tr[tr_m], dtype=np.float64)
    seq_mu = np.mean(seq_tr_raw, axis=(0, 1), keepdims=True)
    seq_sd = np.maximum(np.std(seq_tr_raw, axis=(0, 1), keepdims=True), 1e-6)
    xs_tr_np = ((np.asarray(X_seq_tr[tr_m], dtype=np.float64) - seq_mu) / seq_sd).astype(np.float32)
    xs_va_np = ((np.asarray(X_seq_tr[va_m], dtype=np.float64) - seq_mu) / seq_sd).astype(np.float32)
    xs_te_np = ((np.asarray(X_seq_te, dtype=np.float64) - seq_mu) / seq_sd).astype(np.float32)

    st_tr_np = np.asarray(X_stat_tr[tr_m], dtype=np.float64).copy()
    st_va_np = np.asarray(X_stat_tr[va_m], dtype=np.float64).copy()
    st_te_np = np.asarray(X_stat_te, dtype=np.float64).copy()
    if st_tr_np.shape[1] > int(n_wells_oh):
        c_mu = np.mean(st_tr_np[:, n_wells_oh:], axis=0, keepdims=True)
        c_sd = np.maximum(np.std(st_tr_np[:, n_wells_oh:], axis=0, keepdims=True), 1e-6)
        st_tr_np[:, n_wells_oh:] = (st_tr_np[:, n_wells_oh:] - c_mu) / c_sd
        st_va_np[:, n_wells_oh:] = (st_va_np[:, n_wells_oh:] - c_mu) / c_sd
        st_te_np[:, n_wells_oh:] = (st_te_np[:, n_wells_oh:] - c_mu) / c_sd

    xs_tr = torch.tensor(xs_tr_np, dtype=torch.float32, device=device)
    st_tr = torch.tensor(st_tr_np.astype(np.float32), dtype=torch.float32, device=device)
    yt_tr = torch.tensor(np.asarray(y_tr[tr_m], dtype=np.float32).reshape(-1), dtype=torch.float32, device=device)

    xs_va = torch.tensor(xs_va_np, dtype=torch.float32, device=device)
    st_va = torch.tensor(st_va_np.astype(np.float32), dtype=torch.float32, device=device)
    yt_va = torch.tensor(np.asarray(y_tr[va_m], dtype=np.float32).reshape(-1), dtype=torch.float32, device=device)

    xs_te = torch.tensor(xs_te_np, dtype=torch.float32, device=device)
    st_te = torch.tensor(st_te_np.astype(np.float32), dtype=torch.float32, device=device)

    kwargs: Dict[str, Any] = {
        "n_seq_feats": xs_tr.shape[-1],
        "n_static_feats": st_tr.shape[-1],
        "hidden": 24,
        "n_q": 3,
        "monotonic_quantiles": True,
    }
    if wc_residual_bound is not None:
        kwargs["wc_residual_bound"] = float(wc_residual_bound)
    if is_conv:
        kwargs["dilations"] = (1, 2)
    else:
        kwargs["num_layers"] = 1

    model = model_cls(**kwargs).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=4, factor=0.5)
    qs = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float32, device=device)

    n_tr = int(xs_tr.shape[0])
    bs = max(2, int(batch_size))
    gen = torch.Generator(device=device).manual_seed(int(seed))
    best_val = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    bad_epochs = 0

    try:
        for _ in range(max(int(max_epochs), 1)):
            model.train()
            perm = torch.randperm(n_tr, generator=gen, device=device)
            for start in range(0, n_tr, bs):
                idx = perm[start : start + bs]
                # Guard TCN BatchNorm1d against a trailing mini-batch of size 1.
                if is_conv and idx.numel() == 1 and start > 0:
                    continue
                opt.zero_grad(set_to_none=True)
                pred = model(xs_tr[idx], st_tr[idx])
                loss = pinball_loss(pred, yt_tr[idx], qs).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                opt.step()

            model.eval()
            with torch.no_grad():
                vpred = model(xs_va, st_va)
                vloss = float(pinball_loss(vpred, yt_va, qs).mean().item())
            sched.step(vloss)
            if vloss < best_val - 1e-7:
                best_val = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= int(patience):
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            out = model(xs_te, st_te).cpu().numpy()
    finally:
        if is_conv and torch.cuda.is_available():
            torch.backends.cudnn.deterministic = True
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


def _portfolio_mc_bands(
    pred_cal: pd.DataFrame,
    oof_df: Optional[pd.DataFrame] = None,
    n_paths: int = 2000,
    seed: int = 2026,
    shrinkage: float = 0.15,
) -> Dict[str, float]:
    """Correlated temporal AR(1) + cross-well VAR(1) Portfolio MC cumulative oil bands (kSm3).

    Calibrates per-well step-lag-1 residual autocorrelation ``phi_w`` and cross-well residual
    correlation ``R`` strictly on pre-cutoff ``oof_df`` (asserting ``oof_df['days'].max() <
    pred_cal['days'].min()``). Reuses PSD projection and Jensen-neutral split-lognormal
    centering primitives from ``volve.calibration``.
    """
    rng = np.random.default_rng(int(seed))
    wells = sorted(pred_cal["well"].astype(str).unique().tolist())
    n_w = len(wells)
    if n_w == 0:
        return {
            "mc_cum_oil_p90_ksm3": float("nan"),
            "mc_cum_oil_p50_ksm3": float("nan"),
            "mc_cum_oil_p10_ksm3": float("nan"),
            "naive_cum_oil_p90_ksm3": float("nan"),
            "naive_cum_oil_p10_ksm3": float("nan"),
            "width_reduction_pct": float("nan"),
            "mean_phi_ar1": float("nan"),
        }

    phi_vec = np.full(n_w, 0.50, dtype=np.float64)
    corr_mat = np.full((n_w, n_w), 0.35, dtype=np.float64)
    np.fill_diagonal(corr_mat, 1.0)

    if oof_df is not None and not oof_df.empty:
        oof_max_day = float(oof_df["days"].max())
        blind_min_day = float(pred_cal["days"].min())
        if oof_max_day >= blind_min_day:
            raise ValueError(
                f"Portfolio MC leakage detected: oof max day ({oof_max_day}) >= blind min day ({blind_min_day})."
            )
        oof_c = oof_df.copy()
        mid_l = np.log(np.maximum(oof_c["oil_P50_mid"].to_numpy(dtype=np.float64), 1.0))
        lo_l = np.log(np.maximum(oof_c["oil_P90_low"].to_numpy(dtype=np.float64), 1.0))
        hi_l = np.log(np.maximum(oof_c["oil_P10_high"].to_numpy(dtype=np.float64), 1.0))
        y_l = np.log(np.maximum(oof_c["oil_actual"].to_numpy(dtype=np.float64), 1.0))
        s_lo = np.maximum((mid_l - lo_l) / Z_90, 0.02)
        s_hi = np.maximum((hi_l - mid_l) / Z_90, 0.02)
        diff = y_l - mid_l
        oof_c["_z"] = np.clip(np.where(diff >= 0.0, diff / s_hi, diff / s_lo), -4.0, 4.0)

        piv = (
            oof_c.pivot_table(index="days", columns="well", values="_z", aggfunc="mean")
            .reindex(columns=wells)
            .sort_index()
        )
        z_mat = piv.to_numpy(dtype=np.float64)

        raw_phis: List[Optional[float]] = []
        n_pairs: List[int] = []
        for wi in range(n_w):
            col = z_mat[:, wi]
            ok = np.isfinite(col[:-1]) & np.isfinite(col[1:])
            n_ok = int(ok.sum())
            n_pairs.append(n_ok)
            if n_ok >= 5:
                x0, x1 = col[:-1][ok], col[1:][ok]
                if float(np.std(x0)) > 1e-6 and float(np.std(x1)) > 1e-6:
                    r = float(np.corrcoef(x0, x1)[0, 1])
                    raw_phis.append(float(np.clip(r, 0.0, 0.95)) if np.isfinite(r) else None)
                else:
                    raw_phis.append(None)
            else:
                raw_phis.append(None)
        valid_phis = [p for p in raw_phis if p is not None]
        pooled_phi = float(np.mean(valid_phis)) if valid_phis else 0.50
        for wi in range(n_w):
            p_raw = raw_phis[wi]
            if p_raw is None:
                phi_vec[wi] = pooled_phi
            else:
                wt = n_pairs[wi] / (n_pairs[wi] + 15.0)
                phi_vec[wi] = float(np.clip(wt * p_raw + (1.0 - wt) * pooled_phi, 0.0, 0.95))

        corr_raw = np.eye(n_w, dtype=np.float64)
        for i in range(n_w):
            for j in range(i + 1, n_w):
                ok = np.isfinite(z_mat[:, i]) & np.isfinite(z_mat[:, j])
                if int(ok.sum()) >= 6:
                    xi, xj = z_mat[ok, i], z_mat[ok, j]
                    if float(np.std(xi)) > 1e-6 and float(np.std(xj)) > 1e-6:
                        r = float(np.corrcoef(xi, xj)[0, 1])
                        if np.isfinite(r):
                            corr_raw[i, j] = corr_raw[j, i] = float(np.clip(r, -0.95, 0.95))
        corr_mat = (1.0 - float(shrinkage)) * corr_raw + float(shrinkage) * np.eye(n_w, dtype=np.float64)

    corr_psd = _project_psd_corr(corr_mat)
    sigma_eta = _project_psd_cov(corr_psd * (1.0 - np.outer(phi_vec, phi_vec)), eps=1e-5)
    chol_init = np.linalg.cholesky(corr_psd)
    chol_innov = np.linalg.cholesky(sigma_eta)

    blind_days_u = np.sort(pred_cal["days"].unique().astype(np.float64))
    t_len = len(blind_days_u)
    day_to_ti = {float(d): i for i, d in enumerate(blind_days_u)}

    z_sim = np.empty((int(n_paths), t_len, n_w), dtype=np.float64)
    cur = rng.standard_normal((int(n_paths), n_w)) @ chol_init.T
    z_sim[:, 0, :] = cur
    for t in range(1, t_len):
        eps = rng.standard_normal((int(n_paths), n_w)) @ chol_innov.T
        cur = cur * phi_vec + eps
        z_sim[:, t, :] = cur
    z_sim = np.clip(z_sim, -4.0, 4.0)

    tot_draws = np.zeros(int(n_paths), dtype=np.float64)
    naive_lo = 0.0
    naive_hi = 0.0
    for wi, w in enumerate(wells):
        gw = pred_cal.loc[pred_cal["well"].astype(str) == w].sort_values("days")
        if gw.empty:
            continue
        ti = np.array([day_to_ti[float(d)] for d in gw["days"].to_numpy(dtype=np.float64)], dtype=np.int64)
        p50 = np.maximum(gw["oil_P50"].to_numpy(dtype=np.float64), 0.0)
        p90 = np.maximum(gw["oil_P90"].to_numpy(dtype=np.float64), 0.0)
        p10 = np.maximum(gw["oil_P10"].to_numpy(dtype=np.float64), p50)
        dt_a = (
            gw["dt_days"].to_numpy(dtype=np.float64)
            if "dt_days" in gw.columns
            else np.full(len(gw), float(EGG_STEP_DAYS), dtype=np.float64)
        )
        naive_lo += float(np.sum(p90 * dt_a)) / 1000.0
        naive_hi += float(np.sum(p10 * dt_a)) / 1000.0

        pos_p50 = p50[np.isfinite(p50) & (p50 > 0.0)]
        floor = min(1.0, max(1e-3, 0.1 * float(np.median(pos_p50)))) if pos_p50.size > 0 else 1.0
        mid_log = np.log(np.maximum(p50, floor))
        sig_lo = np.maximum((mid_log - np.log(np.maximum(p90, floor))) / Z_90, 0.02)
        sig_hi = np.maximum((np.log(np.maximum(p10, floor)) - mid_log) / Z_90, 0.02)
        sl_1d, sh_1d = _cap_mc_log_scales(sig_lo, sig_hi)
        shift = _clipped_split_lognormal_log_shift(sl_1d, sh_1d)[None, :]

        zw = z_sim[:, ti, wi]
        sigma = np.where(zw >= 0.0, sh_1d[None, :], sl_1d[None, :])
        log_y = np.clip(
            mid_log[None, :] - shift + sigma * zw,
            mid_log[None, :] + MC_LOG_CLIP_LO,
            mid_log[None, :] + MC_LOG_CLIP_HI,
        )
        rate_sim = np.where(p50[None, :] > 0.0, np.exp(log_y), 0.0)
        tot_draws += np.sum(rate_sim * dt_a[None, :], axis=1) / 1000.0

    p90_mc = float(np.quantile(tot_draws, 0.10))
    p50_mc = float(np.quantile(tot_draws, 0.50))
    p10_mc = float(np.quantile(tot_draws, 0.90))
    mc_width = p10_mc - p90_mc
    naive_width = naive_hi - naive_lo
    width_red = (1.0 - mc_width / max(naive_width, 1e-9)) * 100.0
    return {
        "mc_cum_oil_p90_ksm3": p90_mc,
        "mc_cum_oil_p50_ksm3": p50_mc,
        "mc_cum_oil_p10_ksm3": p10_mc,
        "naive_cum_oil_p90_ksm3": naive_lo,
        "naive_cum_oil_p10_ksm3": naive_hi,
        "width_reduction_pct": float(width_red),
        "mean_phi_ar1": float(np.mean(phi_vec)),
    }


def _fit_predict_egg_models_for_split(
    obs_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    feat_cols: Sequence[str],
    h_days: int,
    seeds: Sequence[int],
    max_epochs: int,
    wells: Sequence[str],
    seq_len: int = 12,
) -> Dict[str, Any]:
    """Fit HistGBR, GRU, TCN, and Ensemble strictly on ``tr_df`` and predict on ``va_df``."""
    X_tr_raw = tr_df[list(feat_cols)].to_numpy(dtype=np.float64)
    X_va_raw = va_df[list(feat_cols)].to_numpy(dtype=np.float64)
    # Keep categorical column 0 (well_idx) unscaled; standardize continuous features 1: strictly on train.
    X_tr_gbr = X_tr_raw.copy()
    X_va_gbr = X_va_raw.copy()
    mu = np.mean(X_tr_raw[:, 1:], axis=0, keepdims=True)
    sd = np.maximum(np.std(X_tr_raw[:, 1:], axis=0, keepdims=True), 1e-6)
    X_tr_gbr[:, 1:] = (X_tr_raw[:, 1:] - mu) / sd
    X_va_gbr[:, 1:] = (X_va_raw[:, 1:] - mu) / sd

    y_oil_tr = tr_df["y_oil"].to_numpy(dtype=np.float64)
    y_wc_tr = tr_df["y_wc"].to_numpy(dtype=np.float64)
    oil_base_tr = tr_df["f_oil_cur"].to_numpy(dtype=np.float64)
    oil_base_va = va_df["f_oil_cur"].to_numpy(dtype=np.float64)
    wc_base_tr = tr_df["f_wc_cur"].to_numpy(dtype=np.float64)
    wc_base_va = va_df["f_wc_cur"].to_numpy(dtype=np.float64)
    wc_bound = 0.15 if int(h_days) >= 90 else None

    # Q-HistGBR
    t0 = time.perf_counter()
    o_gbr_q = np.zeros((len(va_df), 3), dtype=np.float64)
    wc_gbr_q = np.zeros((len(va_df), 3), dtype=np.float64)
    for qi, q_lvl in enumerate((0.1, 0.5, 0.9)):
        m_o = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q_lvl,
            max_iter=60,
            max_depth=4,
            categorical_features=[0],
            random_state=int(seeds[0]) + qi,
        )
        m_o.fit(X_tr_gbr, y_oil_tr - oil_base_tr)
        o_gbr_q[:, qi] = np.maximum(oil_base_va + m_o.predict(X_va_gbr), 0.0)

        m_w = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q_lvl,
            max_iter=60,
            max_depth=4,
            categorical_features=[0],
            random_state=int(seeds[0]) + 10 + qi,
        )
        m_w.fit(X_tr_gbr, y_wc_tr - wc_base_tr)
        dw = m_w.predict(X_va_gbr)
        if wc_bound is not None:
            dw = np.clip(dw, -wc_bound, wc_bound)
        wc_gbr_q[:, qi] = np.clip(wc_base_va + dw, 0.0, 1.0)
    rt_gbr = time.perf_counter() - t0

    # Q-GRU & Q-TCN with true causal 3D sequences + one-hot static well conditioning
    t0 = time.perf_counter()
    X_seq_tr, X_stat_tr = _build_causal_3d_sequences(obs_df, inj_df, tr_df, seq_len=seq_len, wells=wells)
    X_seq_va, X_stat_va = _build_causal_3d_sequences(obs_df, inj_df, va_df, seq_len=seq_len, wells=wells)
    days_tr = tr_df["days"].to_numpy(dtype=np.float64)
    n_wells_oh = len(wells)

    oil_scale = max(float(np.std(y_oil_tr - oil_base_tr)), 1.0)
    y_oil_res_tr = (y_oil_tr - oil_base_tr) / oil_scale
    y_wc_res_tr = y_wc_tr - wc_base_tr

    gru_o_list, gru_w_list = [], []
    tcn_o_list, tcn_w_list = [], []
    for s in seeds:
        go = _train_predict_torch_quantile(
            SingleTargetQuantileGRU,
            X_seq_tr,
            X_stat_tr,
            y_oil_res_tr,
            days_tr,
            X_seq_va,
            X_stat_va,
            n_wells_oh=n_wells_oh,
            seed=int(s),
            max_epochs=max_epochs,
        )
        gw = _train_predict_torch_quantile(
            SingleTargetQuantileGRU,
            X_seq_tr,
            X_stat_tr,
            y_wc_res_tr,
            days_tr,
            X_seq_va,
            X_stat_va,
            n_wells_oh=n_wells_oh,
            seed=int(s) + 100,
            max_epochs=max_epochs,
            wc_residual_bound=wc_bound,
        )
        gru_o_list.append(oil_base_va[:, None] + go * oil_scale)
        gru_w_list.append(wc_base_va[:, None] + gw)

        to = _train_predict_torch_quantile(
            SingleTargetQuantileTCN,
            X_seq_tr,
            X_stat_tr,
            y_oil_res_tr,
            days_tr,
            X_seq_va,
            X_stat_va,
            n_wells_oh=n_wells_oh,
            seed=int(s) + 200,
            max_epochs=max_epochs,
        )
        tw = _train_predict_torch_quantile(
            SingleTargetQuantileTCN,
            X_seq_tr,
            X_stat_tr,
            y_wc_res_tr,
            days_tr,
            X_seq_va,
            X_stat_va,
            n_wells_oh=n_wells_oh,
            seed=int(s) + 300,
            max_epochs=max_epochs,
            wc_residual_bound=wc_bound,
        )
        tcn_o_list.append(oil_base_va[:, None] + to * oil_scale)
        tcn_w_list.append(wc_base_va[:, None] + tw)

    o_gru = np.mean(gru_o_list, axis=0)
    w_gru = np.mean(gru_w_list, axis=0)
    o_tcn = np.mean(tcn_o_list, axis=0)
    w_tcn = np.mean(tcn_w_list, axis=0)
    rt_nn = time.perf_counter() - t0

    o_ens = 0.50 * o_gru + 0.25 * o_tcn + 0.25 * o_gbr_q
    if int(h_days) >= 90:
        w_ens = 0.25 * w_gru + 0.25 * w_tcn + 0.50 * wc_gbr_q
        wc_blend_label = "GRU/TCN/HistGBR=0.25/0.25/0.50"
    else:
        w_ens = 0.50 * w_gru + 0.25 * w_tcn + 0.25 * wc_gbr_q
        wc_blend_label = "GRU/TCN/HistGBR=0.50/0.25/0.25"

    return {
        "o_gbr": o_gbr_q,
        "w_gbr": wc_gbr_q,
        "o_gru": o_gru,
        "w_gru": w_gru,
        "o_tcn": o_tcn,
        "w_tcn": w_tcn,
        "o_ens": o_ens,
        "w_ens": w_ens,
        "wc_blend_label": wc_blend_label,
        "rt_gbr": rt_gbr,
        "rt_nn": rt_nn,
    }


def _macro_well_oil_wc(df: pd.DataFrame, oil_pred: np.ndarray, wc_pred: np.ndarray) -> Tuple[float, float]:
    tmp = pd.DataFrame(
        {
            "well": df["well"].to_numpy(),
            "y_oil": df["y_oil"].to_numpy(dtype=np.float64),
            "p_oil": np.maximum(np.asarray(oil_pred, dtype=np.float64), 0.0),
            "y_wc": df["y_wc"].to_numpy(dtype=np.float64),
            "p_wc": np.clip(np.asarray(wc_pred, dtype=np.float64), 0.0, 1.0),
        }
    )
    wapes: List[float] = []
    wc_maes: List[float] = []
    for _w, gw in tmp.groupby("well", sort=True):
        yo = gw["y_oil"].to_numpy(dtype=np.float64)
        po = gw["p_oil"].to_numpy(dtype=np.float64)
        yw = gw["y_wc"].to_numpy(dtype=np.float64)
        pw = gw["p_wc"].to_numpy(dtype=np.float64)
        wapes.append(100.0 * float(np.sum(np.abs(po - yo)) / max(float(np.sum(np.abs(yo))), 1e-9)))
        wc_maes.append(100.0 * float(np.mean(np.abs(pw - yw))))
    return float(np.mean(wapes)), float(np.mean(wc_maes))


def _resolve_opm_lead_days(panel: pd.DataFrame) -> Optional[np.ndarray]:
    if "lead_days" in panel.columns:
        return pd.to_numeric(panel["lead_days"], errors="coerce").to_numpy(dtype=np.float64)
    if "origin_days" in panel.columns and "days" in panel.columns:
        return (
            pd.to_numeric(panel["days"], errors="coerce").to_numpy(dtype=np.float64)
            - pd.to_numeric(panel["origin_days"], errors="coerce").to_numpy(dtype=np.float64)
        )
    return None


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
    opm_quarterly_open_loop_panel: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Run Mode 2 rolling causal benchmark at ``H=30d`` and ``H=90d`` with CQR+ACI warmup.

    When an OPM rolling panel is supplied at ``H=90d``:
      - Mixed ``10–90d`` stitched quarterly panels are scored on the full blind scoreboard
        strictly under ``OPM Quarterly Open-Loop (10-90d avg)`` (never mislabeled as pure ``H=90d``).
      - Pure ``lead_days == 90`` rows (``days == origin_days + 90``) are scored in a dedicated
        matched exact-``H=90d`` parity table (``h90_exact_parity``) against all pure ``H=90d``
        models on identical ``(well, days)`` targets with exact conservation verification.
    """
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
        "f_log_age",
    ]
    all_scoreboard_rows: List[Dict[str, Any]] = []
    all_per_well: List[pd.DataFrame] = []
    cv_rows: List[Dict[str, Any]] = []
    mc_summary: Dict[str, Dict[str, float]] = {}
    predictions_by_h: Dict[int, Dict[str, pd.DataFrame]] = {}
    h90_exact_parity_rows: List[Dict[str, Any]] = []
    obs_blind_total = obs_df.loc[(obs_df["days"] > float(t_cut_days)) & (obs_df["well"].isin(wells))].copy()
    expected_obs_ksm3 = float(
        np.sum(
            obs_blind_total["oil_rate_sm3d"].to_numpy(dtype=np.float64)
            * obs_blind_total["dt_days"].to_numpy(dtype=np.float64)
        )
    ) / 1000.0
    blind_days_set = {round(float(d), 3) for d in obs_blind_total["days"].unique()}

    def _make_pred_frame(meta_df: pd.DataFrame, o_q: np.ndarray, wc_q: np.ndarray) -> pd.DataFrame:
        out = pd.DataFrame(
            {
                "well": meta_df["well"].to_numpy(),
                "date": _as_dt64_ns(meta_df["date"]).to_numpy(),
                "days": meta_df["days"].to_numpy(dtype=np.float64),
                "dt_days": meta_df["dt_days"].to_numpy(dtype=np.float64),
                "oil_actual": meta_df["y_oil"].to_numpy(dtype=np.float64),
                "wc_actual": meta_df["y_wc"].to_numpy(dtype=np.float64),
                "oil_P90": o_q[:, 0],
                "oil_P50": o_q[:, 1],
                "oil_P10": o_q[:, 2],
                "wc_P90": wc_q[:, 0],
                "wc_P50": wc_q[:, 1],
                "wc_P10": wc_q[:, 2],
            }
        )
        out["date"] = _as_dt64_ns(out["date"])
        return _enforce_non_crossing(out)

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

        # 3-fold non-overlapping expanding pre-cutoff CV (strictly <= T_cut)
        pre_days_sorted = sorted(tr_full["days"].unique())
        n_pd = len(pre_days_sorted)
        c0 = max(1, int(n_pd * 0.50))
        c1 = max(c0 + 1, int(n_pd * 0.67))
        c2 = max(c1 + 1, int(n_pd * 0.83))
        fold_specs = [
            (1, pre_days_sorted[c0], pre_days_sorted[c1]),
            (2, pre_days_sorted[c1], pre_days_sorted[c2]),
            (3, pre_days_sorted[c2], pre_days_sorted[-1]),
        ]
        cv_seeds = (int(seeds[0]),)
        cv_epochs = min(int(max_epochs), 30)
        oof_parts: List[pd.DataFrame] = []

        for fi, tr_end, va_end in fold_specs:
            if tr_end >= va_end:
                continue
            f_tr = tr_full.loc[tr_full["days"] <= tr_end].copy().reset_index(drop=True)
            f_va = tr_full.loc[(tr_full["days"] > tr_end) & (tr_full["days"] <= va_end)].copy().reset_index(drop=True)
            if f_tr.empty or f_va.empty:
                continue

            # Baseline: Last-30d Median
            med_w, med_wc = _macro_well_oil_wc(
                f_va, f_va["f_oil_med3"].to_numpy(dtype=np.float64), f_va["f_wc_med3"].to_numpy(dtype=np.float64)
            )
            cv_rows.append(
                {
                    "horizon_days": int(h_days),
                    "fold": fi,
                    "cutoff_days": float(tr_end),
                    "model": "Last-30d Median",
                    "oil_wape_pct": med_w,
                    "wc_mae_pts": med_wc,
                    "n_rows": int(len(f_va)),
                }
            )

            f_res = _fit_predict_egg_models_for_split(
                obs_df=obs_df,
                inj_df=inj_df,
                tr_df=f_tr,
                va_df=f_va,
                feat_cols=feat_cols,
                h_days=int(h_days),
                seeds=cv_seeds,
                max_epochs=cv_epochs,
                wells=wells,
            )
            for m_name, o_key, w_key in (
                ("Q-HistGBR", "o_gbr", "w_gbr"),
                ("Q-GRU", "o_gru", "w_gru"),
                ("Q-TCN", "o_tcn", "w_tcn"),
                ("Ensemble (raw)", "o_ens", "w_ens"),
            ):
                mw, mwc = _macro_well_oil_wc(f_va, f_res[o_key][:, 1], f_res[w_key][:, 1])
                cv_rows.append(
                    {
                        "horizon_days": int(h_days),
                        "fold": fi,
                        "cutoff_days": float(tr_end),
                        "model": m_name,
                        "oil_wape_pct": mw,
                        "wc_mae_pts": mwc,
                        "n_rows": int(len(f_va)),
                    }
                )

            f_ens_raw = _make_pred_frame(f_va, f_res["o_ens"], f_res["w_ens"])
            oof_parts.append(
                f_ens_raw.rename(
                    columns={
                        "date": "target_date",
                        "oil_P90": "oil_P90_low",
                        "oil_P50": "oil_P50_mid",
                        "oil_P10": "oil_P10_high",
                        "wc_P90": "wc_P90_low",
                        "wc_P50": "wc_P50_mid",
                        "wc_P10": "wc_P10_high",
                    }
                )
            )

        oof_ens_df: Optional[pd.DataFrame] = None
        if oof_parts:
            oof_ens_df = pd.concat(oof_parts, ignore_index=True)
            oof_ens_df["target_date"] = _as_dt64_ns(oof_ens_df["target_date"])
            oof_ens_df = oof_ens_df.drop_duplicates(subset=["well", "days"], keep="last").sort_values(
                ["well", "target_date"]
            ).reset_index(drop=True)

        h_preds: Dict[str, pd.DataFrame] = {}

        # Baseline 1: Last-30d Median (genuine 3-step trailing median)
        t0 = time.perf_counter()
        med_o = te_df["f_oil_med3"].to_numpy(dtype=np.float64)
        med_wc = te_df["f_wc_med3"].to_numpy(dtype=np.float64)
        p_med = _make_pred_frame(
            te_df,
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
        dca_all = (
            pd.concat(dca_rows, ignore_index=True)
            if dca_rows
            else pd.DataFrame(columns=["well", "origin_days", "days", "oil_P50", "wc_P50"])
        )
        dca_m = te_df[["well", "origin_days", "days"]].merge(
            dca_all, on=["well", "origin_days", "days"], how="left"
        )
        dca_o = dca_m["oil_P50"].fillna(te_df["f_oil_med3"]).to_numpy(dtype=np.float64)
        dca_wc = dca_m["wc_P50"].fillna(te_df["f_wc_med3"]).to_numpy(dtype=np.float64)
        p_dca = _make_pred_frame(
            te_df,
            np.column_stack([dca_o * 0.9, dca_o, dca_o * 1.1]),
            np.column_stack([dca_wc - 0.05, dca_wc, dca_wc + 0.05]),
        )
        h_preds["Rolling DCA"] = p_dca
        rt_dca = time.perf_counter() - t0

        # Baseline 3: Rolling CRMP+Koval (fit strictly <= t_cut_days, native-step rolling origin forecast)
        t0 = time.perf_counter()
        crmp_roll = _fit_predict_crmp_koval_rolling_origin(
            obs_df, inj_df, float(t_cut_days), te_df, wells=wells
        )
        crmp_m = te_df[["well", "origin_days", "days"]].merge(
            crmp_roll[["well", "origin_days", "days", "oil_P50", "wc_P50"]],
            on=["well", "origin_days", "days"],
            how="left",
        )
        co = crmp_m["oil_P50"].fillna(te_df["f_oil_med3"]).to_numpy(dtype=np.float64)
        cw = crmp_m["wc_P50"].fillna(te_df["f_wc_med3"]).to_numpy(dtype=np.float64)
        p_crmp = _make_pred_frame(
            te_df,
            np.column_stack([co * 0.85, co, co * 1.15]),
            np.column_stack([cw - 0.06, cw, cw + 0.06]),
        )
        h_preds["Rolling CRMP+Koval"] = p_crmp
        rt_crmp = time.perf_counter() - t0

        # Models 4-7: Q-HistGBR, Q-GRU, Q-TCN, and Ensemble (50/25/25 oil; H=90d WC 25/25/50)
        fit_res = _fit_predict_egg_models_for_split(
            obs_df=obs_df,
            inj_df=inj_df,
            tr_df=tr_full,
            va_df=te_df,
            feat_cols=feat_cols,
            h_days=int(h_days),
            seeds=seeds,
            max_epochs=max_epochs,
            wells=wells,
        )
        p_gbr = _make_pred_frame(te_df, fit_res["o_gbr"], fit_res["w_gbr"])
        p_gru = _make_pred_frame(te_df, fit_res["o_gru"], fit_res["w_gru"])
        p_tcn = _make_pred_frame(te_df, fit_res["o_tcn"], fit_res["w_tcn"])
        p_ens_raw = _make_pred_frame(te_df, fit_res["o_ens"], fit_res["w_ens"])
        h_preds["Q-HistGBR"] = p_gbr
        h_preds["Q-GRU"] = p_gru
        h_preds["Q-TCN"] = p_tcn
        rt_gbr = fit_res["rt_gbr"]
        rt_nn = fit_res["rt_nn"]
        wc_blend_label = fit_res["wc_blend_label"]

        # Strictly causal H-day CQR + ACI calibration with pre-cutoff OOF warmup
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
        cqr_in["target_date"] = _as_dt64_ns(cqr_in["target_date"])
        if oof_ens_df is not None and not oof_ens_df.empty:
            assert oof_ens_df["target_date"].max() < cqr_in["target_date"].min(), (
                f"CQR warmup leakage: {oof_ens_df['target_date'].max()} >= {cqr_in['target_date'].min()}"
            )
        cal = apply_causal_cqr_aci(
            cqr_in,
            horizon_days=int(h_days),
            alpha=0.20,
            min_hist=6,
            max_hist=60,
            use_aci=True,
            warmup_df=oof_ens_df,
        )
        p_ens_cal = _enforce_non_crossing(
            pd.DataFrame(
                {
                    "well": cal["well"].to_numpy(),
                    "date": _as_dt64_ns(cal["target_date"]).to_numpy(),
                    "days": cal["days"].to_numpy(dtype=np.float64),
                    "dt_days": cal["dt_days"].to_numpy(dtype=np.float64),
                    "oil_P90": cal["oil_P90_cal"].to_numpy(dtype=np.float64),
                    "oil_P50": cal["oil_P50_mid"].to_numpy(dtype=np.float64),
                    "oil_P10": cal["oil_P10_cal"].to_numpy(dtype=np.float64),
                    "wc_P90": cal["wc_P90_cal"].to_numpy(dtype=np.float64),
                    "wc_P50": cal["wc_P50_mid"].to_numpy(dtype=np.float64),
                    "wc_P10": cal["wc_P10_cal"].to_numpy(dtype=np.float64),
                    "cal_source": cal["cal_source"].to_numpy(),
                }
            )
        )
        p_ens_cal["date"] = _as_dt64_ns(p_ens_cal["date"])
        h_preds["Ensemble (50/25/25) CQR+ACI"] = p_ens_cal
        mc_summary[f"H={int(h_days)}d"] = _portfolio_mc_bands(
            p_ens_cal,
            oof_df=oof_ens_df,
            n_paths=n_mc_paths,
            seed=int(seeds[0]) + int(h_days),
        )

        # Honest OPM Rolling H=90d / Quarterly Open-Loop ingestion (never mislabel mixed horizons)
        exact_h90_opm: Optional[pd.DataFrame] = None
        mixed_label = "OPM Quarterly Open-Loop (10-90d avg)"
        exact_label = "OPM Rolling 90d Posterior (exact H=90d)"
        if int(h_days) == 90:
            if opm_quarterly_open_loop_panel is not None and not opm_quarterly_open_loop_panel.empty:
                qp = _enforce_non_crossing(opm_quarterly_open_loop_panel.copy())
                qp_days = {round(float(d), 3) for d in qp["days"].unique()}
                if blind_days_set.issubset(qp_days):
                    h_preds[mixed_label] = qp
                q_leads = _resolve_opm_lead_days(qp)
                if q_leads is not None:
                    q_ex = qp.loc[np.isfinite(q_leads) & (np.abs(q_leads - 90.0) <= 1e-3)].copy()
                    if not q_ex.empty:
                        exact_h90_opm = q_ex

            if opm_rolling_90d_panel is not None and not opm_rolling_90d_panel.empty:
                rp = _enforce_non_crossing(opm_rolling_90d_panel.copy())
                r_leads = _resolve_opm_lead_days(rp)
                rp_days = {round(float(d), 3) for d in rp["days"].unique()}
                if r_leads is not None:
                    is_pure_90 = bool(np.all(np.isfinite(r_leads) & (np.abs(r_leads - 90.0) <= 1e-3)))
                    if is_pure_90:
                        exact_h90_opm = rp.copy()
                        if blind_days_set.issubset(rp_days):
                            h_preds[exact_label] = rp
                    else:
                        if mixed_label not in h_preds and blind_days_set.issubset(rp_days):
                            h_preds[mixed_label] = rp
                        if exact_h90_opm is None:
                            r_ex = rp.loc[np.isfinite(r_leads) & (np.abs(r_leads - 90.0) <= 1e-3)].copy()
                            if not r_ex.empty:
                                exact_h90_opm = r_ex
                elif mixed_label not in h_preds and blind_days_set.issubset(rp_days):
                    # Unknown lead_days cannot be assumed pure H=90d; label honestly as quarterly open-loop.
                    h_preds[mixed_label] = rp

        runtimes = {
            "Last-30d Median": rt_med,
            "Rolling DCA": rt_dca,
            "Rolling CRMP+Koval": rt_crmp,
            "Q-HistGBR": rt_gbr,
            "Q-GRU": rt_nn * 0.5,
            "Q-TCN": rt_nn * 0.5,
            "Ensemble (50/25/25) CQR+ACI": rt_gbr + rt_nn,
            mixed_label: 0.0,
            exact_label: 0.0,
        }
        for name, pdf in h_preds.items():
            row, pw = compute_egg_scoreboard(
                pdf,
                obs_df,
                case_name=f"H={int(h_days)}d | {name}",
                t_cut_days=t_cut_days,
                runtime_sec=runtimes.get(name, 0.0),
                wells=wells,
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

        # Dedicated matched exact-H=90d parity table (identical (well, days) targets)
        if int(h_days) == 90 and exact_h90_opm is not None and not exact_h90_opm.empty:
            ex_opm = exact_h90_opm.loc[
                (exact_h90_opm["days"] > float(t_cut_days)) & (exact_h90_opm["well"].isin(wells))
            ].copy()
            if not ex_opm.empty:
                ex_keys = ex_opm[["well", "days"]].drop_duplicates().copy()
                obs_pre_only = obs_df.loc[(obs_df["days"] <= float(t_cut_days)) & (obs_df["well"].isin(wells))].copy()
                obs_matched_blind = obs_blind_total.merge(ex_keys, on=["well", "days"], how="inner")
                obs_matched_all = pd.concat([obs_pre_only, obs_matched_blind], ignore_index=True)
                expected_matched_ksm3 = float(
                    np.sum(
                        obs_matched_blind["oil_rate_sm3d"].to_numpy(dtype=np.float64)
                        * obs_matched_blind["dt_days"].to_numpy(dtype=np.float64)
                    )
                ) / 1000.0
                for name, pdf in h_preds.items():
                    if name in (mixed_label, exact_label):
                        continue
                    sub_pdf = pdf.merge(ex_keys, on=["well", "days"], how="inner")
                    row_ex, _ = compute_egg_scoreboard(
                        sub_pdf,
                        obs_matched_all,
                        case_name=f"Exact H=90d | {name}",
                        t_cut_days=t_cut_days,
                        runtime_sec=runtimes.get(name, 0.0),
                        wells=wells,
                    )
                    row_ex["horizon_days"] = 90
                    row_ex["model"] = name
                    row_ex["n_matched_rows"] = int(len(sub_pdf))
                    h90_exact_parity_rows.append(row_ex)
                row_opm_ex, _ = compute_egg_scoreboard(
                    ex_opm,
                    obs_matched_all,
                    case_name=f"Exact H=90d | {exact_label}",
                    t_cut_days=t_cut_days,
                    runtime_sec=0.0,
                    wells=wells,
                )
                row_opm_ex["horizon_days"] = 90
                row_opm_ex["model"] = exact_label
                row_opm_ex["n_matched_rows"] = int(len(ex_opm))
                h90_exact_parity_rows.append(row_opm_ex)
                verify_egg_obs_conservation(
                    pd.DataFrame(h90_exact_parity_rows), expected_matched_ksm3, tol_ksm3=1e-3
                )

        predictions_by_h[int(h_days)] = h_preds

    scoreboard_df = pd.DataFrame(all_scoreboard_rows)
    per_well_df = pd.concat(all_per_well, ignore_index=True)
    h90_parity_df = pd.DataFrame(h90_exact_parity_rows)
    max_drift = verify_egg_obs_conservation(scoreboard_df, expected_obs_ksm3, tol_ksm3=1e-3)

    return {
        "scoreboard": scoreboard_df,
        "per_well": per_well_df,
        "cv_summary": pd.DataFrame(cv_rows),
        "h90_exact_parity": h90_parity_df,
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


def main(argv: Optional[Sequence[str]] = None, prog: Optional[str] = None) -> int:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Run Egg Model OPM Twin-Experiment Mode 1 & Mode 2 benchmarks."
    )
    parser.add_argument(
        "--egg-dir",
        type=Path,
        default=Path("outputs/egg"),
        help="Output directory for Egg Model benchmark artifacts (default: outputs/egg).",
    )
    parser.add_argument(
        "--from-summaries",
        type=Path,
        default=None,
        help="Load pre-computed plain CSV summaries (egg_observed_panel.csv, egg_injector_panel.csv, prior_frozen_r*.csv, etc.).",
    )
    parser.add_argument(
        "--t-cut-days",
        type=int,
        default=EGG_TCUT_DAYS,
        help=f"Blind forecast cutoff time in days (default: {EGG_TCUT_DAYS}).",
    )
    parser.add_argument(
        "--step-days",
        type=int,
        default=EGG_STEP_DAYS,
        help=f"Simulation reporting step size in days (default: {EGG_STEP_DAYS}).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44, 45, 46],
        help="Random seeds for Mode 2 ML ensembles (default: 42 43 44 45 46).",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=60,
        help="Maximum training epochs for Mode 2 neural models (default: 60).",
    )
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
        if not m2["h90_exact_parity"].empty:
            m2["h90_exact_parity"].to_csv(out_dir / "egg_mode2_h90_exact_parity.csv", index=False)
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
        q_ol_path = sdir / "opm_quarterly_open_loop_posterior.csv"
        q_ol_df = pd.read_csv(q_ol_path) if q_ol_path.is_file() else None
        roll90_exact_path = sdir / "opm_rolling_90d_exact_posterior.csv"
        roll90_legacy_path = sdir / "opm_rolling_90d_posterior.csv"
        if roll90_exact_path.is_file():
            roll90_df = pd.read_csv(roll90_exact_path)
        elif roll90_legacy_path.is_file():
            roll90_df = pd.read_csv(roll90_legacy_path)
        else:
            roll90_df = None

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
            opm_quarterly_open_loop_panel=q_ol_df,
        )
        m1["scoreboard"].to_csv(out_dir / "egg_mode1_scoreboard.csv", index=False)
        m1["per_well"].to_csv(out_dir / "egg_mode1_per_well.csv", index=False)
        m1["posterior_weights"].to_csv(out_dir / "egg_posterior_weights.csv", index=False)
        m2["scoreboard"].to_csv(out_dir / "egg_mode2_scoreboard.csv", index=False)
        m2["per_well"].to_csv(out_dir / "egg_mode2_per_well.csv", index=False)
        m2["cv_summary"].to_csv(out_dir / "egg_mode2_cv.csv", index=False)
        if not m2["h90_exact_parity"].empty:
            m2["h90_exact_parity"].to_csv(out_dir / "egg_mode2_h90_exact_parity.csv", index=False)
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
