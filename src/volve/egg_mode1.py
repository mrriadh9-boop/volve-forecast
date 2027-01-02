"""Egg Model Mode 1 open-loop twin-experiment benchmark and synthetic dataset generator.

Reuses ``MonthlyCRMPKovalModel``, ``KovalFractionalFlowModel``, and Egg evaluation
utilities with zero top-level ``opm``/``resdata``/``res2df`` imports.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from volve.egg_decks import (
    EGG_END_DAYS,
    EGG_INJECTORS,
    EGG_PRODUCERS,
    EGG_START_DATE,
    EGG_STEP_DAYS,
    EGG_TCUT_DAYS,
    EGG_TRUTH_REALIZATION,
    _as_dt64_ns,
    generate_egg_injection_schedule,
    validate_twin_isolation,
)
from volve.egg_eval import (
    aggregate_ensemble_forecast,
    compute_egg_scoreboard,
    compute_pre_tcut_posterior_weights,
    synthesize_observed_egg_panel,
    verify_egg_obs_conservation,
)
from volve.norne_open_loop import MonthlyCRMPKovalModel
from volve.physics import KovalFractionalFlowModel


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

    data: dict[str, Any] = {"days": days, "date": dates}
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
) -> dict[str, Any]:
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
    prior_frozen: dict[int, pd.DataFrame] = {}
    prior_oracle_inj: dict[int, pd.DataFrame] = {}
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
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, dict[int, pd.Timestamp], float]:
    """Map Egg step panels onto complete 30-day blocks for ``MonthlyCRMPKovalModel``."""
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

    obs_m = obs_pre.groupby(["well", "bin_id"], as_index=False).agg(
        liq_rate_obs=("liq_rate_sm3d", "mean"),
        oil_rate_obs=("oil_rate_sm3d", "mean"),
        water_rate_obs=("wat_rate_sm3d", "mean"),
        wc_obs=("wc_frac", "mean"),
        days_in_period=("dt_days", "sum"),
    )
    obs_m["month_start"] = _as_dt64_ns(obs_m["bin_id"].map(bin_to_ts))

    inj_piv = inj_pre.pivot_table(index="bin_id", columns="well", values="winj_rate_sm3d", aggfunc="mean").fillna(0.0)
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

    inj_pre = inj_df.loc[(inj_df["days"] > 0.0) & (inj_df["days"] <= t_cut_days)]
    trail = inj_pre.loc[(inj_pre["days"] > t_cut_days - 30.0) & (inj_pre["days"] <= t_cut_days)]
    if trail.empty:
        trail = inj_pre
    frozen_inj_vals: dict[str, float] = {}
    for w in sorted(inj_pre["well"].unique()):
        w_mean = trail.loc[trail["well"] == w, "winj_rate_sm3d"].mean()
        frozen_inj_vals[w] = float(w_mean) if pd.notna(w_mean) and np.isfinite(w_mean) else 0.0

    last_bin = max(bin_to_ts)
    max_fut_bin = int(np.floor((float(np.max(blind_days)) - step_d + 1e-9) / 30.0))
    fut_bins = list(range(last_bin + 1, max(max_fut_bin + 1, last_bin + 2)))
    fut_inj_rows: list[dict[str, Any]] = []
    fut_obs_rows: list[dict[str, Any]] = []
    for b in fut_bins:
        ts_b = bin_to_ts[last_bin] + pd.DateOffset(months=int(b - last_bin))
        row: dict[str, Any] = {"bin_id": b, "month_start": ts_b}
        for w, val in frozen_inj_vals.items():
            row[f"tot_inj_rate::{w}"] = val
        fut_inj_rows.append(row)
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
    out_rows: list[dict[str, Any]] = []
    for w in wells:
        fw = fc.loc[fc["well"] == w].sort_values("month_start").copy()
        w_pre = obs_df.loc[(obs_df["well"] == w) & (obs_df["days"] > 0.0) & (obs_df["days"] <= t_cut_days)].sort_values(
            "days"
        )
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

        fw_days = np.concatenate(
            [[float(t_cut_days)], np.array([float(b * 30.0 + 15.0) for b in fut_bins[: len(fw)]], dtype=np.float64)]
        )
        o_vals = np.concatenate([[anc_oil], fw["oil_rate_sim"].fillna(0.0).to_numpy(dtype=np.float64)])
        wc_vals = np.concatenate([[anc_wc], fw["wc_sim"].fillna(0.0).to_numpy(dtype=np.float64)])
        order = np.argsort(fw_days, kind="mergesort")
        fw_days = fw_days[order]
        o_vals = o_vals[order]
        wc_vals = wc_vals[order]
        o_interp = np.maximum(np.interp(blind_days, fw_days, o_vals), 0.0)
        wc_interp = np.clip(np.interp(blind_days, fw_days, wc_vals), 0.0, 1.0)
        for d, o_v, wc_v in zip(blind_days, o_interp, wc_interp, strict=True):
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
    """Fit ``MonthlyCRMPKovalModel`` strictly ``<= t_cut_days`` and step natively per origin ``d_orig``."""
    obs_m, inj_m, cutoff_ts, _bin_to_ts, step_d = _panel_to_monthly_crmp_inputs(obs_df, inj_df, t_cut_days)
    model = MonthlyCRMPKovalModel(min_crm_active_months=4, min_koval_active_months=3)
    model.fit(obs_m, inj_m, eval_wells=wells, fit_cutoff=cutoff_ts)

    inj_wells = list(model.injector_wells)
    obs_pos = obs_df.loc[obs_df["days"] > 0.0].copy()
    inj_pos = inj_df.loc[inj_df["days"] > 0.0].copy()
    pred_rows: list[dict[str, Any]] = []

    for d_orig, grp in te_df.groupby("origin_days", sort=True):
        d_orig_f = float(d_orig)
        target_days = np.sort(grp["days"].unique().astype(np.float64))
        if target_days.size == 0:
            continue

        inj_h = inj_pos.loc[inj_pos["days"] <= d_orig_f]
        inj_trail = inj_h.loc[inj_h["days"] > d_orig_f - 30.0]
        if inj_trail.empty:
            inj_trail = inj_h
        i_frozen = np.array(
            [
                float(inj_trail.loc[inj_trail["well"] == iw, "winj_rate_sm3d"].mean()) if not inj_trail.empty else 0.0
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
    rows: list[dict[str, Any]] = []
    for w in wells:
        days_num = obs_df["days"].to_numpy(dtype=np.float64)
        hist = (
            obs_df.loc[(obs_df["well"] == w) & np.isfinite(days_num) & (days_num > 0.0) & (days_num <= origin_days)]
            .sort_values("days", kind="mergesort")
            .drop_duplicates(subset=["days"], keep="last")
        )
        trail = hist.tail(min(len(hist), 36))
        oil_arr = trail["oil_rate_sm3d"].to_numpy(dtype=np.float64)
        pos_oil = trail.loc[np.isfinite(oil_arr) & (oil_arr > 1e-3)]
        oil_finite = oil_arr[np.isfinite(oil_arr)]

        if len(pos_oil) >= 4:
            t_o = pos_oil["days"].to_numpy(dtype=np.float64)
            log_q = np.log(pos_oil["oil_rate_sm3d"].to_numpy(dtype=np.float64))
            dt_o = t_o - t_o[0]
            if float(np.ptp(dt_o)) > 1e-9:
                slope, intercept = np.polyfit(dt_o, log_q, 1)
                if np.isfinite(slope) and np.isfinite(intercept):
                    slope = float(np.clip(slope, -0.02, 0.0))
                    max_exp_arg = float(np.log(np.finfo(np.float64).max))
                    exp_arg = np.minimum(intercept + slope * (target_days - t_o[0]), max_exp_arg)
                    o_pred = np.maximum(np.exp(exp_arg), 0.0)
                else:
                    o_pred = np.full_like(
                        target_days,
                        float(max(np.median(oil_finite), 0.0)) if oil_finite.size > 0 else 0.0,
                        dtype=np.float64,
                    )
            else:
                o_pred = np.full_like(
                    target_days,
                    float(max(np.median(oil_finite), 0.0)) if oil_finite.size > 0 else 0.0,
                    dtype=np.float64,
                )
        elif oil_finite.size > 0:
            o_pred = np.full_like(target_days, float(max(np.median(oil_finite), 0.0)), dtype=np.float64)
        else:
            o_pred = np.zeros_like(target_days, dtype=np.float64)

        wc_raw = trail["wc_frac"].to_numpy(dtype=np.float64)
        wc_valid = trail.loc[np.isfinite(wc_raw)]
        t_all = wc_valid["days"].to_numpy(dtype=np.float64)
        wc_all = np.clip(wc_valid["wc_frac"].to_numpy(dtype=np.float64), 0.0, 1.0)

        if len(t_all) >= 4 and float(np.ptp(t_all)) > 1e-9:
            dt_w = t_all - t_all[0]
            wc_slope, wc_int = np.polyfit(dt_w, wc_all, 1)
            if np.isfinite(wc_slope) and np.isfinite(wc_int):
                wc_slope = float(np.clip(wc_slope, 0.0, 0.005))
                wc_pred = np.clip(wc_int + wc_slope * (target_days - t_all[0]), 0.0, 1.0)
            else:
                wc_pred = np.full_like(target_days, float(np.median(wc_all)), dtype=np.float64)
        elif wc_all.size > 0:
            wc_pred = np.full_like(target_days, float(np.median(wc_all)), dtype=np.float64)
        else:
            wc_pred = np.zeros_like(target_days, dtype=np.float64)

        for d, o_v, wc_v in zip(target_days, o_pred, wc_pred, strict=True):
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
    rows: list[dict[str, Any]] = []
    for w in wells:
        hist = obs_df.loc[(obs_df["well"] == w) & (obs_df["days"] > 0.0) & (obs_df["days"] <= origin_days)]
        trail = hist.loc[hist["days"] > origin_days - 30.0]
        if trail.empty:
            trail = hist.tail(1)
        o_med = float(np.maximum(trail["oil_rate_sm3d"].median(), 0.0)) if not trail.empty else 0.0
        wc_med = float(np.clip(trail["wc_frac"].median(), 0.0, 1.0)) if not trail.empty else 0.0
        for d in target_days:
            d_ts = date_map.get(d, base_ts + pd.Timedelta(days=float(d)))
            rows.append({"well": w, "days": float(d), "date": pd.Timestamp(d_ts), "oil_P50": o_med, "wc_P50": wc_med})
    out = pd.DataFrame(rows).sort_values(["well", "days"]).reset_index(drop=True)
    out["date"] = _as_dt64_ns(out["date"])
    return out


def run_egg_mode1_open_loop(
    obs_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    prior_frozen_summaries: dict[int, pd.DataFrame],
    t_cut_days: int = EGG_TCUT_DAYS,
    oracle_geology_summary: pd.DataFrame | None = None,
    prior_oracle_inj_summaries: dict[int, pd.DataFrame] | None = None,
    truth_id: int = EGG_TRUTH_REALIZATION,
    temperature: float = 1.0,
    wells: Sequence[str] = EGG_PRODUCERS,
) -> dict[str, Any]:
    """Run Egg Model Mode 1 open-loop blind comparison over ``(t_cut_days, end_days]``."""
    validate_twin_isolation(truth_id, sorted(prior_frozen_summaries))
    if prior_oracle_inj_summaries is not None:
        validate_twin_isolation(truth_id, sorted(prior_oracle_inj_summaries))

    obs_blind = obs_df.loc[(obs_df["days"] > float(t_cut_days)) & (obs_df["well"].isin(wells))].copy()
    if obs_blind.empty:
        raise ValueError(f"No blind observations found after t_cut_days={t_cut_days}.")
    blind_days = np.array(sorted(obs_blind["days"].unique()), dtype=np.float64)
    expected_obs_ksm3 = (
        float(
            np.sum(
                obs_blind["oil_rate_sm3d"].to_numpy(dtype=np.float64) * obs_blind["dt_days"].to_numpy(dtype=np.float64)
            )
        )
        / 1000.0
    )

    scoreboard_rows: list[dict[str, Any]] = []
    per_well_frames: list[pd.DataFrame] = []
    predictions: dict[str, pd.DataFrame] = {}

    def _record(name: str, pred: pd.DataFrame, rt: float) -> None:
        predictions[name] = pred
        row, pw = compute_egg_scoreboard(
            pred, obs_df, case_name=name, t_cut_days=t_cut_days, runtime_sec=rt, wells=wells
        )
        scoreboard_rows.append(row)
        per_well_frames.append(pw)

    n_prior = len(prior_frozen_summaries)
    t0 = time.perf_counter()
    prior_agg = aggregate_ensemble_forecast(prior_frozen_summaries, weights=None, producers=wells)
    prior_agg = prior_agg.loc[prior_agg["days"] > float(t_cut_days)].reset_index(drop=True)
    _record(f"OPM Prior (N={n_prior})", prior_agg, time.perf_counter() - t0)

    t0 = time.perf_counter()
    weights_df = compute_pre_tcut_posterior_weights(
        obs_df, prior_frozen_summaries, t_cut_days=t_cut_days, temperature=temperature, producers=wells
    )
    w_map = dict(zip(weights_df["realization_id"].astype(int), weights_df["weight"].astype(float), strict=True))
    post_agg = aggregate_ensemble_forecast(prior_frozen_summaries, weights=w_map, producers=wells)
    post_agg = post_agg.loc[post_agg["days"] > float(t_cut_days)].reset_index(drop=True)
    _record(f"OPM Pre-T_cut Posterior (N={n_prior})", post_agg, time.perf_counter() - t0)

    if oracle_geology_summary is not None:
        t0 = time.perf_counter()
        og_agg = aggregate_ensemble_forecast({0: oracle_geology_summary}, weights=None, producers=wells)
        og_agg = og_agg.loc[og_agg["days"] > float(t_cut_days)].reset_index(drop=True)
        _record("OPM Oracle-Geology", og_agg, time.perf_counter() - t0)

    if prior_oracle_inj_summaries is not None:
        t0 = time.perf_counter()
        poi_agg = aggregate_ensemble_forecast(prior_oracle_inj_summaries, weights=None, producers=wells)
        poi_agg = poi_agg.loc[poi_agg["days"] > float(t_cut_days)].reset_index(drop=True)
        _record("OPM Prior + Oracle Inj", poi_agg, time.perf_counter() - t0)

    t0 = time.perf_counter()
    crmp_pred = _fit_predict_crmp_koval_open_loop(obs_df, inj_df, float(t_cut_days), blind_days, wells=wells)
    _record("CRMP + Koval", crmp_pred, time.perf_counter() - t0)

    t0 = time.perf_counter()
    dca_pred = _fit_predict_arps_dca(obs_df, float(t_cut_days), blind_days, wells=wells)
    _record("Arps DCA", dca_pred, time.perf_counter() - t0)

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
