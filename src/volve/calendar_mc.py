"""Coupled calendar-day Monte Carlo (stochastic uptime x active rate) & validation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from volve.cqr import MC_LOG_CLIP_HI, MC_LOG_CLIP_LO, SM3_TO_BBL, Z_90
from volve.portfolio_mc import (
    ResidualCorrelationModel,
    _align_corr_model_to_wells,
    _cap_mc_log_scales,
    _clipped_empirical_log_shift,
    _clipped_split_lognormal_log_shift,
    _extract_log_scales,
    _project_psd_corr,
    _project_psd_cov,
    fit_residual_correlation_model,
)


@dataclass
class UptimeStochasticModel:
    """Strictly pre-cutoff stochastic uptime model (Markov turnaround + circular block panel)."""

    well_names: list[str]
    p_on_to_on: dict[str, float]
    p_off_to_on: dict[str, float]
    rho_per_well: dict[str, float]
    n_on_trans: dict[str, int]
    n_off_trans: dict[str, int]
    stationary_active: dict[str, float]
    partial_day_samples: dict[str, np.ndarray]
    mean_cond_uptime: dict[str, float]
    turnaround_prob: float
    u_panel: np.ndarray
    panel_mean_per_well: dict[str, float]
    oof_min_date: str
    oof_max_date: str
    n_oof_rows: int
    block_days: int = 14
    u_err_panel: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    sigma_u_bias_per_well: dict[str, float] = field(default_factory=dict)
    pooled_sigma_u_bias: float = 0.0
    u_err_corr_matrix: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    u_err_mean_per_well: dict[str, float] = field(default_factory=dict)


def fit_uptime_stochastic_model(
    oof_uptime_df: pd.DataFrame,
    cutoff_date: str | None = None,
    block_days: int = 14,
    beta_prior_strength: float = 4.0,
) -> UptimeStochasticModel:
    """Fit pre-cutoff Markov on/off + field turnaround shock + block-bootstrap uptime model."""
    if oof_uptime_df is None or len(oof_uptime_df) == 0:
        raise ValueError("oof_uptime_df is empty; cannot fit uptime stochastic model.")
    df = oof_uptime_df.copy()
    df["target_date"] = pd.to_datetime(df["target_date"])
    oof_min = df["target_date"].min()
    oof_max = df["target_date"].max()
    if cutoff_date is not None:
        cutoff_ts = pd.Timestamp(cutoff_date)
        if oof_max >= cutoff_ts:
            raise ValueError(
                f"Post-cutoff uptime leakage detected: oof max target_date ({oof_max}) >= cutoff ({cutoff_ts})."
            )

    if "uptime_frac" in df.columns:
        u_vals = np.clip(df["uptime_frac"].to_numpy(dtype=np.float64), 0.0, 1.0)
    elif "on_stream_hrs" in df.columns:
        u_vals = np.clip(df["on_stream_hrs"].to_numpy(dtype=np.float64) / 24.0, 0.0, 1.0)
    else:
        raise ValueError("oof_uptime_df must contain 'uptime_frac' or 'on_stream_hrs'.")
    df["_u"] = np.nan_to_num(u_vals, nan=0.0)
    if "is_active_target" in df.columns:
        df["_act"] = (df["is_active_target"].to_numpy(dtype=np.float64) > 0.5).astype(np.float64)
    else:
        df["_act"] = (df["_u"].to_numpy(dtype=np.float64) > 0.0).astype(np.float64)

    if "selected_uptime_hat" in df.columns:
        u_hat_src = df["selected_uptime_hat"].to_numpy(dtype=np.float64)
    elif "trailing_uptime_60d" in df.columns:
        u_hat_src = df["trailing_uptime_60d"].to_numpy(dtype=np.float64)
    elif "trailing_uptime_30d" in df.columns:
        u_hat_src = df["trailing_uptime_30d"].to_numpy(dtype=np.float64)
    elif "naive_uptime_hat" in df.columns:
        u_hat_src = df["naive_uptime_hat"].to_numpy(dtype=np.float64)
    else:
        u_hat_src = np.full(len(df), np.nan, dtype=np.float64)
    df["_u_hat"] = np.clip(u_hat_src, 0.0, 1.0)
    # Fill missing forecasts per well strictly using pre-cutoff observed mean uptime
    well_mean_map = df.groupby(df["well"].astype(str))["_u"].mean().to_dict()
    df["_u_hat"] = df["_u_hat"].fillna(df["well"].astype(str).map(well_mean_map)).fillna(0.9).clip(0.0, 1.0)
    df["_u_err"] = np.clip(df["_u"].to_numpy(dtype=np.float64) - df["_u_hat"].to_numpy(dtype=np.float64), -1.0, 1.0)

    wells = sorted(df["well"].astype(str).unique().tolist())
    n_wells = len(wells)
    cal_idx = pd.date_range(oof_min, oof_max, freq="D")

    u_panel_df = df.pivot_table(index="target_date", columns="well", values="_u", aggfunc="mean").reindex(
        index=cal_idx, columns=wells
    )
    a_panel_df = df.pivot_table(index="target_date", columns="well", values="_act", aggfunc="mean").reindex(
        index=cal_idx, columns=wells
    )
    e_panel_df = df.pivot_table(index="target_date", columns="well", values="_u_err", aggfunc="mean").reindex(
        index=cal_idx, columns=wells
    )
    u_raw = u_panel_df.to_numpy(dtype=np.float64)
    a_raw = a_panel_df.to_numpy(dtype=np.float64)
    e_raw = e_panel_df.to_numpy(dtype=np.float64)

    # Field-wide turnaround shock probability: fraction of observed days with >= 3 wells shut in simultaneously
    if n_wells >= 3:
        obs_mask = np.isfinite(a_raw)
        n_obs_day = obs_mask.sum(axis=1)
        n_off_day = ((a_raw < 0.5) & obs_mask).sum(axis=1)
        valid_days = n_obs_day >= 3
        turnaround_prob = float(np.mean(n_off_day[valid_days] >= 3)) if bool(valid_days.any()) else 0.0
    else:
        turnaround_prob = 0.0
    turnaround_prob = float(np.clip(turnaround_prob, 0.0, 0.5))

    p_on_to_on: dict[str, float] = {}
    p_off_to_on: dict[str, float] = {}
    rho_per_well: dict[str, float] = {}
    n_on_trans: dict[str, int] = {}
    n_off_trans: dict[str, int] = {}
    stationary_active: dict[str, float] = {}
    partial_day_samples: dict[str, np.ndarray] = {}
    mean_cond_uptime: dict[str, float] = {}
    panel_mean_per_well: dict[str, float] = {}

    u_filled = u_raw.copy()
    prior_s = max(float(beta_prior_strength), 0.5)
    for wi, w in enumerate(wells):
        gw = df[df["well"].astype(str) == w].sort_values("target_date")
        u_w = u_raw[:, wi]
        a_w = a_raw[:, wi]
        obs_u = u_w[np.isfinite(u_w)]
        w_mean_u = float(np.mean(obs_u)) if obs_u.size > 0 else 0.9
        w_mean_u = float(np.clip(w_mean_u, 0.0, 1.0))
        panel_mean_per_well[w] = w_mean_u

        # Fill missing calendar slots strictly with pre-cutoff well mean uptime
        u_col = u_filled[:, wi]
        u_col[~np.isfinite(u_col)] = w_mean_u
        u_filled[:, wi] = np.clip(u_col, 0.0, 1.0)

        act_vals = gw.loc[(gw["_act"] > 0.5) & (gw["_u"] > 0.0), "_u"].to_numpy(dtype=np.float64)
        if act_vals.size == 0:
            act_vals = np.array([1.0], dtype=np.float64)
        partial_day_samples[w] = np.clip(act_vals, 0.0, 1.0)
        mean_cond_uptime[w] = float(np.clip(np.mean(act_vals), 0.1, 1.0))

        # Stationary active probability target for Beta-binomial shrinkage
        obs_a = a_w[np.isfinite(a_w)]
        pi_w = float(np.mean(obs_a >= 0.5)) if obs_a.size > 0 else w_mean_u
        pi_w = float(np.clip(pi_w, 0.02, 0.98))
        stationary_active[w] = pi_w

        # Count consecutive active/shut-in transitions
        ok_tr = np.isfinite(a_w[:-1]) & np.isfinite(a_w[1:])
        prev_on = a_w[:-1][ok_tr] >= 0.5
        next_on = a_w[1:][ok_tr] >= 0.5
        n1 = int(prev_on.sum())
        n0 = int((~prev_on).sum())
        c11 = int((prev_on & next_on).sum())
        c01 = int((~prev_on & next_on).sum())
        n_on_trans[w] = n1
        n_off_trans[w] = n0

        # Beta-binomial shrinkage toward stationary target pi_w (with mild persistence prior)
        p11 = float(np.clip((c11 + prior_s * min(0.95, pi_w + 0.5 * (1.0 - pi_w))) / (n1 + prior_s), 0.01, 0.99))
        p01 = float(np.clip((c01 + prior_s * max(0.05, pi_w * 0.5)) / (n0 + prior_s), 0.01, 0.99))
        p_on_to_on[w] = p11
        p_off_to_on[w] = p01
        rho_per_well[w] = float(np.clip(p11 - p01, 0.0, 0.95))

    # Build joint uptime forecast residual panel (mean-centered per well, 0.0 on missing pre-well days)
    u_err_panel = np.zeros_like(e_raw, dtype=np.float64)
    u_err_mean_per_well: dict[str, float] = {}
    for wi, w in enumerate(wells):
        col = e_raw[:, wi]
        ok = np.isfinite(col)
        if np.any(ok):
            mu_e = float(np.mean(col[ok]))
            u_err_mean_per_well[w] = mu_e
            u_err_panel[ok, wi] = np.clip(col[ok] - mu_e, -1.0, 1.0)
        else:
            u_err_mean_per_well[w] = 0.0

    # Estimate per-well persistent 30-day block mean uptime-error std (strictly pre-cutoff)
    df["_blk30"] = ((df["target_date"] - oof_min).dt.days // 30).astype(int)
    raw_sigmas: dict[str, float] = {}
    blk_counts: dict[str, int] = {}
    for w in wells:
        gw = df[df["well"].astype(str) == w]
        b_means: list[float] = []
        for _, gb in gw.groupby("_blk30"):
            if len(gb) < 15:
                continue
            b_means.append(float(gb["_u_err"].mean()))
        if len(b_means) >= 2:
            raw_sigmas[w] = float(np.clip(np.std(b_means, ddof=1), 0.0, 0.30))
            blk_counts[w] = len(b_means)
    pooled_sigma_u_bias = float(np.mean(list(raw_sigmas.values()))) if raw_sigmas else 0.0
    sigma_u_bias_per_well: dict[str, float] = {}
    for w in wells:
        nb = blk_counts.get(w, 0)
        wt_b = nb / (nb + 4.0) if nb > 0 else 0.0
        val = wt_b * raw_sigmas.get(w, pooled_sigma_u_bias) + (1.0 - wt_b) * pooled_sigma_u_bias
        sigma_u_bias_per_well[w] = float(np.clip(val, 0.0, 0.30))

    # Pre-cutoff cross-well uptime error correlation (shrunk toward identity, PSD-projected)
    err_corr_raw = np.eye(n_wells, dtype=np.float64)
    for i in range(n_wells):
        for j in range(i + 1, n_wells):
            ok = np.isfinite(e_raw[:, i]) & np.isfinite(e_raw[:, j])
            if int(ok.sum()) >= 15:
                xi, xj = e_raw[ok, i], e_raw[ok, j]
                if float(np.std(xi)) > 1e-6 and float(np.std(xj)) > 1e-6:
                    r = float(np.corrcoef(xi, xj)[0, 1])
                    if np.isfinite(r):
                        err_corr_raw[i, j] = err_corr_raw[j, i] = float(np.clip(r, -0.95, 0.95))
    u_err_corr_matrix = _project_psd_corr(0.85 * err_corr_raw + 0.15 * np.eye(n_wells, dtype=np.float64))

    return UptimeStochasticModel(
        well_names=wells,
        p_on_to_on=p_on_to_on,
        p_off_to_on=p_off_to_on,
        rho_per_well=rho_per_well,
        n_on_trans=n_on_trans,
        n_off_trans=n_off_trans,
        stationary_active=stationary_active,
        partial_day_samples=partial_day_samples,
        mean_cond_uptime=mean_cond_uptime,
        turnaround_prob=turnaround_prob,
        u_panel=u_filled,
        panel_mean_per_well=panel_mean_per_well,
        oof_min_date=oof_min.strftime("%Y-%m-%d"),
        oof_max_date=oof_max.strftime("%Y-%m-%d"),
        n_oof_rows=int(len(df)),
        block_days=int(block_days),
        u_err_panel=u_err_panel,
        sigma_u_bias_per_well=sigma_u_bias_per_well,
        pooled_sigma_u_bias=pooled_sigma_u_bias,
        u_err_corr_matrix=u_err_corr_matrix,
        u_err_mean_per_well=u_err_mean_per_well,
    )


def _extract_calendar_rate_scales(
    cal_df: pd.DataFrame,
    oof_rate_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (mid_log, sig_lo, sig_hi) for stage2_oil_24h_hat with calibrated bound fallbacks."""
    rate_mid = np.clip(cal_df["stage2_oil_24h_hat"].to_numpy(dtype=np.float64), 1.0, None)
    mid_log = np.log(rate_mid)

    if {"stage2_oil_P90_cal", "stage2_oil_P10_cal"}.issubset(cal_df.columns):
        lo_log = np.log(np.clip(cal_df["stage2_oil_P90_cal"].to_numpy(dtype=np.float64), 1.0, None))
        hi_log = np.log(np.clip(cal_df["stage2_oil_P10_cal"].to_numpy(dtype=np.float64), 1.0, None))
        sig_lo = np.maximum((mid_log - lo_log) / Z_90, 0.02)
        sig_hi = np.maximum((hi_log - mid_log) / Z_90, 0.02)
        return mid_log, sig_lo, sig_hi

    if {"stage2_oil_P90_low", "stage2_oil_P10_high"}.issubset(cal_df.columns):
        lo_log = np.log(np.clip(cal_df["stage2_oil_P90_low"].to_numpy(dtype=np.float64), 1.0, None))
        hi_log = np.log(np.clip(cal_df["stage2_oil_P10_high"].to_numpy(dtype=np.float64), 1.0, None))
        sig_lo = np.maximum((mid_log - lo_log) / Z_90, 0.02)
        sig_hi = np.maximum((hi_log - mid_log) / Z_90, 0.02)
        return mid_log, sig_lo, sig_hi

    # Fallback: per-well median relative log half-widths strictly from pre-cutoff oof_rate_df
    _, oof_sl, oof_sh = _extract_log_scales(oof_rate_df)
    oof_wells = oof_rate_df["well"].astype(str).to_numpy()
    med_sl_global = float(np.median(oof_sl)) if oof_sl.size > 0 else 0.15
    med_sh_global = float(np.median(oof_sh)) if oof_sh.size > 0 else 0.15
    sl_map: dict[str, float] = {}
    sh_map: dict[str, float] = {}
    for w in np.unique(oof_wells):
        mw = oof_wells == w
        sl_map[str(w)] = float(np.median(oof_sl[mw])) if mw.any() else med_sl_global
        sh_map[str(w)] = float(np.median(oof_sh[mw])) if mw.any() else med_sh_global
    wells_col = cal_df["well"].astype(str).tolist()
    sig_lo = np.array([max(sl_map.get(w, med_sl_global), 0.02) for w in wells_col], dtype=np.float64)
    sig_hi = np.array([max(sh_map.get(w, med_sh_global), 0.02) for w in wells_col], dtype=np.float64)
    return mid_log, sig_lo, sig_hi


def _align_uptime_err_model_to_wells(
    uptime_model: UptimeStochasticModel,
    target_wells: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align (u_err_panel, sigma_u_bias_vec, chol_u_err) to target well order."""
    n_t = len(target_wells)
    t_oof = uptime_model.u_err_panel.shape[0] if uptime_model.u_err_panel.ndim == 2 else 0
    e_sub = np.zeros((t_oof, n_t), dtype=np.float64)
    idx_map = {w: i for i, w in enumerate(uptime_model.well_names)}
    sig_vec = np.array(
        [uptime_model.sigma_u_bias_per_well.get(w, uptime_model.pooled_sigma_u_bias) for w in target_wells],
        dtype=np.float64,
    )
    corr_sub = np.eye(n_t, dtype=np.float64)
    has_corr = uptime_model.u_err_corr_matrix.ndim == 2 and uptime_model.u_err_corr_matrix.shape[0] == len(
        uptime_model.well_names
    )
    for i, wi in enumerate(target_wells):
        if wi in idx_map:
            if t_oof > 0 and uptime_model.u_err_panel.shape[1] == len(uptime_model.well_names):
                e_sub[:, i] = uptime_model.u_err_panel[:, idx_map[wi]]
            if has_corr:
                for j, wj in enumerate(target_wells):
                    if wj in idx_map:
                        corr_sub[i, j] = uptime_model.u_err_corr_matrix[idx_map[wi], idx_map[wj]]
    corr_sub = _project_psd_corr(corr_sub)
    return e_sub, np.clip(sig_vec, 0.0, 0.30), np.linalg.cholesky(corr_sub)


def _jensen_center_uptime_clipped(
    u_base: np.ndarray,
    delta: np.ndarray,
    target_mean: float,
    n_iter: int = 20,
) -> np.ndarray:
    """Solve scalar shift `c` so mean(clip(u_base + delta - c, 0, 1)) == target_mean.

    Preserves the shape and variance of shut-in tails (unlike multiplicative rescaling
    of raw uptime that lifts 0.0 shut-ins to ~0.67) while eliminating downward clipping
    bias when target uptime is near 1.0.
    """
    tgt = float(np.clip(target_mean, 0.0, 1.0))
    if tgt <= 1e-6:
        return np.zeros_like(u_base + delta, dtype=np.float64)
    if tgt >= 1.0 - 1e-6:
        return np.ones_like(u_base + delta, dtype=np.float64)
    x = u_base + delta
    lo = float(min(-1.0, np.min(x) - 1.0))
    hi = float(max(1.0, np.max(x) + 1.0))
    for _ in range(max(n_iter, 28)):
        mid = 0.5 * (lo + hi)
        em = float(np.mean(np.clip(x - mid, 0.0, 1.0)))
        if em > tgt:
            lo = mid
        else:
            hi = mid
    return np.clip(x - 0.5 * (lo + hi), 0.0, 1.0)


def simulate_coupled_calendar_oil(
    cal_pred_df: pd.DataFrame,
    oof_rate_df: pd.DataFrame,
    oof_uptime_df: pd.DataFrame,
    n_sims: int = 2000,
    seed: int = 42,
    uptime_method: str = "moving_block_uptime",
    rate_method: str = "gaussian_ar1_bias",
    block_days: int = 14,
    sm3_to_bbl: float = SM3_TO_BBL,
    uptime_model: UptimeStochasticModel | None = None,
    corr_model: ResidualCorrelationModel | None = None,
    allow_in_sample_validation: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Simulate coupled calendar-day booked oil paths: V_sim = u_sim * r_sim.

    Strict temporal causality: unless ``allow_in_sample_validation=True``, both
    ``oof_uptime_df`` and ``oof_rate_df`` must strictly precede
    ``cal_pred_df['target_date'].min()``.
    """
    if uptime_method not in {"markov_turnaround", "moving_block_uptime"}:
        raise ValueError(
            f"Unsupported uptime_method: {uptime_method!r}. Use 'markov_turnaround' or 'moving_block_uptime'."
        )
    if rate_method not in {"gaussian_ar1", "gaussian_ar1_bias", "moving_block"}:
        raise ValueError(
            f"Unsupported rate_method: {rate_method!r}. Use 'gaussian_ar1', 'gaussian_ar1_bias', or 'moving_block'."
        )

    df = cal_pred_df.copy()
    df["target_date"] = pd.to_datetime(df["target_date"])
    cal_min = df["target_date"].min()
    cal_max = df["target_date"].max()

    oof_up_dates = pd.to_datetime(oof_uptime_df["target_date"])
    oof_rt_dates = pd.to_datetime(oof_rate_df["target_date"])
    if not allow_in_sample_validation:
        if oof_up_dates.max() >= cal_min:
            raise ValueError(
                f"Post-cutoff uptime leakage detected: oof_uptime_df max target_date ({oof_up_dates.max()}) "
                f">= cal_pred_df min target_date ({cal_min})."
            )
        if oof_rt_dates.max() >= cal_min:
            raise ValueError(
                f"Post-cutoff rate residual leakage detected: oof_rate_df max target_date ({oof_rt_dates.max()}) "
                f">= cal_pred_df min target_date ({cal_min})."
            )

    cutoff_str = None if allow_in_sample_validation else cal_min.strftime("%Y-%m-%d")
    if uptime_model is None:
        uptime_model = fit_uptime_stochastic_model(oof_uptime_df, cutoff_date=cutoff_str, block_days=block_days)
    if corr_model is None:
        corr_model = fit_residual_correlation_model(
            oof_rate_df, cutoff_date=cutoff_str, block_days=block_days, seed=seed
        )

    wells = sorted(df["well"].astype(str).unique().tolist())
    w_to_i = {w: i for i, w in enumerate(wells)}
    n_w = len(wells)
    cal_dates = pd.date_range(cal_min, cal_max, freq="D")
    t_len = len(cal_dates)

    # 1. Sample joint calendar uptime trajectories u_sim in [0, 1] with shape (n_sims, T, W)
    rng_u = np.random.default_rng(seed)
    u_sim = np.ones((n_sims, t_len, n_w), dtype=np.float64)
    u_col_name = "selected_uptime_hat" if "selected_uptime_hat" in df.columns else "naive_uptime_hat"
    t_idx = (df["target_date"] - cal_min).dt.days.to_numpy(dtype=np.int64)
    w_idx = df["well"].astype(str).map(w_to_i).to_numpy(dtype=np.int64)
    u_hat_all = np.clip(df[u_col_name].to_numpy(dtype=np.float64), 0.0, 1.0)

    e_panel, sigma_u_bias_vec, chol_u_err = _align_uptime_err_model_to_wells(uptime_model, wells)
    # Correlated per-path persistent well uptime-error shifts (mean-zero across paths)
    delta_u_bias = rng_u.standard_normal((n_sims, n_w)) @ chol_u_err.T
    delta_u_bias = np.clip(delta_u_bias, -3.5, 3.5)
    if n_sims > 1:
        delta_u_bias = delta_u_bias - delta_u_bias.mean(axis=0, keepdims=True)
    delta_u_bias = delta_u_bias * sigma_u_bias_vec[None, :]

    if uptime_method == "moving_block_uptime":
        t_oof = e_panel.shape[0]
        if t_oof < 2:
            e_u_sim = np.zeros((n_sims, t_len, n_w), dtype=np.float64)
        else:
            b_len = max(1, min(int(block_days), t_oof))
            n_blocks = int(np.ceil(t_len / b_len))
            e_u_sim = np.empty((n_sims, t_len, n_w), dtype=np.float64)
            for s in range(n_sims):
                starts = rng_u.integers(0, t_oof, size=n_blocks)
                pos = 0
                for st in starts:
                    take = min(b_len, t_len - pos)
                    idx_b = (np.arange(take) + int(st)) % t_oof
                    e_u_sim[s, pos : pos + take, :] = e_panel[idx_b]
                    pos += take
                    if pos >= t_len:
                        break
        for wi in range(n_w):
            mask = w_idx == wi
            if not mask.any():
                continue
            ti = t_idx[mask]
            u_hat_w = u_hat_all[mask][None, :]
            u_sim[:, ti, wi] = _jensen_center_uptime_clipped(
                u_hat_w,
                e_u_sim[:, ti, wi] + delta_u_bias[:, wi : wi + 1],
                float(u_hat_w.mean()),
            )
    else:
        # "markov_turnaround": per-well 2-state Markov + Beta shrinkage + empirical partial day + field turnaround shock
        p_ta = float(uptime_model.turnaround_prob)
        ta_shock = rng_u.random((n_sims, t_len)) < p_ta
        mean_rho = float(np.mean(list(uptime_model.rho_per_well.values()))) if uptime_model.rho_per_well else 0.7
        for wi, w in enumerate(wells):
            mask = w_idx == wi
            if not mask.any():
                continue
            ti = t_idx[mask]
            u_tgt = u_hat_all[mask]
            cond_u = float(uptime_model.mean_cond_uptime.get(w, 0.95))
            rho_w = float(uptime_model.rho_per_well.get(w, mean_rho))
            p_samples = uptime_model.partial_day_samples.get(w, np.array([1.0], dtype=np.float64))

            # Target active probability accounting for field turnaround shock & partial-day hours
            pi_seq = np.clip(u_tgt / max((1.0 - p_ta) * cond_u, 1e-6), 0.0, 1.0)
            state = rng_u.random(n_sims) < pi_seq[0]
            u_w_sim = np.zeros((n_sims, len(ti)), dtype=np.float64)
            u_mat = rng_u.random((n_sims, len(ti)))
            p_draw_idx = rng_u.integers(0, len(p_samples), size=(n_sims, len(ti)))
            partial_draws = p_samples[p_draw_idx]

            for k, t_pos in enumerate(ti):
                if k > 0:
                    pi_k = pi_seq[k]
                    p11_k = float(np.clip(pi_k + rho_w * (1.0 - pi_k), 0.01, 0.99))
                    p01_k = float(np.clip(pi_k * (1.0 - rho_w), 0.01, 0.99))
                    trans_p = np.where(state, p11_k, p01_k)
                    state = u_mat[:, k] < trans_p
                eff_on = state & (~ta_shock[:, t_pos])
                u_w_sim[:, k] = np.where(eff_on, partial_draws[:, k], 0.0)

            # Generate directly from target-matched Markov chain + Jensen-centered persistent shift
            u_sim[:, ti, wi] = _jensen_center_uptime_clipped(
                u_w_sim,
                delta_u_bias[:, wi : wi + 1],
                float(u_tgt.mean()),
            )

    u_sim = np.clip(u_sim, 0.0, 1.0)

    # 2. Sample correlated active-rate trajectories r_sim >= 0 using existing residual correlation model
    phi_vec, chol_init, chol_innov, z_panel = _align_corr_model_to_wells(corr_model, wells)
    r_sub = chol_init @ chol_init.T
    if rate_method == "gaussian_ar1_bias":
        gam_vec = np.array(
            [corr_model.gamma_per_well.get(w, corr_model.pooled_gamma) for w in wells],
            dtype=np.float64,
        )
    else:
        gam_vec = np.zeros(n_w, dtype=np.float64)

    rng_r = np.random.default_rng(seed + 10007)
    z_sim = np.empty((n_sims, t_len, n_w), dtype=np.float64)
    b_sim: np.ndarray | None = None
    if rate_method == "gaussian_ar1":
        cur = rng_r.standard_normal((n_sims, n_w)) @ chol_init.T
        z_sim[:, 0, :] = cur
        for t in range(1, t_len):
            eps = rng_r.standard_normal((n_sims, n_w)) @ chol_innov.T
            cur = cur * phi_vec + eps
            z_sim[:, t, :] = cur
    elif rate_method == "gaussian_ar1_bias":
        phi_u = np.clip((phi_vec - gam_vec) / np.maximum(1.0 - gam_vec, 0.10), 0.0, 0.95)
        sigma_eta_u = _project_psd_cov(r_sub * (1.0 - np.outer(phi_u, phi_u)), eps=1e-5)
        chol_innov_u = np.linalg.cholesky(sigma_eta_u)
        r_bias = _project_psd_corr(0.5 * r_sub + 0.5 * np.eye(n_w, dtype=np.float64))
        chol_bias = np.linalg.cholesky(r_bias)
        b_sim = np.clip(rng_r.standard_normal((n_sims, n_w)) @ chol_bias.T, -3.5, 3.5)
        cur = rng_r.standard_normal((n_sims, n_w)) @ chol_init.T
        z_sim[:, 0, :] = cur
        for t in range(1, t_len):
            eps = rng_r.standard_normal((n_sims, n_w)) @ chol_innov_u.T
            cur = cur * phi_u + eps
            z_sim[:, t, :] = cur
    else:
        t_oof_r = z_panel.shape[0]
        if t_oof_r < 2:
            z_sim[:] = rng_r.standard_normal((n_sims, t_len, n_w)) @ chol_init.T
        else:
            b_len = max(1, min(int(block_days), t_oof_r))
            n_blocks = int(np.ceil(t_len / b_len))
            for s in range(n_sims):
                starts = rng_r.integers(0, t_oof_r, size=n_blocks)
                pos = 0
                for st in starts:
                    take = min(b_len, t_len - pos)
                    idx_b = (np.arange(take) + int(st)) % t_oof_r
                    z_sim[s, pos : pos + take, :] = z_panel[idx_b]
                    pos += take
                    if pos >= t_len:
                        break
    z_sim = np.clip(z_sim, -4.0, 4.0)

    mid_log, sig_lo, sig_hi = _extract_calendar_rate_scales(df, oof_rate_df)

    # 3. Couple V_sim = u_sim * r_sim (kSm3/day)
    well_totals = np.zeros((n_sims, n_w), dtype=np.float64)
    field_daily_sim = np.zeros((n_sims, t_len), dtype=np.float64)
    v_min_seen = float("inf")
    for wi in range(n_w):
        mask = w_idx == wi
        if not mask.any():
            continue
        ti = t_idx[mask]
        ml = mid_log[mask][None, :]
        sl_1d, sh_1d = _cap_mc_log_scales(sig_lo[mask], sig_hi[mask], scale_factor=1.0)
        sl = sl_1d[None, :]
        sh = sh_1d[None, :]
        zw = z_sim[:, ti, wi]

        if rate_method == "gaussian_ar1":
            sigma = np.where(zw >= 0.0, sh, sl)
            shift = _clipped_split_lognormal_log_shift(sl_1d, sh_1d)[None, :]
            log_r = np.clip(ml - shift + sigma * zw, ml + MC_LOG_CLIP_LO, ml + MC_LOG_CLIP_HI)
        elif rate_method == "gaussian_ar1_bias" and b_sim is not None:
            su = float(np.sqrt(max(1.0 - gam_vec[wi], 0.0)))
            sb = float(np.sqrt(max(gam_vec[wi], 0.0)))
            bw = b_sim[:, wi : wi + 1]
            sig_u = np.where(zw >= 0.0, su * sh, su * sl)
            sig_b = np.where(bw >= 0.0, sb * sh, sb * sl)
            shift_u = _clipped_split_lognormal_log_shift(su * sl_1d, su * sh_1d)[None, :]
            log_r = np.clip(ml - shift_u + (sig_u * zw + sig_b * bw), ml + MC_LOG_CLIP_LO, ml + MC_LOG_CLIP_HI)
        else:
            sigma = np.where(zw >= 0.0, sh, sl)
            if z_panel.shape[0] >= 2:
                shift_emp = _clipped_empirical_log_shift(z_panel[:, wi], sl_1d, sh_1d)[None, :]
            else:
                shift_emp = _clipped_split_lognormal_log_shift(sl_1d, sh_1d)[None, :]
            log_r = np.clip(ml - shift_emp + sigma * zw, ml + MC_LOG_CLIP_LO, ml + MC_LOG_CLIP_HI)

        r_sim = np.clip(np.exp(log_r), 0.0, None)
        v_ksm3 = (u_sim[:, ti, wi] * r_sim) / 1e3
        v_min_seen = min(v_min_seen, float(np.min(v_ksm3)))
        well_totals[:, wi] = v_ksm3.sum(axis=1)
        np.add.at(field_daily_sim, (slice(None), ti), v_ksm3)

    assert np.all((u_sim >= 0.0) & (u_sim <= 1.0)), "u_sim violated [0, 1] bound!"
    assert v_min_seen >= 0.0, f"V_sim became negative: {v_min_seen}"

    field_totals = field_daily_sim.sum(axis=1)
    cum_field_sim = np.cumsum(field_daily_sim, axis=1)
    cum_p90_mc = np.quantile(cum_field_sim, 0.10, axis=0)
    cum_p50_mc = np.quantile(cum_field_sim, 0.50, axis=0)
    cum_p10_mc = np.quantile(cum_field_sim, 0.90, axis=0)

    daily_act = np.zeros(t_len, dtype=np.float64)
    daily_det = np.zeros(t_len, dtype=np.float64)
    det_vals = u_hat_all * np.clip(df["stage2_oil_24h_hat"].to_numpy(dtype=np.float64), 0.0, None)
    act_vals = np.clip(df["booked_oil_actual"].to_numpy(dtype=np.float64), 0.0, None)
    np.add.at(daily_act, t_idx, act_vals / 1e3)
    np.add.at(daily_det, t_idx, det_vals / 1e3)

    order = df.groupby("well")["booked_oil_actual"].sum().sort_values(ascending=False).index.tolist()
    rows = []
    for w in order:
        g = df[df["well"] == w]
        wi = w_to_i[str(w)]
        reg = str(g["regime"].iloc[0]) if "regime" in g.columns else "Continuous"
        act_k = float(g["booked_oil_actual"].sum() / 1e3)
        det_k = float(
            (
                np.clip(g[u_col_name].to_numpy(dtype=np.float64), 0.0, 1.0)
                * np.clip(g["stage2_oil_24h_hat"].to_numpy(dtype=np.float64), 0.0, None)
            ).sum()
            / 1e3
        )
        draws = well_totals[:, wi]
        p90_mc = float(np.quantile(draws, 0.10))
        p50_mc = float(np.quantile(draws, 0.50))
        p10_mc = float(np.quantile(draws, 0.90))
        rows.append(
            {
                "Well": str(w),
                "Regime": reg,
                "Calendar Days": int(len(g)),
                "Actual Booked (kSm3)": act_k,
                "Actual Booked (kbbl)": act_k * sm3_to_bbl,
                "Deterministic 2-Stage (kSm3)": det_k,
                "MC P90 (kSm3)": p90_mc,
                "MC P50 (kSm3)": p50_mc,
                "MC P10 (kSm3)": p10_mc,
                "MC_Width (kSm3)": p10_mc - p90_mc,
                "P50 Drift (%)": (p50_mc - det_k) / max(det_k, 1e-9) * 100.0,
                "In Band?": bool(p90_mc <= act_k <= p10_mc),
                "Uptime Method": uptime_method,
                "Rate Method": rate_method,
            }
        )

    tot_act = float(daily_act.sum())
    tot_det = float(daily_det.sum())
    tot_p90 = float(np.quantile(field_totals, 0.10))
    tot_p50 = float(np.quantile(field_totals, 0.50))
    tot_p10 = float(np.quantile(field_totals, 0.90))
    tot_row = {
        "Well": f"FIELD TOTAL ({len(order)} wells)",
        "Regime": "All",
        "Calendar Days": int(len(df)),
        "Actual Booked (kSm3)": tot_act,
        "Actual Booked (kbbl)": tot_act * sm3_to_bbl,
        "Deterministic 2-Stage (kSm3)": tot_det,
        "MC P90 (kSm3)": tot_p90,
        "MC P50 (kSm3)": tot_p50,
        "MC P10 (kSm3)": tot_p10,
        "MC_Width (kSm3)": tot_p10 - tot_p90,
        "P50 Drift (%)": (tot_p50 - tot_det) / max(tot_det, 1e-9) * 100.0,
        "In Band?": bool(tot_p90 <= tot_act <= tot_p10),
        "Uptime Method": uptime_method,
        "Rate Method": rate_method,
    }
    summary_df = pd.concat([pd.DataFrame(rows), pd.DataFrame([tot_row])], ignore_index=True)

    sim_bundle: dict[str, Any] = {
        "dates": cal_dates,
        "cum_actual": np.cumsum(daily_act),
        "cum_det": np.cumsum(daily_det),
        "cum_p90_mc": cum_p90_mc,
        "cum_p50_mc": cum_p50_mc,
        "cum_p10_mc": cum_p10_mc,
        "final_portfolio_draws": field_totals,
        "actual_total_ksm3": tot_act,
        "det_total_ksm3": tot_det,
        "p90_mc_total_ksm3": tot_p90,
        "p50_mc_total_ksm3": tot_p50,
        "p10_mc_total_ksm3": tot_p10,
        "u_sim_min": float(np.min(u_sim)),
        "u_sim_max": float(np.max(u_sim)),
        "v_sim_min": float(v_min_seen),
        "uptime_method": uptime_method,
        "rate_method": rate_method,
        "uptime_model": uptime_model,
        "corr_model": corr_model,
    }
    return summary_df, sim_bundle


def select_calendar_mc_method(val_df: pd.DataFrame, default_method: str = "moving_block_uptime") -> str:
    """Select calendar-day MC uptime method strictly from pre-cutoff OOF rolling validation.

    Prefers methods with mean(|Mean P50 Drift (%)|) <= 2.5%, then minimizes
    (mean(|MC Cov 80 (%) - 80%|), mean(MC Winkler (kSm3))).
    """
    if val_df is None or len(val_df) == 0 or "Uptime Method" not in val_df.columns:
        return default_method
    scores: dict[str, tuple[int, float, float]] = {}
    for meth, g in val_df.groupby("Uptime Method"):
        drift_ok = 0
        if "Mean P50 Drift (%)" in g.columns:
            mean_abs_drift = float(np.mean(np.abs(g["Mean P50 Drift (%)"].to_numpy(dtype=np.float64))))
            drift_ok = 0 if (np.isfinite(mean_abs_drift) and mean_abs_drift <= 2.5) else 1
        cov_err = float(np.mean(np.abs(g["MC Cov 80 (%)"].to_numpy(dtype=np.float64) - 80.0)))
        winkler = float(np.mean(g["MC Winkler (kSm3)"].to_numpy(dtype=np.float64)))
        scores[str(meth)] = (
            drift_ok,
            cov_err if np.isfinite(cov_err) else float("inf"),
            winkler if np.isfinite(winkler) else float("inf"),
        )
    if not scores or all(not np.isfinite(v[1]) and not np.isfinite(v[2]) for v in scores.values()):
        return default_method
    return min(scores, key=lambda k: scores[k])


def validate_calendar_mc_calibration(
    cal_oof_df: pd.DataFrame,
    oof_rate_df: pd.DataFrame | None = None,
    window_days: Sequence[int] = (30, 90),
    step_days: int = 7,
    n_sims: int = 500,
    seed: int = 42,
    uptime_methods: Sequence[str] = ("markov_turnaround", "moving_block_uptime"),
    rate_method: str = "gaussian_ar1_bias",
    block_days: int = 14,
    alpha: float = 0.20,
    causal_only: bool = True,
    uptime_history_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, str]:
    """Validate coupled calendar-day MC calibration strictly causally on pre-cutoff rolling windows.

    When ``uptime_history_df`` is provided (e.g. full 2008..cutoff uptime history), uptime
    models are fitted on ``uptime_history_df[target_date < window_start]`` instead of only
    the shorter ``cal_oof_df`` rate-OOF span.

    Returns ``(val_df, selected_uptime_method)``.
    """
    df = cal_oof_df.copy()
    df["target_date"] = pd.to_datetime(df["target_date"])
    up_hist = uptime_history_df.copy() if uptime_history_df is not None else df.copy()
    up_hist["target_date"] = pd.to_datetime(up_hist["target_date"])
    rate_src = oof_rate_df.copy() if oof_rate_df is not None else df.copy()
    rate_src["target_date"] = pd.to_datetime(rate_src["target_date"])
    if "oil_actual" not in rate_src.columns and "booked_oil_actual" in rate_src.columns:
        rate_src["oil_actual"] = rate_src["booked_oil_actual"]
    if "oil_P50_mid" not in rate_src.columns and "stage2_oil_24h_hat" in rate_src.columns:
        rate_src["oil_P50_mid"] = rate_src["stage2_oil_24h_hat"]
    if "oil_P90_low" not in rate_src.columns and "oil_P50_mid" in rate_src.columns:
        rate_src["oil_P90_low"] = rate_src["oil_P50_mid"] * 0.85
        rate_src["oil_P10_high"] = rate_src["oil_P50_mid"] * 1.15

    d_min = df["target_date"].min()
    d_max = df["target_date"].max()
    rows = []
    for u_method in uptime_methods:
        for w_days in window_days:
            w_end_max = d_max - pd.Timedelta(days=int(w_days) - 1)
            if w_end_max < d_min:
                continue
            starts = pd.date_range(d_min, w_end_max, freq=f"{int(step_days)}D")
            mc_covs, mc_widths, mc_wks, mc_drifts = [], [], [], []
            for wi, st in enumerate(starts):
                en = st + pd.Timedelta(days=int(w_days) - 1)
                win_df = df.loc[(df["target_date"] >= st) & (df["target_date"] <= en)]
                if len(win_df) < 15:
                    continue
                if causal_only:
                    fit_up = up_hist.loc[up_hist["target_date"] < st]
                    fit_rt = rate_src.loc[rate_src["target_date"] < st]
                    if (
                        len(fit_up) < 40
                        or int(fit_up["target_date"].nunique()) < 30
                        or len(fit_rt) < 40
                        or int(fit_rt["target_date"].nunique()) < 30
                    ):
                        continue
                    assert fit_up["target_date"].max() < st
                    assert fit_rt["target_date"].max() < st
                else:
                    fit_up = up_hist.loc[(up_hist["target_date"] < st) | (up_hist["target_date"] > en)]
                    fit_rt = rate_src.loc[(rate_src["target_date"] < st) | (rate_src["target_date"] > en)]
                    if (
                        len(fit_up) < 40
                        or int(fit_up["target_date"].nunique()) < 30
                        or len(fit_rt) < 40
                        or int(fit_rt["target_date"].nunique()) < 30
                    ):
                        continue

                um = fit_uptime_stochastic_model(
                    fit_up,
                    cutoff_date=st.strftime("%Y-%m-%d") if causal_only else None,
                    block_days=block_days,
                )
                cm = fit_residual_correlation_model(
                    fit_rt,
                    cutoff_date=st.strftime("%Y-%m-%d") if causal_only else None,
                    block_days=block_days,
                    seed=seed + wi,
                )
                sum_df, _ = simulate_coupled_calendar_oil(
                    win_df,
                    fit_rt,
                    fit_up,
                    n_sims=n_sims,
                    seed=seed + wi,
                    uptime_method=u_method,
                    rate_method=rate_method,
                    block_days=block_days,
                    uptime_model=um,
                    corr_model=cm,
                    allow_in_sample_validation=not causal_only,
                )
                tot = sum_df.iloc[-1]
                act = float(tot["Actual Booked (kSm3)"])
                p90 = float(tot["MC P90 (kSm3)"])
                p10 = float(tot["MC P10 (kSm3)"])
                mc_covs.append(1.0 if p90 <= act <= p10 else 0.0)
                mc_widths.append(p10 - p90)
                mc_drifts.append(float(tot["P50 Drift (%)"]))
                below = max(p90 - act, 0.0)
                above = max(act - p10, 0.0)
                mc_wks.append((p10 - p90) + (2.0 / alpha) * (below + above))

            if not mc_covs:
                continue
            rows.append(
                {
                    "Uptime Method": u_method,
                    "Rate Method": rate_method,
                    "Window (days)": int(w_days),
                    "N Windows": int(len(mc_covs)),
                    "MC Cov 80 (%)": float(np.mean(mc_covs) * 100.0),
                    "MC Mean Width (kSm3)": float(np.mean(mc_widths)),
                    "MC Winkler (kSm3)": float(np.mean(mc_wks)),
                    "Mean P50 Drift (%)": float(np.mean(mc_drifts)),
                    "Target Cov (%)": (1.0 - alpha) * 100.0,
                }
            )
    val_df = pd.DataFrame(rows)
    selected = select_calendar_mc_method(val_df)
    return val_df, selected


def evaluate_blind_rolling_calendar_mc(
    cal_pred_df: pd.DataFrame,
    oof_rate_df: pd.DataFrame,
    oof_uptime_df: pd.DataFrame,
    window_days: Sequence[int] = (30, 90),
    step_days: int = 7,
    n_sims: int = 500,
    seed: int = 42,
    uptime_methods: Sequence[str] = ("markov_turnaround", "moving_block_uptime"),
    rate_method: str = "gaussian_ar1_bias",
    block_days: int = 14,
    alpha: float = 0.20,
) -> pd.DataFrame:
    """Evaluate pre-cutoff-fitted coupled calendar-day MC on blind-test rolling windows."""
    te_df = cal_pred_df.copy()
    te_df["target_date"] = pd.to_datetime(te_df["target_date"])
    oof_up_dates = pd.to_datetime(oof_uptime_df["target_date"])
    oof_rt_dates = pd.to_datetime(oof_rate_df["target_date"])
    if oof_up_dates.max() >= te_df["target_date"].min():
        raise ValueError(
            f"Post-cutoff uptime leakage detected: oof_uptime_df max target_date ({oof_up_dates.max()}) "
            f">= blind-test min target_date ({te_df['target_date'].min()})."
        )
    if oof_rt_dates.max() >= te_df["target_date"].min():
        raise ValueError(
            f"Post-cutoff rate residual leakage detected: oof_rate_df max target_date ({oof_rt_dates.max()}) "
            f">= blind-test min target_date ({te_df['target_date'].min()})."
        )

    cutoff_str = te_df["target_date"].min().strftime("%Y-%m-%d")
    um = fit_uptime_stochastic_model(oof_uptime_df, cutoff_date=cutoff_str, block_days=block_days)
    cm = fit_residual_correlation_model(oof_rate_df, cutoff_date=cutoff_str, block_days=block_days, seed=seed)

    d_min = te_df["target_date"].min()
    d_max = te_df["target_date"].max()
    rows = []
    for u_method in uptime_methods:
        for w_days in window_days:
            w_end_max = d_max - pd.Timedelta(days=int(w_days) - 1)
            if w_end_max < d_min:
                continue
            starts = pd.date_range(d_min, w_end_max, freq=f"{int(step_days)}D")
            mc_covs, mc_widths, mc_wks, mc_drifts = [], [], [], []
            for wi, st in enumerate(starts):
                en = st + pd.Timedelta(days=int(w_days) - 1)
                win_df = te_df.loc[(te_df["target_date"] >= st) & (te_df["target_date"] <= en)]
                if len(win_df) < 15:
                    continue
                sum_df, _ = simulate_coupled_calendar_oil(
                    win_df,
                    oof_rate_df,
                    oof_uptime_df,
                    n_sims=n_sims,
                    seed=seed + wi,
                    uptime_method=u_method,
                    rate_method=rate_method,
                    block_days=block_days,
                    uptime_model=um,
                    corr_model=cm,
                )
                tot = sum_df.iloc[-1]
                act = float(tot["Actual Booked (kSm3)"])
                p90 = float(tot["MC P90 (kSm3)"])
                p10 = float(tot["MC P10 (kSm3)"])
                mc_covs.append(1.0 if p90 <= act <= p10 else 0.0)
                mc_widths.append(p10 - p90)
                mc_drifts.append(float(tot["P50 Drift (%)"]))
                below = max(p90 - act, 0.0)
                above = max(act - p10, 0.0)
                mc_wks.append((p10 - p90) + (2.0 / alpha) * (below + above))

            if not mc_covs:
                continue
            rows.append(
                {
                    "Uptime Method": u_method,
                    "Rate Method": rate_method,
                    "Window (days)": int(w_days),
                    "N Windows": int(len(mc_covs)),
                    "MC Cov 80 (%)": float(np.mean(mc_covs) * 100.0),
                    "MC Mean Width (kSm3)": float(np.mean(mc_widths)),
                    "MC Winkler (kSm3)": float(np.mean(mc_wks)),
                    "Mean P50 Drift (%)": float(np.mean(mc_drifts)),
                    "Target Cov (%)": (1.0 - alpha) * 100.0,
                }
            )
    return pd.DataFrame(rows)
