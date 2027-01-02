"""Egg Model Mode 2 rolling causal benchmark (H=30d & H=90d) with CQR+ACI and Portfolio MC.

Imports Mode 1 helpers strictly one-way from ``volve.egg_mode1`` and Egg constants/scoring
from ``volve.egg_decks`` and ``volve.egg_eval``.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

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
from volve.egg_decks import (
    EGG_PRODUCERS,
    EGG_STEP_DAYS,
    EGG_TCUT_DAYS,
    _as_dt64_ns,
)
from volve.egg_eval import (
    compute_egg_scoreboard,
    verify_egg_obs_conservation,
)
from volve.egg_mode1 import (
    _fit_predict_arps_dca,
    _fit_predict_crmp_koval_rolling_origin,
)
from volve.models import (
    SingleTargetQuantileGRU,
    SingleTargetQuantileTCN,
    _deterministic_torch_algorithms,
    fit_convex_blend_weights,
    pinball_loss,
    stack_quantile_predictions,
)

_EGG_ML_CANDIDATES = (
    ("Q-HistGBR", "o_gbr", "w_gbr"),
    ("Q-GRU", "o_gru", "w_gru"),
    ("Q-TCN", "o_tcn", "w_tcn"),
)
_STACK_CANDIDATES = ("Last-Median", "Rolling-DCA", *(name for name, _, _ in _EGG_ML_CANDIDATES))
_STACK_NAME = "Ensemble (CV-Stack)"
_CQR_COLUMNS = {
    "date": "target_date",
    "oil_P90": "oil_P90_low",
    "oil_P50": "oil_P50_mid",
    "oil_P10": "oil_P10_high",
    "wc_P90": "wc_P90_low",
    "wc_P50": "wc_P50_mid",
    "wc_P10": "wc_P10_high",
}


def _build_rolling_features(
    obs_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    horizon_steps: int,
    lookback_steps: int = 12,
    wells: Sequence[str] = EGG_PRODUCERS,
) -> pd.DataFrame:
    """Build strictly causal step-level features and ``H``-step targets from observed panels only."""
    inj_pos = inj_df.loc[inj_df["days"] > 0.0]
    inj_wide = (
        inj_pos.pivot_table(index="days", columns="well", values="winj_rate_sm3d", aggfunc="mean")
        .fillna(0.0)
        .sort_index()
    )
    inj_total = inj_wide.sum(axis=1)
    inj_roll3 = inj_total.rolling(3, min_periods=1).mean()
    inj_roll6 = inj_total.rolling(6, min_periods=1).mean()

    rows: list[dict[str, Any]] = []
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
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly causal 3D sequences ``(N, seq_len, 5)`` and static ``(N, W + 4)``."""
    inj_pos = inj_df.loc[inj_df["days"] > 0.0]
    inj_total = (
        inj_pos.pivot_table(index="days", columns="well", values="winj_rate_sm3d", aggfunc="mean")
        .fillna(0.0)
        .sum(axis=1)
        .sort_index()
    )
    n_wells = len(wells)
    well_to_oh = {w: i for i, w in enumerate(wells)}
    per_well_mat: dict[str, np.ndarray] = {}
    per_well_idx: dict[str, dict[float, int]] = {}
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
        x_stat[r_i, n_wells] = mat[end_i, 0]
        x_stat[r_i, n_wells + 1] = mat[end_i, 1]
        x_stat[r_i, n_wells + 2] = float(np.mean(mat[s0 : end_i + 1, 2]))
        x_stat[r_i, n_wells + 3] = float(np.mean(mat[s0 : end_i + 1, 3]))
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
    wc_residual_bound: float | None = None,
) -> np.ndarray:
    """Deterministic torch quantile trainer with chronological val split, early stopping, and grad clipping."""
    import torch
    import torch.nn as nn

    is_conv = model_cls is SingleTargetQuantileTCN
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

    kwargs: dict[str, Any] = {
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

    qs = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float32, device=device)

    n_tr = int(xs_tr.shape[0])
    bs = max(2, int(batch_size))
    gen = torch.Generator(device=device).manual_seed(int(seed))
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    bad_epochs = 0

    cudnn_deterministic = torch.backends.cudnn.deterministic
    try:
        seed_everything(int(seed), deterministic=not is_conv or torch.are_deterministic_algorithms_enabled())
        model = model_cls(**kwargs).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=4, factor=0.5)
        for _ in range(max(int(max_epochs), 1)):
            model.train()
            perm = torch.randperm(n_tr, generator=gen, device=device)
            for start in range(0, n_tr, bs):
                idx = perm[start : start + bs]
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
        torch.backends.cudnn.deterministic = cudnn_deterministic
    return out


def _enforce_non_crossing(pred: pd.DataFrame) -> pd.DataFrame:
    out = pred.copy()
    oil_q = np.sort(
        np.maximum(out[["oil_P90", "oil_P50", "oil_P10"]].to_numpy(dtype=np.float64), 0.0),
        axis=-1,
    )
    wc_q = np.sort(
        np.clip(out[["wc_P90", "wc_P50", "wc_P10"]].to_numpy(dtype=np.float64), 0.0, 1.0),
        axis=-1,
    )
    out["oil_P90"], out["oil_P50"], out["oil_P10"] = oil_q[:, 0], oil_q[:, 1], oil_q[:, 2]
    out["wc_P90"], out["wc_P50"], out["wc_P10"] = wc_q[:, 0], wc_q[:, 1], wc_q[:, 2]
    return out


def _portfolio_mc_bands(
    pred_cal: pd.DataFrame,
    oof_df: pd.DataFrame | None = None,
    n_paths: int = 2000,
    seed: int = 2026,
    shrinkage: float = 0.15,
) -> dict[str, float]:
    """Correlated temporal AR(1) + cross-well VAR(1) Portfolio MC cumulative oil bands (kSm3)."""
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

        raw_phis: list[float | None] = []
        n_pairs: list[int] = []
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
) -> dict[str, Any]:
    """Fit HistGBR, GRU, and TCN on ``tr_df`` and return candidate and fixed-blend quantiles."""
    X_tr_raw = tr_df[list(feat_cols)].to_numpy(dtype=np.float64)
    X_va_raw = va_df[list(feat_cols)].to_numpy(dtype=np.float64)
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

    o_gbr_q = np.sort(o_gbr_q, axis=-1)
    wc_gbr_q = np.sort(wc_gbr_q, axis=-1)
    o_gru = np.sort(o_gru, axis=-1)
    w_gru = np.sort(w_gru, axis=-1)
    o_tcn = np.sort(o_tcn, axis=-1)
    w_tcn = np.sort(w_tcn, axis=-1)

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


def _macro_well_oil_wc(df: pd.DataFrame, oil_pred: np.ndarray, wc_pred: np.ndarray) -> tuple[float, float]:
    tmp = pd.DataFrame(
        {
            "well": df["well"].to_numpy(),
            "y_oil": df["y_oil"].to_numpy(dtype=np.float64),
            "p_oil": np.maximum(np.asarray(oil_pred, dtype=np.float64), 0.0),
            "y_wc": df["y_wc"].to_numpy(dtype=np.float64),
            "p_wc": np.clip(np.asarray(wc_pred, dtype=np.float64), 0.0, 1.0),
        }
    )
    wapes: list[float] = []
    wc_maes: list[float] = []
    for _w, gw in tmp.groupby("well", sort=True):
        yo = gw["y_oil"].to_numpy(dtype=np.float64)
        po = gw["p_oil"].to_numpy(dtype=np.float64)
        yw = gw["y_wc"].to_numpy(dtype=np.float64)
        pw = gw["p_wc"].to_numpy(dtype=np.float64)
        wapes.append(100.0 * float(np.sum(np.abs(po - yo)) / max(float(np.sum(np.abs(yo))), 1e-9)))
        wc_maes.append(100.0 * float(np.mean(np.abs(pw - yw))))
    return float(np.mean(wapes)), float(np.mean(wc_maes))


def _resolve_opm_lead_days(panel: pd.DataFrame) -> np.ndarray | None:
    if "lead_days" in panel.columns:
        return pd.to_numeric(panel["lead_days"], errors="coerce").to_numpy(dtype=np.float64)
    if "origin_days" in panel.columns and "days" in panel.columns:
        return pd.to_numeric(panel["days"], errors="coerce").to_numpy(dtype=np.float64) - pd.to_numeric(
            panel["origin_days"], errors="coerce"
        ).to_numpy(dtype=np.float64)
    return None


def _predict_egg_rolling_dca(
    obs_df: pd.DataFrame, rows: pd.DataFrame, wells: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    keys = ["well", "origin_days", "days"]
    parts = []
    for origin, group in rows.groupby("origin_days", sort=True):
        targets = np.sort(group["days"].unique().astype(np.float64))
        pred = _fit_predict_arps_dca(obs_df, float(origin), targets, wells=wells)
        pred["origin_days"] = float(origin)
        parts.append(pred[keys + ["oil_P50", "wc_P50"]])
    if not parts:
        return rows["f_oil_med3"].to_numpy(dtype=np.float64), rows["f_wc_med3"].to_numpy(dtype=np.float64)
    aligned = rows[keys + ["f_oil_med3", "f_wc_med3"]].merge(
        pd.concat(parts, ignore_index=True), on=keys, how="left", validate="many_to_one"
    )
    oil = aligned["oil_P50"].fillna(aligned["f_oil_med3"]).to_numpy(dtype=np.float64)
    wc = aligned["wc_P50"].fillna(aligned["f_wc_med3"]).to_numpy(dtype=np.float64)
    return oil, wc


def _egg_stack_candidates(
    rows: pd.DataFrame, dca_oil: np.ndarray, dca_wc: np.ndarray, fitted: dict[str, Any]
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    oil = [rows["f_oil_med3"].to_numpy(dtype=np.float64), dca_oil]
    wc = [rows["f_wc_med3"].to_numpy(dtype=np.float64), dca_wc]
    for _, o_key, w_key in _EGG_ML_CANDIDATES:
        oil.append(np.maximum(fitted[o_key], 0.0))
        wc.append(np.clip(fitted[w_key], 0.0, 1.0))
    return oil, wc


def _fit_egg_stack_weights(
    history: list[tuple[pd.DataFrame, list[np.ndarray], list[np.ndarray]]],
    before: pd.Timestamp,
    step_days: float,
) -> tuple[np.ndarray, np.ndarray]:
    meta = (
        pd.concat([rows for rows, _, _ in history], ignore_index=True)
        if history
        else pd.DataFrame(columns=["well", "date", "y_oil", "y_wc"])
    )
    weights = []
    for target, parts in (("oil", [oil for _, oil, _ in history]), ("wc", [wc for _, _, wc in history])):
        candidates = (
            [np.concatenate(arrays) for arrays in zip(*parts, strict=True)]
            if parts
            else [np.empty(0) for _ in _STACK_CANDIDATES]
        )
        weights.append(
            fit_convex_blend_weights(
                candidates,
                meta[f"y_{target}"],
                meta["well"],
                target=target,
                candidate_names=_STACK_CANDIDATES,
                step_days=step_days,
                oof_dates=meta["date"],
                cutoff_date=before,
            )["weights"]
        )
    return weights[0], weights[1]


def _calibrate_egg_ensemble(pred: pd.DataFrame, warmup: pd.DataFrame | None, horizon_days: int) -> pd.DataFrame:
    cal = apply_causal_cqr_aci(
        pred.rename(columns=_CQR_COLUMNS),
        horizon_days=horizon_days,
        alpha=0.20,
        min_hist=6,
        max_hist=60,
        use_aci=True,
        warmup_df=warmup,
    )
    return _enforce_non_crossing(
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
    opm_rolling_90d_panel: pd.DataFrame | None = None,
    opm_quarterly_open_loop_panel: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run Mode 2 rolling causal benchmark at ``H=30d`` and ``H=90d`` with CQR+ACI warmup."""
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
    all_scoreboard_rows: list[dict[str, Any]] = []
    all_per_well: list[pd.DataFrame] = []
    cv_rows: list[dict[str, Any]] = []
    mc_summary: dict[str, dict[str, float]] = {}
    predictions_by_h: dict[int, dict[str, pd.DataFrame]] = {}
    stack_weights: dict[int, dict[str, Any]] = {}
    h90_exact_parity_rows: list[dict[str, Any]] = []
    obs_blind_total = obs_df.loc[(obs_df["days"] > float(t_cut_days)) & (obs_df["well"].isin(wells))].copy()
    expected_obs_ksm3 = (
        float(
            np.sum(
                obs_blind_total["oil_rate_sm3d"].to_numpy(dtype=np.float64)
                * obs_blind_total["dt_days"].to_numpy(dtype=np.float64)
            )
        )
        / 1000.0
    )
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
        pre_mask = ds["days"] <= float(t_cut_days)
        blind_mask = ds["days"] > float(t_cut_days)
        tr_full = ds.loc[pre_mask].copy().reset_index(drop=True)
        te_df = ds.loc[blind_mask].copy().reset_index(drop=True)
        if tr_full.empty or te_df.empty:
            raise ValueError(f"Insufficient rows for H={h_days}d rolling benchmark.")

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
        oof_parts: list[pd.DataFrame] = []
        oof_stack_parts: list[pd.DataFrame] = []
        stack_history: list[tuple[pd.DataFrame, list[np.ndarray], list[np.ndarray]]] = []
        blind_start_date = te_df["date"].min()

        for fi, tr_end, va_end in fold_specs:
            if tr_end >= va_end:
                continue
            f_tr = tr_full.loc[tr_full["days"] <= tr_end].copy().reset_index(drop=True)
            f_va = tr_full.loc[(tr_full["days"] > tr_end) & (tr_full["days"] <= va_end)].copy().reset_index(drop=True)
            if f_tr.empty or f_va.empty:
                continue

            with _deterministic_torch_algorithms():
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
            dca_o, dca_wc = _predict_egg_rolling_dca(obs_df, f_va, wells)
            oil, wc = _egg_stack_candidates(f_va, dca_o, dca_wc, f_res)
            oil_weights, wc_weights = _fit_egg_stack_weights(stack_history, f_va["date"].min(), float(step_days))
            stacked = stack_quantile_predictions(oil, wc, oil_weights, wc_weights, candidate_names=_STACK_CANDIDATES)
            models = (*_EGG_ML_CANDIDATES, ("Ensemble (raw)", "o_ens", "w_ens"))
            medians = (
                ("Last-30d Median", oil[0], wc[0]),
                *((name, f_res[o][:, 1], f_res[w][:, 1]) for name, o, w in models),
                (_STACK_NAME, stacked[:, 0, 1], stacked[:, 1, 1]),
            )
            for m_name, oil_p50, wc_p50 in medians:
                mw, mwc = _macro_well_oil_wc(f_va, oil_p50, wc_p50)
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

            oof_parts.append(_make_pred_frame(f_va, f_res["o_ens"], f_res["w_ens"]).rename(columns=_CQR_COLUMNS))
            oof_stack_parts.append(_make_pred_frame(f_va, stacked[:, 0], stacked[:, 1]).rename(columns=_CQR_COLUMNS))
            stack_history.append((f_va[["well", "date", "y_oil", "y_wc"]], oil, wc))

        def concat_oof(parts: list[pd.DataFrame]) -> pd.DataFrame | None:
            if not parts:
                return None
            return (
                pd.concat(parts, ignore_index=True)
                .drop_duplicates(subset=["well", "days"], keep="last")
                .sort_values(["well", "target_date"])
                .reset_index(drop=True)
            )

        oof_ens_df = concat_oof(oof_parts)
        oof_stack_df = concat_oof(oof_stack_parts)
        t0 = time.perf_counter()
        oil_weights, wc_weights = _fit_egg_stack_weights(stack_history, blind_start_date, float(step_days))
        rt_stack_fit = time.perf_counter() - t0
        stack_weights[int(h_days)] = {
            "candidate_names": _STACK_CANDIDATES,
            "oil_weights": oil_weights.tolist(),
            "wc_weights": wc_weights.tolist(),
        }
        h_preds: dict[str, pd.DataFrame] = {}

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

        t0 = time.perf_counter()
        dca_o, dca_wc = _predict_egg_rolling_dca(obs_df, te_df, wells)
        p_dca = _make_pred_frame(
            te_df,
            np.column_stack([dca_o * 0.9, dca_o, dca_o * 1.1]),
            np.column_stack([dca_wc - 0.05, dca_wc, dca_wc + 0.05]),
        )
        h_preds["Rolling DCA"] = p_dca
        rt_dca = time.perf_counter() - t0

        t0 = time.perf_counter()
        crmp_roll = _fit_predict_crmp_koval_rolling_origin(obs_df, inj_df, float(t_cut_days), te_df, wells=wells)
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

        p_ens_cal = _calibrate_egg_ensemble(p_ens_raw, oof_ens_df, int(h_days))
        h_preds["Ensemble (50/25/25) CQR+ACI"] = p_ens_cal
        mc_summary[f"H={int(h_days)}d"] = _portfolio_mc_bands(
            p_ens_cal,
            oof_df=oof_ens_df,
            n_paths=n_mc_paths,
            seed=int(seeds[0]) + int(h_days),
        )

        t0 = time.perf_counter()
        oil, wc = _egg_stack_candidates(te_df, dca_o, dca_wc, fit_res)
        stacked = stack_quantile_predictions(oil, wc, oil_weights, wc_weights, candidate_names=_STACK_CANDIDATES)
        p_stack = _make_pred_frame(te_df, stacked[:, 0], stacked[:, 1])
        rt_stack_infer = time.perf_counter() - t0
        stack_label = f"{_STACK_NAME} CQR+ACI"
        h_preds[stack_label] = _calibrate_egg_ensemble(p_stack, oof_stack_df, int(h_days))

        exact_h90_opm: pd.DataFrame | None = None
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
                    h_preds[mixed_label] = rp

        runtimes = {
            "Last-30d Median": rt_med,
            "Rolling DCA": rt_dca,
            "Rolling CRMP+Koval": rt_crmp,
            "Q-HistGBR": rt_gbr,
            "Q-GRU": rt_nn * 0.5,
            "Q-TCN": rt_nn * 0.5,
            "Ensemble (50/25/25) CQR+ACI": rt_gbr + rt_nn,
            stack_label: rt_med + rt_dca + rt_gbr + rt_nn + rt_stack_fit + rt_stack_infer,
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
            if name == stack_label:
                candidates = "/".join(_STACK_CANDIDATES)
                for target, weights in (("oil", oil_weights), ("wc", wc_weights)):
                    row[f"{target}_blend_weights"] = candidates + "=" + "/".join(f"{w:.12g}" for w in weights)
            all_scoreboard_rows.append(row)
            pw["horizon_days"] = int(h_days)
            pw["model"] = name
            all_per_well.append(pw)

        if int(h_days) == 90 and exact_h90_opm is not None and not exact_h90_opm.empty:
            ex_opm = exact_h90_opm.loc[
                (exact_h90_opm["days"] > float(t_cut_days)) & (exact_h90_opm["well"].isin(wells))
            ].copy()
            if not ex_opm.empty:
                ex_keys = ex_opm[["well", "days"]].drop_duplicates().copy()
                obs_pre_only = obs_df.loc[(obs_df["days"] <= float(t_cut_days)) & (obs_df["well"].isin(wells))].copy()
                obs_matched_blind = obs_blind_total.merge(ex_keys, on=["well", "days"], how="inner")
                obs_matched_all = pd.concat([obs_pre_only, obs_matched_blind], ignore_index=True)
                expected_matched_ksm3 = (
                    float(
                        np.sum(
                            obs_matched_blind["oil_rate_sm3d"].to_numpy(dtype=np.float64)
                            * obs_matched_blind["dt_days"].to_numpy(dtype=np.float64)
                        )
                    )
                    / 1000.0
                )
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
                verify_egg_obs_conservation(pd.DataFrame(h90_exact_parity_rows), expected_matched_ksm3, tol_ksm3=1e-3)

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
        "stack_weights": stack_weights,
        "expected_obs_ksm3": expected_obs_ksm3,
        "max_conservation_drift_ksm3": max_drift,
    }
