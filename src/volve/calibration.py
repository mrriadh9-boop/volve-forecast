"""Strictly causal Conformalized Quantile Regression (CQR) + Adaptive Conformal Inference (ACI)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SM3_TO_BBL = 6.28981077
Z_90 = 1.2815515655446004  # norm.ppf(0.90)
MC_LOG_CLIP_LO: float = -3.5
MC_LOG_CLIP_HI: float = 2.5
MC_SIGMA_CLIP_Z: float = 2.75  # max_sig_hi=0.909 (> Volve max 0.836), max_sig_lo=1.273 (> Volve max 0.898)


def conformal_quantile(scores: np.ndarray, alpha_eff: float) -> float:
    """Finite-sample conformal quantile (Romano et al., 2019)."""
    arr = np.asarray(scores, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0
    q_level = min(1.0, max(0.0, float(np.ceil((1.0 - alpha_eff) * (n + 1)) / n)))
    return float(np.quantile(arr, q_level))


def _enforce_raw_monotonicity(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    o_mat = np.sort(
        out[["oil_P90_low", "oil_P50_mid", "oil_P10_high"]].to_numpy(dtype=np.float64),
        axis=1,
    )
    o_mat = np.clip(o_mat, 0.0, None)
    out["oil_P90_low"] = o_mat[:, 0]
    out["oil_P50_mid"] = o_mat[:, 1]
    out["oil_P10_high"] = o_mat[:, 2]

    w_mat = np.sort(
        out[["wc_P90_low", "wc_P50_mid", "wc_P10_high"]].to_numpy(dtype=np.float64),
        axis=1,
    )
    w_mat = np.clip(w_mat, 0.0, 1.0)
    out["wc_P90_low"] = w_mat[:, 0]
    out["wc_P50_mid"] = w_mat[:, 1]
    out["wc_P10_high"] = w_mat[:, 2]
    return out


def _compute_cqr_scores(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    log_y_o = np.log(df["oil_actual"].clip(lower=1.0).to_numpy(dtype=np.float64))
    log_lo_o = np.log(df["oil_P90_low"].clip(lower=1.0).to_numpy(dtype=np.float64))
    log_hi_o = np.log(df["oil_P10_high"].clip(lower=1.0).to_numpy(dtype=np.float64))
    so = np.maximum(log_lo_o - log_y_o, log_y_o - log_hi_o)

    w_y = df["wc_actual"].to_numpy(dtype=np.float64)
    w_lo = df["wc_P90_low"].to_numpy(dtype=np.float64)
    w_hi = df["wc_P10_high"].to_numpy(dtype=np.float64)
    sw = np.maximum(w_lo - w_y, w_y - w_hi)
    return so, sw, log_lo_o, log_hi_o


def _compute_asymmetric_cqr_scores(
    df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    log_y_o = np.log(df["oil_actual"].clip(lower=1.0).to_numpy(dtype=np.float64))
    log_lo_o = np.log(df["oil_P90_low"].clip(lower=1.0).to_numpy(dtype=np.float64))
    log_hi_o = np.log(df["oil_P10_high"].clip(lower=1.0).to_numpy(dtype=np.float64))
    s_lo_o = log_lo_o - log_y_o
    s_hi_o = log_y_o - log_hi_o

    w_y = df["wc_actual"].to_numpy(dtype=np.float64)
    w_lo = df["wc_P90_low"].to_numpy(dtype=np.float64)
    w_hi = df["wc_P10_high"].to_numpy(dtype=np.float64)
    s_lo_w = w_lo - w_y
    s_hi_w = w_y - w_hi
    return s_lo_o, s_hi_o, s_lo_w, s_hi_w, log_lo_o, log_hi_o


def apply_causal_cqr_aci(
    pred_df: pd.DataFrame,
    horizon_days: int = 30,
    alpha: float = 0.20,
    min_hist: int = 15,
    max_hist: int = 90,
    use_aci: bool = True,
    aci_gamma: float = 0.01,
    warmup_df: Optional[pd.DataFrame] = None,
    asymmetric: bool = False,
    max_oil_cap: Optional[float] = None,
    oil_score_mask_col: Optional[str] = None,
) -> pd.DataFrame:
    """Apply strictly causal CQR + ACI band calibration with full non-crossing guarantees.

    When `asymmetric=True`, lower and upper tails use separate nonconformity scores
    (`s_lo = lo - y`, `s_hi = y - hi` in log-space for oil and linear [0, 1] for WC)
    with independent ACI effective miscoverage levels targeting `alpha / 2` per side.
    When `asymmetric=False`, uses the single symmetric CQR score (`max(lo - y, y - hi)`).

    Optional `max_oil_cap` physically bounds `oil_P10_cal` (never below `oil_P50_mid` to
    preserve non-crossing). Optional `oil_score_mask_col` restricts strictly resolved past
    rows (`target_date <= current_target_date - horizon_days`) and `warmup_df` rows entering
    oil CQR score history and oil ACI updates without ever peeking at the current row.

    When `warmup_df` is supplied, it MUST contain strictly out-of-sample pre-test validation
    predictions with `warmup_df['target_date'].max() < pred_df['target_date'].min()`.
    Only outcomes with `target_date <= current_target_date - horizon_days` are ever accessed.
    """
    oil_cap_val: Optional[float] = None
    oil_log_cap = 15.0
    if max_oil_cap is not None:
        oil_cap_val = float(max_oil_cap)
        if not np.isfinite(oil_cap_val) or oil_cap_val <= 0.0:
            raise ValueError(f"max_oil_cap must be a finite positive number, got {max_oil_cap!r}.")
        oil_log_cap = min(15.0, float(np.log(max(oil_cap_val, 1.0))))

    df = _enforce_raw_monotonicity(pred_df)
    df["target_date"] = pd.to_datetime(df["target_date"])
    if "lag_date" in df.columns:
        df["lag_date"] = pd.to_datetime(df["lag_date"])
    df = df.sort_values(["well", "target_date"]).reset_index(drop=True)

    use_oil_mask = oil_score_mask_col is not None
    if use_oil_mask:
        if oil_score_mask_col not in df.columns:
            raise ValueError(f"oil_score_mask_col={oil_score_mask_col!r} not found in pred_df.")
        df["_oil_valid"] = df[oil_score_mask_col].fillna(False).to_numpy(dtype=bool)
    else:
        df["_oil_valid"] = np.ones(len(df), dtype=bool)

    # Prepare optional strictly pre-test out-of-sample warmup buffer
    warm: Optional[pd.DataFrame] = None
    if warmup_df is not None and len(warmup_df) > 0:
        warm = _enforce_raw_monotonicity(warmup_df)
        warm["target_date"] = pd.to_datetime(warm["target_date"])
        max_warm = warm["target_date"].max()
        min_pred = df["target_date"].min()
        if max_warm >= min_pred:
            raise ValueError(
                f"Warmup leakage detected: warmup max target_date ({max_warm}) "
                f">= pred min target_date ({min_pred}). Warmup must be strictly pre-test OOF."
            )
        warm = warm.sort_values(["well", "target_date"]).reset_index(drop=True)
        if use_oil_mask and oil_score_mask_col in warm.columns:
            warm["_oil_valid"] = warm[oil_score_mask_col].fillna(False).to_numpy(dtype=bool)
        else:
            warm["_oil_valid"] = np.ones(len(warm), dtype=bool)

    cal_o_lo = df["oil_P90_low"].to_numpy(dtype=np.float64).copy()
    cal_o_hi = df["oil_P10_high"].to_numpy(dtype=np.float64).copy()
    cal_w_lo = df["wc_P90_low"].to_numpy(dtype=np.float64).copy()
    cal_w_hi = df["wc_P10_high"].to_numpy(dtype=np.float64).copy()
    cal_src = np.full(len(df), "raw", dtype=object)
    h_delta = np.timedelta64(int(horizon_days), "D")

    if not asymmetric:
        so_pred, sw_pred, llo_pred, lhi_pred = _compute_cqr_scores(df)
        df["_so"] = so_pred
        df["_sw"] = sw_pred
        df["_llo"] = llo_pred
        df["_lhi"] = lhi_pred

        if warm is not None:
            so_w, sw_w, _, _ = _compute_cqr_scores(warm)
            warm["_so"] = so_w
            warm["_sw"] = sw_w
            global_pool_df = pd.concat(
                [warm[["target_date", "_so", "_sw", "_oil_valid"]], df[["target_date", "_so", "_sw", "_oil_valid"]]],
                ignore_index=True,
            )
        else:
            global_pool_df = df[["target_date", "_so", "_sw", "_oil_valid"]].copy()

        g_sort = np.argsort(global_pool_df["target_date"].to_numpy(), kind="mergesort")
        gd_s = global_pool_df["target_date"].to_numpy()[g_sort]
        g_score_o = global_pool_df["_so"].to_numpy()[g_sort]
        g_score_w = global_pool_df["_sw"].to_numpy()[g_sort]
        g_oval_s = global_pool_df["_oil_valid"].to_numpy()[g_sort]

        for well, grp in df.groupby("well", sort=False):
            w_idx = grp.index.to_numpy()
            wd = grp["target_date"].to_numpy()
            w_so = grp["_so"].to_numpy()
            w_sw = grp["_sw"].to_numpy()
            w_oval = grp["_oil_valid"].to_numpy()
            llo_raw = grp["_llo"].to_numpy()
            lhi_raw = grp["_lhi"].to_numpy()
            o_p50_w = grp["oil_P50_mid"].to_numpy(dtype=np.float64)
            wlo_raw = grp["wc_P90_low"].to_numpy(dtype=np.float64)
            w_p50_w = grp["wc_P50_mid"].to_numpy(dtype=np.float64)
            whi_raw = grp["wc_P10_high"].to_numpy(dtype=np.float64)
            o_act_w = grp["oil_actual"].to_numpy(dtype=np.float64)
            wc_act_w = grp["wc_actual"].to_numpy(dtype=np.float64)

            if warm is not None:
                w_warm = warm[warm["well"] == well].sort_values("target_date")
                wm_dates = w_warm["target_date"].to_numpy()
                all_wd = np.concatenate([wm_dates, wd])
                all_so = np.concatenate([w_warm["_so"].to_numpy(), w_so])
                all_sw = np.concatenate([w_warm["_sw"].to_numpy(), w_sw])
                all_oval = np.concatenate([w_warm["_oil_valid"].to_numpy(), w_oval])
                n_wm = len(wm_dates)
            else:
                all_wd, all_so, all_sw, all_oval, n_wm = wd, w_so, w_sw, w_oval, 0

            alpha_o_t = float(alpha)
            alpha_w_t = float(alpha)
            resolved_ptr = 0  # Tracks resolved predictions inside pred_df only (strictly causal)

            for j, row_i in enumerate(w_idx):
                cutoff_dt = wd[j] - h_delta
                k_pred = int(np.searchsorted(wd, cutoff_dt, side="right"))

                if use_aci:
                    while resolved_ptr < k_pred:
                        prev_row = w_idx[resolved_ptr]
                        if (not use_oil_mask) or w_oval[resolved_ptr]:
                            miss_o = 0.0 if (cal_o_lo[prev_row] <= o_act_w[resolved_ptr] <= cal_o_hi[prev_row]) else 1.0
                            alpha_o_t = float(np.clip(alpha_o_t + aci_gamma * (alpha - miss_o), 0.02, 0.50))
                        miss_w = 0.0 if (cal_w_lo[prev_row] <= wc_act_w[resolved_ptr] <= cal_w_hi[prev_row]) else 1.0
                        alpha_w_t = float(np.clip(alpha_w_t + aci_gamma * (alpha - miss_w), 0.02, 0.50))
                        resolved_ptr += 1

                k_all = int(np.searchsorted(all_wd, cutoff_dt, side="right"))
                kg = int(np.searchsorted(gd_s, cutoff_dt, side="right"))
                if k_all >= min_hist:
                    s0 = max(0, k_all - max_hist)
                    sw_hist = all_sw[s0:k_all]
                    if use_oil_mask:
                        so_avail = all_so[:k_all][all_oval[:k_all]]
                        if len(so_avail) >= min_hist:
                            so_hist: Optional[np.ndarray] = so_avail[-max_hist:]
                        else:
                            g_o_avail = g_score_o[:kg][g_oval_s[:kg]]
                            so_hist = g_o_avail[-(max_hist * 3) :] if len(g_o_avail) >= min_hist else None
                    else:
                        so_hist = all_so[s0:k_all]
                    tag = "well_cqr_aci" if use_aci else "well_cqr"
                    if n_wm > 0 and k_pred < min_hist:
                        tag += "_warm"
                    cal_src[row_i] = tag
                elif kg >= min_hist:
                    sg0 = max(0, kg - max_hist * 3)
                    sw_hist = g_score_w[sg0:kg]
                    if use_oil_mask:
                        g_o_avail = g_score_o[:kg][g_oval_s[:kg]]
                        so_hist = g_o_avail[-(max_hist * 3) :] if len(g_o_avail) >= min_hist else None
                    else:
                        so_hist = g_score_o[sg0:kg]
                    tag = "field_cqr_aci" if use_aci else "field_cqr"
                    if n_wm > 0 and k_pred < min_hist:
                        tag += "_warm"
                    cal_src[row_i] = tag
                else:
                    continue

                # Conformalized Oil Band (log space) with strict non-crossing guard P90 <= P50 <= P10
                if so_hist is not None and len(so_hist) >= min_hist:
                    q_o = conformal_quantile(so_hist, alpha_o_t)
                    raw_log_w = max(0.0, float(lhi_raw[j] - llo_raw[j]))
                    q_o_eff = max(q_o, -0.45 * raw_log_w)
                    new_lo_o = float(np.exp(np.clip(llo_raw[j] - q_o_eff, -5.0, oil_log_cap)))
                    new_hi_o = float(np.exp(np.clip(lhi_raw[j] + q_o_eff, -5.0, oil_log_cap)))
                    p50_o = max(0.0, float(o_p50_w[j]))
                    cal_o_lo[row_i] = max(0.0, min(new_lo_o, new_hi_o, p50_o))
                    cal_o_hi[row_i] = max(new_lo_o, new_hi_o, p50_o)

                # Conformalized Water Cut Band ([0, 1]) with strict non-crossing guard P90 <= P50 <= P10
                q_w = conformal_quantile(sw_hist, alpha_w_t)
                raw_wc_w = max(0.0, float(whi_raw[j] - wlo_raw[j]))
                q_w_eff = max(q_w, -0.45 * raw_wc_w)
                new_lo_w = float(np.clip(wlo_raw[j] - q_w_eff, 0.0, 1.0))
                new_hi_w = float(np.clip(whi_raw[j] + q_w_eff, 0.0, 1.0))
                p50_w = float(np.clip(w_p50_w[j], 0.0, 1.0))
                cal_w_lo[row_i] = float(np.clip(min(new_lo_w, new_hi_w, p50_w), 0.0, 1.0))
                cal_w_hi[row_i] = float(np.clip(max(new_lo_w, new_hi_w, p50_w), 0.0, 1.0))

        df = df.drop(columns=["_so", "_sw", "_llo", "_lhi", "_oil_valid"])
    else:
        slo_o, shi_o, slo_w, shi_w, llo_pred, lhi_pred = _compute_asymmetric_cqr_scores(df)
        df["_slo_o"] = slo_o
        df["_shi_o"] = shi_o
        df["_slo_w"] = slo_w
        df["_shi_w"] = shi_w
        df["_llo"] = llo_pred
        df["_lhi"] = lhi_pred

        score_cols = ["_slo_o", "_shi_o", "_slo_w", "_shi_w", "_oil_valid"]
        if warm is not None:
            w_slo_o, w_shi_o, w_slo_w, w_shi_w, _, _ = _compute_asymmetric_cqr_scores(warm)
            warm["_slo_o"] = w_slo_o
            warm["_shi_o"] = w_shi_o
            warm["_slo_w"] = w_slo_w
            warm["_shi_w"] = w_shi_w
            global_pool_df = pd.concat(
                [warm[["target_date", *score_cols]], df[["target_date", *score_cols]]],
                ignore_index=True,
            )
        else:
            global_pool_df = df[["target_date", *score_cols]].copy()

        g_sort = np.argsort(global_pool_df["target_date"].to_numpy(), kind="mergesort")
        gd_s = global_pool_df["target_date"].to_numpy()[g_sort]
        g_slo_o = global_pool_df["_slo_o"].to_numpy()[g_sort]
        g_shi_o = global_pool_df["_shi_o"].to_numpy()[g_sort]
        g_slo_w = global_pool_df["_slo_w"].to_numpy()[g_sort]
        g_shi_w = global_pool_df["_shi_w"].to_numpy()[g_sort]
        g_oval_s = global_pool_df["_oil_valid"].to_numpy()[g_sort]

        alpha_half = float(alpha) / 2.0
        for well, grp in df.groupby("well", sort=False):
            w_idx = grp.index.to_numpy()
            wd = grp["target_date"].to_numpy()
            w_slo_o = grp["_slo_o"].to_numpy()
            w_shi_o = grp["_shi_o"].to_numpy()
            w_slo_w = grp["_slo_w"].to_numpy()
            w_shi_w = grp["_shi_w"].to_numpy()
            w_oval = grp["_oil_valid"].to_numpy()
            llo_raw = grp["_llo"].to_numpy()
            lhi_raw = grp["_lhi"].to_numpy()
            o_p50_w = grp["oil_P50_mid"].to_numpy(dtype=np.float64)
            wlo_raw = grp["wc_P90_low"].to_numpy(dtype=np.float64)
            w_p50_w = grp["wc_P50_mid"].to_numpy(dtype=np.float64)
            whi_raw = grp["wc_P10_high"].to_numpy(dtype=np.float64)
            o_act_w = grp["oil_actual"].to_numpy(dtype=np.float64)
            wc_act_w = grp["wc_actual"].to_numpy(dtype=np.float64)

            if warm is not None:
                w_warm = warm[warm["well"] == well].sort_values("target_date")
                wm_dates = w_warm["target_date"].to_numpy()
                all_wd = np.concatenate([wm_dates, wd])
                all_slo_o = np.concatenate([w_warm["_slo_o"].to_numpy(), w_slo_o])
                all_shi_o = np.concatenate([w_warm["_shi_o"].to_numpy(), w_shi_o])
                all_slo_w = np.concatenate([w_warm["_slo_w"].to_numpy(), w_slo_w])
                all_shi_w = np.concatenate([w_warm["_shi_w"].to_numpy(), w_shi_w])
                all_oval = np.concatenate([w_warm["_oil_valid"].to_numpy(), w_oval])
                n_wm = len(wm_dates)
            else:
                all_wd = wd
                all_slo_o, all_shi_o = w_slo_o, w_shi_o
                all_slo_w, all_shi_w = w_slo_w, w_shi_w
                all_oval = w_oval
                n_wm = 0

            alpha_o_lo_t = alpha_half
            alpha_o_hi_t = alpha_half
            alpha_w_lo_t = alpha_half
            alpha_w_hi_t = alpha_half
            resolved_ptr = 0

            for j, row_i in enumerate(w_idx):
                cutoff_dt = wd[j] - h_delta
                k_pred = int(np.searchsorted(wd, cutoff_dt, side="right"))

                if use_aci:
                    while resolved_ptr < k_pred:
                        prev_row = w_idx[resolved_ptr]
                        if (not use_oil_mask) or w_oval[resolved_ptr]:
                            miss_o_lo = 1.0 if o_act_w[resolved_ptr] < cal_o_lo[prev_row] else 0.0
                            miss_o_hi = 1.0 if o_act_w[resolved_ptr] > cal_o_hi[prev_row] else 0.0
                            alpha_o_lo_t = float(np.clip(alpha_o_lo_t + aci_gamma * (alpha_half - miss_o_lo), 0.01, 0.25))
                            alpha_o_hi_t = float(np.clip(alpha_o_hi_t + aci_gamma * (alpha_half - miss_o_hi), 0.01, 0.25))
                        miss_w_lo = 1.0 if wc_act_w[resolved_ptr] < cal_w_lo[prev_row] else 0.0
                        miss_w_hi = 1.0 if wc_act_w[resolved_ptr] > cal_w_hi[prev_row] else 0.0
                        alpha_w_lo_t = float(np.clip(alpha_w_lo_t + aci_gamma * (alpha_half - miss_w_lo), 0.01, 0.25))
                        alpha_w_hi_t = float(np.clip(alpha_w_hi_t + aci_gamma * (alpha_half - miss_w_hi), 0.01, 0.25))
                        resolved_ptr += 1

                k_all = int(np.searchsorted(all_wd, cutoff_dt, side="right"))
                kg = int(np.searchsorted(gd_s, cutoff_dt, side="right"))
                if k_all >= min_hist:
                    s0 = max(0, k_all - max_hist)
                    slo_w_h, shi_w_h = all_slo_w[s0:k_all], all_shi_w[s0:k_all]
                    if use_oil_mask:
                        slo_avail = all_slo_o[:k_all][all_oval[:k_all]]
                        shi_avail = all_shi_o[:k_all][all_oval[:k_all]]
                        if len(slo_avail) >= min_hist:
                            slo_o_h: Optional[np.ndarray] = slo_avail[-max_hist:]
                            shi_o_h: Optional[np.ndarray] = shi_avail[-max_hist:]
                        else:
                            g_slo_avail = g_slo_o[:kg][g_oval_s[:kg]]
                            g_shi_avail = g_shi_o[:kg][g_oval_s[:kg]]
                            if len(g_slo_avail) >= min_hist:
                                slo_o_h = g_slo_avail[-(max_hist * 3) :]
                                shi_o_h = g_shi_avail[-(max_hist * 3) :]
                            else:
                                slo_o_h, shi_o_h = None, None
                    else:
                        slo_o_h, shi_o_h = all_slo_o[s0:k_all], all_shi_o[s0:k_all]
                    tag = "well_cqr_aci_asym" if use_aci else "well_cqr_asym"
                    if n_wm > 0 and k_pred < min_hist:
                        tag += "_warm"
                    cal_src[row_i] = tag
                elif kg >= min_hist:
                    sg0 = max(0, kg - max_hist * 3)
                    slo_w_h, shi_w_h = g_slo_w[sg0:kg], g_shi_w[sg0:kg]
                    if use_oil_mask:
                        g_slo_avail = g_slo_o[:kg][g_oval_s[:kg]]
                        g_shi_avail = g_shi_o[:kg][g_oval_s[:kg]]
                        if len(g_slo_avail) >= min_hist:
                            slo_o_h = g_slo_avail[-(max_hist * 3) :]
                            shi_o_h = g_shi_avail[-(max_hist * 3) :]
                        else:
                            slo_o_h, shi_o_h = None, None
                    else:
                        slo_o_h, shi_o_h = g_slo_o[sg0:kg], g_shi_o[sg0:kg]
                    tag = "field_cqr_aci_asym" if use_aci else "field_cqr_asym"
                    if n_wm > 0 and k_pred < min_hist:
                        tag += "_warm"
                    cal_src[row_i] = tag
                else:
                    continue

                # Separate lower/upper oil adjustments (log space) with half-width shrink guard
                if slo_o_h is not None and shi_o_h is not None and len(slo_o_h) >= min_hist:
                    p50_o = max(0.0, float(o_p50_w[j]))
                    lp50_o = float(np.log(max(p50_o, 1.0)))
                    raw_lo_o = max(0.0, float(lp50_o - llo_raw[j]))
                    raw_hi_o = max(0.0, float(lhi_raw[j] - lp50_o))
                    qo_lo = max(conformal_quantile(slo_o_h, alpha_o_lo_t), -0.45 * raw_lo_o)
                    qo_hi = max(conformal_quantile(shi_o_h, alpha_o_hi_t), -0.45 * raw_hi_o)
                    new_lo_o = float(np.exp(np.clip(llo_raw[j] - qo_lo, -5.0, oil_log_cap)))
                    new_hi_o = float(np.exp(np.clip(lhi_raw[j] + qo_hi, -5.0, oil_log_cap)))
                    cal_o_lo[row_i] = max(0.0, min(new_lo_o, new_hi_o, p50_o))
                    cal_o_hi[row_i] = max(new_lo_o, new_hi_o, p50_o)

                # Separate lower/upper water cut adjustments ([0, 1]) with half-width shrink guard
                p50_w = float(np.clip(w_p50_w[j], 0.0, 1.0))
                raw_lo_w = max(0.0, float(p50_w - wlo_raw[j]))
                raw_hi_w = max(0.0, float(whi_raw[j] - p50_w))
                qw_lo = max(conformal_quantile(slo_w_h, alpha_w_lo_t), -0.45 * raw_lo_w)
                qw_hi = max(conformal_quantile(shi_w_h, alpha_w_hi_t), -0.45 * raw_hi_w)
                new_lo_w = float(np.clip(wlo_raw[j] - qw_lo, 0.0, 1.0))
                new_hi_w = float(np.clip(whi_raw[j] + qw_hi, 0.0, 1.0))
                cal_w_lo[row_i] = float(np.clip(min(new_lo_w, new_hi_w, p50_w), 0.0, 1.0))
                cal_w_hi[row_i] = float(np.clip(max(new_lo_w, new_hi_w, p50_w), 0.0, 1.0))

        df = df.drop(columns=[*score_cols, "_llo", "_lhi"])

    if oil_cap_val is not None:
        p50_arr = np.maximum(0.0, df["oil_P50_mid"].to_numpy(dtype=np.float64))
        cal_o_hi = np.minimum(cal_o_hi, np.maximum(oil_cap_val, p50_arr))
        cal_o_lo = np.clip(np.minimum(cal_o_lo, p50_arr), 0.0, None)
        cal_o_hi = np.maximum(cal_o_hi, p50_arr)

    df["oil_P90_cal"] = cal_o_lo
    df["oil_P10_cal"] = cal_o_hi
    df["wc_P90_cal"] = cal_w_lo
    df["wc_P10_cal"] = cal_w_hi
    df["cal_source"] = cal_src
    df["cal_mode"] = "asymmetric" if asymmetric else "symmetric"
    return df


def compute_cumulative_oil(
    pred_df: pd.DataFrame,
    sm3_to_bbl: float = SM3_TO_BBL,
) -> pd.DataFrame:
    """Compute active-day 24h-equivalent cumulative oil accounting (kSm3 & kbbl)."""
    order = (
        pred_df.groupby("well")["oil_actual"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    rows = []
    for w in order:
        g = pred_df[pred_df["well"] == w]
        reg = g["regime"].iloc[0] if "regime" in g.columns else "Continuous"
        act_k = float(g["oil_actual"].sum() / 1e3)
        nai_k = float(g["anchor_oil"].sum() / 1e3)
        p50_k = float(g["oil_P50_mid"].sum() / 1e3)
        p90_k = float(g["oil_P90_cal"].sum() / 1e3) if "oil_P90_cal" in g.columns else float(g["oil_P90_low"].sum() / 1e3)
        p10_k = float(g["oil_P10_cal"].sum() / 1e3) if "oil_P10_cal" in g.columns else float(g["oil_P10_high"].sum() / 1e3)

        rows.append(
            {
                "Well": w,
                "Regime": reg,
                "Test Days": int(len(g)),
                "Actual (kSm3)": act_k,
                "Actual (kbbl)": act_k * sm3_to_bbl,
                "Naive (kSm3)": nai_k,
                "Naive Err (%)": (nai_k - act_k) / act_k * 100.0 if act_k > 0 else 0.0,
                "P50 (kSm3)": p50_k,
                "P50 Err (%)": (p50_k - act_k) / act_k * 100.0 if act_k > 0 else 0.0,
                "Sum P90_cqr (kSm3)*": p90_k,
                "Sum P10_cqr (kSm3)*": p10_k,
            }
        )

    cum_df = pd.DataFrame(rows)
    tot_act = float(cum_df["Actual (kSm3)"].sum())
    tot_nai = float(cum_df["Naive (kSm3)"].sum())
    tot_p50 = float(cum_df["P50 (kSm3)"].sum())
    tot_row = pd.DataFrame(
        [
            {
                "Well": f"FIELD TOTAL ({len(order)} wells)",
                "Regime": "All",
                "Test Days": int(cum_df["Test Days"].sum()),
                "Actual (kSm3)": tot_act,
                "Actual (kbbl)": tot_act * sm3_to_bbl,
                "Naive (kSm3)": tot_nai,
                "Naive Err (%)": (tot_nai - tot_act) / tot_act * 100.0 if tot_act > 0 else 0.0,
                "P50 (kSm3)": tot_p50,
                "P50 Err (%)": (tot_p50 - tot_act) / tot_act * 100.0 if tot_act > 0 else 0.0,
                "Sum P90_cqr (kSm3)*": float(cum_df["Sum P90_cqr (kSm3)*"].sum()),
                "Sum P10_cqr (kSm3)*": float(cum_df["Sum P10_cqr (kSm3)*"].sum()),
            }
        ]
    )
    return pd.concat([cum_df, tot_row], ignore_index=True)


# ============================================================================
# Correlated Portfolio Cumulative P90 / P50 / P10
# ============================================================================


def _project_psd_cov(mat: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Symmetrize and project matrix to positive semi-definite cone."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, eps)
    proj = (eigvecs * eigvals) @ eigvecs.T
    return 0.5 * (proj + proj.T)


def _project_psd_corr(mat: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Project a symmetric matrix to a valid strictly PSD correlation matrix (unit diagonal)."""
    proj = _project_psd_cov(mat, eps=eps)
    d = np.sqrt(np.maximum(np.diag(proj), 1e-12))
    corr = proj / np.outer(d, d)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    return corr


def _dynamic_oil_log_floor(p50_vals: np.ndarray) -> float:
    """Compute a scale-aware positive log floor (<= 1.0 Sm3/d; exact 1.0 on high-rate wells)."""
    arr = np.asarray(p50_vals, dtype=np.float64)
    pos = arr[np.isfinite(arr) & (arr > 0.0)]
    return min(1.0, max(1e-3, 0.1 * float(np.median(pos)))) if pos.size > 0 else 1.0


def _extract_log_scales(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (mid_log, sig_lo, sig_hi) from calibrated (preferred) or raw oil quantile bands."""
    lo_col = "oil_P90_cal" if "oil_P90_cal" in df.columns else "oil_P90_low"
    hi_col = "oil_P10_cal" if "oil_P10_cal" in df.columns else "oil_P10_high"
    floor = _dynamic_oil_log_floor(df["oil_P50_mid"].to_numpy(dtype=np.float64))
    mid_log = np.log(df["oil_P50_mid"].clip(lower=floor).to_numpy(dtype=np.float64))
    lo_log = np.log(df[lo_col].clip(lower=floor).to_numpy(dtype=np.float64))
    hi_log = np.log(df[hi_col].clip(lower=floor).to_numpy(dtype=np.float64))
    sig_lo = np.maximum((mid_log - lo_log) / Z_90, 0.02)
    sig_hi = np.maximum((hi_log - mid_log) / Z_90, 0.02)
    return mid_log, sig_lo, sig_hi


def _cap_mc_log_scales(
    sig_lo: np.ndarray,
    sig_hi: np.ndarray,
    scale_factor: float = 1.0,
    clip_lo: float = MC_LOG_CLIP_LO,
    clip_hi: float = MC_LOG_CLIP_HI,
    sigma_clip_z: float = MC_SIGMA_CLIP_Z,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bound effective MC log-scales consistently with the draw clip range `[clip_lo, clip_hi]`."""
    max_sl = abs(float(clip_lo)) / float(sigma_clip_z)
    max_sh = float(clip_hi) / float(sigma_clip_z)
    sl_eff = np.clip(float(scale_factor) * np.asarray(sig_lo, dtype=np.float64), 0.02, max_sl)
    sh_eff = np.clip(float(scale_factor) * np.asarray(sig_hi, dtype=np.float64), 0.02, max_sh)
    return sl_eff, sh_eff


def _clipped_split_lognormal_log_shift(
    sig_lo: np.ndarray,
    sig_hi: np.ndarray,
    clip_lo: float = MC_LOG_CLIP_LO,
    clip_hi: float = MC_LOG_CLIP_HI,
    n_iter: int = 40,
) -> np.ndarray:
    """Solve for `c` such that `E[exp(clip(-c + X, clip_lo, clip_hi))] == 1.0` for split-normal `X`."""
    from scipy.stats import norm

    sl = np.maximum(np.asarray(sig_lo, dtype=np.float64), 1e-6)
    sh = np.maximum(np.asarray(sig_hi, dtype=np.float64), 1e-6)
    c_lo = float(clip_lo)
    c_hi = float(clip_hi)
    exp_lo = float(np.exp(c_lo))
    exp_hi = float(np.exp(c_hi))

    def _expected_mult(c: np.ndarray) -> np.ndarray:
        z_lp = np.maximum(0.0, (c_lo + c) / sh)
        z_up = np.maximum(0.0, (c_hi + c) / sh)
        p_clip_lo_p = norm.cdf(z_lp) - 0.5
        p_clip_hi_p = norm.sf(z_up)
        diff_p = np.where(
            (z_lp - sh) > 0.0,
            norm.sf(z_lp - sh) - norm.sf(z_up - sh),
            norm.cdf(z_up - sh) - norm.cdf(z_lp - sh),
        )
        mid_p = np.where(
            z_up > z_lp,
            np.exp(np.clip(-c + 0.5 * sh * sh + np.log(np.maximum(diff_p, 1e-300)), -700.0, 50.0)),
            0.0,
        )

        z_lm = np.minimum(0.0, (c_lo + c) / sl)
        z_um = np.minimum(0.0, (c_hi + c) / sl)
        p_clip_lo_m = norm.cdf(z_lm)
        p_clip_hi_m = 0.5 - norm.cdf(z_um)
        diff_m = np.where(
            (z_lm - sl) > 0.0,
            norm.sf(z_lm - sl) - norm.sf(z_um - sl),
            norm.cdf(z_um - sl) - norm.cdf(z_lm - sl),
        )
        mid_m = np.where(
            z_um > z_lm,
            np.exp(np.clip(-c + 0.5 * sl * sl + np.log(np.maximum(diff_m, 1e-300)), -700.0, 50.0)),
            0.0,
        )
        return exp_lo * (p_clip_lo_p + p_clip_lo_m) + mid_p + mid_m + exp_hi * (p_clip_hi_p + p_clip_hi_m)

    lo = np.full_like(sl, -10.0)
    hi = np.maximum(0.5 * sh * sh + 2.0, 10.0)
    for _ in range(5):
        hi = np.where(_expected_mult(hi) > 1.0, hi * 2.0, hi)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        em = _expected_mult(mid)
        lo = np.where(em > 1.0, mid, lo)
        hi = np.where(em > 1.0, hi, mid)
    return 0.5 * (lo + hi)


def _clipped_empirical_log_shift(
    z_col: np.ndarray,
    sig_lo: np.ndarray,
    sig_hi: np.ndarray,
    clip_lo: float = MC_LOG_CLIP_LO,
    clip_hi: float = MC_LOG_CLIP_HI,
    n_iter: int = 35,
) -> np.ndarray:
    """Solve for `c` such that `mean_k exp(clip(-c + sig(z_k)*z_k, clip_lo, clip_hi)) == 1.0`."""
    zc = np.clip(np.asarray(z_col, dtype=np.float64), -4.0, 4.0)[:, None]
    sl = np.asarray(sig_lo, dtype=np.float64)[None, :]
    sh = np.asarray(sig_hi, dtype=np.float64)[None, :]
    x = np.where(zc >= 0.0, sh, sl) * zc
    c_lo = float(clip_lo)
    c_hi = float(clip_hi)

    lo = np.full(x.shape[1], -6.0, dtype=np.float64)
    hi = np.full(x.shape[1], 10.0, dtype=np.float64)
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        em = np.mean(np.exp(np.clip(x - mid[None, :], c_lo, c_hi)), axis=0)
        lo = np.where(em > 1.0, mid, lo)
        hi = np.where(em > 1.0, hi, mid)
    return 0.5 * (lo + hi)


def _split_lognormal_log_shift(sig_lo: np.ndarray, sig_hi: np.ndarray) -> np.ndarray:
    """Exact log(E[exp(sig_hi*Z*I(Z>=0) + sig_lo*Z*I(Z<0))]) for Z ~ N(0, 1).

    Reduces to 0.5 * sigma^2 when sig_lo == sig_hi == sigma, eliminating upward Jensen drift
    when summing daily lognormal forecasts across long multi-month horizons.
    """
    from scipy.stats import norm

    sl = np.asarray(sig_lo, dtype=np.float64)
    sh = np.asarray(sig_hi, dtype=np.float64)
    mean_mult = np.exp(0.5 * sh * sh) * norm.cdf(sh) + np.exp(0.5 * sl * sl) * norm.cdf(-sl)
    return np.log(np.maximum(mean_mult, 1e-12))


@dataclass
class ResidualCorrelationModel:
    """Pre-cutoff OOF standardized residual autocorrelation & cross-well correlation model."""

    well_names: List[str]
    phi_per_well: Dict[str, float]
    corr_matrix: np.ndarray
    chol_init: np.ndarray
    chol_innov: np.ndarray
    z_panel_filled: np.ndarray
    oof_min_date: str
    oof_max_date: str
    n_oof_rows: int
    block_days: int = 14
    u_err_panel: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    sigma_u_bias_per_well: Dict[str, float] = field(default_factory=dict)
    pooled_sigma_u_bias: float = 0.0
    u_err_corr_matrix: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    u_err_mean_per_well: Dict[str, float] = field(default_factory=dict)
    gamma_per_well: Dict[str, float] = field(default_factory=dict)
    pooled_gamma: float = 0.0


def fit_residual_correlation_model(
    oof_df: pd.DataFrame,
    cutoff_date: Optional[str] = None,
    shrinkage: float = 0.15,
    min_pairs: int = 10,
    block_days: int = 14,
    seed: int = 42,
    bias_block_days: int = 90,
    max_gamma: float = 0.25,
) -> ResidualCorrelationModel:
    """Estimate shrunk per-well AR(1) phi and cross-well residual correlation strictly pre-cutoff."""
    if len(oof_df) == 0:
        raise ValueError("oof_df is empty; cannot fit residual correlation model.")
    df = oof_df.copy()
    df["target_date"] = pd.to_datetime(df["target_date"])
    oof_min = df["target_date"].min()
    oof_max = df["target_date"].max()
    if cutoff_date is not None:
        cutoff_ts = pd.Timestamp(cutoff_date)
        if oof_max >= cutoff_ts:
            raise ValueError(
                f"Post-cutoff residual leakage detected: oof max target_date ({oof_max}) "
                f">= cutoff ({cutoff_ts})."
            )

    mid_log, sig_lo, sig_hi = _extract_log_scales(df)
    floor = _dynamic_oil_log_floor(df["oil_P50_mid"].to_numpy(dtype=np.float64))
    y_log = np.log(df["oil_actual"].clip(lower=floor).to_numpy(dtype=np.float64))
    diff = y_log - mid_log
    z_vals = np.where(diff >= 0.0, diff / sig_hi, diff / sig_lo)
    z_vals = np.clip(z_vals, -4.0, 4.0)
    df["_z"] = z_vals

    wells = sorted(df["well"].astype(str).unique().tolist())
    n_wells = len(wells)
    cal_idx = pd.date_range(oof_min, oof_max, freq="D")
    panel = (
        df.pivot_table(index="target_date", columns="well", values="_z", aggfunc="mean")
        .reindex(index=cal_idx, columns=wells)
    )
    z_mat = panel.to_numpy(dtype=np.float64)

    # Estimate raw lag-1 AR(1) autocorrelation per well with empirical-Bayes shrinkage
    raw_phis: List[Optional[float]] = []
    n_pair_list: List[int] = []
    for wi in range(n_wells):
        col = z_mat[:, wi]
        ok = np.isfinite(col[:-1]) & np.isfinite(col[1:])
        n_ok = int(ok.sum())
        n_pair_list.append(n_ok)
        if n_ok >= 5:
            x0, x1 = col[:-1][ok], col[1:][ok]
            s0, s1 = float(np.std(x0)), float(np.std(x1))
            if s0 > 1e-6 and s1 > 1e-6:
                r = float(np.corrcoef(x0, x1)[0, 1])
                raw_phis.append(float(np.clip(r, 0.0, 0.95)) if np.isfinite(r) else None)
            else:
                raw_phis.append(None)
        else:
            raw_phis.append(None)

    valid_phis = [p for p in raw_phis if p is not None]
    pooled_phi = float(np.mean(valid_phis)) if valid_phis else 0.5
    phi_vec = np.zeros(n_wells, dtype=np.float64)
    for wi in range(n_wells):
        n_ok = n_pair_list[wi]
        p_raw = raw_phis[wi]
        if p_raw is None:
            phi_vec[wi] = pooled_phi
        else:
            wt = n_ok / (n_ok + 25.0)
            phi_vec[wi] = float(np.clip(wt * p_raw + (1.0 - wt) * pooled_phi, 0.0, 0.95))

    # Pairwise cross-well correlation matrix with shrinkage toward Identity
    corr_raw = np.eye(n_wells, dtype=np.float64)
    for i in range(n_wells):
        for j in range(i + 1, n_wells):
            ok = np.isfinite(z_mat[:, i]) & np.isfinite(z_mat[:, j])
            if int(ok.sum()) >= min_pairs:
                xi, xj = z_mat[ok, i], z_mat[ok, j]
                if float(np.std(xi)) > 1e-6 and float(np.std(xj)) > 1e-6:
                    r = float(np.corrcoef(xi, xj)[0, 1])
                    if np.isfinite(r):
                        corr_raw[i, j] = corr_raw[j, i] = float(np.clip(r, -0.95, 0.95))
    corr_shrunk = (1.0 - shrinkage) * corr_raw + shrinkage * np.eye(n_wells, dtype=np.float64)
    corr_mat = _project_psd_corr(corr_shrunk)

    # Analytical stationary VAR(1) innovation covariance: Sigma_eta_ij = R_ij * (1 - phi_i * phi_j)
    sigma_eta = corr_mat * (1.0 - np.outer(phi_vec, phi_vec))
    sigma_eta = _project_psd_cov(sigma_eta, eps=1e-5)
    chol_init = np.linalg.cholesky(corr_mat)
    chol_innov = np.linalg.cholesky(sigma_eta)

    # Build gap-filled standardized residual panel for moving-block bootstrap (purely pre-cutoff)
    rng = np.random.default_rng(seed)
    z_filled = z_mat.copy()
    t_len = z_filled.shape[0]
    if t_len > 0:
        cur = rng.standard_normal(n_wells) @ chol_init.T
        for t in range(t_len):
            miss = ~np.isfinite(z_filled[t])
            if t > 0:
                eps = rng.standard_normal(n_wells) @ chol_innov.T
                cur = phi_vec * cur + eps
            if miss.any():
                z_filled[t, miss] = cur[miss]
            cur[~miss] = z_filled[t, ~miss]
        # Center & rescale each well to unit variance so MBB matches calibrated CQR marginal scale
        for wi in range(n_wells):
            col = z_filled[:, wi]
            mu = float(np.mean(col))
            sd = float(np.std(col))
            if sd > 1e-6:
                z_filled[:, wi] = np.clip((col - mu) / sd, -4.0, 4.0)
            else:
                z_filled[:, wi] = 0.0

    # Estimate strictly pre-cutoff multi-quarter persistent bias variance fraction (gamma)
    # from non-overlapping `bias_block_days` blocks in OOF (excess block-mean variance over pure AR(1)).
    df["_blk"] = ((df["target_date"] - oof_min).dt.days // max(int(bias_block_days), 30)).astype(int)
    raw_gammas: Dict[str, float] = {}
    block_counts: Dict[str, int] = {}
    for wi, w in enumerate(wells):
        gw = df[df["well"].astype(str) == w]
        phi_w = float(phi_vec[wi])
        b_means: List[float] = []
        v_ar1s: List[float] = []
        for _, gb in gw.groupby("_blk"):
            if len(gb) < 15:
                continue
            b_means.append(float(gb["_z"].mean()))
            days = (gb["target_date"] - gb["target_date"].min()).dt.days.to_numpy(dtype=np.float64)
            v_ar1 = float(np.mean(phi_w ** np.abs(days[:, None] - days[None, :])))
            v_ar1s.append(v_ar1)
        if len(b_means) >= 2:
            obs_v = float(np.mean(np.square(b_means)))
            exp_v = float(np.mean(v_ar1s))
            g_raw = (obs_v - exp_v) / max(1.0 - exp_v, 0.10)
            raw_gammas[w] = float(np.clip(g_raw, 0.0, max_gamma))
            block_counts[w] = len(b_means)

    pooled_gamma = float(np.mean(list(raw_gammas.values()))) if raw_gammas else 0.0
    gamma_per_well: Dict[str, float] = {}
    for w in wells:
        n_b = block_counts.get(w, 0)
        wt_b = n_b / (n_b + 3.0) if n_b > 0 else 0.0
        g_shrunk = wt_b * raw_gammas.get(w, pooled_gamma) + (1.0 - wt_b) * pooled_gamma
        gamma_per_well[w] = float(np.clip(g_shrunk, 0.0, max_gamma))

    return ResidualCorrelationModel(
        well_names=wells,
        phi_per_well={w: float(phi_vec[i]) for i, w in enumerate(wells)},
        corr_matrix=corr_mat,
        chol_init=chol_init,
        chol_innov=chol_innov,
        z_panel_filled=z_filled,
        oof_min_date=oof_min.strftime("%Y-%m-%d"),
        oof_max_date=oof_max.strftime("%Y-%m-%d"),
        n_oof_rows=int(len(df)),
        block_days=int(block_days),
        gamma_per_well=gamma_per_well,
        pooled_gamma=pooled_gamma,
    )


def _align_corr_model_to_wells(
    corr_model: ResidualCorrelationModel,
    target_wells: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract (phi_vec, chol_init, chol_innov, z_panel_aligned) for arbitrary target well list."""
    n_t = len(target_wells)
    if target_wells == corr_model.well_names:
        phi_vec = np.array([corr_model.phi_per_well[w] for w in target_wells], dtype=np.float64)
        return phi_vec, corr_model.chol_init, corr_model.chol_innov, corr_model.z_panel_filled

    idx_map = {w: i for i, w in enumerate(corr_model.well_names)}
    mean_phi = float(np.mean(list(corr_model.phi_per_well.values()))) if corr_model.phi_per_well else 0.5
    phi_vec = np.array([corr_model.phi_per_well.get(w, mean_phi) for w in target_wells], dtype=np.float64)
    corr_sub = np.eye(n_t, dtype=np.float64)
    t_oof = corr_model.z_panel_filled.shape[0]
    z_sub = np.zeros((t_oof, n_t), dtype=np.float64)
    for i, wi in enumerate(target_wells):
        if wi in idx_map:
            z_sub[:, i] = corr_model.z_panel_filled[:, idx_map[wi]]
            for j, wj in enumerate(target_wells):
                if wj in idx_map:
                    corr_sub[i, j] = corr_model.corr_matrix[idx_map[wi], idx_map[wj]]
    corr_sub = _project_psd_corr(corr_sub)
    sigma_eta = _project_psd_cov(corr_sub * (1.0 - np.outer(phi_vec, phi_vec)), eps=1e-5)
    return phi_vec, np.linalg.cholesky(corr_sub), np.linalg.cholesky(sigma_eta), z_sub


def simulate_correlated_cumulative_oil(
    pred_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    n_sims: int = 2000,
    seed: int = 42,
    method: str = "gaussian_ar1",
    block_days: int = 14,
    scale_factor: float = 1.0,
    sm3_to_bbl: float = SM3_TO_BBL,
    corr_model: Optional[ResidualCorrelationModel] = None,
    allow_in_sample_validation: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Simulate correlated multi-well cumulative oil distributions strictly from pre-cutoff OOF residuals.

    Supports:
      - `method="gaussian_ar1"`: Jensen-centered stationary cross-well VAR(1) Gaussian-copula log residuals
      - `method="gaussian_ar1_bias"`: transient-centered VAR(1) + correlated well-level persistent bias factor
        estimated strictly from pre-cutoff OOF 90-day blocks (captures multi-quarter drift without inflating P50)
      - `method="moving_block"`: empirically centered joint multi-well circular moving-block bootstrap
    """
    if method not in {"gaussian_ar1", "gaussian_ar1_bias", "moving_block"}:
        raise ValueError(
            f"Unsupported MC method: {method!r}. Use 'gaussian_ar1', 'gaussian_ar1_bias', or 'moving_block'."
        )

    df = pred_df.copy()
    df["target_date"] = pd.to_datetime(df["target_date"])
    oof_dates = pd.to_datetime(oof_df["target_date"])
    if not allow_in_sample_validation and oof_dates.max() >= df["target_date"].min():
        raise ValueError(
            f"Post-cutoff residual leakage detected: oof max target_date ({oof_dates.max()}) "
            f">= pred min target_date ({df['target_date'].min()})."
        )

    if corr_model is None:
        cutoff_str = None if allow_in_sample_validation else df["target_date"].min().strftime("%Y-%m-%d")
        corr_model = fit_residual_correlation_model(
            oof_df,
            cutoff_date=cutoff_str,
            block_days=block_days,
            seed=seed,
        )

    wells = sorted(df["well"].astype(str).unique().tolist())
    w_to_i = {w: i for i, w in enumerate(wells)}
    n_w = len(wells)
    phi_vec, chol_init, chol_innov, z_panel = _align_corr_model_to_wells(corr_model, wells)
    r_sub = chol_init @ chol_init.T
    if method == "gaussian_ar1_bias":
        gam_vec = np.array(
            [corr_model.gamma_per_well.get(w, corr_model.pooled_gamma) for w in wells],
            dtype=np.float64,
        )
    else:
        gam_vec = np.zeros(n_w, dtype=np.float64)

    d_min = df["target_date"].min()
    d_max = df["target_date"].max()
    cal_dates = pd.date_range(d_min, d_max, freq="D")
    t_len = len(cal_dates)

    rng = np.random.default_rng(seed)
    z_sim = np.empty((n_sims, t_len, n_w), dtype=np.float64)
    b_sim: Optional[np.ndarray] = None
    if method == "gaussian_ar1":
        cur = rng.standard_normal((n_sims, n_w)) @ chol_init.T
        z_sim[:, 0, :] = cur
        for t in range(1, t_len):
            eps = rng.standard_normal((n_sims, n_w)) @ chol_innov.T
            cur = cur * phi_vec + eps
            z_sim[:, t, :] = cur
    elif method == "gaussian_ar1_bias":
        phi_u = np.clip((phi_vec - gam_vec) / np.maximum(1.0 - gam_vec, 0.10), 0.0, 0.95)
        sigma_eta_u = _project_psd_cov(r_sub * (1.0 - np.outer(phi_u, phi_u)), eps=1e-5)
        chol_innov_u = np.linalg.cholesky(sigma_eta_u)
        r_bias = _project_psd_corr(0.5 * r_sub + 0.5 * np.eye(n_w, dtype=np.float64))
        chol_bias = np.linalg.cholesky(r_bias)
        b_sim = np.clip(rng.standard_normal((n_sims, n_w)) @ chol_bias.T, -3.5, 3.5)
        cur = rng.standard_normal((n_sims, n_w)) @ chol_init.T
        z_sim[:, 0, :] = cur
        for t in range(1, t_len):
            eps = rng.standard_normal((n_sims, n_w)) @ chol_innov_u.T
            cur = cur * phi_u + eps
            z_sim[:, t, :] = cur
    else:
        t_oof = z_panel.shape[0]
        if t_oof < 2:
            z_sim[:] = rng.standard_normal((n_sims, t_len, n_w)) @ chol_init.T
        else:
            b_len = max(1, min(int(block_days), t_oof))
            n_blocks = int(np.ceil(t_len / b_len))
            for s in range(n_sims):
                starts = rng.integers(0, t_oof, size=n_blocks)
                pos = 0
                for st in starts:
                    take = min(b_len, t_len - pos)
                    idx_b = (np.arange(take) + int(st)) % t_oof
                    z_sim[s, pos : pos + take, :] = z_panel[idx_b]
                    pos += take
                    if pos >= t_len:
                        break

    z_sim = np.clip(z_sim, -4.0, 4.0)

    mid_log, sig_lo, sig_hi = _extract_log_scales(df)
    t_idx = (df["target_date"] - d_min).dt.days.to_numpy(dtype=np.int64)
    w_idx = df["well"].astype(str).map(w_to_i).to_numpy(dtype=np.int64)

    lo_col = "oil_P90_cal" if "oil_P90_cal" in df.columns else "oil_P90_low"
    hi_col = "oil_P10_cal" if "oil_P10_cal" in df.columns else "oil_P10_high"

    # Accumulate per-well total draws (n_sims, W) and daily portfolio sums (n_sims, T)
    well_totals = np.zeros((n_sims, n_w), dtype=np.float64)
    field_daily_sim = np.zeros((n_sims, t_len), dtype=np.float64)
    for wi, w in enumerate(wells):
        mask = w_idx == wi
        if not mask.any():
            continue
        ti = t_idx[mask]
        ml = mid_log[mask][None, :]
        sl_1d, sh_1d = _cap_mc_log_scales(sig_lo[mask], sig_hi[mask], scale_factor=scale_factor)
        sl = sl_1d[None, :]
        sh = sh_1d[None, :]
        zw = z_sim[:, ti, wi]

        if method == "gaussian_ar1":
            sigma = np.where(zw >= 0.0, sh, sl)
            shift = _clipped_split_lognormal_log_shift(sl_1d, sh_1d)[None, :]
            log_y = np.clip(ml - shift + sigma * zw, ml + MC_LOG_CLIP_LO, ml + MC_LOG_CLIP_HI)
        elif method == "gaussian_ar1_bias" and b_sim is not None:
            su = float(np.sqrt(max(1.0 - gam_vec[wi], 0.0)))
            sb = float(np.sqrt(max(gam_vec[wi], 0.0)))
            bw = b_sim[:, wi : wi + 1]
            sig_u = np.where(zw >= 0.0, su * sh, su * sl)
            sig_b = np.where(bw >= 0.0, sb * sh, sb * sl)
            # Center daily transient multiplier on clipped support so E[exp(transient)] == 1.0
            shift_u = _clipped_split_lognormal_log_shift(su * sl_1d, su * sh_1d)[None, :]
            log_y = np.clip(ml - shift_u + (sig_u * zw + sig_b * bw), ml + MC_LOG_CLIP_LO, ml + MC_LOG_CLIP_HI)
        else:
            sigma = np.where(zw >= 0.0, sh, sl)
            if z_panel.shape[0] >= 2:
                shift_emp = _clipped_empirical_log_shift(z_panel[:, wi], sl_1d, sh_1d)[None, :]
            else:
                shift_emp = _clipped_split_lognormal_log_shift(sl_1d, sh_1d)[None, :]
            log_y = np.clip(ml - shift_emp + sigma * zw, ml + MC_LOG_CLIP_LO, ml + MC_LOG_CLIP_HI)

        p50_w = df["oil_P50_mid"].to_numpy(dtype=np.float64)[mask][None, :]
        y_ksm3 = np.where(p50_w > 0.0, np.exp(log_y), 0.0) / 1e3
        well_totals[:, wi] = y_ksm3.sum(axis=1)
        np.add.at(field_daily_sim, (slice(None), ti), y_ksm3)

    field_totals = field_daily_sim.sum(axis=1)
    cum_field_sim = np.cumsum(field_daily_sim, axis=1)
    cum_p90_mc = np.quantile(cum_field_sim, 0.10, axis=0)
    cum_p50_mc = np.quantile(cum_field_sim, 0.50, axis=0)
    cum_p10_mc = np.quantile(cum_field_sim, 0.90, axis=0)

    # Daily actual and naive perfectly-correlated cumulative curves
    daily_act = np.zeros(t_len, dtype=np.float64)
    daily_nlo = np.zeros(t_len, dtype=np.float64)
    daily_nhi = np.zeros(t_len, dtype=np.float64)
    np.add.at(daily_act, t_idx, df["oil_actual"].to_numpy(dtype=np.float64) / 1e3)
    np.add.at(daily_nlo, t_idx, df[lo_col].to_numpy(dtype=np.float64) / 1e3)
    np.add.at(daily_nhi, t_idx, df[hi_col].to_numpy(dtype=np.float64) / 1e3)

    order = (
        df.groupby("well")["oil_actual"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    rows = []
    for w in order:
        g = df[df["well"] == w]
        wi = w_to_i[str(w)]
        reg = str(g["regime"].iloc[0]) if "regime" in g.columns else "Continuous"
        act_k = float(g["oil_actual"].sum() / 1e3)
        p50_sum_k = float(g["oil_P50_mid"].sum() / 1e3)
        nlo_k = float(g[lo_col].sum() / 1e3)
        nhi_k = float(g[hi_col].sum() / 1e3)
        n_wid = nhi_k - nlo_k
        draws = well_totals[:, wi]
        p90_mc = float(np.quantile(draws, 0.10))
        p50_mc = float(np.quantile(draws, 0.50))
        p10_mc = float(np.quantile(draws, 0.90))
        mc_wid = p10_mc - p90_mc
        rows.append(
            {
                "Well": str(w),
                "Regime": reg,
                "Test Days": int(len(g)),
                "Actual (kSm3)": act_k,
                "Actual (kbbl)": act_k * sm3_to_bbl,
                "P50_daily_sum (kSm3)": p50_sum_k,
                "Sum_P90_cqr (kSm3)": nlo_k,
                "Sum_P10_cqr (kSm3)": nhi_k,
                "Naive_Width (kSm3)": n_wid,
                "P90_mc (kSm3)": p90_mc,
                "P50_mc (kSm3)": p50_mc,
                "P10_mc (kSm3)": p10_mc,
                "P90_mc (kbbl)": p90_mc * sm3_to_bbl,
                "P50_mc (kbbl)": p50_mc * sm3_to_bbl,
                "P10_mc (kbbl)": p10_mc * sm3_to_bbl,
                "MC_Width (kSm3)": mc_wid,
                "Width_Reduction (%)": (1.0 - mc_wid / max(n_wid, 1e-9)) * 100.0,
                "Actual_In_MC_Band": bool(p90_mc <= act_k <= p10_mc),
                "P50_Drift (%)": (p50_mc - p50_sum_k) / max(p50_sum_k, 1e-9) * 100.0,
                "Method": method,
                "Phi_AR1": float(phi_vec[wi]),
                "Gamma_Bias": float(gam_vec[wi]),
            }
        )

    tot_act = float(daily_act.sum())
    tot_p50_sum = float(df["oil_P50_mid"].sum() / 1e3)
    tot_nlo = float(daily_nlo.sum())
    tot_nhi = float(daily_nhi.sum())
    tot_n_wid = tot_nhi - tot_nlo
    tot_p90_mc = float(np.quantile(field_totals, 0.10))
    tot_p50_mc = float(np.quantile(field_totals, 0.50))
    tot_p10_mc = float(np.quantile(field_totals, 0.90))
    tot_mc_wid = tot_p10_mc - tot_p90_mc
    tot_row = {
        "Well": f"FIELD TOTAL ({len(order)} wells)",
        "Regime": "All",
        "Test Days": int(len(df)),
        "Actual (kSm3)": tot_act,
        "Actual (kbbl)": tot_act * sm3_to_bbl,
        "P50_daily_sum (kSm3)": tot_p50_sum,
        "Sum_P90_cqr (kSm3)": tot_nlo,
        "Sum_P10_cqr (kSm3)": tot_nhi,
        "Naive_Width (kSm3)": tot_n_wid,
        "P90_mc (kSm3)": tot_p90_mc,
        "P50_mc (kSm3)": tot_p50_mc,
        "P10_mc (kSm3)": tot_p10_mc,
        "P90_mc (kbbl)": tot_p90_mc * sm3_to_bbl,
        "P50_mc (kbbl)": tot_p50_mc * sm3_to_bbl,
        "P10_mc (kbbl)": tot_p10_mc * sm3_to_bbl,
        "MC_Width (kSm3)": tot_mc_wid,
        "Width_Reduction (%)": (1.0 - tot_mc_wid / max(tot_n_wid, 1e-9)) * 100.0,
        "Actual_In_MC_Band": bool(tot_p90_mc <= tot_act <= tot_p10_mc),
        "P50_Drift (%)": (tot_p50_mc - tot_p50_sum) / max(tot_p50_sum, 1e-9) * 100.0,
        "Method": method,
        "Phi_AR1": float(np.mean(phi_vec)),
        "Gamma_Bias": float(np.mean(gam_vec)),
    }
    summary_df = pd.concat([pd.DataFrame(rows), pd.DataFrame([tot_row])], ignore_index=True)

    sim_bundle: Dict[str, Any] = {
        "dates": cal_dates,
        "cum_actual": np.cumsum(daily_act),
        "cum_p90_mc": cum_p90_mc,
        "cum_p50_mc": cum_p50_mc,
        "cum_p10_mc": cum_p10_mc,
        "cum_naive_p90": np.cumsum(daily_nlo),
        "cum_naive_p10": np.cumsum(daily_nhi),
        "final_portfolio_draws": field_totals,
        "actual_total_ksm3": tot_act,
        "p90_mc_total_ksm3": tot_p90_mc,
        "p50_mc_total_ksm3": tot_p50_mc,
        "p10_mc_total_ksm3": tot_p10_mc,
        "naive_p90_total_ksm3": tot_nlo,
        "naive_p10_total_ksm3": tot_nhi,
        "method": method,
        "corr_model": corr_model,
    }
    return summary_df, sim_bundle


def validate_portfolio_mc_calibration(
    oof_df: pd.DataFrame,
    window_days: Sequence[int] = (30, 90),
    step_days: int = 7,
    n_sims: int = 500,
    seed: int = 42,
    methods: Sequence[str] = ("gaussian_ar1", "gaussian_ar1_bias", "moving_block"),
    block_days: int = 14,
    alpha: float = 0.20,
    causal_only: bool = True,
) -> pd.DataFrame:
    """Validate empirical 80% coverage of correlated portfolio MC on pre-cutoff rolling cumulative windows.

    When `causal_only=True` (default), enforces strictly forward-chaining fitting:
    every residual correlation model is fitted solely on rows with `target_date < window_start`,
    and windows with fewer than 40 prior rows or fewer than 30 prior calendar days are skipped
    (never falling back to future rows).
    """
    df = oof_df.copy()
    df["target_date"] = pd.to_datetime(df["target_date"])
    d_min = df["target_date"].min()
    d_max = df["target_date"].max()

    rows = []
    for method in methods:
        for w_days in window_days:
            w_end_max = d_max - pd.Timedelta(days=int(w_days) - 1)
            if w_end_max < d_min:
                continue
            starts = pd.date_range(d_min, w_end_max, freq=f"{int(step_days)}D")
            mc_covs, mc_widths, mc_wks, mc_drifts = [], [], [], []
            nai_covs, nai_widths = [], []
            for wi, st in enumerate(starts):
                en = st + pd.Timedelta(days=int(w_days) - 1)
                win_mask = (df["target_date"] >= st) & (df["target_date"] <= en)
                win_df = df.loc[win_mask]
                if len(win_df) < 15:
                    continue
                if causal_only:
                    fit_src = df.loc[df["target_date"] < st]
                    if len(fit_src) < 40 or int(fit_src["target_date"].nunique()) < 30:
                        continue
                    assert fit_src["target_date"].max() < st, (
                        f"Causal MC validation leak: max fit date {fit_src['target_date'].max()} >= window start {st}"
                    )
                else:
                    lwo_df = df.loc[~win_mask]
                    fit_src = lwo_df if len(lwo_df) >= 40 else df
                cm = fit_residual_correlation_model(
                    fit_src,
                    block_days=block_days,
                    seed=seed + wi,
                )
                sum_df, _ = simulate_correlated_cumulative_oil(
                    win_df,
                    fit_src,
                    n_sims=n_sims,
                    seed=seed + wi,
                    method=method,
                    block_days=block_days,
                    corr_model=cm,
                    allow_in_sample_validation=not causal_only,
                )
                tot = sum_df.iloc[-1]
                act = float(tot["Actual (kSm3)"])
                p90 = float(tot["P90_mc (kSm3)"])
                p10 = float(tot["P10_mc (kSm3)"])
                nlo = float(tot["Sum_P90_cqr (kSm3)"])
                nhi = float(tot["Sum_P10_cqr (kSm3)"])

                mc_covs.append(1.0 if p90 <= act <= p10 else 0.0)
                mc_widths.append(p10 - p90)
                mc_drifts.append(float(tot["P50_Drift (%)"]))
                below = max(p90 - act, 0.0)
                above = max(act - p10, 0.0)
                mc_wks.append((p10 - p90) + (2.0 / alpha) * (below + above))
                nai_covs.append(1.0 if nlo <= act <= nhi else 0.0)
                nai_widths.append(nhi - nlo)

            if not mc_covs:
                continue
            rows.append(
                {
                    "Method": method,
                    "Window (days)": int(w_days),
                    "N Windows": int(len(mc_covs)),
                    "MC Cov 80 (%)": float(np.mean(mc_covs) * 100.0),
                    "MC Mean Width (kSm3)": float(np.mean(mc_widths)),
                    "MC Winkler (kSm3)": float(np.mean(mc_wks)),
                    "Mean P50 Drift (%)": float(np.mean(mc_drifts)),
                    "Naive Cov 80 (%)": float(np.mean(nai_covs) * 100.0),
                    "Naive Mean Width (kSm3)": float(np.mean(nai_widths)),
                    "Target Cov (%)": (1.0 - alpha) * 100.0,
                }
            )
    return pd.DataFrame(rows)


def evaluate_blind_rolling_portfolio_mc(
    pred_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    window_days: Sequence[int] = (30, 90),
    step_days: int = 7,
    n_sims: int = 500,
    seed: int = 42,
    methods: Sequence[str] = ("gaussian_ar1", "gaussian_ar1_bias", "moving_block"),
    block_days: int = 14,
    alpha: float = 0.20,
) -> pd.DataFrame:
    """Evaluate pre-cutoff-fitted Portfolio MC strictly out-of-sample on blind-test rolling windows."""
    te_df = pred_df.copy()
    te_df["target_date"] = pd.to_datetime(te_df["target_date"])
    oof_dates = pd.to_datetime(oof_df["target_date"])
    if oof_dates.max() >= te_df["target_date"].min():
        raise ValueError(
            f"Post-cutoff residual leakage detected: oof max target_date ({oof_dates.max()}) "
            f">= blind-test min target_date ({te_df['target_date'].min()})."
        )

    cutoff_str = te_df["target_date"].min().strftime("%Y-%m-%d")
    cm = fit_residual_correlation_model(
        oof_df,
        cutoff_date=cutoff_str,
        block_days=block_days,
        seed=seed,
    )
    d_min = te_df["target_date"].min()
    d_max = te_df["target_date"].max()

    rows = []
    for method in methods:
        for w_days in window_days:
            w_end_max = d_max - pd.Timedelta(days=int(w_days) - 1)
            if w_end_max < d_min:
                continue
            starts = pd.date_range(d_min, w_end_max, freq=f"{int(step_days)}D")
            mc_covs, mc_widths, mc_wks, mc_drifts = [], [], [], []
            nai_covs, nai_widths = [], []
            for wi, st in enumerate(starts):
                en = st + pd.Timedelta(days=int(w_days) - 1)
                win_df = te_df.loc[(te_df["target_date"] >= st) & (te_df["target_date"] <= en)]
                if len(win_df) < 15:
                    continue
                sum_df, _ = simulate_correlated_cumulative_oil(
                    win_df,
                    oof_df,
                    n_sims=n_sims,
                    seed=seed + wi,
                    method=method,
                    block_days=block_days,
                    corr_model=cm,
                )
                tot = sum_df.iloc[-1]
                act = float(tot["Actual (kSm3)"])
                p90 = float(tot["P90_mc (kSm3)"])
                p10 = float(tot["P10_mc (kSm3)"])
                nlo = float(tot["Sum_P90_cqr (kSm3)"])
                nhi = float(tot["Sum_P10_cqr (kSm3)"])
                mc_covs.append(1.0 if p90 <= act <= p10 else 0.0)
                mc_widths.append(p10 - p90)
                mc_drifts.append(float(tot["P50_Drift (%)"]))
                below = max(p90 - act, 0.0)
                above = max(act - p10, 0.0)
                mc_wks.append((p10 - p90) + (2.0 / alpha) * (below + above))
                nai_covs.append(1.0 if nlo <= act <= nhi else 0.0)
                nai_widths.append(nhi - nlo)

            if not mc_covs:
                continue
            rows.append(
                {
                    "Method": method,
                    "Window (days)": int(w_days),
                    "N Windows": int(len(mc_covs)),
                    "MC Cov 80 (%)": float(np.mean(mc_covs) * 100.0),
                    "MC Mean Width (kSm3)": float(np.mean(mc_widths)),
                    "MC Winkler (kSm3)": float(np.mean(mc_wks)),
                    "Mean P50 Drift (%)": float(np.mean(mc_drifts)),
                    "Naive Cov 80 (%)": float(np.mean(nai_covs) * 100.0),
                    "Naive Mean Width (kSm3)": float(np.mean(nai_widths)),
                    "Target Cov (%)": (1.0 - alpha) * 100.0,
                }
            )
    return pd.DataFrame(rows)


# ============================================================================
# Coupled Calendar-Day Monte Carlo (Uptime x Active Rate)
# ============================================================================


@dataclass
class UptimeStochasticModel:
    """Strictly pre-cutoff stochastic uptime model (Markov turnaround + circular block panel)."""

    well_names: List[str]
    p_on_to_on: Dict[str, float]
    p_off_to_on: Dict[str, float]
    rho_per_well: Dict[str, float]
    n_on_trans: Dict[str, int]
    n_off_trans: Dict[str, int]
    stationary_active: Dict[str, float]
    partial_day_samples: Dict[str, np.ndarray]
    mean_cond_uptime: Dict[str, float]
    turnaround_prob: float
    u_panel: np.ndarray
    panel_mean_per_well: Dict[str, float]
    oof_min_date: str
    oof_max_date: str
    n_oof_rows: int
    block_days: int = 14
    u_err_panel: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    sigma_u_bias_per_well: Dict[str, float] = field(default_factory=dict)
    pooled_sigma_u_bias: float = 0.0
    u_err_corr_matrix: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=np.float64))
    u_err_mean_per_well: Dict[str, float] = field(default_factory=dict)


def _align_uptime_mean(u_raw: np.ndarray, target_u: np.ndarray) -> np.ndarray:
    """Piecewise-linear [0, 1] mean alignment so mean_s(u[:, t]) == target_u[t] without clipping bias."""
    u = np.clip(np.asarray(u_raw, dtype=np.float64), 0.0, 1.0)
    tgt = np.clip(np.asarray(target_u, dtype=np.float64), 0.0, 1.0)
    mu = u.mean(axis=0)
    out = np.empty_like(u)
    scale_down = tgt <= mu
    # Avoid division by zero when empirical mean is near 0 or 1
    down_factor = np.where(mu > 1e-6, tgt / np.maximum(mu, 1e-6), 0.0)
    up_factor = np.where((1.0 - mu) > 1e-6, (1.0 - tgt) / np.maximum(1.0 - mu, 1e-6), 0.0)
    down_vals = u * down_factor[None, :]
    up_vals = 1.0 - (1.0 - u) * up_factor[None, :]
    out = np.where(scale_down[None, :], down_vals, up_vals)
    # Exact fallback if empirical column is degenerate at 0 or 1 while target differs
    deg_lo = (mu <= 1e-6) & (tgt > 1e-6)
    deg_hi = (mu >= 1.0 - 1e-6) & (tgt < 1.0 - 1e-6)
    if np.any(deg_lo):
        out[:, deg_lo] = tgt[None, deg_lo]
    if np.any(deg_hi):
        out[:, deg_hi] = tgt[None, deg_hi]
    return np.clip(out, 0.0, 1.0)


def fit_uptime_stochastic_model(
    oof_uptime_df: pd.DataFrame,
    cutoff_date: Optional[str] = None,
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
                f"Post-cutoff uptime leakage detected: oof max target_date ({oof_max}) "
                f">= cutoff ({cutoff_ts})."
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

    u_panel_df = (
        df.pivot_table(index="target_date", columns="well", values="_u", aggfunc="mean")
        .reindex(index=cal_idx, columns=wells)
    )
    a_panel_df = (
        df.pivot_table(index="target_date", columns="well", values="_act", aggfunc="mean")
        .reindex(index=cal_idx, columns=wells)
    )
    e_panel_df = (
        df.pivot_table(index="target_date", columns="well", values="_u_err", aggfunc="mean")
        .reindex(index=cal_idx, columns=wells)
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

    p_on_to_on: Dict[str, float] = {}
    p_off_to_on: Dict[str, float] = {}
    rho_per_well: Dict[str, float] = {}
    n_on_trans: Dict[str, int] = {}
    n_off_trans: Dict[str, int] = {}
    stationary_active: Dict[str, float] = {}
    partial_day_samples: Dict[str, np.ndarray] = {}
    mean_cond_uptime: Dict[str, float] = {}
    panel_mean_per_well: Dict[str, float] = {}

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
        prev_on = (a_w[:-1][ok_tr] >= 0.5)
        next_on = (a_w[1:][ok_tr] >= 0.5)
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
    u_err_mean_per_well: Dict[str, float] = {}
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
    raw_sigmas: Dict[str, float] = {}
    blk_counts: Dict[str, int] = {}
    for w in wells:
        gw = df[df["well"].astype(str) == w]
        b_means: List[float] = []
        for _, gb in gw.groupby("_blk30"):
            if len(gb) < 15:
                continue
            b_means.append(float(gb["_u_err"].mean()))
        if len(b_means) >= 2:
            raw_sigmas[w] = float(np.clip(np.std(b_means, ddof=1), 0.0, 0.30))
            blk_counts[w] = len(b_means)
    pooled_sigma_u_bias = float(np.mean(list(raw_sigmas.values()))) if raw_sigmas else 0.0
    sigma_u_bias_per_well: Dict[str, float] = {}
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
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    sl_map: Dict[str, float] = {}
    sh_map: Dict[str, float] = {}
    for w in np.unique(oof_wells):
        mw = oof_wells == w
        sl_map[str(w)] = float(np.median(oof_sl[mw])) if mw.any() else med_sl_global
        sh_map[str(w)] = float(np.median(oof_sh[mw])) if mw.any() else med_sh_global
    wells_col = cal_df["well"].astype(str).tolist()
    sig_lo = np.array([max(sl_map.get(w, med_sl_global), 0.02) for w in wells_col], dtype=np.float64)
    sig_hi = np.array([max(sh_map.get(w, med_sh_global), 0.02) for w in wells_col], dtype=np.float64)
    return mid_log, sig_lo, sig_hi


def _align_uptime_panel_to_wells(
    uptime_model: UptimeStochasticModel,
    target_wells: List[str],
) -> np.ndarray:
    """Align pre-cutoff daily uptime panel columns to target well order."""
    if target_wells == uptime_model.well_names:
        return uptime_model.u_panel
    idx_map = {w: i for i, w in enumerate(uptime_model.well_names)}
    t_oof = uptime_model.u_panel.shape[0]
    default_u = (
        float(np.mean(list(uptime_model.panel_mean_per_well.values())))
        if uptime_model.panel_mean_per_well
        else 0.9
    )
    u_sub = np.full((t_oof, len(target_wells)), default_u, dtype=np.float64)
    for i, w in enumerate(target_wells):
        if w in idx_map:
            u_sub[:, i] = uptime_model.u_panel[:, idx_map[w]]
    return np.clip(u_sub, 0.0, 1.0)


def _align_uptime_err_model_to_wells(
    uptime_model: UptimeStochasticModel,
    target_wells: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    has_corr = (
        uptime_model.u_err_corr_matrix.ndim == 2
        and uptime_model.u_err_corr_matrix.shape[0] == len(uptime_model.well_names)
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
    uptime_model: Optional[UptimeStochasticModel] = None,
    corr_model: Optional[ResidualCorrelationModel] = None,
    allow_in_sample_validation: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Simulate coupled calendar-day booked oil paths: V_sim = u_sim * r_sim.

    Strict temporal causality: unless ``allow_in_sample_validation=True``, both
    ``oof_uptime_df`` and ``oof_rate_df`` must strictly precede
    ``cal_pred_df['target_date'].min()``.
    """
    if uptime_method not in {"markov_turnaround", "moving_block_uptime"}:
        raise ValueError(
            f"Unsupported uptime_method: {uptime_method!r}. "
            "Use 'markov_turnaround' or 'moving_block_uptime'."
        )
    if rate_method not in {"gaussian_ar1", "gaussian_ar1_bias", "moving_block"}:
        raise ValueError(
            f"Unsupported rate_method: {rate_method!r}. "
            "Use 'gaussian_ar1', 'gaussian_ar1_bias', or 'moving_block'."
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
        uptime_model = fit_uptime_stochastic_model(
            oof_uptime_df, cutoff_date=cutoff_str, block_days=block_days
        )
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
    b_sim: Optional[np.ndarray] = None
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

    order = (
        df.groupby("well")["booked_oil_actual"]
        .sum()
        .sort_values(ascending=False)
        .index.tolist()
    )
    rows = []
    for w in order:
        g = df[df["well"] == w]
        wi = w_to_i[str(w)]
        reg = str(g["regime"].iloc[0]) if "regime" in g.columns else "Continuous"
        act_k = float(g["booked_oil_actual"].sum() / 1e3)
        det_k = float((np.clip(g[u_col_name].to_numpy(dtype=np.float64), 0.0, 1.0) * np.clip(g["stage2_oil_24h_hat"].to_numpy(dtype=np.float64), 0.0, None)).sum() / 1e3)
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

    sim_bundle: Dict[str, Any] = {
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
    scores: Dict[str, Tuple[int, float, float]] = {}
    for meth, g in val_df.groupby("Uptime Method"):
        drift_ok = 0
        if "Mean P50 Drift (%)" in g.columns:
            mean_abs_drift = float(np.mean(np.abs(g["Mean P50 Drift (%)"].to_numpy(dtype=np.float64))))
            drift_ok = 0 if mean_abs_drift <= 2.5 else 1
        scores[str(meth)] = (
            drift_ok,
            float(np.mean(np.abs(g["MC Cov 80 (%)"].to_numpy(dtype=np.float64) - 80.0))),
            float(np.mean(g["MC Winkler (kSm3)"].to_numpy(dtype=np.float64))),
        )
    return min(scores, key=lambda k: scores[k]) if scores else default_method


def validate_calendar_mc_calibration(
    cal_oof_df: pd.DataFrame,
    oof_rate_df: Optional[pd.DataFrame] = None,
    window_days: Sequence[int] = (30, 90),
    step_days: int = 7,
    n_sims: int = 500,
    seed: int = 42,
    uptime_methods: Sequence[str] = ("markov_turnaround", "moving_block_uptime"),
    rate_method: str = "gaussian_ar1_bias",
    block_days: int = 14,
    alpha: float = 0.20,
    causal_only: bool = True,
    uptime_history_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, str]:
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
                    fit_up = up_hist.loc[up_hist["target_date"] != st] if len(up_hist) > 40 else up_hist
                    fit_rt = rate_src.loc[rate_src["target_date"] != st] if len(rate_src) > 40 else rate_src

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
