"""Strictly causal Conformalized Quantile Regression (CQR) + Adaptive Conformal Inference (ACI)."""

from __future__ import annotations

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
    arr = arr[np.isfinite(arr)]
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
    warmup_df: pd.DataFrame | None = None,
    asymmetric: bool = False,
    max_oil_cap: float | None = None,
    oil_score_mask_col: str | None = None,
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
    oil_cap_val: float | None = None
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
    warm: pd.DataFrame | None = None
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
                            so_hist: np.ndarray | None = so_avail[-max_hist:]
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
                            alpha_o_lo_t = float(
                                np.clip(alpha_o_lo_t + aci_gamma * (alpha_half - miss_o_lo), 0.01, 0.25)
                            )
                            alpha_o_hi_t = float(
                                np.clip(alpha_o_hi_t + aci_gamma * (alpha_half - miss_o_hi), 0.01, 0.25)
                            )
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
                            slo_o_h: np.ndarray | None = slo_avail[-max_hist:]
                            shi_o_h: np.ndarray | None = shi_avail[-max_hist:]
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
    order = pred_df.groupby("well")["oil_actual"].mean().sort_values(ascending=False).index.tolist()
    rows = []
    for w in order:
        g = pred_df[pred_df["well"] == w]
        reg = g["regime"].iloc[0] if "regime" in g.columns else "Continuous"
        act_k = float(g["oil_actual"].sum() / 1e3)
        nai_k = float(g["anchor_oil"].sum() / 1e3)
        p50_k = float(g["oil_P50_mid"].sum() / 1e3)
        p90_k = (
            float(g["oil_P90_cal"].sum() / 1e3) if "oil_P90_cal" in g.columns else float(g["oil_P90_low"].sum() / 1e3)
        )
        p10_k = (
            float(g["oil_P10_cal"].sum() / 1e3) if "oil_P10_cal" in g.columns else float(g["oil_P10_high"].sum() / 1e3)
        )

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
