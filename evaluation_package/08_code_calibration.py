"""Strictly causal Conformalized Quantile Regression (CQR) + Adaptive Conformal Inference (ACI)."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

SM3_TO_BBL = 6.28981077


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


def apply_causal_cqr_aci(
    pred_df: pd.DataFrame,
    horizon_days: int = 30,
    alpha: float = 0.20,
    min_hist: int = 25,
    max_hist: int = 90,
    use_aci: bool = True,
    aci_gamma: float = 0.02,
    warmup_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Apply strictly causal CQR + ACI band calibration with full non-crossing guarantees.

    When `warmup_df` is supplied, it MUST contain strictly out-of-sample pre-test validation
    predictions with `warmup_df['target_date'].max() < pred_df['target_date'].min()`.
    Only outcomes with `target_date <= current_target_date - horizon_days` are ever accessed.
    """
    df = _enforce_raw_monotonicity(pred_df)
    df["target_date"] = pd.to_datetime(df["target_date"])
    if "lag_date" in df.columns:
        df["lag_date"] = pd.to_datetime(df["lag_date"])
    df = df.sort_values(["well", "target_date"]).reset_index(drop=True)

    so_pred, sw_pred, llo_pred, lhi_pred = _compute_cqr_scores(df)
    df["_so"] = so_pred
    df["_sw"] = sw_pred
    df["_llo"] = llo_pred
    df["_lhi"] = lhi_pred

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
        so_w, sw_w, _, _ = _compute_cqr_scores(warm)
        warm["_so"] = so_w
        warm["_sw"] = sw_w
        global_pool_df = pd.concat(
            [warm[["target_date", "_so", "_sw"]], df[["target_date", "_so", "_sw"]]],
            ignore_index=True,
        )
    else:
        global_pool_df = df[["target_date", "_so", "_sw"]].copy()

    g_sort = np.argsort(global_pool_df["target_date"].to_numpy(), kind="mergesort")
    gd_s = global_pool_df["target_date"].to_numpy()[g_sort]
    g_score_o = global_pool_df["_so"].to_numpy()[g_sort]
    g_score_w = global_pool_df["_sw"].to_numpy()[g_sort]

    cal_o_lo = df["oil_P90_low"].to_numpy(dtype=np.float64).copy()
    cal_o_hi = df["oil_P10_high"].to_numpy(dtype=np.float64).copy()
    cal_w_lo = df["wc_P90_low"].to_numpy(dtype=np.float64).copy()
    cal_w_hi = df["wc_P10_high"].to_numpy(dtype=np.float64).copy()
    cal_src = np.full(len(df), "raw", dtype=object)

    h_delta = np.timedelta64(int(horizon_days), "D")

    for well, grp in df.groupby("well", sort=False):
        w_idx = grp.index.to_numpy()
        wd = grp["target_date"].to_numpy()
        w_so = grp["_so"].to_numpy()
        w_sw = grp["_sw"].to_numpy()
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
            wm_so = w_warm["_so"].to_numpy()
            wm_sw = w_warm["_sw"].to_numpy()
            all_wd = np.concatenate([wm_dates, wd])
            all_so = np.concatenate([wm_so, w_so])
            all_sw = np.concatenate([wm_sw, w_sw])
            n_wm = len(wm_dates)
        else:
            all_wd = wd
            all_so = w_so
            all_sw = w_sw
            n_wm = 0

        alpha_o_t = float(alpha)
        alpha_w_t = float(alpha)
        resolved_ptr = 0  # Tracks resolved predictions inside pred_df only (strictly causal)

        for j, row_i in enumerate(w_idx):
            cutoff_dt = wd[j] - h_delta
            k_pred = int(np.searchsorted(wd, cutoff_dt, side="right"))

            # Update ACI effective miscoverage rate only from newly resolved past predictions
            if use_aci:
                while resolved_ptr < k_pred:
                    prev_row = w_idx[resolved_ptr]
                    miss_o = 0.0 if (cal_o_lo[prev_row] <= o_act_w[resolved_ptr] <= cal_o_hi[prev_row]) else 1.0
                    miss_w = 0.0 if (cal_w_lo[prev_row] <= wc_act_w[resolved_ptr] <= cal_w_hi[prev_row]) else 1.0
                    alpha_o_t = float(np.clip(alpha_o_t + aci_gamma * (alpha - miss_o), 0.02, 0.50))
                    alpha_w_t = float(np.clip(alpha_w_t + aci_gamma * (alpha - miss_w), 0.02, 0.50))
                    resolved_ptr += 1

            k_all = int(np.searchsorted(all_wd, cutoff_dt, side="right"))
            if k_all >= min_hist:
                s0 = max(0, k_all - max_hist)
                so_hist = all_so[s0:k_all]
                sw_hist = all_sw[s0:k_all]
                tag = "well_cqr_aci" if use_aci else "well_cqr"
                if n_wm > 0 and k_pred < min_hist:
                    tag += "_warm"
                cal_src[row_i] = tag
            else:
                kg = int(np.searchsorted(gd_s, cutoff_dt, side="right"))
                if kg >= min_hist:
                    sg0 = max(0, kg - max_hist * 3)
                    so_hist = g_score_o[sg0:kg]
                    sw_hist = g_score_w[sg0:kg]
                    tag = "field_cqr_aci" if use_aci else "field_cqr"
                    if n_wm > 0 and k_pred < min_hist:
                        tag += "_warm"
                    cal_src[row_i] = tag
                else:
                    continue

            # Conformalized Oil Band (log space) with strict non-crossing guard P90 <= P50 <= P10
            q_o = conformal_quantile(so_hist, alpha_o_t)
            raw_log_w = max(0.0, float(lhi_raw[j] - llo_raw[j]))
            q_o_eff = max(q_o, -0.45 * raw_log_w)
            new_lo_o = float(np.exp(np.clip(llo_raw[j] - q_o_eff, -5.0, 15.0)))
            new_hi_o = float(np.exp(np.clip(lhi_raw[j] + q_o_eff, -5.0, 15.0)))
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

    df = df.drop(columns=["_so", "_sw", "_llo", "_lhi"])
    df["oil_P90_cal"] = cal_o_lo
    df["oil_P10_cal"] = cal_o_hi
    df["wc_P90_cal"] = cal_w_lo
    df["wc_P10_cal"] = cal_w_hi
    df["cal_source"] = cal_src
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
