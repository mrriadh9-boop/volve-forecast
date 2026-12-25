"""Norne head-to-head benchmark: OPM Flow vs. analytical physics and probabilistic ML.

Strictly Windows/CI-safe (zero hard ``resdata`` or ``opm`` imports). All models consume ONLY
observed producer/injector history — never OPM-simulated oil rates, water cuts, or WBHP.

Two explicitly separated modes share the exact monthly volume-weighted cohort
(10 scored producers, 4 excluded, T_cut = 2005-09-01, 15 blind months, conserved
``field_cum_oil_obs_ksm3 = 3450.4446 kSm3``):
- Mode 1: Pure 15-month open-loop forecast from ``T_cut`` (direct OPM Flow parity).
- Mode 2: Rolling causal multi-horizon benchmark (``H=1`` & ``H=3`` months) with 3-fold
  expanding pre-cutoff CV, strictly causal CQR+ACI, and monthly Jensen-centered Portfolio MC.
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import re
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.optimize import least_squares, minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

from volve.calibration import (
    MC_LOG_CLIP_HI,
    MC_LOG_CLIP_LO,
    _cap_mc_log_scales,
    _clipped_split_lognormal_log_shift,
    _extract_log_scales,
    _project_psd_corr,
    _project_psd_cov,
    apply_causal_cqr_aci,
)
from volve.config import ModelConfig, seed_everything
from volve.evaluation import winkler_interval_score
from volve.models import (
    RollingCausalDCABaseline,
    SingleTargetQuantileGRU,
    SingleTargetQuantileTCN,
    blend_quantile_predictions,
    predict_torch_model,
    train_torch_model,
)
from volve.opm_norne import (
    FLOWING_OIL_RATE_THRESHOLD_SM3D,
    NORNE_DEFAULT_TCUT,
    aggregate_summary_to_monthly,
    compute_norne_opm_scoreboard,
)
from volve.physics import (
    KovalFractionalFlowModel,
    _crm_exp_filter,
    _project_capped_simplex,
)

# ---------------------------------------------------------------------------
# Locked Norne Benchmark Constants
# ---------------------------------------------------------------------------

NORNE_TCUT: str = NORNE_DEFAULT_TCUT.isoformat()
NORNE_SCORED_WELLS: Tuple[str, ...] = (
    "B-1H",
    "B-2H",
    "B-3H",
    "B-4DH",
    "D-1CH",
    "D-2H",
    "D-4AH",
    "E-1H",
    "E-2AH",
    "E-3CH",
)
NORNE_CONTINUOUS_WELLS: Tuple[str, ...] = (
    "B-2H",
    "B-4DH",
    "D-1CH",
    "D-2H",
    "E-1H",
    "E-3CH",
)
NORNE_INTERMITTENT_WELLS: Tuple[str, ...] = (
    "B-1H",
    "B-3H",
    "D-4AH",
    "E-2AH",
)
NORNE_EXCLUDED_WELLS: Tuple[str, ...] = (
    "B-1AH",
    "B-1BH",
    "D-3BH",
    "K-3H",
)
NORNE_INJECTOR_WELLS: Tuple[str, ...] = (
    "C-1H",
    "C-2H",
    "C-3H",
    "C-4AH",
    "C-4H",
    "F-1H",
    "F-2H",
    "F-3H",
    "F-4H",
)
NORNE_REGIME_MAP: Dict[str, str] = {
    w: ("continuous" if w in NORNE_CONTINUOUS_WELLS else "intermittent")
    for w in NORNE_SCORED_WELLS
}

# Approximate reservoir gas formation volume factor (rm3/Sm3) at ~250 bar for WAG voidage equivalence
BG_RES_EQUIV: float = 0.004

# Reference Colab CPU High-RAM wall-clock seconds: (history_ckpt_sec, restart_sec, total_sec)
OPM_RUNTIME_SEC: Dict[str, Tuple[float, float, float]] = {
    "wconhist_oracle": (215.42, 0.0, 215.42),
    "opm_blind_bhp_frozen_inj": (215.42, 24.83, 240.25),
    "opm_blind_lrat_frozen_inj": (215.42, 34.21, 249.63),
    "opm_oracle_inj_bhp": (215.42, 39.85, 255.27),
}

# Symmetric target / inverse log1p-delta bounds for Mode 2 Stage-2 oil training
OIL_DELTA_CLIP_LO: float = -8.5
OIL_DELTA_CLIP_HI: float = 2.0


def _load_opm_runtime_sec(opm_dir: Optional[Path | str]) -> Dict[str, Tuple[float, float, float]]:
    """Parse OPM case timings from opm_report.md when available."""
    timings = dict(OPM_RUNTIME_SEC)
    if opm_dir is None:
        return timings
    report_path = Path(opm_dir) / "opm_report.md"
    if not report_path.is_file():
        return timings
    try:
        text = report_path.read_text(encoding="utf-8")
        m = re.search(r"Case Timings \(s\):\s*`(\{[^}]+\})`", text)
        if m:
            parsed = ast.literal_eval(m.group(1))
            if isinstance(parsed, dict) and "case0_hist_ref" in parsed:
                h_sec = float(parsed["case0_hist_ref"])
                timings["wconhist_oracle"] = (h_sec, 0.0, h_sec)
                for cn in ("opm_blind_bhp_frozen_inj", "opm_blind_lrat_frozen_inj", "opm_oracle_inj_bhp"):
                    if cn in parsed:
                        r_sec = float(parsed[cn])
                        timings[cn] = (h_sec, r_sec, h_sec + r_sec)
    except (OSError, ValueError, SyntaxError, TypeError) as exc:
        warnings.warn(
            f"Failed to parse OPM runtime timings from {report_path} ({type(exc).__name__}: {exc}); "
            "falling back to default OPM_RUNTIME_SEC.",
            UserWarning,
            stacklevel=2,
        )
    return timings

# Pre-cutoff 3-fold expanding CV windows (strictly < 2005-09-01; 6 months each)
DEFAULT_CV_FOLDS: Tuple[Tuple[str, str], ...] = (
    ("2004-03-01", "2004-08-01"),
    ("2004-09-01", "2005-02-01"),
    ("2005-03-01", "2005-08-01"),
)

# Minimum calendar-day lag matching exact month-level H-step causal delay across 28–31d months:
# H=1m: min 1-month span is 28d (Feb); 2006-03-01 - 28d = 2006-02-01 <= 2006-02-01, excludes 2006-03-01.
# H=3m: min 3-month span is 89d (Feb+Mar+Apr=28+31+30), max 2-month span is 62d -> 88d strictly excludes m-2, m-1, m.
CAUSAL_CQR_HORIZON_DAYS: Dict[int, int] = {1: 28, 3: 88}


# ---------------------------------------------------------------------------
# Data Loading, Injector Extraction & Ground-Truth Conservation
# ---------------------------------------------------------------------------


def extract_norne_injector_monthly(
    raw_summary_csv: Path | str,
    out_csv: Optional[Path | str] = None,
    injector_wells: Sequence[str] = NORNE_INJECTOR_WELLS,
    bg_res_equiv: float = BG_RES_EQUIV,
) -> pd.DataFrame:
    """Extract compact monthly water/gas injection rates for Norne injectors from raw summary CSV."""
    df_hist = pd.read_csv(raw_summary_csv, index_col=0)
    df_hist.index = pd.to_datetime(df_hist.index, format="mixed")
    inj_long = aggregate_summary_to_monthly(df_hist, wells=list(injector_wells), include_history=False)
    inj_long["month_start"] = pd.to_datetime(inj_long["month_start"])

    # Use cumulative monthly volumes divided by days_in_period for exact volume-weighted rates
    days = inj_long["days_in_period"].clip(lower=1e-9)
    inj_long["winj_rate"] = inj_long["winj_vol_sim"] / days
    inj_long["ginj_rate"] = inj_long["ginj_vol_sim"] / days
    inj_long["tot_inj_rate"] = inj_long["winj_rate"] + float(bg_res_equiv) * inj_long["ginj_rate"]

    months = sorted(inj_long["month_start"].unique())
    days_map = inj_long.groupby("month_start")["days_in_period"].first()
    wide = pd.DataFrame({"month_start": months})
    wide["days_in_period"] = [float(days_map.loc[m]) for m in months]

    field_w = np.zeros(len(months), dtype=np.float64)
    field_g = np.zeros(len(months), dtype=np.float64)
    for w in injector_wells:
        gw = inj_long.loc[inj_long["well"] == w].set_index("month_start").reindex(months)
        wr = gw["winj_rate"].fillna(0.0).to_numpy(dtype=np.float64)
        gr = gw["ginj_rate"].fillna(0.0).to_numpy(dtype=np.float64)
        tr = wr + float(bg_res_equiv) * gr
        wide[f"winj_rate::{w}"] = wr
        wide[f"ginj_rate::{w}"] = gr
        wide[f"tot_inj_rate::{w}"] = tr
        field_w += wr
        field_g += gr

    wide["field_winj_rate"] = field_w
    wide["field_ginj_rate"] = field_g
    wide["field_tot_inj_rate"] = field_w + float(bg_res_equiv) * field_g

    if out_csv is not None:
        out_p = Path(out_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        wide_save = wide.copy()
        wide_save["month_start"] = wide_save["month_start"].dt.strftime("%Y-%m-%d")
        wide_save.to_csv(out_p, index=False)
    return wide


def load_norne_panels(
    norne_dir: Path | str = "outputs/norne",
    raw_summary_csv: Optional[Path | str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load verified monthly observed producer panel and lightweight injector monthly table."""
    d = Path(norne_dir)
    obs = pd.read_csv(d / "observed_monthly.csv")
    obs["month_start"] = pd.to_datetime(obs["month_start"], format="mixed")
    obs = obs.sort_values(["well", "month_start"]).reset_index(drop=True)

    inj_csv = d / "injector_monthly.csv"
    if inj_csv.is_file():
        inj = pd.read_csv(inj_csv)
        inj["month_start"] = pd.to_datetime(inj["month_start"], format="mixed")
        inj = inj.sort_values("month_start").reset_index(drop=True)
    elif raw_summary_csv is not None and Path(raw_summary_csv).is_file():
        inj = extract_norne_injector_monthly(raw_summary_csv, out_csv=inj_csv)
    else:
        raise FileNotFoundError(
            f"Neither {inj_csv} nor raw summary {raw_summary_csv} exists to supply Norne injector rates."
        )
    return obs, inj


def assert_norne_obs_conservation(
    scoreboard_df: pd.DataFrame,
    obs_monthly: pd.DataFrame,
    eval_wells: Sequence[str] = NORNE_SCORED_WELLS,
    t_cut: str | dt.date | pd.Timestamp = NORNE_TCUT,
    tol_ksm3: float = 1e-3,
) -> float:
    """Assert every blind scoreboard row shares exact observed cumulative oil (kSm3)."""
    obs = obs_monthly.copy()
    obs["month_start"] = pd.to_datetime(obs["month_start"], format="mixed")
    t_cut_ts = pd.Timestamp(t_cut)
    mask = (obs["month_start"] >= t_cut_ts) & (obs["well"].isin(list(eval_wells)))
    expected_ksm3 = float(obs.loc[mask, "oil_vol_obs"].sum() / 1000.0)

    for _, row in scoreboard_df.iterrows():
        got = float(row["field_cum_oil_obs_ksm3"])
        label = row.get("case_name", row.get("model", "unknown"))
        if not np.isfinite(got) or abs(got - expected_ksm3) > tol_ksm3:
            raise ValueError(
                f"Observed cum oil conservation FAILED for {label}: "
                f"got={got:.6f} kSm3 vs expected={expected_ksm3:.6f} kSm3 (tol={tol_ksm3})."
            )
    return expected_ksm3


def _last_active_pre_tcut(
    obs_well: pd.DataFrame,
    t_cut_ts: pd.Timestamp,
) -> Dict[str, float]:
    """Return strictly pre-cutoff last active oil/water/liq rates and WC for a single well."""
    pre = obs_well.loc[obs_well["month_start"] < t_cut_ts].sort_values("month_start")
    act = pre.loc[pre["oil_rate_obs"] > FLOWING_OIL_RATE_THRESHOLD_SM3D]
    if act.empty:
        return {"oil": 0.0, "water": 0.0, "liq": 0.0, "wc": np.nan, "n_active": 0}
    last = act.iloc[-1]
    wc_val = float(last["wc_obs"]) if pd.notna(last["wc_obs"]) else 0.0
    liq_val = float(last["liq_rate_obs"])
    oil_val = float(last["oil_rate_obs"])
    wat_val = float(last["water_rate_obs"])
    return {
        "oil": max(0.0, oil_val),
        "water": max(0.0, wat_val),
        "liq": max(0.0, liq_val),
        "wc": float(np.clip(wc_val, 0.0, 1.0)),
        "n_active": int(len(act)),
    }


def _make_pred_row(
    month_start: pd.Timestamp,
    days_in_period: float,
    well: str,
    oil_rate: float,
    liq_rate: float,
    wc: float,
    allow_zero_liq_wc: bool = False,
) -> Dict[str, Any]:
    """Construct a standardized prediction row compatible with ``compute_norne_opm_scoreboard``."""
    o = max(0.0, float(oil_rate)) if np.isfinite(oil_rate) else 0.0
    l = max(o, float(liq_rate)) if np.isfinite(liq_rate) else o
    w = max(0.0, l - o)
    has_wc = (l > 1e-9 or allow_zero_liq_wc) and np.isfinite(wc)
    wc_out = float(np.clip(wc, 0.0, 1.0)) if has_wc else np.nan
    return {
        "month_start": month_start,
        "days_in_period": float(days_in_period),
        "well": well,
        "oil_rate_sim": o,
        "water_rate_sim": w,
        "liq_rate_sim": l,
        "wc_sim": wc_out,
        "oil_vol_sim": o * float(days_in_period),
    }


# ---------------------------------------------------------------------------
# Monthly CRMP + Koval Fractional-Flow Model (Reusing volve.physics Primitives)
# ---------------------------------------------------------------------------


@dataclass
class MonthlyCRMPKovalParams:
    producer: str
    tau_months: float
    q0: float
    f_weights: Dict[str, float]
    crm_fallback: bool
    r2_liq_train: float
    n_active_fit: int
    K_val: float
    V_p: float
    koval_fallback: bool
    wc_mae_train_pts: float
    converged: bool = True
    opt_status: int = 0
    koval_converged: bool = True
    koval_opt_status: int = 0


@dataclass
class MonthlyCRMPKovalModel:
    """Strictly causal monthly CRMP + Koval model reusing ``volve.physics`` primitives."""

    tau_grid: Tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 6.0, 12.0, 18.0, 24.0)
    min_crm_active_months: int = 6
    min_koval_active_months: int = 4
    k_bounds: Tuple[float, float] = (1.05, 25.0)
    fit_cutoff: str = ""
    injector_wells: List[str] = field(default_factory=list)
    params: Dict[str, MonthlyCRMPKovalParams] = field(default_factory=dict)

    @staticmethod
    def _inj_cols(inj_df: pd.DataFrame) -> List[str]:
        cols = sorted(c for c in inj_df.columns if str(c).startswith("tot_inj_rate::"))
        if not cols:
            cols = sorted(c for c in inj_df.columns if str(c).startswith("winj_rate::"))
        return cols

    def fit(
        self,
        obs_monthly: pd.DataFrame,
        inj_monthly: pd.DataFrame,
        eval_wells: Sequence[str],
        fit_cutoff: str | dt.date | pd.Timestamp,
    ) -> "MonthlyCRMPKovalModel":
        cutoff_ts = pd.Timestamp(fit_cutoff)
        self.fit_cutoff = cutoff_ts.strftime("%Y-%m-%d")

        obs = obs_monthly.copy()
        obs["month_start"] = pd.to_datetime(obs["month_start"], format="mixed")
        obs_pre = obs.loc[obs["month_start"] < cutoff_ts].copy()
        if obs_pre.empty:
            raise ValueError(f"MonthlyCRMPKovalModel.fit found zero rows before {self.fit_cutoff}.")

        inj = inj_monthly.copy()
        inj["month_start"] = pd.to_datetime(inj["month_start"], format="mixed")
        inj_pre = inj.loc[inj["month_start"] < cutoff_ts].sort_values("month_start").reset_index(drop=True)
        inj_cols = self._inj_cols(inj_pre)
        self.injector_wells = [c.split("::", 1)[1] for c in inj_cols]
        n_inj = len(inj_cols)
        months_pre = sorted(obs_pre["month_start"].unique())
        inj_aligned = inj_pre.set_index("month_start").reindex(months_pre)[inj_cols].fillna(0.0)
        I_mat = inj_aligned.to_numpy(dtype=np.float64)

        global_inj_active = [
            bool(np.max(np.abs(I_mat[:, j])) > 1e-12 and np.std(I_mat[:, j]) > 1e-12)
            for j in range(n_inj)
        ]
        if n_inj > 0 and not all(global_inj_active):
            zero_injs = [self.injector_wells[j] for j, ok in enumerate(global_inj_active) if not ok]
            warnings.warn(
                f"MonthlyCRMPKovalModel.fit detected zero-variance/zero-injection column(s) "
                f"before {self.fit_cutoff}: {zero_injs}. Forcing f_weights = 0.0 for these injectors.",
                UserWarning,
                stacklevel=2,
            )

        raw_f_matrix = np.zeros((len(eval_wells), n_inj), dtype=np.float64)
        temp_info: Dict[str, Dict[str, Any]] = {}

        for wi, w in enumerate(eval_wells):
            gw = obs_pre.loc[obs_pre["well"] == w].set_index("month_start").reindex(months_pre)
            q_liq = gw["liq_rate_obs"].fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)
            days = gw["days_in_period"].fillna(30.0).clip(lower=0.0).to_numpy(dtype=np.float64)
            wc = gw["wc_obs"].to_numpy(dtype=np.float64)
            act_mask = q_liq > FLOWING_OIL_RATE_THRESHOLD_SM3D
            n_act = int(act_mask.sum())

            # ---- CRMP Liquid Fit (column-scaled, objective-normalized SLSQP) ----
            if n_act < self.min_crm_active_months or n_inj == 0:
                last_q = float(q_liq[act_mask][-1]) if n_act > 0 else 0.0
                temp_info[w] = {
                    "tau": 3.0,
                    "q0": last_q,
                    "f": np.zeros(n_inj, dtype=np.float64),
                    "crm_fb": True,
                    "crm_ok": True,
                    "crm_status": 0,
                    "r2": np.nan,
                    "n_act": n_act,
                    "m0": 0,
                    "q_liq": q_liq,
                    "act_mask": act_mask,
                }
            else:
                m0 = int(np.nonzero(act_mask)[0][0])
                q_sub = q_liq[m0:]
                act_sub = act_mask[m0:]
                I_sub = I_mat[m0:, :]
                t_idx = np.arange(len(q_sub), dtype=np.float64)
                y_fit = q_sub[act_sub]
                y_mean = float(np.mean(y_fit))
                y_scale = max(y_mean, 1.0)
                y_norm = y_fit / y_scale
                n_fit = float(len(y_fit))
                denom = float(np.sum((y_fit - y_mean) ** 2))

                best_ok = False
                best_sse = float("inf")
                best_tau = 3.0
                best_q0 = float(q_sub[0])
                best_f = np.zeros(n_inj, dtype=np.float64)
                best_status = 0

                for tau in self.tau_grid:
                    dec = np.exp(-t_idx / float(tau))
                    X_inj = np.column_stack([_crm_exp_filter(I_sub[:, j], float(tau)) for j in range(n_inj)])
                    X_act = X_inj[act_sub, :]
                    active_j = [
                        j
                        for j in range(n_inj)
                        if global_inj_active[j]
                        and float(np.std(X_act[:, j])) > 1e-9
                        and float(np.max(np.abs(X_act[:, j]))) > 1e-9
                    ]
                    n_a = len(active_j)
                    s_col = np.array(
                        [max(float(np.mean(np.abs(X_act[:, j]))), 1.0) for j in active_j],
                        dtype=np.float64,
                    )
                    s_rel = s_col / y_scale
                    A_sc = (
                        np.column_stack([dec[act_sub]] + [X_act[:, j] / s_col[k] for k, j in enumerate(active_j)])
                        if n_a > 0
                        else dec[act_sub][:, None]
                    )
                    # Bounded SLSQP in O(1) coordinates: u = [q0/y_scale, s_rel * f_act]
                    bounds = [(0.0, None)] + [(0.0, float(s_rel[k])) for k in range(n_a)]
                    cons = (
                        (
                            {
                                "type": "ineq",
                                "fun": lambda u, sr=s_rel: 1.5 - float(np.sum(u[1:] / sr)),
                                "jac": lambda u, sr=s_rel: np.concatenate([[0.0], -1.0 / sr]),
                            },
                        )
                        if n_a > 0
                        else ()
                    )

                    def _obj(
                        u: np.ndarray,
                        A: np.ndarray = A_sc,
                        yn: np.ndarray = y_norm,
                        sr: np.ndarray = s_rel,
                        nf: float = n_fit,
                    ) -> float:
                        r = A @ u - yn
                        f_raw = u[1:] / sr if len(sr) > 0 else np.empty(0, dtype=np.float64)
                        return float(np.dot(r, r) / nf + 1e-4 * np.dot(f_raw, f_raw))

                    def _jac(
                        u: np.ndarray,
                        A: np.ndarray = A_sc,
                        yn: np.ndarray = y_norm,
                        sr: np.ndarray = s_rel,
                        nf: float = n_fit,
                    ) -> np.ndarray:
                        r = A @ u - yn
                        g = (2.0 / nf) * (A.T @ r)
                        if len(sr) > 0:
                            g[1:] += 2e-4 * u[1:] / (sr * sr)
                        return g

                    u0 = np.zeros(1 + n_a, dtype=np.float64)
                    u0[0] = max(0.0, float(q_sub[0]) / y_scale)
                    res = minimize(
                        _obj,
                        u0,
                        jac=_jac,
                        method="SLSQP",
                        bounds=bounds,
                        constraints=cons,
                        options={"maxiter": 200, "ftol": 1e-10},
                    )
                    u_opt = np.clip(res.x, 0.0, None)
                    f_full = np.zeros(n_inj, dtype=np.float64)
                    for k, j in enumerate(active_j):
                        f_full[j] = float(np.clip(u_opt[1 + k] / s_rel[k], 0.0, 1.0))
                    pred_sub = (A_sc @ u_opt) * y_scale
                    sse = float(np.sum((pred_sub - y_fit) ** 2))
                    cur_ok = bool(res.success)
                    cur_status = int(res.status)
                    if (cur_ok and not best_ok) or (cur_ok == best_ok and sse < best_sse):
                        best_ok = cur_ok
                        best_sse = sse
                        best_tau = float(tau)
                        best_q0 = float(u_opt[0] * y_scale)
                        best_f = f_full
                        best_status = cur_status

                if not best_ok:
                    warnings.warn(
                        f"MonthlyCRMPKovalModel SLSQP did not converge for well '{w}' "
                        f"before {self.fit_cutoff} (status={best_status}, tau={best_tau}).",
                        UserWarning,
                        stacklevel=2,
                    )

                raw_f_matrix[wi, :] = best_f
                temp_info[w] = {
                    "tau": best_tau,
                    "q0": best_q0,
                    "f": best_f,
                    "crm_fb": False,
                    "crm_ok": best_ok,
                    "crm_status": best_status,
                    "r2": float(1.0 - best_sse / denom) if denom > 1e-9 else np.nan,
                    "n_act": n_act,
                    "m0": m0,
                    "q_liq": q_liq,
                    "act_mask": act_mask,
                }

            # ---- Koval Fractional-Flow Fit (reusing KovalFractionalFlowModel) ----
            cum_liq = np.cumsum(q_liq * days)
            wc_ok = act_mask & np.isfinite(wc)
            n_wc = int(wc_ok.sum())
            W_fit = cum_liq[wc_ok]
            wc_fit = np.clip(wc[wc_ok], 0.0, 1.0)
            W_max = float(W_fit[-1]) if n_wc > 0 else 0.0

            if n_wc < self.min_koval_active_months or W_max <= 1.0 or float(np.ptp(wc_fit)) < 0.01:
                temp_info[w]["K_val"] = 2.0
                temp_info[w]["V_p"] = max(W_max * 5.0, 1e6)
                temp_info[w]["koval_fb"] = True
                temp_info[w]["kov_ok"] = True
                temp_info[w]["kov_status"] = 0
                temp_info[w]["wc_mae"] = np.nan
            else:
                k_lo, k_hi = self.k_bounds
                vp_lo = max(0.1 * W_max, 1.0)
                vp_hi = max(50.0 * W_max, vp_lo * 10.0)
                med_w = max(float(np.median(W_fit)), 1.0)
                init_list = [(2.5, max(vp_lo, min(vp_hi, med_w))), (8.0, max(vp_lo, min(vp_hi, W_max * 1.5)))]
                best_res = None
                for k0, vp0 in init_list:
                    r_ls = least_squares(
                        lambda theta, W=W_fit, y=wc_fit: KovalFractionalFlowModel.koval_fw(W / np.exp(theta[1]), theta[0]) - y,
                        x0=np.array([np.clip(k0, k_lo, k_hi), np.log(vp0)], dtype=np.float64),
                        bounds=([k_lo, np.log(vp_lo)], [k_hi, np.log(vp_hi)]),
                        max_nfev=200,
                    )
                    if best_res is None or r_ls.cost < best_res.cost:
                        best_res = r_ls
                kov_ok = bool(best_res.success)  # type: ignore[union-attr]
                kov_status = int(best_res.status)  # type: ignore[union-attr]
                if not kov_ok:
                    warnings.warn(
                        f"MonthlyCRMPKovalModel Koval least_squares did not converge for well '{w}' "
                        f"before {self.fit_cutoff} (status={kov_status}, message={getattr(best_res, 'message', '')!r}).",
                        UserWarning,
                        stacklevel=2,
                    )
                k_hat = float(np.clip(best_res.x[0], k_lo, k_hi))  # type: ignore[union-attr]
                vp_hat = float(np.exp(best_res.x[1]))  # type: ignore[union-attr]
                wc_hat = KovalFractionalFlowModel.koval_fw(W_fit / vp_hat, k_hat)
                temp_info[w]["K_val"] = k_hat
                temp_info[w]["V_p"] = vp_hat
                temp_info[w]["koval_fb"] = False
                temp_info[w]["kov_ok"] = kov_ok
                temp_info[w]["kov_status"] = kov_status
                temp_info[w]["wc_mae"] = float(np.mean(np.abs(wc_hat - wc_fit)) * 100.0)

        # Global per-injector column mass-balance projection: sum_j f_ij <= 1.0
        for j in range(n_inj):
            if not global_inj_active[j]:
                raw_f_matrix[:, j] = 0.0
            elif float(raw_f_matrix[:, j].sum()) > 1.0:
                raw_f_matrix[:, j] = _project_capped_simplex(raw_f_matrix[:, j], cap=1.0)

        # Refit q0 and train R^2 cleanly after column projection
        self.params = {}
        for wi, w in enumerate(eval_wells):
            ti = temp_info[w]
            f_proj = raw_f_matrix[wi, :].copy()
            if not ti["crm_fb"] and n_inj > 0:
                m0 = ti["m0"]
                q_sub = ti["q_liq"][m0:]
                act_sub = ti["act_mask"][m0:]
                I_sub = I_mat[m0:, :]
                tau = ti["tau"]
                t_idx = np.arange(len(q_sub), dtype=np.float64)
                dec = np.exp(-t_idx / tau)
                inj_term = sum(
                    (f_proj[j] * _crm_exp_filter(I_sub[:, j], tau) for j in range(n_inj)),
                    np.zeros(len(q_sub), dtype=np.float64),
                )
                y_fit = q_sub[act_sub]
                d_fit = dec[act_sub]
                denom_d = float(np.dot(d_fit, d_fit))
                q0_hat = float(max(0.0, np.dot(d_fit, y_fit - inj_term[act_sub]) / denom_d)) if denom_d > 1e-9 else float(ti["q0"])
                pred_fit = q0_hat * d_fit + inj_term[act_sub]
                ss_res = float(np.sum((pred_fit - y_fit) ** 2))
                ss_tot = float(np.sum((y_fit - float(np.mean(y_fit))) ** 2))
                r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-9 else np.nan
            else:
                q0_hat = float(ti["q0"])
                r2 = np.nan

            self.params[w] = MonthlyCRMPKovalParams(
                producer=w,
                tau_months=float(ti["tau"]),
                q0=q0_hat,
                f_weights={self.injector_wells[j]: float(f_proj[j]) for j in range(n_inj)},
                crm_fallback=bool(ti["crm_fb"]),
                r2_liq_train=r2,
                n_active_fit=int(ti["n_act"]),
                K_val=float(ti["K_val"]),
                V_p=float(ti["V_p"]),
                koval_fallback=bool(ti["koval_fb"]),
                wc_mae_train_pts=float(ti["wc_mae"]) if np.isfinite(ti["wc_mae"]) else np.nan,
                converged=bool(ti["crm_ok"] and ti["kov_ok"]),
                opt_status=int(ti["crm_status"]),
                koval_converged=bool(ti["kov_ok"]),
                koval_opt_status=int(ti["kov_status"]),
            )
        return self

    def _frozen_inj_rates(self, inj_monthly: pd.DataFrame, cutoff_ts: pd.Timestamp) -> np.ndarray:
        """Last active injection rate in trailing 3 pre-cutoff months (0.0 if shut-in in all 3)."""
        inj = inj_monthly.copy()
        inj["month_start"] = pd.to_datetime(inj["month_start"], format="mixed")
        inj_pre = inj.loc[inj["month_start"] < cutoff_ts].sort_values("month_start")
        tail = inj_pre.tail(3)
        inj_cols = self._inj_cols(inj_pre)
        vec = np.zeros(len(inj_cols), dtype=np.float64)
        for j, c in enumerate(inj_cols):
            vals = tail[c].fillna(0.0).to_numpy(dtype=np.float64)
            pos = vals[vals > 1.0]
            vec[j] = float(pos[-1]) if len(pos) > 0 else 0.0
        return vec

    def predict_open_loop(
        self,
        obs_monthly: pd.DataFrame,
        inj_monthly: pd.DataFrame,
        eval_wells: Sequence[str],
        t_cut: str | dt.date | pd.Timestamp = NORNE_TCUT,
        frozen_inj: bool = True,
    ) -> pd.DataFrame:
        """Roll forward open-loop from ``T_cut`` using either frozen pre-cutoff or oracle injection."""
        t_cut_ts = pd.Timestamp(t_cut)
        obs = obs_monthly.copy()
        obs["month_start"] = pd.to_datetime(obs["month_start"], format="mixed")
        inj = inj_monthly.copy()
        inj["month_start"] = pd.to_datetime(inj["month_start"], format="mixed")
        inj_cols = self._inj_cols(inj)
        inj_by_m = inj.set_index("month_start")

        blind_months = sorted(obs.loc[obs["month_start"] >= t_cut_ts, "month_start"].unique())
        days_map = obs.groupby("month_start")["days_in_period"].first().to_dict()
        frozen_vec = self._frozen_inj_rates(inj, t_cut_ts)

        rows: List[Dict[str, Any]] = []
        for w in eval_wells:
            p = self.params[w]
            gw = obs.loc[obs["well"] == w]
            anc = _last_active_pre_tcut(gw, t_cut_ts)
            q_liq = float(anc["liq"])
            wc_cur = float(anc["wc"]) if np.isfinite(anc["wc"]) else 0.0
            td_cur = KovalFractionalFlowModel.koval_invert_td(wc_cur, p.K_val)
            f_vec = np.array([p.f_weights.get(iw, 0.0) for iw in self.injector_wells], dtype=np.float64)
            a = float(np.exp(-1.0 / max(p.tau_months, 1e-6)))

            for m in blind_months:
                days = float(days_map[m])
                if not p.crm_fallback and len(inj_cols) > 0:
                    if frozen_inj:
                        i_vec = frozen_vec
                    else:
                        i_vec = np.array([float(inj_by_m.loc[m, c]) if (m in inj_by_m.index) else 0.0 for c in inj_cols], dtype=np.float64)
                    q_liq = max(0.0, q_liq * a + (1.0 - a) * float(np.dot(f_vec, i_vec)))

                td_cur = td_cur + (q_liq * days) / max(p.V_p, 1.0)
                if p.koval_fallback:
                    wc_step = wc_cur
                else:
                    wc_step = float(KovalFractionalFlowModel.koval_fw(td_cur, p.K_val))
                    wc_step = float(np.clip(wc_step, 0.0, 1.0))

                oil_step = q_liq * (1.0 - wc_step)
                rows.append(_make_pred_row(m, days, w, oil_step, q_liq, wc_step))

        return pd.DataFrame(rows)

    def predict_rolling(
        self,
        obs_monthly: pd.DataFrame,
        inj_monthly: pd.DataFrame,
        eval_wells: Sequence[str],
        target_months: Sequence[pd.Timestamp],
        horizon_months: int,
    ) -> pd.DataFrame:
        """Strictly causal ``H``-month rolling CRMP+Koval forecast anchored at ``m - H``."""
        obs = obs_monthly.copy()
        obs["month_start"] = pd.to_datetime(obs["month_start"], format="mixed")
        inj = inj_monthly.copy()
        inj["month_start"] = pd.to_datetime(inj["month_start"], format="mixed")
        inj_cols = self._inj_cols(inj)
        all_months = sorted(obs["month_start"].unique())
        m_to_idx = {m: i for i, m in enumerate(all_months)}
        days_map = obs.groupby("month_start")["days_in_period"].first().to_dict()
        inj_mat = inj.set_index("month_start").reindex(all_months)[inj_cols].fillna(0.0).to_numpy(dtype=np.float64)

        rows: List[Dict[str, Any]] = []
        target_set = sorted(pd.Timestamp(m) for m in target_months)
        for w in eval_wells:
            p = self.params[w]
            gw = obs.loc[obs["well"] == w].set_index("month_start").reindex(all_months)
            oil_arr = gw["oil_rate_obs"].fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)
            liq_arr = gw["liq_rate_obs"].fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)
            wc_arr = gw["wc_obs"].to_numpy(dtype=np.float64)
            cum_oil = np.cumsum(oil_arr * gw["days_in_period"].fillna(30.0).to_numpy(dtype=np.float64))
            f_vec = np.array([p.f_weights.get(iw, 0.0) for iw in self.injector_wells], dtype=np.float64)
            a = float(np.exp(-1.0 / max(p.tau_months, 1e-6)))

            for tm in target_set:
                ti = m_to_idx[tm]
                wi_end = ti - int(horizon_months)
                if wi_end < 0:
                    raise ValueError(f"Insufficient history for target {tm} at H={horizon_months}m.")
                days_t = float(days_map[tm])
                if cum_oil[wi_end] <= 1.0:
                    rows.append(_make_pred_row(tm, days_t, w, 0.0, 0.0, np.nan))
                    continue

                wc_hist = wc_arr[: wi_end + 1]
                fin_wc = wc_hist[np.isfinite(wc_hist)]
                wc_cur = float(np.clip(fin_wc[-1], 0.0, 1.0)) if len(fin_wc) > 0 else 0.0
                if liq_arr[wi_end] <= FLOWING_OIL_RATE_THRESHOLD_SM3D:
                    # Carry forward last valid observed WC on started wells for Mode 2 WC parity
                    rows.append(_make_pred_row(tm, days_t, w, 0.0, 0.0, wc_cur, allow_zero_liq_wc=True))
                    continue

                q_liq = float(liq_arr[wi_end])
                td_cur = KovalFractionalFlowModel.koval_invert_td(wc_cur, p.K_val)
                i_frozen = inj_mat[wi_end, :]

                for step in range(1, int(horizon_months) + 1):
                    d_step = float(days_map[all_months[wi_end + step]])
                    if not p.crm_fallback and len(inj_cols) > 0:
                        q_liq = max(0.0, q_liq * a + (1.0 - a) * float(np.dot(f_vec, i_frozen)))
                    td_cur = td_cur + (q_liq * d_step) / max(p.V_p, 1.0)

                wc_step = wc_cur if p.koval_fallback else float(np.clip(KovalFractionalFlowModel.koval_fw(td_cur, p.K_val), 0.0, 1.0))
                oil_step = q_liq * (1.0 - wc_step)
                rows.append(_make_pred_row(tm, days_t, w, oil_step, q_liq, wc_step, allow_zero_liq_wc=True))

        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Mode 1: Pure 15-Month Open-Loop Benchmark (Direct OPM Flow Parity)
# ---------------------------------------------------------------------------


def _fit_predict_arps_open_loop(
    obs_monthly: pd.DataFrame,
    eval_wells: Sequence[str],
    t_cut_ts: pd.Timestamp,
) -> pd.DataFrame:
    """Per-well post-peak Arps decline fit strictly ``< T_cut`` reusing ``RollingCausalDCABaseline._fit_window``."""
    blind_months = sorted(obs_monthly.loc[obs_monthly["month_start"] >= t_cut_ts, "month_start"].unique())
    days_map = obs_monthly.groupby("month_start")["days_in_period"].first().to_dict()
    dca_helper = RollingCausalDCABaseline(mode="hyperbolic", b_grid=(0.0, 0.25, 0.5, 0.75, 1.0), d_max=0.008)
    dca_exp = RollingCausalDCABaseline(mode="exponential", d_max=0.008)

    rows: List[Dict[str, Any]] = []
    for w in eval_wells:
        gw = obs_monthly.loc[obs_monthly["well"] == w].sort_values("month_start")
        pre_act = gw.loc[(gw["month_start"] < t_cut_ts) & (gw["oil_rate_obs"] > FLOWING_OIL_RATE_THRESHOLD_SM3D)].copy()
        anc = _last_active_pre_tcut(gw, t_cut_ts)
        wc_fix = float(anc["wc"]) if np.isfinite(anc["wc"]) else 0.0
        q_anc = float(anc["oil"])
        n_act = len(pre_act)

        if n_act < 4:
            best_b, best_di = 0.0, 0.0
            t_end_ref = t_cut_ts
        else:
            smooth = pre_act["oil_rate_obs"].rolling(3, min_periods=1, center=True).mean()
            peak_pos = int(np.argmax(smooth.to_numpy(dtype=np.float64)))
            d_fit = pre_act.iloc[peak_pos:]
            if len(d_fit) < 4:
                d_fit = pre_act
            if len(d_fit) > 36:
                d_fit = d_fit.iloc[-36:]
            t_days = (d_fit["month_start"] - d_fit["month_start"].iloc[0]).dt.days.to_numpy(dtype=np.float64)
            log_y = np.log(d_fit["oil_rate_obs"].clip(lower=1.0).to_numpy(dtype=np.float64))
            if len(d_fit) >= 8:
                best_b, best_di = dca_helper._fit_window(t_days, log_y)
            else:
                best_b, best_di = dca_exp._fit_window(t_days, log_y)
            t_end_ref = d_fit["month_start"].iloc[-1]
            t_span = max(0.0, float((t_end_ref - d_fit["month_start"].iloc[0]).days))
            if best_b > 0.0:
                best_di = best_di / (1.0 + best_b * best_di * t_span)

        for m in blind_months:
            days = float(days_map[m])
            dt_days = max(0.0, float((m - t_end_ref).days))
            if best_b <= 0.0:
                q_oil = max(0.0, q_anc * float(np.exp(-best_di * dt_days)))
            else:
                q_oil = max(0.0, q_anc * float((1.0 + best_b * best_di * dt_days) ** (-1.0 / best_b)))
            q_liq = q_oil / max(1.0 - wc_fix, 1e-3) if q_oil > 0.0 else 0.0
            rows.append(_make_pred_row(m, days, w, q_oil, q_liq, wc_fix))

    return pd.DataFrame(rows)


def run_mode1_open_loop_benchmark(
    obs_monthly: pd.DataFrame,
    inj_monthly: pd.DataFrame,
    opm_dir: Optional[Path | str] = "outputs/norne",
    eval_wells: Sequence[str] = NORNE_SCORED_WELLS,
    excluded_wells: Sequence[str] = NORNE_EXCLUDED_WELLS,
    t_cut: str | dt.date | pd.Timestamp = NORNE_TCUT,
    regime_map: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Run Mode 1 pure 15-month open-loop benchmark (OPM Flow vs Naive, Arps DCA, CRMP+Koval)."""
    t_cut_ts = pd.Timestamp(t_cut)
    eff_regimes = regime_map or NORNE_REGIME_MAP
    obs = obs_monthly.copy()
    obs["month_start"] = pd.to_datetime(obs["month_start"], format="mixed")
    blind_months = sorted(obs.loc[obs["month_start"] >= t_cut_ts, "month_start"].unique())
    days_map = obs.groupby("month_start")["days_in_period"].first().to_dict()

    sb_rows: List[Dict[str, Any]] = []
    pw_parts: List[pd.DataFrame] = []
    pred_panels: Dict[str, pd.DataFrame] = {}

    # Load OPM Flow monthly rows when available
    opm_timings = _load_opm_runtime_sec(opm_dir)
    if opm_dir is not None and (Path(opm_dir) / "opm_scoreboard.csv").is_file():
        opm_sb = pd.read_csv(Path(opm_dir) / "opm_scoreboard.csv")
        opm_sb_m = opm_sb.loc[opm_sb["cadence"] == "monthly"].copy()
        for _, r in opm_sb_m.iterrows():
            cn = str(r["case_name"])
            h_sec, r_sec, tot_sec = opm_timings.get(cn, (np.nan, np.nan, np.nan))
            d = r.to_dict()
            d["mode"] = "mode1_open_loop"
            d["history_ckpt_sec"] = h_sec
            d["fit_sec"] = np.nan
            d["infer_sec"] = r_sec
            d["total_runtime_sec"] = tot_sec
            sb_rows.append(d)
        opm_pw_path = Path(opm_dir) / "opm_per_well_metrics.csv"
        if opm_pw_path.is_file():
            opm_pw = pd.read_csv(opm_pw_path)
            pw_parts.append(opm_pw.loc[opm_pw["cadence"] == "monthly"].copy())

    # 1. Naive frozen T_cut
    t0 = time.perf_counter()
    naive_rows = []
    for w in eval_wells:
        anc = _last_active_pre_tcut(obs.loc[obs["well"] == w], t_cut_ts)
        for m in blind_months:
            naive_rows.append(_make_pred_row(m, float(days_map[m]), w, anc["oil"], anc["liq"], anc["wc"]))
    pred_naive = pd.DataFrame(naive_rows)
    naive_sec = time.perf_counter() - t0
    pred_panels["naive_frozen_tcut"] = pred_naive

    # 2. Arps DCA open-loop
    t0 = time.perf_counter()
    pred_dca = _fit_predict_arps_open_loop(obs, eval_wells, t_cut_ts)
    dca_sec = time.perf_counter() - t0
    pred_panels["arps_dca_open_loop"] = pred_dca

    # 3 & 4. CRMP + Koval (frozen vs oracle injection, single pre-T_cut fit!)
    t0 = time.perf_counter()
    crmp = MonthlyCRMPKovalModel().fit(obs, inj_monthly, eval_wells=eval_wells, fit_cutoff=t_cut_ts)
    crmp_fit_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    pred_crmp_froz = crmp.predict_open_loop(obs, inj_monthly, eval_wells=eval_wells, t_cut=t_cut_ts, frozen_inj=True)
    crmp_froz_inf = time.perf_counter() - t0
    pred_panels["crmp_koval_open_loop_frozen_inj"] = pred_crmp_froz

    t0 = time.perf_counter()
    pred_crmp_ora = crmp.predict_open_loop(obs, inj_monthly, eval_wells=eval_wells, t_cut=t_cut_ts, frozen_inj=False)
    crmp_ora_inf = time.perf_counter() - t0
    pred_panels["crmp_koval_open_loop_oracle_inj"] = pred_crmp_ora

    cases_meta = [
        ("naive_frozen_tcut", pred_naive, 0.0, naive_sec),
        ("arps_dca_open_loop", pred_dca, dca_sec, 0.0),
        ("crmp_koval_open_loop_frozen_inj", pred_crmp_froz, crmp_fit_sec, crmp_froz_inf),
        ("crmp_koval_open_loop_oracle_inj", pred_crmp_ora, crmp_fit_sec, crmp_ora_inf),
    ]
    for cname, pdf, fit_s, inf_s in cases_meta:
        sm, pwm = compute_norne_opm_scoreboard(
            pdf,
            obs,
            eval_wells=eval_wells,
            t_cut=t_cut_ts,
            case_name=cname,
            excluded_wells=excluded_wells,
            cadence="monthly",
            regime_map=eff_regimes,
        )
        sm["mode"] = "mode1_open_loop"
        sm["history_ckpt_sec"] = 0.0
        sm["fit_sec"] = float(fit_s)
        sm["infer_sec"] = float(inf_s)
        sm["total_runtime_sec"] = float(fit_s + inf_s)
        sb_rows.append(sm)
        pw_parts.append(pwm)

    scoreboard_df = pd.DataFrame(sb_rows)
    per_well_df = pd.concat(pw_parts, ignore_index=True) if pw_parts else pd.DataFrame()
    exact_obs_ksm3 = assert_norne_obs_conservation(scoreboard_df, obs, eval_wells=eval_wells, t_cut=t_cut_ts, tol_ksm3=1e-3)

    return {
        "scoreboard_df": scoreboard_df,
        "per_well_df": per_well_df,
        "pred_panels": pred_panels,
        "crmp_model": crmp,
        "exact_obs_ksm3": exact_obs_ksm3,
    }


# ---------------------------------------------------------------------------
# Mode 2: Strictly Causal Monthly Dataset, ML Ensemble, CQR+ACI & Portfolio MC
# ---------------------------------------------------------------------------


def _causal_dca_predict_single(
    dates_days: np.ndarray,
    oil_arr: np.ndarray,
    wi_end: int,
    dt_horizon_days: float,
    dca_helper: RollingCausalDCABaseline,
) -> float:
    """Fast strictly causal exponential/hyperbolic DCA projection using indices ``<= wi_end``."""
    act = np.nonzero(oil_arr[: wi_end + 1] > FLOWING_OIL_RATE_THRESHOLD_SM3D)[0]
    if len(act) == 0:
        return 0.0
    q_last = float(oil_arr[wi_end])
    if q_last <= FLOWING_OIL_RATE_THRESHOLD_SM3D:
        return 0.0
    if len(act) < 4:
        return q_last
    tail = act[-18:]
    t_d = dates_days[tail] - dates_days[tail[0]]
    if t_d[-1] <= 1.0:
        return q_last
    log_y = np.log(np.clip(oil_arr[tail], 1.0, None))
    b, di = dca_helper._fit_window(t_d, log_y)
    if b <= 0.0:
        return max(0.0, q_last * float(np.exp(-di * dt_horizon_days)))
    t_end = float(dates_days[wi_end] - dates_days[tail[0]])
    d_end = di / (1.0 + b * di * max(0.0, t_end))
    return max(0.0, q_last * float((1.0 + b * d_end * dt_horizon_days) ** (-1.0 / b)))


def build_norne_monthly_causal_dataset(
    obs_monthly: pd.DataFrame,
    inj_monthly: pd.DataFrame,
    eval_wells: Sequence[str],
    horizon_months: int,
    crmp_model: MonthlyCRMPKovalModel,
    seq_len: int = 6,
    regime_map: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Build strictly causal monthly sequence + tabular dataset (``win_end == target - H``)."""
    eff_regimes = regime_map or NORNE_REGIME_MAP
    obs = obs_monthly.copy()
    obs["month_start"] = pd.to_datetime(obs["month_start"], format="mixed")
    inj = inj_monthly.copy()
    inj["month_start"] = pd.to_datetime(inj["month_start"], format="mixed")

    all_months = sorted(obs["month_start"].unique())
    n_m = len(all_months)
    t_days_all = np.array([(m - all_months[0]).total_seconds() / 86400.0 for m in all_months], dtype=np.float64)
    days_map = obs.groupby("month_start")["days_in_period"].first().to_dict()
    inj_aligned = inj.set_index("month_start").reindex(all_months).fillna(0.0)
    field_winj = inj_aligned["field_winj_rate"].to_numpy(dtype=np.float64) if "field_winj_rate" in inj_aligned.columns else np.zeros(n_m)
    field_ginj = inj_aligned["field_ginj_rate"].to_numpy(dtype=np.float64) if "field_ginj_rate" in inj_aligned.columns else np.zeros(n_m)
    if "field_tot_inj_rate" in inj_aligned.columns:
        field_tot_inj = inj_aligned["field_tot_inj_rate"].to_numpy(dtype=np.float64)
    else:
        field_tot_inj = field_winj + BG_RES_EQUIV * field_ginj
    gas_inj_frac = np.clip((BG_RES_EQUIV * field_ginj) / np.maximum(field_tot_inj, 1.0), 0.0, 1.0)
    inj_cols = MonthlyCRMPKovalModel._inj_cols(inj_aligned)
    inj_mat = inj_aligned[inj_cols].to_numpy(dtype=np.float64) if inj_cols else np.zeros((n_m, 0))
    inj_names = [c.split("::", 1)[1] for c in inj_cols]

    dca_helper = RollingCausalDCABaseline(mode="exponential", d_max=0.008)
    well_to_id = {w: i for i, w in enumerate(eval_wells)}
    n_wells = len(eval_wells)

    X_seq_list: List[np.ndarray] = []
    X_stat_list: List[np.ndarray] = []
    tab_rows: List[Dict[str, Any]] = []
    meta_rows: List[Dict[str, Any]] = []
    y_oil_list: List[float] = []
    y_wc_list: List[float] = []

    for w in eval_wells:
        gw = obs.loc[obs["well"] == w].set_index("month_start").reindex(all_months)
        oil = gw["oil_rate_obs"].fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)
        wat = gw["water_rate_obs"].fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)
        liq = gw["liq_rate_obs"].fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)
        wc_raw = gw["wc_obs"].to_numpy(dtype=np.float64)
        days_arr = gw["days_in_period"].fillna(30.0).to_numpy(dtype=np.float64)
        oil_vol_arr = gw["oil_vol_obs"].fillna(0.0).to_numpy(dtype=np.float64)

        is_act = (liq > FLOWING_OIL_RATE_THRESHOLD_SM3D).astype(np.float64)
        cum_oil = np.cumsum(oil * days_arr)
        cum_liq = np.cumsum(liq * days_arr)

        # Forward-filled causal WC (strictly past->present)
        wc_ff = np.zeros(n_m, dtype=np.float64)
        last_w = 0.0
        for idx in range(n_m):
            if np.isfinite(wc_raw[idx]):
                last_w = float(np.clip(wc_raw[idx], 0.0, 1.0))
            wc_ff[idx] = last_w

        # CRMP-allocated injection stream for this well
        p = crmp_model.params[w]
        f_vec = np.array([p.f_weights.get(iw, 0.0) for iw in inj_names], dtype=np.float64)
        alloc_inj = inj_mat @ f_vec if len(inj_names) > 0 else np.zeros(n_m, dtype=np.float64)
        a_crm = float(np.exp(-1.0 / max(p.tau_months, 1e-6)))
        well_oh = np.zeros(n_wells, dtype=np.float64)
        well_oh[well_to_id[w]] = 1.0

        for m in range(int(horizon_months), n_m):
            wi_end = m - int(horizon_months)
            tm = all_months[m]
            wm = all_months[wi_end]
            assert wi_end == m - int(horizon_months) and wm < tm

            has_started = bool(cum_oil[wi_end] > 1.0)
            # Anchor strictly <= wi_end
            anc_slice = oil[max(0, wi_end - 2) : wi_end + 1]
            anc_oil = float(np.median(anc_slice))
            last_oil = float(oil[wi_end])
            anc_wc = float(wc_ff[wi_end])
            dt_h_days = float(t_days_all[m] - t_days_all[wi_end])

            # Causal DCA & CRMP+Koval H-step anchors
            dca_oil = _causal_dca_predict_single(t_days_all, oil, wi_end, dt_h_days, dca_helper) if has_started else 0.0
            if (not has_started) or (liq[wi_end] <= FLOWING_OIL_RATE_THRESHOLD_SM3D):
                crm_oil = 0.0
                kov_wc = anc_wc
            else:
                q_c = float(liq[wi_end])
                td_c = KovalFractionalFlowModel.koval_invert_td(anc_wc, p.K_val)
                i_froz = inj_mat[wi_end, :] if len(inj_names) > 0 else np.zeros(0)
                for step in range(1, int(horizon_months) + 1):
                    d_s = float(days_map[all_months[wi_end + step]])
                    if not p.crm_fallback and len(inj_names) > 0:
                        q_c = max(0.0, q_c * a_crm + (1.0 - a_crm) * float(np.dot(f_vec, i_froz)))
                    td_c += (q_c * d_s) / max(p.V_p, 1.0)
                kov_wc = anc_wc if p.koval_fallback else float(np.clip(KovalFractionalFlowModel.koval_fw(td_c, p.K_val), 0.0, 1.0))
                crm_oil = q_c * (1.0 - kov_wc)

            # Build seq_len causal sequence ending strictly at wi_end
            seq = np.zeros((seq_len, 12), dtype=np.float32)
            pad_cnt = 0
            log_anc_o = float(np.log1p(anc_oil))
            for k in range(seq_len):
                src_i = wi_end - (seq_len - 1 - k)
                if src_i < 0:
                    pad_cnt += 1
                    continue
                lo_k = float(np.log1p(oil[src_i]))
                lw_k = float(np.log1p(wat[src_i]))
                ll_k = float(np.log1p(liq[src_i]))
                wc_k = float(wc_ff[src_i])
                ia_k = float(is_act[src_i])
                prev_lo = float(np.log1p(oil[src_i - 1])) if src_i > 0 else lo_k
                prev_wc = float(wc_ff[src_i - 1]) if src_i > 0 else wc_k
                seq[k, :] = [
                    lo_k,
                    lw_k,
                    ll_k,
                    wc_k,
                    ia_k,
                    lo_k - log_anc_o,
                    wc_k - anc_wc,
                    lo_k - prev_lo,
                    wc_k - prev_wc,
                    float(np.log1p(field_tot_inj[src_i])),
                    float(gas_inj_frac[src_i]),
                    float(np.log1p(alloc_inj[src_i])),
                ]

            # Summary static features strictly <= wi_end
            hist_act_idx = np.nonzero(is_act[: wi_end + 1] > 0.5)[0]
            months_since_act = float(wi_end - hist_act_idx[-1]) if len(hist_act_idx) > 0 else float(wi_end + 1)
            well_age = float(wi_end - hist_act_idx[0] + 1) if len(hist_act_idx) > 0 else 0.0
            act_frac_6 = float(np.mean(seq[:, 4]))
            oil_slope = float(seq[-1, 0] - seq[0, 0]) / max(1.0, float(seq_len - 1))
            wc_slope = float(seq[-1, 3] - seq[0, 3]) / max(1.0, float(seq_len - 1))
            pad_frac = float(pad_cnt) / float(seq_len)

            cont_stat = np.array(
                [
                    np.log1p(dca_oil),
                    np.log1p(crm_oil),
                    kov_wc,
                    log_anc_o,
                    np.log1p(last_oil),
                    anc_wc,
                    float(is_act[wi_end]),
                    act_frac_6,
                    np.log1p(months_since_act),
                    np.log1p(cum_oil[wi_end]),
                    np.log1p(cum_liq[wi_end]),
                    np.log1p(well_age),
                    oil_slope,
                    wc_slope,
                    pad_frac,
                    np.log1p(field_tot_inj[wi_end]),
                    gas_inj_frac[wi_end],
                ],
                dtype=np.float32,
            )
            X_seq_list.append(seq)
            X_stat_list.append(np.concatenate([cont_stat, well_oh.astype(np.float32)]))

            tab_rows.append(
                {
                    "well_id": int(well_to_id[w]),
                    "log_dca_oil": float(cont_stat[0]),
                    "log_crm_oil": float(cont_stat[1]),
                    "koval_wc": float(cont_stat[2]),
                    "log_anc_oil": float(cont_stat[3]),
                    "log_last_oil": float(cont_stat[4]),
                    "anc_wc": float(cont_stat[5]),
                    "last_is_active": float(cont_stat[6]),
                    "active_frac_6m": float(cont_stat[7]),
                    "log_months_since_act": float(cont_stat[8]),
                    "log_cum_oil": float(cont_stat[9]),
                    "log_cum_liq": float(cont_stat[10]),
                    "log_well_age": float(cont_stat[11]),
                    "oil_slope_6m": float(cont_stat[12]),
                    "wc_slope_6m": float(cont_stat[13]),
                    "pad_frac": float(cont_stat[14]),
                    "log_field_tot_inj": float(cont_stat[15]),
                    "gas_inj_frac": float(cont_stat[16]),
                    "mean3_log_oil": float(np.mean(seq[-3:, 0])),
                    "mean3_wc": float(np.mean(seq[-3:, 3])),
                    "last_mom_oil": float(seq[-1, 7]),
                    "last_mom_wc": float(seq[-1, 8]),
                    "mean3_alloc_inj": float(np.mean(seq[-3:, 11])),
                }
            )

            oil_t = float(oil[m])
            liq_t = float(liq[m])
            wc_t = float(wc_raw[m]) if (np.isfinite(wc_raw[m]) and liq_t > FLOWING_OIL_RATE_THRESHOLD_SM3D) else np.nan
            wc_valid = bool(np.isfinite(wc_t))
            y_oil_list.append(float(np.log1p(oil_t) - log_anc_o))
            y_wc_list.append(float(wc_t - anc_wc) if wc_valid else np.nan)

            meta_rows.append(
                {
                    "well": w,
                    "regime": eff_regimes.get(w, "intermittent"),
                    "target_date": tm,
                    "win_end_date": wm,
                    "days_in_period": float(days_arr[m]),
                    "has_started": has_started,
                    "anchor_oil": anc_oil,
                    "last_oil": last_oil,
                    "anchor_wc": anc_wc,
                    "oil_actual": oil_t,
                    "water_actual": float(wat[m]),
                    "liq_actual": liq_t,
                    "wc_actual": wc_t,
                    "oil_vol_obs": float(oil_vol_arr[m]),
                    "wc_valid": wc_valid,
                    "dca_pred_oil": float(dca_oil),
                    "crm_pred_oil": float(crm_oil),
                    "koval_pred_wc": float(kov_wc),
                }
            )

    return {
        "X_seq": np.stack(X_seq_list, axis=0).astype(np.float32),
        "X_stat": np.stack(X_stat_list, axis=0).astype(np.float32),
        "X_tab": pd.DataFrame(tab_rows),
        "y_oil": np.asarray(y_oil_list, dtype=np.float32),
        "y_wc": np.asarray(y_wc_list, dtype=np.float32),
        "meta_df": pd.DataFrame(meta_rows),
        "n_cont_stat": 17,
    }


def _scale_seq_stat_pre_split(
    X_seq: np.ndarray,
    X_stat: np.ndarray,
    train_mask: np.ndarray,
    n_cont_stat: int,
    clip_z: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler, StandardScaler]:
    """Fit StandardScalers strictly on ``train_mask``, transform, and clip z-scores to ``[-clip_z, clip_z]``."""
    n_s, t_l, n_f = X_seq.shape
    seq_scaler = StandardScaler().fit(X_seq[train_mask].reshape(-1, n_f))
    X_seq_sc = seq_scaler.transform(X_seq.reshape(-1, n_f)).reshape(n_s, t_l, n_f)
    if clip_z > 0.0:
        X_seq_sc = np.clip(X_seq_sc, -float(clip_z), float(clip_z))
    X_seq_sc = X_seq_sc.astype(np.float32)

    stat_scaler = StandardScaler().fit(X_stat[train_mask, :n_cont_stat])
    X_stat_sc = X_stat.copy().astype(np.float32)
    stat_trf = stat_scaler.transform(X_stat[:, :n_cont_stat])
    if clip_z > 0.0:
        stat_trf = np.clip(stat_trf, -float(clip_z), float(clip_z))
    X_stat_sc[:, :n_cont_stat] = stat_trf.astype(np.float32)
    return X_seq_sc, X_stat_sc, seq_scaler, stat_scaler


def _deltas_to_orig_quantiles(
    oil_q_delta: np.ndarray,
    wc_q_delta: np.ndarray,
    meta_sub: pd.DataFrame,
    max_oil_rate: float = 15000.0,
) -> np.ndarray:
    """Convert delta quantiles ``(N, 3)`` to sorted non-crossing original-unit ``(N, 2, 3)``."""
    anc_o_log = np.log1p(meta_sub["anchor_oil"].to_numpy(dtype=np.float64))[:, None]
    anc_w = meta_sub["anchor_wc"].to_numpy(dtype=np.float64)[:, None]
    has_st = meta_sub["has_started"].to_numpy(dtype=bool)

    d_oil = np.clip(np.asarray(oil_q_delta, dtype=np.float64), OIL_DELTA_CLIP_LO, OIL_DELTA_CLIP_HI)
    log_cap = float(np.log1p(max(float(max_oil_rate), 1000.0)))
    oil_orig = np.expm1(np.clip(anc_o_log + d_oil, 0.0, log_cap))
    oil_orig = np.sort(np.clip(oil_orig, 0.0, None), axis=-1)
    oil_orig[~has_st, :] = 0.0

    wc_orig = np.sort(np.clip(anc_w + np.asarray(wc_q_delta, dtype=np.float64), 0.0, 1.0), axis=-1)
    wc_orig[~has_st, :] = np.nan

    return np.stack([oil_orig, wc_orig], axis=1).astype(np.float64)


def _build_ml_pred_df(meta_sub: pd.DataFrame, q_orig: np.ndarray, model_name: str, horizon_months: int) -> pd.DataFrame:
    """Attach ``(N, 2, 3)`` original-unit quantiles to metadata for CQR/MC/scoreboard."""
    df = meta_sub.copy().reset_index(drop=True)
    df["model"] = model_name
    df["horizon_months"] = int(horizon_months)
    df["oil_P90_low"] = q_orig[:, 0, 0]
    df["oil_P50_mid"] = q_orig[:, 0, 1]
    df["oil_P10_high"] = q_orig[:, 0, 2]
    df["wc_P90_low"] = q_orig[:, 1, 0]
    df["wc_P50_mid"] = q_orig[:, 1, 1]
    df["wc_P10_high"] = q_orig[:, 1, 2]
    return df


def _ml_pred_df_to_scoreboard_panel(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Convert Mode 2 ML prediction DataFrame into ``compute_norne_opm_scoreboard`` panel format."""
    rows: List[Dict[str, Any]] = []
    has_started_col = "has_started" in pred_df.columns
    for r in pred_df.itertuples(index=False):
        o = max(0.0, float(r.oil_P50_mid))
        wc_raw = float(r.wc_P50_mid) if pd.notna(r.wc_P50_mid) else np.nan
        started = bool(r.has_started) if has_started_col else np.isfinite(wc_raw)
        if not started:
            liq = 0.0
            wc_out = np.nan
            allow_z = False
        elif o <= 1e-6:
            liq = 0.0
            wc_out = float(np.clip(wc_raw, 0.0, 1.0)) if np.isfinite(wc_raw) else np.nan
            allow_z = np.isfinite(wc_out)
        elif np.isfinite(wc_raw):
            wc_out = float(np.clip(wc_raw, 0.0, 1.0))
            liq = o / max(1.0 - wc_out, 1e-2)
            allow_z = True
        else:
            liq = o
            wc_out = np.nan
            allow_z = False
        rows.append(_make_pred_row(pd.Timestamp(r.target_date), float(r.days_in_period), str(r.well), o, liq, wc_out, allow_zero_liq_wc=allow_z))
    return pd.DataFrame(rows)


def _build_norne_ml_split_masks(
    meta: pd.DataFrame,
    train_end_excl: pd.Timestamp,
    val_start: pd.Timestamp,
    test_start: pd.Timestamp,
    test_end_incl: pd.Timestamp,
    active_oil_threshold: float = FLOWING_OIL_RATE_THRESHOLD_SM3D,
) -> Dict[str, np.ndarray]:
    """Build strictly causal split masks with Volve Stage-2 active-to-active oil filtering.

    Oil training and early-stopping masks (``tr_oil_nn``, ``va_oil_nn``, ``tr_oil_gbr``)
    retain ONLY started active-to-active rows (``oil_actual > 1.0`` AND
    ``anchor_oil > 1.0`` Sm3/d), mirroring ``tr_wc`` and Volve Stage-2 parity.
    Blind evaluation ``te_mask`` is unfiltered so all 15 months x 10 wells are scored.
    """
    td = meta["target_date"]
    has_st = meta["has_started"].to_numpy(dtype=bool)
    wc_val = meta["wc_valid"].to_numpy(dtype=bool)
    oil_act = meta["oil_actual"].to_numpy(dtype=np.float64) > float(active_oil_threshold)
    anc_act = meta["anchor_oil"].to_numpy(dtype=np.float64) > float(active_oil_threshold)
    oil_active_pair = oil_act & anc_act

    tr_nn = (td < val_start).to_numpy(dtype=bool)
    va_nn = ((td >= val_start) & (td < test_start)).to_numpy(dtype=bool)
    tr_all = (td < train_end_excl).to_numpy(dtype=bool)
    te_mask = ((td >= test_start) & (td <= test_end_incl)).to_numpy(dtype=bool)

    return {
        "tr_nn": tr_nn,
        "va_nn": va_nn,
        "tr_all": tr_all,
        "te_mask": te_mask,
        "oil_act": oil_act,
        "anc_act": anc_act,
        "oil_active_pair": oil_active_pair,
        "tr_oil_started_nn": tr_nn & has_st,
        "va_oil_started_nn": va_nn & has_st,
        "tr_oil_started_gbr": tr_all & has_st,
        "tr_oil_nn": tr_nn & has_st & oil_active_pair,
        "va_oil_nn": va_nn & has_st & oil_active_pair,
        "tr_wc_nn": tr_nn & has_st & wc_val,
        "va_wc_nn": va_nn & has_st & wc_val,
        "tr_oil_gbr": tr_all & has_st & oil_active_pair,
        "tr_wc_gbr": tr_all & has_st & wc_val,
    }


def _safe_range(arr: np.ndarray, mask: np.ndarray) -> Tuple[float, float]:
    """Return finite ``(min, max)`` of ``arr[mask]`` or ``(nan, nan)`` when empty."""
    vals = np.asarray(arr[mask], dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan"), float("nan")
    return float(vals.min()), float(vals.max())


def fit_predict_norne_ml_split(
    ds: Dict[str, Any],
    train_end_excl: pd.Timestamp,
    val_start: pd.Timestamp,
    test_start: pd.Timestamp,
    test_end_incl: pd.Timestamp,
    horizon_months: int,
    seeds: Sequence[int] = (42, 43, 44),
    max_epochs: int = 60,
    device: Optional[torch.device] = None,
    ds_nn: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Fit Q-HistGBR, 3-seed Q-GRU, 3-seed Q-TCN & Blend strictly before ``test_start``.

    When ``ds_nn`` is provided (built from a ``MonthlyCRMPKovalModel`` fit strictly before
    ``val_start``), neural models use ``ds_nn`` so early-stopping ``va_nn`` never sees
    in-sample physics features. Active oil training targets are clipped to
    ``[OIL_DELTA_CLIP_LO, OIL_DELTA_CLIP_HI]`` matching the inverse transform.
    """
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds_nn_eff = ds_nn if ds_nn is not None else ds
    meta = ds["meta_df"]
    masks = _build_norne_ml_split_masks(meta, train_end_excl, val_start, test_start, test_end_incl)
    tr_nn = masks["tr_nn"]
    tr_oil_nn = masks["tr_oil_nn"]
    va_oil_nn = masks["va_oil_nn"]
    tr_wc_nn = masks["tr_wc_nn"]
    va_wc_nn = masks["va_wc_nn"]
    tr_oil_gbr = masks["tr_oil_gbr"]
    tr_wc_gbr = masks["tr_wc_gbr"]
    te_mask = masks["te_mask"]

    if not (bool(tr_oil_nn.any()) and bool(va_oil_nn.any()) and bool(tr_oil_gbr.any())):
        raise ValueError(
            f"Empty active-to-active oil mask for H={horizon_months}m "
            f"(tr_oil_nn={int(tr_oil_nn.sum())}, va_oil_nn={int(va_oil_nn.sum())}, "
            f"tr_oil_gbr={int(tr_oil_gbr.sum())})."
        )

    # Fit scalers strictly on active-to-active started pre-cutoff training rows
    scaler_mask = tr_oil_nn if bool(tr_oil_nn.any()) else tr_nn
    X_seq_sc, X_stat_sc, _, _ = _scale_seq_stat_pre_split(
        ds_nn_eff["X_seq"], ds_nn_eff["X_stat"], scaler_mask, ds_nn_eff["n_cont_stat"], clip_z=4.0
    )

    # Physical pre-cutoff ceiling derived strictly from training observed rates (< val_start)
    max_oil_rate = max(1000.0, float(meta.loc[scaler_mask, "oil_actual"].max()) * 1.5)

    meta_te = meta.loc[te_mask].reset_index(drop=True)
    X_tab = ds["X_tab"]
    X_tab_te = X_tab.loc[te_mask]
    y_oil = ds["y_oil"]
    y_oil_fit = np.clip(y_oil, OIL_DELTA_CLIP_LO, OIL_DELTA_CLIP_HI).astype(np.float32)
    y_wc = ds["y_wc"]

    # Audit before/after active-to-active oil training mask counts and target ranges
    mask_audit: Dict[str, Any] = {
        "n_tr_wc_nn": int(tr_wc_nn.sum()),
        "n_va_wc_nn": int(va_wc_nn.sum()),
        "n_tr_wc_gbr": int(tr_wc_gbr.sum()),
        "n_test": int(te_mask.sum()),
        "n_spikes_gt5p5_before": int((masks["tr_oil_started_gbr"] & (y_oil > 5.5)).sum()),
        "n_spikes_gt5p5_after": int((tr_oil_gbr & (y_oil > 5.5)).sum()),
        "n_clipped_gt2p0_gbr": int((tr_oil_gbr & (y_oil > OIL_DELTA_CLIP_HI)).sum()),
    }
    for key, m_started, m_active in (
        ("tr_oil_nn", masks["tr_oil_started_nn"], tr_oil_nn),
        ("va_oil_nn", masks["va_oil_started_nn"], va_oil_nn),
        ("tr_oil_gbr", masks["tr_oil_started_gbr"], tr_oil_gbr),
    ):
        b_min, b_max = _safe_range(y_oil, m_started)
        a_min, a_max = _safe_range(y_oil, m_active)
        mask_audit[f"n_{key}_started"] = int(m_started.sum())
        mask_audit[f"n_{key}_active"] = int(m_active.sum())
        mask_audit[f"n_{key}_removed"] = int((m_started & ~m_active).sum())
        mask_audit[f"n_{key}_zero_anchor"] = int((m_started & ~masks["anc_act"]).sum())
        mask_audit[f"n_{key}_shutin_target"] = int((m_started & ~masks["oil_act"]).sum())
        mask_audit[f"y_oil_{key}_min_before"] = b_min
        mask_audit[f"y_oil_{key}_max_before"] = b_max
        mask_audit[f"y_oil_{key}_min_after"] = a_min
        mask_audit[f"y_oil_{key}_max_after"] = a_max

    n_seq_f = X_seq_sc.shape[2]
    n_stat_f = X_stat_sc.shape[1]
    quantiles = (0.10, 0.50, 0.90)
    cfg = ModelConfig(
        batch_size=64,
        max_epochs=max_epochs,
        lr=2e-3,
        weight_decay=1e-2,
        early_stop_patience=12,
        lr_patience=5,
        grad_clip=1.0,
        quantiles=quantiles,
        use_amp=False,
        use_gpu_cache=True,
    )

    runtimes: Dict[str, Dict[str, float]] = {}

    # ---- 1. Q-HistGBR (decoupled Oil & WC masks, zero NaN target pollution) ----
    t0 = time.perf_counter()
    cat_cols = ["well_id"]
    gbr_oil = [
        HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_depth=3, learning_rate=0.05,
            max_iter=150, min_samples_leaf=10, categorical_features=cat_cols, random_state=42,
        ).fit(X_tab.loc[tr_oil_gbr], y_oil_fit[tr_oil_gbr])
        for q in quantiles
    ]
    gbr_wc = [
        HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_depth=3, learning_rate=0.05,
            max_iter=150, min_samples_leaf=10, categorical_features=cat_cols, random_state=42,
        ).fit(X_tab.loc[tr_wc_gbr], y_wc[tr_wc_gbr])
        for q in quantiles
    ]
    gbr_train_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    gbr_o_d = np.sort(np.stack([m.predict(X_tab_te) for m in gbr_oil], axis=-1), axis=-1)
    gbr_w_d = np.sort(np.stack([m.predict(X_tab_te) for m in gbr_wc], axis=-1), axis=-1)
    gbr_infer_s = time.perf_counter() - t0
    q_gbr = _deltas_to_orig_quantiles(gbr_o_d, gbr_w_d, meta_te, max_oil_rate=max_oil_rate)
    runtimes["Q-HistGBR"] = {"fit_sec": gbr_train_s, "infer_sec": gbr_infer_s, "total_sec": gbr_train_s + gbr_infer_s}

    # ---- 2. Q-GRU (multi-seed, monotonic Oil, unconstrained WC) ----
    w_tr_o = np.ones(int(tr_oil_nn.sum()), dtype=np.float32)
    w_tr_w = np.ones(int(tr_wc_nn.sum()), dtype=np.float32)
    gru_o_preds, gru_w_preds = [], []
    gru_fit_s, gru_inf_s = 0.0, 0.0
    for s in seeds:
        seed_everything(s)
        mo: torch.nn.Module = SingleTargetQuantileGRU(
            n_seq_f, n_stat_f, hidden=32, num_layers=1, n_q=3,
            gru_dropout=0.0, head_dropout=0.15, monotonic_quantiles=True,
        )
        t0 = time.perf_counter()
        mo, _ = train_torch_model(
            mo, X_seq_sc[tr_oil_nn], X_stat_sc[tr_oil_nn], y_oil_fit[tr_oil_nn], w_tr_o,
            X_seq_sc[va_oil_nn], X_stat_sc[va_oil_nn], y_oil_fit[va_oil_nn],
            cfg=cfg, device=dev, is_quantile=True, seed=s, max_epochs=max_epochs, target_kind="oil",
        )
        gru_fit_s += time.perf_counter() - t0
        p_o, ms_o = predict_torch_model(mo, X_seq_sc[te_mask], X_stat_sc[te_mask], dev)
        gru_inf_s += ms_o / 1000.0
        gru_o_preds.append(p_o)

        mw: torch.nn.Module = SingleTargetQuantileGRU(
            n_seq_f, n_stat_f, hidden=32, num_layers=1, n_q=3,
            gru_dropout=0.0, head_dropout=0.15, monotonic_quantiles=False,
        )
        t0 = time.perf_counter()
        mw, _ = train_torch_model(
            mw, X_seq_sc[tr_wc_nn], X_stat_sc[tr_wc_nn], y_wc[tr_wc_nn], w_tr_w,
            X_seq_sc[va_wc_nn], X_stat_sc[va_wc_nn], y_wc[va_wc_nn],
            cfg=cfg, device=dev, is_quantile=True, seed=s, max_epochs=max_epochs, target_kind="wc",
        )
        gru_fit_s += time.perf_counter() - t0
        p_w, ms_w = predict_torch_model(mw, X_seq_sc[te_mask], X_stat_sc[te_mask], dev)
        gru_inf_s += ms_w / 1000.0
        gru_w_preds.append(np.sort(p_w, axis=-1))

    q_gru = _deltas_to_orig_quantiles(np.mean(gru_o_preds, axis=0), np.mean(gru_w_preds, axis=0), meta_te, max_oil_rate=max_oil_rate)
    runtimes["Q-GRU"] = {"fit_sec": gru_fit_s, "infer_sec": gru_inf_s, "total_sec": gru_fit_s + gru_inf_s}

    # ---- 3. Q-TCN (multi-seed, monotonic Oil, unconstrained WC) ----
    tcn_o_preds, tcn_w_preds = [], []
    tcn_fit_s, tcn_inf_s = 0.0, 0.0
    for s in seeds:
        seed_everything(s)
        mo = SingleTargetQuantileTCN(
            n_seq_f, n_stat_f, hidden=32, dilations=(1, 2), kernel_size=3, n_q=3,
            dropout=0.15, head_dropout=0.15, monotonic_quantiles=True,
        )
        t0 = time.perf_counter()
        mo, _ = train_torch_model(
            mo, X_seq_sc[tr_oil_nn], X_stat_sc[tr_oil_nn], y_oil_fit[tr_oil_nn], w_tr_o,
            X_seq_sc[va_oil_nn], X_stat_sc[va_oil_nn], y_oil_fit[va_oil_nn],
            cfg=cfg, device=dev, is_quantile=True, seed=s, max_epochs=max_epochs, target_kind="oil",
        )
        tcn_fit_s += time.perf_counter() - t0
        p_o, ms_o = predict_torch_model(mo, X_seq_sc[te_mask], X_stat_sc[te_mask], dev)
        tcn_inf_s += ms_o / 1000.0
        tcn_o_preds.append(p_o)

        mw = SingleTargetQuantileTCN(
            n_seq_f, n_stat_f, hidden=32, dilations=(1, 2), kernel_size=3, n_q=3,
            dropout=0.15, head_dropout=0.15, monotonic_quantiles=False,
        )
        t0 = time.perf_counter()
        mw, _ = train_torch_model(
            mw, X_seq_sc[tr_wc_nn], X_stat_sc[tr_wc_nn], y_wc[tr_wc_nn], w_tr_w,
            X_seq_sc[va_wc_nn], X_stat_sc[va_wc_nn], y_wc[va_wc_nn],
            cfg=cfg, device=dev, is_quantile=True, seed=s, max_epochs=max_epochs, target_kind="wc",
        )
        tcn_fit_s += time.perf_counter() - t0
        p_w, ms_w = predict_torch_model(mw, X_seq_sc[te_mask], X_stat_sc[te_mask], dev)
        tcn_inf_s += ms_w / 1000.0
        tcn_w_preds.append(np.sort(p_w, axis=-1))

    q_tcn = _deltas_to_orig_quantiles(np.mean(tcn_o_preds, axis=0), np.mean(tcn_w_preds, axis=0), meta_te, max_oil_rate=max_oil_rate)
    runtimes["Q-TCN"] = {"fit_sec": tcn_fit_s, "infer_sec": tcn_inf_s, "total_sec": tcn_fit_s + tcn_inf_s}

    # ---- 4. Blend (50/25/25) reusing blend_quantile_predictions ----
    t0 = time.perf_counter()
    # Blend oil strictly non-crossing; blend WC across valid started rows (NaN preserved on unstarted)
    q_blend = np.empty_like(q_gru, dtype=np.float64)
    q_blend[:, 0, :] = blend_quantile_predictions([q_gru[:, 0, :], q_tcn[:, 0, :], q_gbr[:, 0, :]], [0.50, 0.25, 0.25])
    q_blend[:, 0, :] = np.sort(np.clip(q_blend[:, 0, :], 0.0, None), axis=-1)
    q_blend[:, 1, :] = blend_quantile_predictions([q_gru[:, 1, :], q_tcn[:, 1, :], q_gbr[:, 1, :]], [0.50, 0.25, 0.25])
    q_blend[:, 1, :] = np.sort(np.clip(q_blend[:, 1, :], 0.0, 1.0), axis=-1)
    has_st_te = meta_te["has_started"].to_numpy(dtype=bool)
    q_blend[~has_st_te, 0, :] = 0.0
    q_blend[~has_st_te, 1, :] = np.nan
    b_inf_s = time.perf_counter() - t0
    runtimes["Blend (50/25/25)"] = {
        "fit_sec": gbr_train_s + gru_fit_s + tcn_fit_s,
        "infer_sec": gbr_infer_s + gru_inf_s + tcn_inf_s + b_inf_s,
        "total_sec": gbr_train_s + gru_fit_s + tcn_fit_s + gbr_infer_s + gru_inf_s + tcn_inf_s + b_inf_s,
    }

    preds = {
        "Q-HistGBR": _build_ml_pred_df(meta_te, q_gbr, "Q-HistGBR", horizon_months),
        "Q-GRU": _build_ml_pred_df(meta_te, q_gru, "Q-GRU", horizon_months),
        "Q-TCN": _build_ml_pred_df(meta_te, q_tcn, "Q-TCN", horizon_months),
        "Blend (50/25/25)": _build_ml_pred_df(meta_te, q_blend, "Blend (50/25/25)", horizon_months),
    }
    return {"preds": preds, "runtimes": runtimes, "mask_audit": mask_audit}


def _active_to_active_oil_mask(frame: pd.DataFrame) -> np.ndarray:
    """Return boolean mask for started active-to-active well-months (matching Stage-2 oil)."""
    mask = frame["oil_actual"].to_numpy(dtype=np.float64) > FLOWING_OIL_RATE_THRESHOLD_SM3D
    if "anchor_oil" in frame.columns:
        mask &= frame["anchor_oil"].to_numpy(dtype=np.float64) > FLOWING_OIL_RATE_THRESHOLD_SM3D
    if "has_started" in frame.columns:
        mask &= frame["has_started"].fillna(False).to_numpy(dtype=bool)
    return mask


def calibrate_norne_cqr_aci(
    pred_df: pd.DataFrame,
    warmup_df: Optional[pd.DataFrame],
    horizon_months: int,
    alpha: float = 0.20,
    min_hist: int = 12,
    max_hist: int = 60,
    aci_gamma: float = 0.02,
    max_oil_cap: Optional[float] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Apply strictly causal CQR+ACI reusing ``volve.calibration.apply_causal_cqr_aci``.

    Oil CQR scores and ACI updates are scoped strictly to resolved active-to-active
    well-months (``has_started & oil_actual > 1.0 & anchor_oil > 1.0``) with optional
    physical ``max_oil_cap``, matching Stage-2 training and Volve's active-day
    calibration contract without peeking at the current row's outcome. WC is calibrated
    strictly on active finite-WC rows so shut-in ``NaN`` never pollutes ``conformal_quantile``.
    """
    h_days = CAUSAL_CQR_HORIZON_DAYS.get(int(horizon_months), int(horizon_months) * 28)

    # ---- Oil CQR+ACI (strictly causal active-to-active score mask; dummy WC discarded) ----
    p_oil = pred_df.copy()
    p_oil["_oil_cqr_valid"] = _active_to_active_oil_mask(p_oil)
    p_oil["wc_actual"] = 0.5
    p_oil["wc_P90_low"] = 0.4
    p_oil["wc_P50_mid"] = 0.5
    p_oil["wc_P10_high"] = 0.6
    w_oil = None
    if warmup_df is not None and not warmup_df.empty:
        w_tmp = warmup_df.copy()
        w_a2a = _active_to_active_oil_mask(w_tmp)
        if bool(w_a2a.any()):
            w_oil = w_tmp.loc[w_a2a].copy()
            w_oil["_oil_cqr_valid"] = True
            w_oil["wc_actual"] = 0.5
            w_oil["wc_P90_low"] = 0.4
            w_oil["wc_P50_mid"] = 0.5
            w_oil["wc_P10_high"] = 0.6
    cal_oil = apply_causal_cqr_aci(
        p_oil,
        horizon_days=h_days,
        alpha=alpha,
        min_hist=min_hist,
        max_hist=max_hist,
        use_aci=True,
        aci_gamma=aci_gamma,
        warmup_df=w_oil,
        asymmetric=False,
        max_oil_cap=max_oil_cap,
        oil_score_mask_col="_oil_cqr_valid",
    )

    out = pred_df.copy()
    out["target_date"] = pd.to_datetime(out["target_date"])
    oil_cols = ["well", "target_date", "oil_P90_cal", "oil_P10_cal", "cal_source"]
    out = out.drop(columns=[c for c in ["oil_P90_cal", "oil_P10_cal", "cal_source", "wc_P90_cal", "wc_P10_cal"] if c in out.columns])
    out = out.merge(cal_oil[oil_cols], on=["well", "target_date"], how="left")

    # Zero-out unstarted rows strictly so P90=P50=P10=0 (known strictly at m - H)
    unstarted = ~out["has_started"].to_numpy(dtype=bool) if "has_started" in out.columns else np.zeros(len(out), dtype=bool)
    out.loc[unstarted, ["oil_P90_low", "oil_P50_mid", "oil_P10_high", "oil_P90_cal", "oil_P10_cal"]] = 0.0

    # Zero-anchor started rows (known strictly at m - H) stay at capped raw quantiles
    if "anchor_oil" in out.columns:
        zero_anc = (~unstarted) & (out["anchor_oil"].to_numpy(dtype=np.float64) <= FLOWING_OIL_RATE_THRESHOLD_SM3D)
        if bool(zero_anc.any()):
            out.loc[zero_anc, "oil_P90_cal"] = out.loc[zero_anc, "oil_P90_low"].to_numpy(dtype=np.float64)
            out.loc[zero_anc, "oil_P10_cal"] = out.loc[zero_anc, "oil_P10_high"].to_numpy(dtype=np.float64)

    # Enforce physical cap & strict non-crossing Oil ordering
    o_p50 = np.maximum(0.0, out["oil_P50_mid"].to_numpy(dtype=np.float64))
    o_lo = np.maximum(0.0, out["oil_P90_cal"].to_numpy(dtype=np.float64))
    o_hi = np.maximum(0.0, out["oil_P10_cal"].to_numpy(dtype=np.float64))
    if max_oil_cap is not None:
        o_hi = np.minimum(o_hi, np.maximum(float(max_oil_cap), o_p50))
    o_mat = np.sort(np.column_stack([o_lo, o_p50, o_hi]), axis=1)
    out["oil_P90_cal"] = o_mat[:, 0]
    out["oil_P50_mid"] = o_mat[:, 1]
    out["oil_P10_cal"] = o_mat[:, 2]

    # ---- WC CQR+ACI (strictly finite active rows) ----
    wc_mask = out["wc_actual"].notna() & out["wc_P50_mid"].notna()
    out["wc_P90_cal"] = out["wc_P90_low"].to_numpy(dtype=np.float64)
    out["wc_P10_cal"] = out["wc_P10_high"].to_numpy(dtype=np.float64)
    if wc_mask.any():
        p_wc = out.loc[wc_mask].copy()
        w_wc = None
        if warmup_df is not None and not warmup_df.empty:
            wm = warmup_df["wc_actual"].notna() & warmup_df["wc_P50_mid"].notna()
            if wm.any():
                w_wc = warmup_df.loc[wm].copy()
        cal_wc = apply_causal_cqr_aci(
            p_wc,
            horizon_days=h_days,
            alpha=alpha,
            min_hist=min_hist,
            max_hist=max_hist,
            use_aci=True,
            aci_gamma=aci_gamma,
            warmup_df=w_wc,
            asymmetric=False,
        )
        wc_map = cal_wc.set_index(["well", "target_date"])[["wc_P90_cal", "wc_P10_cal"]]
        for idx, row in out.loc[wc_mask].iterrows():
            key = (row["well"], row["target_date"])
            if key in wc_map.index:
                lo_w = float(wc_map.loc[key, "wc_P90_cal"])
                hi_w = float(wc_map.loc[key, "wc_P10_cal"])
                mid_w = float(np.clip(row["wc_P50_mid"], 0.0, 1.0))
                out.loc[idx, "wc_P90_cal"] = float(np.clip(min(lo_w, mid_w, hi_w), 0.0, 1.0))
                out.loc[idx, "wc_P10_cal"] = float(np.clip(max(lo_w, mid_w, hi_w), 0.0, 1.0))

    # Empirical coverage & Winkler scores (scoped cleanly to active-to-active / active well-months)
    act_oil = out["oil_actual"].to_numpy(dtype=np.float64)
    o_lo_c = out["oil_P90_cal"].to_numpy(dtype=np.float64)
    o_hi_c = out["oil_P10_cal"].to_numpy(dtype=np.float64)
    o_lo_r = out["oil_P90_low"].to_numpy(dtype=np.float64)
    o_hi_r = out["oil_P10_high"].to_numpy(dtype=np.float64)
    act_mask = act_oil > FLOWING_OIL_RATE_THRESHOLD_SM3D
    a2a_mask = _active_to_active_oil_mask(out)
    eval_mask = a2a_mask if bool(a2a_mask.any()) else act_mask

    if bool(eval_mask.any()):
        oil_cov_raw = float(np.mean((act_oil[eval_mask] >= o_lo_r[eval_mask]) & (act_oil[eval_mask] <= o_hi_r[eval_mask])) * 100.0)
        oil_cov_cal = float(np.mean((act_oil[eval_mask] >= o_lo_c[eval_mask]) & (act_oil[eval_mask] <= o_hi_c[eval_mask])) * 100.0)
        oil_wk_cal = float(
            winkler_interval_score(
                np.log1p(act_oil[eval_mask]),
                np.log1p(o_lo_c[eval_mask]),
                np.log1p(o_hi_c[eval_mask]),
                alpha=alpha,
            )
        )
    else:
        oil_cov_raw, oil_cov_cal, oil_wk_cal = np.nan, np.nan, np.nan

    oil_cov_cal_act = (
        float(np.mean((act_oil[act_mask] >= o_lo_c[act_mask]) & (act_oil[act_mask] <= o_hi_c[act_mask])) * 100.0)
        if bool(act_mask.any())
        else np.nan
    )

    if wc_mask.any():
        gw = out.loc[wc_mask]
        wy = gw["wc_actual"].to_numpy(dtype=np.float64)
        wc_cov_raw = float(np.mean((wy >= gw["wc_P90_low"]) & (wy <= gw["wc_P10_high"])) * 100.0)
        wc_cov_cal = float(np.mean((wy >= gw["wc_P90_cal"]) & (wy <= gw["wc_P10_cal"])) * 100.0)
        wc_wk_cal = winkler_interval_score(
            wy,
            gw["wc_P90_cal"].to_numpy(dtype=np.float64),
            gw["wc_P10_cal"].to_numpy(dtype=np.float64),
            alpha=alpha,
        )
    else:
        wc_cov_raw, wc_cov_cal, wc_wk_cal = np.nan, np.nan, np.nan

    uq_metrics = {
        "oil_cov_raw_pct": oil_cov_raw,
        "oil_cov_cal_pct": oil_cov_cal,
        "oil_cov_cal_active_pct": oil_cov_cal_act,
        "oil_winkler_cal": float(oil_wk_cal),
        "wc_cov_raw_pct": wc_cov_raw,
        "wc_cov_cal_pct": wc_cov_cal,
        "wc_winkler_cal": float(wc_wk_cal),
        "max_oil_p10_cal": float(np.max(o_hi_c)) if len(o_hi_c) > 0 else 0.0,
    }
    return out, uq_metrics


def simulate_monthly_correlated_cumulative_oil(
    pred_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    n_sims: int = 2000,
    seed: int = 42,
    shrinkage: float = 0.25,
    max_gamma: float = 0.35,
) -> Dict[str, Any]:
    """Monthly Jensen-centered ``gaussian_ar1_bias`` Portfolio MC reusing ``volve.calibration`` helpers."""
    df = pred_df.copy()
    df["target_date"] = pd.to_datetime(df["target_date"])
    oof = oof_df.copy()
    oof["target_date"] = pd.to_datetime(oof["target_date"])

    if oof.empty or df.empty:
        raise ValueError("Both pred_df and oof_df must be non-empty for monthly Portfolio MC.")
    if oof["target_date"].max() >= df["target_date"].min():
        raise ValueError(
            f"Post-cutoff residual leakage detected: oof max ({oof['target_date'].max()}) "
            f">= pred min ({df['target_date'].min()})."
        )

    # Fit monthly residual AR(1), cross-well correlation R, and 3-month persistent bias gamma
    # Exclude shut-in and unstarted rows from _z residual fitting
    oof_active_mask = (oof["oil_actual"].to_numpy(dtype=np.float64) > FLOWING_OIL_RATE_THRESHOLD_SM3D) & (
        oof["oil_P50_mid"].to_numpy(dtype=np.float64) > FLOWING_OIL_RATE_THRESHOLD_SM3D
    )
    if "has_started" in oof.columns:
        oof_active_mask &= oof["has_started"].fillna(False).to_numpy(dtype=bool)
    if "anchor_oil" in oof.columns:
        oof_active_mask &= oof["anchor_oil"].to_numpy(dtype=np.float64) > FLOWING_OIL_RATE_THRESHOLD_SM3D
    oof_fit = oof.loc[oof_active_mask].copy() if bool(oof_active_mask.any()) else oof.copy()

    mid_o, sl_o_raw, sh_o_raw = _extract_log_scales(oof_fit)
    sl_o, sh_o = _cap_mc_log_scales(sl_o_raw, sh_o_raw)
    y_o = np.log(oof_fit["oil_actual"].clip(lower=1.0).to_numpy(dtype=np.float64))
    diff = y_o - mid_o
    oof_fit["_z"] = np.clip(np.where(diff >= 0.0, diff / sh_o, diff / sl_o), -4.0, 4.0)

    wells = sorted(df["well"].astype(str).unique().tolist())
    n_w = len(wells)
    w_to_i = {w: i for i, w in enumerate(wells)}
    oof_months = sorted(oof_fit["target_date"].unique())
    z_mat = (
        oof_fit.pivot_table(index="target_date", columns="well", values="_z", aggfunc="mean")
        .reindex(index=oof_months, columns=wells)
        .to_numpy(dtype=np.float64)
    )

    raw_phis: List[Optional[float]] = []
    n_pairs: List[int] = []
    for wi in range(n_w):
        col = z_mat[:, wi]
        ok = np.isfinite(col[:-1]) & np.isfinite(col[1:])
        n_ok = int(ok.sum())
        n_pairs.append(n_ok)
        if n_ok >= 4 and np.std(col[:-1][ok]) > 1e-6 and np.std(col[1:][ok]) > 1e-6:
            r = float(np.corrcoef(col[:-1][ok], col[1:][ok])[0, 1])
            raw_phis.append(float(np.clip(r, 0.0, 0.90)) if np.isfinite(r) else None)
        else:
            raw_phis.append(None)
    valid_p = [p for p in raw_phis if p is not None]
    pooled_phi = float(np.mean(valid_p)) if valid_p else 0.40
    phi_vec = np.array(
        [
            pooled_phi
            if (p_raw := raw_phis[i]) is None
            else float(np.clip((n_pairs[i] / (n_pairs[i] + 8.0)) * p_raw + (8.0 / (n_pairs[i] + 8.0)) * pooled_phi, 0.0, 0.90))
            for i in range(n_w)
        ],
        dtype=np.float64,
    )

    corr_raw = np.eye(n_w, dtype=np.float64)
    for i in range(n_w):
        for j in range(i + 1, n_w):
            ok = np.isfinite(z_mat[:, i]) & np.isfinite(z_mat[:, j])
            if int(ok.sum()) >= 5 and np.std(z_mat[ok, i]) > 1e-6 and np.std(z_mat[ok, j]) > 1e-6:
                r = float(np.corrcoef(z_mat[ok, i], z_mat[ok, j])[0, 1])
                if np.isfinite(r):
                    corr_raw[i, j] = corr_raw[j, i] = float(np.clip(r, -0.90, 0.90))
    corr_mat = _project_psd_corr((1.0 - shrinkage) * corr_raw + shrinkage * np.eye(n_w, dtype=np.float64))

    # 3-month block persistent bias fraction gamma
    raw_g: List[float] = []
    for wi in range(n_w):
        col = z_mat[:, wi]
        phi_w = float(phi_vec[wi])
        b_means, v_ar1s = [], []
        for s0 in range(0, len(col), 3):
            blk = col[s0 : s0 + 3]
            idx = np.nonzero(np.isfinite(blk))[0]
            if len(idx) < 2:
                continue
            b_means.append(float(np.mean(blk[idx])))
            v_ar1s.append(float(np.mean(phi_w ** np.abs(idx[:, None] - idx[None, :]))))
        if len(b_means) >= 2:
            obs_v = float(np.mean(np.square(b_means)))
            exp_v = float(np.mean(v_ar1s))
            raw_g.append(float(np.clip((obs_v - exp_v) / max(1.0 - exp_v, 0.10), 0.0, max_gamma)))
    pooled_gamma = float(np.mean(raw_g)) if raw_g else 0.0
    gam_vec = np.full(n_w, pooled_gamma, dtype=np.float64)

    phi_u = np.clip((phi_vec - gam_vec) / np.maximum(1.0 - gam_vec, 0.10), 0.0, 0.90)
    chol_init = np.linalg.cholesky(corr_mat)
    chol_innov_u = np.linalg.cholesky(_project_psd_cov(corr_mat * (1.0 - np.outer(phi_u, phi_u)), eps=1e-5))
    chol_bias = np.linalg.cholesky(_project_psd_corr(0.5 * corr_mat + 0.5 * np.eye(n_w, dtype=np.float64)))

    pred_months = sorted(df["target_date"].unique())
    t_len = len(pred_months)
    m_to_t = {m: i for i, m in enumerate(pred_months)}

    rng = np.random.default_rng(seed)
    b_sim = np.clip(rng.standard_normal((n_sims, n_w)) @ chol_bias.T, -3.5, 3.5)
    z_sim = np.empty((n_sims, t_len, n_w), dtype=np.float64)
    cur = rng.standard_normal((n_sims, n_w)) @ chol_init.T
    z_sim[:, 0, :] = cur
    for t in range(1, t_len):
        cur = cur * phi_u + rng.standard_normal((n_sims, n_w)) @ chol_innov_u.T
        z_sim[:, t, :] = cur
    z_sim = np.clip(z_sim, -4.0, 4.0)

    mid_log, sig_lo, sig_hi = _extract_log_scales(df)
    lo_col = "oil_P90_cal" if "oil_P90_cal" in df.columns else "oil_P90_low"
    hi_col = "oil_P10_cal" if "oil_P10_cal" in df.columns else "oil_P10_high"
    t_idx = df["target_date"].map(m_to_t).to_numpy(dtype=np.int64)
    w_idx = df["well"].astype(str).map(w_to_i).to_numpy(dtype=np.int64)
    days_arr = df["days_in_period"].to_numpy(dtype=np.float64)

    field_m_sim = np.zeros((n_sims, t_len), dtype=np.float64)
    for wi in range(n_w):
        mask = w_idx == wi
        if not mask.any():
            continue
        ti = t_idx[mask]
        ml = mid_log[mask][None, :]
        sl_1d, sh_1d = _cap_mc_log_scales(sig_lo[mask], sig_hi[mask])
        d_scale = (days_arr[mask] / 1000.0)[None, :]
        zero_mask = (df.loc[mask, "oil_P50_mid"].to_numpy(dtype=np.float64) <= 1e-6) & (
            df.loc[mask, hi_col].to_numpy(dtype=np.float64) <= 1e-6
        )

        su = float(np.sqrt(max(1.0 - gam_vec[wi], 0.0)))
        sb = float(np.sqrt(max(gam_vec[wi], 0.0)))
        zw = z_sim[:, ti, wi]
        bw = b_sim[:, wi : wi + 1]
        sig_u = np.where(zw >= 0.0, su * sh_1d[None, :], su * sl_1d[None, :])
        sig_b = np.where(bw >= 0.0, sb * sh_1d[None, :], sb * sl_1d[None, :])
        shift_u = _clipped_split_lognormal_log_shift(su * sl_1d, su * sh_1d)[None, :]
        log_y = np.clip(ml - shift_u + sig_u * zw + sig_b * bw, ml + MC_LOG_CLIP_LO, ml + MC_LOG_CLIP_HI)
        y_ksm3 = np.exp(log_y) * d_scale
        if zero_mask.any():
            y_ksm3[:, zero_mask] = 0.0
        np.add.at(field_m_sim, (slice(None), ti), y_ksm3)

    cum_sim = np.cumsum(field_m_sim, axis=1)
    field_tot = field_m_sim.sum(axis=1)
    act_m = np.zeros(t_len, dtype=np.float64)
    nlo_m = np.zeros(t_len, dtype=np.float64)
    nhi_m = np.zeros(t_len, dtype=np.float64)
    np.add.at(act_m, t_idx, df["oil_vol_obs"].to_numpy(dtype=np.float64) / 1000.0)
    np.add.at(nlo_m, t_idx, df[lo_col].to_numpy(dtype=np.float64) * days_arr / 1000.0)
    np.add.at(nhi_m, t_idx, df[hi_col].to_numpy(dtype=np.float64) * days_arr / 1000.0)

    p50_sum = float(np.sum(df["oil_P50_mid"].to_numpy(dtype=np.float64) * days_arr / 1000.0))
    act_tot = float(act_m.sum())
    p90_mc = float(np.quantile(field_tot, 0.10))
    p50_mc = float(np.quantile(field_tot, 0.50))
    p10_mc = float(np.quantile(field_tot, 0.90))
    naive_wid = float(nhi_m.sum() - nlo_m.sum())
    mc_wid = p10_mc - p90_mc

    return {
        "dates": pred_months,
        "cum_actual": np.cumsum(act_m),
        "cum_p90_mc": np.quantile(cum_sim, 0.10, axis=0),
        "cum_p50_mc": np.quantile(cum_sim, 0.50, axis=0),
        "cum_p10_mc": np.quantile(cum_sim, 0.90, axis=0),
        "actual_total_ksm3": act_tot,
        "mc_p90_ksm3": p90_mc,
        "mc_p50_ksm3": p50_mc,
        "mc_p10_ksm3": p10_mc,
        "mc_actual_in_band": bool(p90_mc <= act_tot <= p10_mc),
        "mc_p50_drift_pct": float((p50_mc - p50_sum) / max(p50_sum, 1e-9) * 100.0),
        "mc_width_reduction_pct": float((1.0 - mc_wid / max(naive_wid, 1e-9)) * 100.0),
        "pooled_phi_monthly": pooled_phi,
        "pooled_gamma_monthly": pooled_gamma,
    }


def _classify_window_regimes(
    obs_window: pd.DataFrame,
    eval_wells: Sequence[str],
    min_active_frac: float = 0.80,
) -> Dict[str, str]:
    """Classify wells strictly from observed activity inside ``obs_window``."""
    n_tot = max(1, int(obs_window["month_start"].nunique()))
    min_active_m = int(np.ceil(float(min_active_frac) * n_tot))
    regimes: Dict[str, str] = {}
    for w in eval_wells:
        g = obs_window.loc[obs_window["well"] == w]
        active_m = int(
            (pd.to_numeric(g["liq_rate_obs"], errors="coerce").fillna(0.0) > FLOWING_OIL_RATE_THRESHOLD_SM3D).sum()
        )
        regimes[w] = "continuous" if active_m >= min_active_m else "intermittent"
    return regimes


def _baseline_rolling_preds_from_meta(
    meta_sub: pd.DataFrame,
    target_months: Sequence[pd.Timestamp],
    obs_monthly: pd.DataFrame,
    inj_monthly: pd.DataFrame,
    crmp_model: MonthlyCRMPKovalModel,
    eval_wells: Sequence[str],
    horizon_months: int,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, float]]:
    """Generate rolling_naive, rolling_dca, and rolling_crmp_koval panels with individual timings."""
    t0 = time.perf_counter()
    naive_rows = []
    for r in meta_sub.itertuples(index=False):
        started = bool(r.has_started)
        wc_n = float(r.anchor_wc) if (started and np.isfinite(r.anchor_wc)) else np.nan
        liq_n = (
            float(r.last_oil) / max(1.0 - wc_n, 1e-2)
            if (r.last_oil > FLOWING_OIL_RATE_THRESHOLD_SM3D and np.isfinite(wc_n))
            else float(r.last_oil)
        )
        naive_rows.append(
            _make_pred_row(
                pd.Timestamp(r.target_date),
                float(r.days_in_period),
                str(r.well),
                float(r.last_oil),
                liq_n,
                wc_n,
                allow_zero_liq_wc=started,
            )
        )
    naive_df = pd.DataFrame(naive_rows)
    t_naive = time.perf_counter() - t0

    t0 = time.perf_counter()
    dca_rows = []
    for r in meta_sub.itertuples(index=False):
        started = bool(r.has_started)
        d_o = float(r.dca_pred_oil)
        wc_d = float(r.anchor_wc) if (started and np.isfinite(r.anchor_wc)) else np.nan
        liq_d = d_o / max(1.0 - wc_d, 1e-2) if (d_o > 1e-6 and np.isfinite(wc_d)) else d_o
        dca_rows.append(
            _make_pred_row(
                pd.Timestamp(r.target_date),
                float(r.days_in_period),
                str(r.well),
                d_o,
                liq_d,
                wc_d,
                allow_zero_liq_wc=started,
            )
        )
    dca_df = pd.DataFrame(dca_rows)
    t_dca = time.perf_counter() - t0

    t0 = time.perf_counter()
    crmp_df = crmp_model.predict_rolling(
        obs_monthly,
        inj_monthly,
        eval_wells=eval_wells,
        target_months=target_months,
        horizon_months=horizon_months,
    )
    t_crmp = time.perf_counter() - t0

    return (
        {
            "rolling_naive": naive_df,
            "rolling_dca": dca_df,
            "rolling_crmp_koval": crmp_df,
        },
        {
            "rolling_naive": float(t_naive),
            "rolling_dca": float(t_dca),
            "rolling_crmp_koval": float(t_crmp),
        },
    )


def _resolve_pre_tcut_cv_folds(
    obs: pd.DataFrame,
    t_cut_ts: pd.Timestamp,
    cv_folds: Optional[Sequence[Tuple[str, str]]],
) -> Tuple[Tuple[str, str], ...]:
    """Return explicit CV folds, locked defaults for Norne T_cut, or dynamic pre-t_cut folds."""
    if cv_folds is not None:
        return tuple(cv_folds)
    if t_cut_ts == pd.Timestamp(NORNE_TCUT):
        return DEFAULT_CV_FOLDS
    pre_months = sorted(obs.loc[obs["month_start"] < t_cut_ts, "month_start"].unique())
    if len(pre_months) < 12:
        raise ValueError(f"Insufficient pre-t_cut months ({len(pre_months)}) to derive dynamic CV folds.")
    fold_len = min(6, max(2, len(pre_months) // 4))
    folds: List[Tuple[str, str]] = []
    for k in (3, 2, 1):
        end_idx = len(pre_months) - (k - 1) * fold_len - 1
        start_idx = end_idx - fold_len + 1
        if start_idx >= fold_len:
            folds.append(
                (
                    pd.Timestamp(pre_months[start_idx]).strftime("%Y-%m-%d"),
                    pd.Timestamp(pre_months[end_idx]).strftime("%Y-%m-%d"),
                )
            )
    if not folds:
        folds.append(
            (
                pd.Timestamp(pre_months[-fold_len]).strftime("%Y-%m-%d"),
                pd.Timestamp(pre_months[-1]).strftime("%Y-%m-%d"),
            )
        )
    return tuple(folds)


def run_mode2_rolling_benchmark(
    obs_monthly: pd.DataFrame,
    inj_monthly: pd.DataFrame,
    horizons: Sequence[int] = (1, 3),
    eval_wells: Sequence[str] = NORNE_SCORED_WELLS,
    excluded_wells: Sequence[str] = NORNE_EXCLUDED_WELLS,
    t_cut: str | dt.date | pd.Timestamp = NORNE_TCUT,
    cv_folds: Optional[Sequence[Tuple[str, str]]] = None,
    regime_map: Optional[Dict[str, str]] = None,
    seeds: Sequence[int] = (42, 43, 44),
    max_epochs: int = 60,
    seq_len: int = 6,
    mc_n_sims: int = 2000,
    blind_val_months: int = 6,
) -> Dict[str, Any]:
    """Run Mode 2 rolling causal benchmark (3-fold pre-cutoff CV + blind CQR+ACI + Portfolio MC)."""
    t_cut_ts = pd.Timestamp(t_cut)
    eff_regimes = regime_map or NORNE_REGIME_MAP
    obs = obs_monthly.copy()
    obs["month_start"] = pd.to_datetime(obs["month_start"], format="mixed")
    eff_cv_folds = _resolve_pre_tcut_cv_folds(obs, t_cut_ts, cv_folds)
    blind_months = sorted(obs.loc[obs["month_start"] >= t_cut_ts, "month_start"].unique())
    blind_end = blind_months[-1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Pre-cutoff physical cap strictly from < t_cut_ts observed rates
    pre_obs = obs.loc[(obs["month_start"] < t_cut_ts) & (obs["well"].isin(list(eval_wells)))]
    max_train_oil_rate = max(1000.0, float(pre_obs["oil_rate_obs"].max()) if not pre_obs.empty else 1000.0)
    max_oil_cap = 2.5 * max_train_oil_rate

    cv_rows: List[Dict[str, Any]] = []
    sb_rows: List[Dict[str, Any]] = []
    pw_parts: List[pd.DataFrame] = []
    mc_bundles: Dict[int, Dict[str, Any]] = {}
    blind_preds_by_h: Dict[int, Dict[str, pd.DataFrame]] = {}
    mask_audit_by_h: Dict[int, Dict[str, Any]] = {}

    for H in horizons:
        print(f"\n[Mode 2 | H={H}m] Running {len(eff_cv_folds)}-fold expanding pre-cutoff CV on {device}...")
        oof_by_model: Dict[str, List[pd.DataFrame]] = {m: [] for m in ("Q-HistGBR", "Q-GRU", "Q-TCN", "Blend (50/25/25)")}
        cv_base_panels: Dict[str, List[pd.DataFrame]] = {m: [] for m in ("rolling_naive", "rolling_dca", "rolling_crmp_koval")}
        fold_mask_audits: List[Dict[str, Any]] = []

        # ---- Pre-Cutoff Expanding CV (< T_cut) ----
        for fi, (vs_str, ve_str) in enumerate(eff_cv_folds, start=1):
            vs_ts, ve_ts = pd.Timestamp(vs_str), pd.Timestamp(ve_str)
            assert ve_ts < t_cut_ts, f"CV fold leaks past T_cut: {ve_ts} >= {t_cut_ts}"
            inner_val_start = vs_ts - pd.DateOffset(months=4)

            t0 = time.perf_counter()
            crmp_f = MonthlyCRMPKovalModel().fit(obs, inj_monthly, eval_wells=eval_wells, fit_cutoff=vs_ts)
            # Fit separate CRMP+Koval strictly before inner_val_start for early-stopping va_nn
            crmp_val_f = MonthlyCRMPKovalModel().fit(obs, inj_monthly, eval_wells=eval_wells, fit_cutoff=inner_val_start)
            ds_f = build_norne_monthly_causal_dataset(obs, inj_monthly, eval_wells, H, crmp_f, seq_len=seq_len, regime_map=eff_regimes)
            ds_nn_f = build_norne_monthly_causal_dataset(obs, inj_monthly, eval_wells, H, crmp_val_f, seq_len=seq_len, regime_map=eff_regimes)
            f_meta = ds_f["meta_df"]
            f_mask = ((f_meta["target_date"] >= vs_ts) & (f_meta["target_date"] <= ve_ts)).to_numpy(dtype=bool)
            f_months = sorted(f_meta.loc[f_mask, "target_date"].unique())

            base_f, _ = _baseline_rolling_preds_from_meta(f_meta.loc[f_mask], f_months, obs, inj_monthly, crmp_f, eval_wells, H)
            for bn, bdf in base_f.items():
                cv_base_panels[bn].append(bdf)

            ml_f = fit_predict_norne_ml_split(
                ds_f, train_end_excl=vs_ts, val_start=inner_val_start,
                test_start=vs_ts, test_end_incl=ve_ts, horizon_months=H,
                seeds=seeds, max_epochs=max_epochs, device=device, ds_nn=ds_nn_f,
            )
            fold_mask_audits.append(ml_f["mask_audit"])
            for mn, mdf in ml_f["preds"].items():
                oof_by_model[mn].append(mdf)
            print(f"  Fold {fi} ({vs_str}..{ve_str}) done in {time.perf_counter() - t0:.1f}s")

        # Score pre-cutoff OOF across all 7 models using strictly CV-window regime stratification
        oof_concat: Dict[str, pd.DataFrame] = {mn: pd.concat(lst, ignore_index=True) for mn, lst in oof_by_model.items()}
        cv_obs_start = pd.Timestamp(eff_cv_folds[0][0])
        cv_obs_end = pd.Timestamp(eff_cv_folds[-1][1])
        obs_cv = obs.loc[(obs["month_start"] >= cv_obs_start) & (obs["month_start"] <= cv_obs_end)]
        cv_regime_map = _classify_window_regimes(obs_cv, eval_wells)

        for bn, lst in cv_base_panels.items():
            bdf = pd.concat(lst, ignore_index=True)
            sm, _ = compute_norne_opm_scoreboard(bdf, obs_cv, eval_wells, cv_obs_start, bn, excluded_wells=excluded_wells, cadence="monthly", regime_map=cv_regime_map)
            sm["horizon_months"] = int(H)
            sm["cv_window"] = f"{eff_cv_folds[0][0]}..{eff_cv_folds[-1][1]}"
            cv_rows.append(sm)
        for mn, mdf in oof_concat.items():
            panel_m = _ml_pred_df_to_scoreboard_panel(mdf)
            sm, _ = compute_norne_opm_scoreboard(panel_m, obs_cv, eval_wells, cv_obs_start, mn, excluded_wells=excluded_wells, cadence="monthly", regime_map=cv_regime_map)
            sm["horizon_months"] = int(H)
            sm["cv_window"] = f"{eff_cv_folds[0][0]}..{eff_cv_folds[-1][1]}"
            cv_rows.append(sm)

        # ---- Blind Test Fit (< t_cut_ts) ----
        print(f"[Mode 2 | H={H}m] Training blind models strictly < {t_cut_ts.date()}...")
        val_start_blind = t_cut_ts - pd.DateOffset(months=int(blind_val_months))
        t0 = time.perf_counter()
        crmp_blind = MonthlyCRMPKovalModel().fit(obs, inj_monthly, eval_wells=eval_wells, fit_cutoff=t_cut_ts)
        crmp_fit_s = time.perf_counter() - t0
        # Fit separate CRMP+Koval strictly before val_start_blind for early-stopping va_nn
        crmp_val_blind = MonthlyCRMPKovalModel().fit(obs, inj_monthly, eval_wells=eval_wells, fit_cutoff=val_start_blind)

        ds_b = build_norne_monthly_causal_dataset(obs, inj_monthly, eval_wells, H, crmp_blind, seq_len=seq_len, regime_map=eff_regimes)
        ds_nn_b = build_norne_monthly_causal_dataset(obs, inj_monthly, eval_wells, H, crmp_val_blind, seq_len=seq_len, regime_map=eff_regimes)
        b_meta = ds_b["meta_df"]
        b_mask = (b_meta["target_date"] >= t_cut_ts).to_numpy(dtype=bool)

        base_blind, base_inf_times = _baseline_rolling_preds_from_meta(
            b_meta.loc[b_mask], blind_months, obs, inj_monthly, crmp_blind, eval_wells, H
        )

        ml_blind = fit_predict_norne_ml_split(
            ds_b, train_end_excl=t_cut_ts, val_start=val_start_blind,
            test_start=t_cut_ts, test_end_incl=blind_end, horizon_months=H,
            seeds=seeds, max_epochs=max_epochs, device=device, ds_nn=ds_nn_b,
        )
        mask_audit_by_h[int(H)] = {
            "blind": ml_blind["mask_audit"],
            "cv_folds": fold_mask_audits,
            "val_start_blind": val_start_blind.strftime("%Y-%m-%d"),
            "max_oil_cap": float(max_oil_cap),
            "cv_regime_map": cv_regime_map,
            "crmp_blind_params": {
                w: {
                    "converged": bool(p.converged),
                    "opt_status": int(p.opt_status),
                    "koval_converged": bool(p.koval_converged),
                    "koval_opt_status": int(p.koval_opt_status),
                    "r2_liq_train": float(p.r2_liq_train) if np.isfinite(p.r2_liq_train) else np.nan,
                    "crm_fallback": bool(p.crm_fallback),
                    "koval_fallback": bool(p.koval_fallback),
                }
                for w, p in crmp_blind.params.items()
            },
        }

        blind_preds_by_h[H] = {}
        for bn, bdf in base_blind.items():
            blind_preds_by_h[H][bn] = bdf
            sm, pwm = compute_norne_opm_scoreboard(bdf, obs, eval_wells, t_cut_ts, bn, excluded_wells=excluded_wells, cadence="monthly", regime_map=eff_regimes)
            sm["mode"] = f"mode2_rolling_h{H}m"
            sm["horizon_months"] = int(H)
            sm["fit_sec"] = float(crmp_fit_s if bn == "rolling_crmp_koval" else 0.0)
            sm["infer_sec"] = float(base_inf_times[bn])
            sm["total_runtime_sec"] = sm["fit_sec"] + sm["infer_sec"]
            for k in ("oil_cov_raw_pct", "oil_cov_cal_pct", "oil_cov_cal_active_pct", "oil_winkler_cal", "wc_cov_raw_pct", "wc_cov_cal_pct", "wc_winkler_cal", "max_oil_p10_cal", "mc_p90_ksm3", "mc_p50_ksm3", "mc_p10_ksm3", "mc_actual_in_band", "mc_p50_drift_pct", "mc_width_reduction_pct"):
                sm[k] = np.nan
            sb_rows.append(sm)
            pwm["horizon_months"] = int(H)
            pw_parts.append(pwm)

        for mn, mdf in ml_blind["preds"].items():
            # Apply strictly pre-cutoff CQR+ACI to OOF so MC residual fitting shares consistent band scaling
            oof_cal_df, _ = calibrate_norne_cqr_aci(
                oof_concat[mn], warmup_df=None, horizon_months=H,
                alpha=0.20, min_hist=12, max_hist=60, aci_gamma=0.02, max_oil_cap=max_oil_cap,
            )
            cal_df, uq = calibrate_norne_cqr_aci(
                mdf, warmup_df=oof_concat[mn], horizon_months=H,
                alpha=0.20, min_hist=12, max_hist=60, aci_gamma=0.02, max_oil_cap=max_oil_cap,
            )
            blind_preds_by_h[H][mn] = cal_df
            panel_m = _ml_pred_df_to_scoreboard_panel(cal_df)
            sm, pwm = compute_norne_opm_scoreboard(panel_m, obs, eval_wells, t_cut_ts, mn, excluded_wells=excluded_wells, cadence="monthly", regime_map=eff_regimes)
            rt = ml_blind["runtimes"][mn]
            sm["mode"] = f"mode2_rolling_h{H}m"
            sm["horizon_months"] = int(H)
            sm["fit_sec"] = float(rt["fit_sec"])
            sm["infer_sec"] = float(rt["infer_sec"])
            sm["total_runtime_sec"] = float(rt["total_sec"])
            sm.update(uq)

            mc = simulate_monthly_correlated_cumulative_oil(cal_df, oof_cal_df, n_sims=mc_n_sims, seed=42)
            sm["mc_p90_ksm3"] = mc["mc_p90_ksm3"]
            sm["mc_p50_ksm3"] = mc["mc_p50_ksm3"]
            sm["mc_p10_ksm3"] = mc["mc_p10_ksm3"]
            sm["mc_actual_in_band"] = mc["mc_actual_in_band"]
            sm["mc_p50_drift_pct"] = mc["mc_p50_drift_pct"]
            sm["mc_width_reduction_pct"] = mc["mc_width_reduction_pct"]
            if mn == "Blend (50/25/25)":
                mc_bundles[H] = mc
            sb_rows.append(sm)
            pwm["horizon_months"] = int(H)
            pw_parts.append(pwm)

    cv_df = pd.DataFrame(cv_rows)
    scoreboard_df = pd.DataFrame(sb_rows)
    per_well_df = pd.concat(pw_parts, ignore_index=True) if pw_parts else pd.DataFrame()
    exact_obs_ksm3 = assert_norne_obs_conservation(scoreboard_df, obs, eval_wells=eval_wells, t_cut=t_cut_ts, tol_ksm3=1e-3)

    return {
        "cv_df": cv_df,
        "scoreboard_df": scoreboard_df,
        "per_well_df": per_well_df,
        "mc_bundles": mc_bundles,
        "blind_preds_by_h": blind_preds_by_h,
        "mask_audit_by_h": mask_audit_by_h,
        "exact_obs_ksm3": exact_obs_ksm3,
    }


# ---------------------------------------------------------------------------
# Figures & Summary Report
# ---------------------------------------------------------------------------


def _plot_mode1_figure(
    obs_monthly: pd.DataFrame,
    mode1_res: Dict[str, Any],
    mode2_res: Optional[Dict[str, Any]],
    out_path: Path,
    t_cut_ts: pd.Timestamp,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    obs = obs_monthly.copy()
    obs["month_start"] = pd.to_datetime(obs["month_start"], format="mixed")
    sb1 = mode1_res["scoreboard_df"]
    pw1 = mode1_res["per_well_df"]
    panels1 = mode1_res["pred_panels"]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))

    # (a) 15-month blind cumulative oil
    ax = axes[0, 0]
    obs_b = obs.loc[(obs["month_start"] >= t_cut_ts) & (obs["well"].isin(NORNE_SCORED_WELLS))]
    obs_cum = obs_b.groupby("month_start")["oil_vol_obs"].sum().sort_index().cumsum() / 1000.0
    ax.plot(obs_cum.index, obs_cum.values, color="black", lw=2.4, label=f"Observed ({obs_cum.iloc[-1]:,.1f} kSm³)")
    for cn, lbl_base, col, ls in [
        ("naive_frozen_tcut", "Last observed", "#7f8c8d", ":"),
        ("arps_dca_open_loop", "Arps DCA", "#2980b9", "--"),
        ("crmp_koval_open_loop_frozen_inj", "CRMP + Koval (frozen inj", "#16a085", "-"),
        ("crmp_koval_open_loop_oracle_inj", "CRMP + Koval (actual inj", "#27ae60", "-."),
    ]:
        pc = panels1[cn].groupby("month_start")["oil_vol_sim"].sum().sort_index().cumsum() / 1000.0
        lbl = f"{lbl_base}, {pc.iloc[-1]:,.1f})" if "(" in lbl_base else f"{lbl_base} ({pc.iloc[-1]:,.1f})"
        ax.plot(pc.index, pc.values, color=col, ls=ls, lw=1.8, label=lbl)
    opm_pts = [
        ("opm_blind_bhp_frozen_inj", "OPM Flow (frozen inj", "#e74c3c", "o"),
        ("opm_blind_lrat_frozen_inj", "OPM Flow LRAT (frozen inj", "#e67e22", "s"),
        ("opm_oracle_inj_bhp", "OPM Flow (actual inj", "#8e44ad", "^"),
    ]
    for cn, lbl_base, col, mk in opm_pts:
        r = sb1.loc[sb1["case_name"] == cn]
        if not r.empty:
            val = float(r["field_cum_oil_pred_ksm3"].iloc[0])
            ax.scatter([obs_cum.index[-1]], [val], color=col, marker=mk, s=78, zorder=5, label=f"{lbl_base}, {val:,.1f})")
    ax.set_title("(a) 15-Month Field Cumulative Oil (kSm³)", fontweight="bold", fontsize=10.5)
    ax.set_ylabel("Cumulative oil (kSm³)")
    ax.legend(fontsize=7.6, loc="upper left")
    ax.grid(alpha=0.3)

    # (b) Mode 1 Cont (6) & Vol-Weighted (10) Oil WAPE (%)
    ax = axes[0, 1]
    m1_elig = sb1.loc[sb1["blind_oil_eligible"] == True].copy()
    labels_short = {
        "opm_blind_bhp_frozen_inj": "OPM\n(frozen inj)",
        "opm_blind_lrat_frozen_inj": "OPM LRAT\n(frozen inj)",
        "opm_oracle_inj_bhp": "OPM\n(actual inj)",
        "naive_frozen_tcut": "Last\nobserved",
        "arps_dca_open_loop": "Arps\nDCA",
        "crmp_koval_open_loop_frozen_inj": "CRMP+Koval\n(frozen inj)",
        "crmp_koval_open_loop_oracle_inj": "CRMP+Koval\n(actual inj)",
    }
    x = np.arange(len(m1_elig))
    w_bar = 0.36
    ax.bar(x - w_bar / 2, m1_elig["oil_wape_continuous_pct"], w_bar, label="Continuous (6 wells)", color="#1f77b4")
    ax.bar(x + w_bar / 2, m1_elig["oil_wape_vol_weighted_pct"], w_bar, label="Volume-weighted (10 wells)", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels([labels_short.get(c, c) for c in m1_elig["case_name"]], fontsize=7.6)
    ax.set_ylabel("Oil WAPE (%)")
    ax.set_title("(b) Open-Loop Oil WAPE (%)", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # (c) D-1CH Water Cut Recovery (OPM vs CRMP+Koval, optional Mode 2 Blend H=1m)
    ax = axes[1, 0]
    d1_start = t_cut_ts - pd.DateOffset(months=6)
    d1_obs = obs.loc[(obs["well"] == "D-1CH") & (obs["month_start"] >= d1_start)].sort_values("month_start")
    ax.plot(d1_obs["month_start"], d1_obs["wc_obs"] * 100.0, color="black", lw=2.3, label="Observed D-1CH")
    d1_cf = panels1["crmp_koval_open_loop_frozen_inj"].loc[lambda d: d["well"] == "D-1CH"].sort_values("month_start")
    if not pw1.empty:
        r_opm = pw1.loc[(pw1["case_name"] == "opm_blind_bhp_frozen_inj") & (pw1["well"] == "D-1CH")]
        if not r_opm.empty:
            opm_mae = float(r_opm["wc_mae_pts"].iloc[0])
            opm_mean_wc = float(r_opm["pred_mean_wc_pct"].iloc[0])
            ax.hlines(
                opm_mean_wc,
                xmin=t_cut_ts,
                xmax=d1_cf["month_start"].max(),
                color="#e74c3c",
                ls="--",
                lw=1.8,
                label=f"OPM Flow mean ({opm_mean_wc:.1f}%, MAE {opm_mae:.1f} pts)",
            )
    ax.plot(d1_cf["month_start"], d1_cf["wc_sim"] * 100.0, color="#16a085", lw=1.9, label="CRMP + Koval (frozen inj)")
    if mode2_res is not None and isinstance(mode2_res.get("blind_preds_by_h"), dict):
        d1_bl = mode2_res["blind_preds_by_h"].get(1, {}).get("Blend (50/25/25)")
        if d1_bl is not None:
            d1_b = d1_bl.loc[d1_bl["well"] == "D-1CH"].sort_values("target_date")
            ax.plot(d1_b["target_date"], d1_b["wc_P50_mid"] * 100.0, color="#9b59b6", lw=2.0, label="Final ensemble (1-month)")
    ax.axvline(t_cut_ts, ymin=0.0, ymax=0.80, color="red", ls=":", lw=1.4, label="Forecast cutoff", zorder=2)
    ax.set_title("(c) D-1CH Water Cut Recovery (%)", fontweight="bold", fontsize=10.5)
    ax.set_ylabel("Water cut (%)")
    ax.set_ylim(0, 118)
    ax.tick_params(axis="x", rotation=25, labelsize=8)
    ax.legend(fontsize=7.6, loc="upper left", ncol=2, frameon=True, framealpha=1.0)
    ax.grid(alpha=0.3)

    # (d) Continuous 6-well Oil WAPE breakdown
    ax = axes[1, 1]
    case_specs = [
        ("opm_blind_bhp_frozen_inj", "OPM Flow (frozen inj)", "#e74c3c"),
        ("crmp_koval_open_loop_frozen_inj", "CRMP + Koval (frozen inj)", "#16a085"),
        ("arps_dca_open_loop", "Arps DCA", "#2980b9"),
    ]
    case_cols = [c for c, _, _ in case_specs]
    cont_pw = pw1.loc[(pw1["well"].isin(NORNE_CONTINUOUS_WELLS)) & (pw1["case_name"].isin(case_cols))]
    if not cont_pw.empty:
        piv_raw = cont_pw.pivot(index="well", columns="case_name", values="oil_wape_pct").reindex(
            list(NORNE_CONTINUOUS_WELLS)
        )
        avail_specs = [(c, lbl, col) for c, lbl, col in case_specs if c in piv_raw.columns]
        if avail_specs:
            piv = piv_raw[[c for c, _, _ in avail_specs]]
            piv.rename(columns={c: lbl for c, lbl, _ in avail_specs}).plot(
                kind="bar", ax=ax, color=[col for _, _, col in avail_specs]
            )
    ax.set_title("(d) Continuous 6-Well Open-Loop Oil WAPE (%)", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("")
    ax.set_ylabel("Oil WAPE (%)")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_mode2_figure(
    mode1_res: Dict[str, Any],
    mode2_res: Dict[str, Any],
    out_path: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    sb1 = mode1_res["scoreboard_df"]
    sb2 = mode2_res["scoreboard_df"]
    model_order = ["rolling_naive", "rolling_dca", "rolling_crmp_koval", "Q-HistGBR", "Q-GRU", "Q-TCN", "Blend (50/25/25)"]
    short_m = ["Last\nobs", "Arps\nDCA", "CRMP\n+Koval", "HistGBR", "GRU", "TCN", "Final\nensemble"]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))

    # (a) Cont (6) Oil WAPE (%) H=1m vs H=3m
    ax = axes[0, 0]
    x = np.arange(len(model_order))
    w_bar = 0.35
    h1 = sb2.loc[sb2["horizon_months"] == 1].set_index("case_name").reindex(model_order)
    h3 = sb2.loc[sb2["horizon_months"] == 3].set_index("case_name").reindex(model_order)
    ax.bar(x - w_bar / 2, h1["oil_wape_continuous_pct"], w_bar, label="1-month (6 continuous wells)", color="#2c7bb6")
    ax.bar(x + w_bar / 2, h3["oil_wape_continuous_pct"], w_bar, label="3-month (6 continuous wells)", color="#fdae61")
    opm_c1 = sb1.loc[sb1["case_name"] == "opm_blind_bhp_frozen_inj", "oil_wape_continuous_pct"]
    if not opm_c1.empty:
        ax.axhline(
            float(opm_c1.iloc[0]),
            color="#d7191c",
            ls="--",
            lw=1.6,
            label=f"OPM Flow 15m open-loop ({float(opm_c1.iloc[0]):.1f}%)",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(short_m, fontsize=8.3)
    ax.set_ylabel("Oil WAPE (%)")
    ax.set_ylim(0, 62)
    ax.set_title("(a) Rolling Monthly Oil WAPE — Continuous 6 Wells (%)", fontweight="bold", fontsize=10.5)
    ax.legend(fontsize=7.8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    # (b) Cont (6) WC MAE (pts) H=1m vs H=3m
    ax = axes[0, 1]
    ax.bar(x - w_bar / 2, h1["wc_mae_continuous_pts"], w_bar, label="1-month water cut MAE", color="#1a9641")
    ax.bar(x + w_bar / 2, h3["wc_mae_continuous_pts"], w_bar, label="3-month water cut MAE", color="#a6d96a")
    opm_wc = sb1.loc[sb1["case_name"] == "opm_blind_bhp_frozen_inj", "wc_mae_continuous_pts"]
    ora_wc = sb1.loc[sb1["case_name"] == "wconhist_oracle", "wc_mae_continuous_pts"]
    if not opm_wc.empty:
        ax.axhline(float(opm_wc.iloc[0]), color="#d7191c", ls="--", lw=1.5, label=f"OPM Flow ({float(opm_wc.iloc[0]):.2f} pts)")
    if not ora_wc.empty:
        ax.axhline(float(ora_wc.iloc[0]), color="#7f8c8d", ls=":", lw=1.6, label=f"OPM history-matched ({float(ora_wc.iloc[0]):.2f} pts)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_m, fontsize=8.3)
    ax.set_ylabel("Water cut MAE (pts)")
    ax.set_title("(b) Rolling Monthly Water Cut MAE — Continuous 6 Wells (pts)", fontweight="bold", fontsize=10.5)
    ax.set_ylim(0, 15.5)
    ax.legend(fontsize=7.6, loc="center left", bbox_to_anchor=(0.01, 0.70), ncol=2)
    ax.grid(axis="y", alpha=0.3)

    # (c) Cumulative Oil Portfolio MC (monthly trajectory if available, else cached endpoint intervals)
    ax = axes[1, 0]
    mc_bundles = mode2_res.get("mc_bundles") or {}
    if mc_bundles:
        for H, col, alpha_f in [(1, "#2c7bb6", 0.22), (3, "#d95f02", 0.16)]:
            mc = mc_bundles.get(H)
            if mc is None:
                continue
            dts = mc["dates"]
            if H == 1:
                ax.plot(dts, mc["cum_actual"], color="black", lw=2.3, label=f"Observed ({mc['actual_total_ksm3']:,.1f} kSm³)")
            ax.fill_between(dts, mc["cum_p90_mc"], mc["cum_p10_mc"], color=col, alpha=alpha_f, label=f"{H}-month MC P90–P10 ({mc['mc_p90_ksm3']:,.0f}–{mc['mc_p10_ksm3']:,.0f})")
            ax.plot(dts, mc["cum_p50_mc"], color=col, lw=1.8, ls=("-" if H == 1 else "--"), label=f"{H}-month MC P50 ({mc['mc_p50_ksm3']:,.1f})")
        ax.set_title("(c) Final Ensemble Cumulative Oil and Portfolio MC", fontweight="bold", fontsize=10.5)
        ax.set_ylabel("Cumulative oil (kSm³)")
        ax.legend(fontsize=7.8, loc="lower right")
        ax.grid(alpha=0.3)
    else:
        obs_tot = float(sb2["field_cum_oil_obs_ksm3"].iloc[0])
        ml_order = [("Q-HistGBR", "HistGBR"), ("Q-GRU", "GRU"), ("Q-TCN", "TCN"), ("Blend (50/25/25)", "Final ensemble")]
        y_rows = []
        y_lbls = []
        for H, col in [(1, "#2c7bb6"), (3, "#d95f02")]:
            for cn, nice in ml_order:
                row = sb2.loc[(sb2["horizon_months"] == H) & (sb2["case_name"] == cn)]
                if row.empty:
                    continue
                r = row.iloc[0]
                y_rows.append((float(r["mc_p90_ksm3"]), float(r["mc_p50_ksm3"]), float(r["mc_p10_ksm3"]), bool(r["mc_actual_in_band"]), col))
                y_lbls.append(f"{nice} ({H}m)")
        yy = np.arange(len(y_rows))
        for yi, (p90, p50, p10, in_b, col) in zip(yy, y_rows):
            ax.plot([p90, p10], [yi, yi], color=col, lw=6.5, alpha=0.35, solid_capstyle="butt")
            ax.plot([p90, p10], [yi, yi], color=col, lw=1.4, marker="|", markersize=10)
            ax.scatter([p50], [yi], color=col, s=55, zorder=4, edgecolor="white", linewidth=0.7)
            status = "In band" if in_b else "Outside"
            ax.text(p10 + 45, yi, status, va="center", ha="left", fontsize=7.6, color=("#1e293b" if in_b else "#b91c1c"))
        ax.axvline(obs_tot, color="black", lw=2.0, ls="-", label=f"Observed ({obs_tot:,.1f} kSm³)")
        ax.set_yticks(yy)
        ax.set_yticklabels(y_lbls, fontsize=8.4)
        ax.set_ylim(len(y_rows) + 0.35, -0.65)
        ax.set_xlim(2900, 5650)
        ax.set_xlabel("15-month cumulative oil (kSm³)")
        ax.set_title("(c) 15-Month Portfolio MC P90–P10 Ranges (7/8 Contain Observed)", fontweight="bold", fontsize=10.5)
        ax.legend(
            handles=[
                Line2D([0], [0], color="black", lw=2.0, label=f"Observed ({obs_tot:,.1f} kSm³)"),
                Line2D([0], [0], color="#2c7bb6", lw=5, alpha=0.45, label="1-month MC P90–P10"),
                Line2D([0], [0], color="#d95f02", lw=5, alpha=0.45, label="3-month MC P90–P10"),
            ],
            fontsize=7.6,
            loc="lower center",
            ncol=3,
            frameon=True,
            framealpha=1.0,
        )
        ax.grid(axis="x", alpha=0.3)

    # (d) Accuracy vs Wall-Clock Runtime (log-x seconds)
    ax = axes[1, 1]
    key_labels = {
        ("opm_blind_bhp_frozen_inj", 0): ("OPM Flow", (-54, 10)),
        ("crmp_koval_open_loop_frozen_inj", 0): ("CRMP + Koval", (-14, 10)),
        ("arps_dca_open_loop", 0): ("Arps DCA", (7, 4)),
        ("Q-HistGBR", 3): ("HistGBR (3m)", (-26, 10)),
        ("Q-GRU", 1): ("GRU (1m)", (-18, 10)),
        ("Blend (50/25/25)", 1): ("Final ensemble (1m)", (8, -4)),
        ("Blend (50/25/25)", 3): ("Final ensemble (3m)", (8, 1)),
    }
    for _, r in sb1.loc[sb1["blind_oil_eligible"] == True].iterrows():
        cn = str(r["case_name"])
        rt = max(float(r["total_runtime_sec"]), 1e-3)
        wape = float(r["oil_wape_continuous_pct"])
        col = "#e74c3c" if "opm" in cn else "#16a085"
        ax.scatter([rt], [wape], color=col, marker="o", s=78, alpha=0.9, zorder=3)
        if (cn, 0) in key_labels:
            nice, (dx, dy) = key_labels[(cn, 0)]
            ax.annotate(nice, (rt, wape), fontsize=8.0, xytext=(dx, dy), textcoords="offset points", color="#0f172a")
    for H, col, mk in [(1, "#2c7bb6", "s"), (3, "#d95f02", "^")]:
        sub = sb2.loc[(sb2["horizon_months"] == H) & (sb2["case_name"].isin(["Q-HistGBR", "Q-GRU", "Q-TCN", "Blend (50/25/25)"]))]
        for _, r in sub.iterrows():
            cn = str(r["case_name"])
            rt = max(float(r["total_runtime_sec"]), 1e-3)
            wape = float(r["oil_wape_continuous_pct"])
            ax.scatter([rt], [wape], color=col, marker=mk, s=78, alpha=0.9, zorder=3)
            if (cn, H) in key_labels:
                nice, (dx, dy) = key_labels[(cn, H)]
                ax.annotate(nice, (rt, wape), fontsize=8.0, xytext=(dx, dy), textcoords="offset points", color="#0f172a")
    ax.set_xscale("log")
    ax.set_xlim(0.012, 650)
    ax.set_ylim(23, 106)
    ax.set_xlabel("Total wall-clock runtime (seconds, log scale)")
    ax.set_ylabel("Continuous 6-well oil WAPE (%)")
    ax.set_title("(d) Accuracy vs. Runtime", fontweight="bold", fontsize=10.5)
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#e74c3c", markersize=8, label="Open-loop: OPM Flow"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#16a085", markersize=8, label="Open-loop: Analytical"),
            Line2D([0], [0], marker="s", color="w", markerfacecolor="#2c7bb6", markersize=8, label="Rolling: 1-month"),
            Line2D([0], [0], marker="^", color="w", markerfacecolor="#d95f02", markersize=8, label="Rolling: 3-month"),
        ],
        fontsize=7.7,
        loc="upper right",
    )
    ax.grid(True, which="both", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def regenerate_norne_figures_from_cache(
    norne_dir: Path | str = "outputs/norne",
    t_cut: str = NORNE_TCUT,
) -> None:
    """Regenerate both Norne PNG figures strictly from cached CSVs (zero PyTorch, zero OPM, zero CSV writes)."""
    d = Path(norne_dir)
    obs, inj = load_norne_panels(norne_dir=d, raw_summary_csv=None)
    sb1_cached = pd.read_csv(d / "open_loop_scoreboard.csv")
    sb2_cached = pd.read_csv(d / "rolling_scoreboard.csv")
    pw_all = pd.read_csv(d / "per_well_comparison.csv")
    pw1_cached = pw_all.loc[pw_all["mode"] == "mode1_open_loop"].copy()

    # Deterministic analytical Mode 1 curves in memory only (~0.4s); CSV metrics come strictly from cache.
    mode1_mem = run_mode1_open_loop_benchmark(obs, inj, opm_dir=d, t_cut=t_cut)
    mode1_for_plot = {
        "scoreboard_df": sb1_cached,
        "per_well_df": pw1_cached,
        "pred_panels": mode1_mem["pred_panels"],
    }
    mode2_for_plot = {
        "scoreboard_df": sb2_cached,
        "mc_bundles": {},
        "blind_preds_by_h": {},
    }
    _plot_mode1_figure(obs, mode1_for_plot, mode2_for_plot, d / "open_loop_opm_vs_crmp.png", pd.Timestamp(t_cut))
    _plot_mode2_figure(mode1_for_plot, mode2_for_plot, d / "rolling_cqr_and_runtime.png")


def write_norne_summary_report(
    mode1_res: Dict[str, Any],
    mode2_res: Dict[str, Any],
    per_well_cmp: pd.DataFrame,
    out_path: Path,
    t_cut: str,
) -> None:
    sb1 = mode1_res["scoreboard_df"]
    sb2 = mode2_res["scoreboard_df"]
    cv_df = mode2_res["cv_df"]
    obs_k = mode1_res["exact_obs_ksm3"]

    m1_cols = [
        "case_name", "n_scored_wells", "n_wc_scored_wells", "n_wc_periods_total", "n_excluded_wells",
        "oil_wape_continuous_pct", "oil_wape_vol_weighted_pct",
        "active_only_oil_wape_all10_pct", "oil_mean_error_pct",
        "wc_mae_continuous_pts", "wc_mean_error_pts",
        "field_cum_oil_obs_ksm3", "field_cum_oil_err_pct", "total_runtime_sec",
    ]
    m2_cols = [
        "horizon_months", "case_name", "n_wc_scored_wells", "n_wc_periods_total",
        "oil_wape_continuous_pct", "oil_wape_vol_weighted_pct",
        "active_only_oil_wape_all10_pct", "wc_mae_continuous_pts", "wc_mean_error_pts",
        "field_cum_oil_obs_ksm3", "field_cum_oil_err_pct",
        "oil_cov_cal_pct", "oil_cov_cal_active_pct", "wc_cov_cal_pct",
        "oil_winkler_cal", "wc_winkler_cal", "max_oil_p10_cal",
        "mc_p90_ksm3", "mc_p10_ksm3", "mc_p50_drift_pct", "mc_width_reduction_pct",
        "mc_actual_in_band", "total_runtime_sec",
    ]
    cv_cols = [
        "horizon_months", "case_name", "n_wc_scored_wells", "n_wc_periods_total",
        "oil_wape_continuous_pct", "oil_wape_vol_weighted_pct",
        "active_only_oil_wape_all10_pct", "wc_mae_continuous_pts",
        "wc_mean_error_pts", "field_cum_oil_err_pct",
    ]
    d1_rows = per_well_cmp.loc[per_well_cmp["well"] == "D-1CH"]

    audit_by_h = mode2_res.get("mask_audit_by_h", {})
    audit_lines: List[str] = [
        "## Active-Transition Training Mask",
        "- `_build_norne_ml_split_masks()` restricts Mode 2 oil training and validation masks (`tr_oil_nn`, `va_oil_nn`, `tr_oil_gbr`) to active-to-active transitions (`oil_actual > 1.0` AND `anchor_oil > 1.0` Sm3/d), keeping `y_oil` aligned with the inverse delta clip (`[-8.5, 2.0]`) and the `tr_wc_*` masks. Model architecture (`hidden=32`), seeds `(42, 43, 44)`, hyperparameters, Mode 1, CQR+ACI, Portfolio MC, and the blind evaluation cohort (`15` months x `10` wells, `3450.4446 kSm3`) are evaluated on the full unfiltered blind test split.",
    ]
    if audit_by_h:
        audit_rows: List[Dict[str, Any]] = []
        for h_key in sorted(audit_by_h.keys()):
            ba = audit_by_h[h_key].get("blind", {})
            for split_lbl in ("tr_oil_nn", "va_oil_nn", "tr_oil_gbr"):
                audit_rows.append(
                    {
                        "horizon": f"H={h_key}m",
                        "mask": split_lbl,
                        "N_before": ba.get(f"n_{split_lbl}_started"),
                        "N_active": ba.get(f"n_{split_lbl}_active"),
                        "removed": ba.get(f"n_{split_lbl}_removed"),
                        "zero_anc": ba.get(f"n_{split_lbl}_zero_anchor"),
                        "shutin_tgt": ba.get(f"n_{split_lbl}_shutin_target"),
                        "y_before": f"[{ba.get(f'y_oil_{split_lbl}_min_before', float('nan')):+.2f}, {ba.get(f'y_oil_{split_lbl}_max_before', float('nan')):+.2f}]",
                        "y_after": f"[{ba.get(f'y_oil_{split_lbl}_min_after', float('nan')):+.2f}, {ba.get(f'y_oil_{split_lbl}_max_after', float('nan')):+.2f}]",
                    }
                )
            audit_lines.append(
                f"- **`H={h_key}m` Blind Split Spikes (`y_oil > 5.5`):** "
                f"`{ba.get('n_spikes_gt5p5_before', 0)}` -> **`{ba.get('n_spikes_gt5p5_after', 0)}`** "
                f"(unfiltered blind test rows preserved: `N_test = {ba.get('n_test', 0)}`)."
            )
        audit_lines.append("```text\n" + pd.DataFrame(audit_rows).to_string(index=False) + "\n```")

    opm_t = _load_opm_runtime_sec(out_path.parent)
    h_t = opm_t["wconhist_oracle"][0]
    r_lo = min(opm_t[c][1] for c in ("opm_blind_bhp_frozen_inj", "opm_blind_lrat_frozen_inj", "opm_oracle_inj_bhp"))
    r_hi = max(opm_t[c][1] for c in ("opm_blind_bhp_frozen_inj", "opm_blind_lrat_frozen_inj", "opm_oracle_inj_bhp"))
    pred_panels = mode1_res.get("pred_panels") or {}
    sample_panel = next(iter(pred_panels.values()), None)
    if sample_panel is not None and not sample_panel.empty and "month_start" in sample_panel.columns:
        bm = sorted(pd.to_datetime(sample_panel["month_start"], format="mixed").unique())
        n_blind_m = len(bm)
        bm_range = f"{pd.Timestamp(bm[0]).strftime('%Y-%m-%d')} .. {pd.Timestamp(bm[-1]).strftime('%Y-%m-%d')}"
    else:
        n_blind_m = 15
        bm_range = f"{t_cut} .. 2006-11-01"
    lines = [
        "# Norne Head-to-Head Benchmark Summary",
        f"- **Branch:** `main` | **T_cut:** `{t_cut}` (`{n_blind_m}` blind months `{bm_range}`)",
        f"- **Cohort Parity:** `10` scored wells (`6` continuous, `4` intermittent); `4` excluded (`{list(NORNE_EXCLUDED_WELLS)}`)",
        f"- **Exact Ground-Truth Conservation:** `field_cum_oil_obs_ksm3 = {obs_k:.4f} kSm3` **verified across EVERY row** of Mode 1 & Mode 2 (`tol = 0.001 kSm3`).",
        "- **Zero-Leakage Note:** Analytical & ML models consume ONLY observed producer/injector monthly data (never OPM-simulated rates, WC, or WBHP). `wconhist_oracle` is WC-only and excluded from Oil rankings.",
        "",
        "## Mode 1 — Pure 15-Month Open-Loop from `T_cut` (Direct OPM Flow Parity)",
        "```text\n" + sb1[m1_cols].round(2).to_string(index=False) + "\n```",
        "",
        "## Mode 2 — Pre-Cutoff 3-Fold Expanding CV (`2004-03 .. 2005-08`, Strictly `< T_cut`)",
        "> *CV Regime Stratification:* `cv_regime_map` is computed strictly from CV-window observed activity (`>= 80%` active months), never applying blind-period `NORNE_REGIME_MAP` backward.",
        "```text\n" + cv_df[cv_cols].round(2).to_string(index=False) + "\n```",
        "",
        "## Mode 2 — Blind Test Rolling Causal Multi-Horizon (`H=1m` & `H=3m`)",
        f"> *Calibration & Modeling Notes:* Column-scaled SLSQP, strictly causal active-to-active CQR+ACI with `max_oil_cap = 2.5 * max_train_oil_rate`, clipped-support Jensen-centered Portfolio MC using pre-cutoff calibrated OOF, carried-forward WC parity across all 7 models, dynamic `val_start_blind`, clipped active oil target `[-8.5, 2.0]`, and `val_start`-fit neural physics features. Blind evaluation conserves `field_cum_oil_obs_ksm3 = {obs_k:.4f} kSm3`.",
        "```text\n" + sb2[m2_cols].round(2).to_string(index=False) + "\n```",
        "",
        *audit_lines,
        "",
        "## Highlight: `D-1CH` Water-Cut Recovery (OPM Flow vs Analytical Physics vs ML)",
        "```text\n" + d1_rows[["mode", "case_name", "oil_wape_pct", "wc_mae_pts", "obs_mean_wc_pct", "pred_mean_wc_pct", "cum_oil_err_pct"]].round(2).to_string(index=False) + "\n```",
        "",
        "## Limitations",
        "- **Open-Loop Shut-In Blindness:** Mode 1 models (`OPM`, `CRMP+Koval`, `Arps DCA`, `Naive`) have zero knowledge of post-`T_cut` operational shut-ins (`B-1H` active only 2/15 mo, `E-2AH` 6/15 mo, `D-4AH` 8/15 mo), inflating unweighted macro All-10 Oil WAPE across every open-loop method.",
        "- **Young-Well & Small-Sample Monthly Panel:** Only `109` monthly steps (`94` pre-cutoff) exist; `E-2AH` (`1` active pre-cutoff month) and `E-3CH` (`4` active pre-cutoff months) require CRMP/Koval/DCA fallbacks and unstarted masking for `E-2AH` at `H=3m` (`2005-09`, `2005-10`).",
        "- **WAG Gas Equivalence Approximation:** `tot_inj_rate = winj_rate + 0.004 * ginj_rate` approximates ~250 bar reservoir gas FVF without full EOS PVT coupling, whereas OPM Flow solves 3-phase black-oil + gas dissolution rigorously.",
        "- **Deck Artifact (`E-3CH`):** `NORNE_ATW2013.DATA` enforces an atmospheric `1.01325 bara` BHP floor on `E-3CH`.",
        f"- **Compute Context:** OPM Flow runtimes reflect 4-rank CPU High-RAM Colab (`{h_t:.2f}s` history checkpoint + `{r_lo:.2f}–{r_hi:.2f}s` restarts); CRMP+Koval and Mode 2 ML runtimes reflect local Windows GTX 1650.",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_norne_benchmark(
    norne_dir: Path | str = "outputs/norne",
    raw_summary_csv: Optional[Path | str] = None,
    t_cut: str = NORNE_TCUT,
    seeds: Sequence[int] = (42, 43, 44),
    max_epochs: int = 60,
) -> Dict[str, Any]:
    """Execute complete Norne Mode 1 + Mode 2 benchmark and export all deliverables."""
    out_dir = Path(norne_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    obs, inj = load_norne_panels(norne_dir=out_dir, raw_summary_csv=raw_summary_csv)

    mode1_res = run_mode1_open_loop_benchmark(obs, inj, opm_dir=out_dir, t_cut=t_cut)
    mode2_res = run_mode2_rolling_benchmark(obs, inj, horizons=(1, 3), t_cut=t_cut, seeds=seeds, max_epochs=max_epochs)

    # Export clean CSVs
    mode1_res["scoreboard_df"].to_csv(out_dir / "open_loop_scoreboard.csv", index=False)
    mode2_res["cv_df"].to_csv(out_dir / "rolling_cv_scoreboard.csv", index=False)
    mode2_res["scoreboard_df"].to_csv(out_dir / "rolling_scoreboard.csv", index=False)

    pw1 = mode1_res["per_well_df"].copy()
    pw1["mode"] = "mode1_open_loop"
    pw2 = mode2_res["per_well_df"].copy()
    pw2["mode"] = pw2["horizon_months"].apply(lambda h: f"mode2_rolling_h{int(h)}m")
    per_well_cmp = pd.concat([pw1, pw2], ignore_index=True)
    per_well_cmp.to_csv(out_dir / "per_well_comparison.csv", index=False)

    # Figures
    _plot_mode1_figure(obs, mode1_res, mode2_res, out_dir / "open_loop_opm_vs_crmp.png", pd.Timestamp(t_cut))
    _plot_mode2_figure(mode1_res, mode2_res, out_dir / "rolling_cqr_and_runtime.png")

    # Summary report
    write_norne_summary_report(mode1_res, mode2_res, per_well_cmp, out_dir / "summary_report.md", t_cut=t_cut)

    return {"mode1": mode1_res, "mode2": mode2_res, "per_well_cmp": per_well_cmp}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for the Norne Mode 1 + Mode 2 benchmark runner."""
    parser = argparse.ArgumentParser(
        description="Run the Norne head-to-head benchmark (Mode 1 open-loop + Mode 2 rolling monthly)."
    )
    parser.add_argument(
        "--norne-dir",
        default="outputs/norne",
        help="Directory containing Norne observed/OPM CSVs and destination for outputs (default: outputs/norne).",
    )
    parser.add_argument(
        "--raw-summary-csv",
        default=None,
        help="Optional path to raw norne_history_summary.csv for rebuilding monthly injector totals.",
    )
    parser.add_argument(
        "--t-cut",
        default=NORNE_TCUT,
        help=f"Blind forecast cutoff date YYYY-MM-DD (default: {NORNE_TCUT}).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
        help="Random seeds for Mode 2 GRU/TCN ensembles (default: 42 43 44).",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=60,
        help="Maximum training epochs for Mode 2 neural models (default: 60).",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entrypoint for `python -m volve.norne_benchmark`."""
    args = parse_args(argv)
    t_start = time.perf_counter()
    run_norne_benchmark(
        norne_dir=args.norne_dir,
        raw_summary_csv=args.raw_summary_csv,
        t_cut=args.t_cut,
        seeds=tuple(args.seeds),
        max_epochs=int(args.max_epochs),
    )
    report_path = Path(args.norne_dir) / "summary_report.md"
    print(f"\n[DONE] Norne benchmark completed in {time.perf_counter() - t_start:.1f}s")
    if report_path.is_file():
        print(report_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
