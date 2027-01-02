"""Norne Mode 1 open-loop monthly CRMP/Koval/DCA/OPM comparison helpers."""

from __future__ import annotations

import ast
import datetime as dt
import re
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize

from volve.io_utils import atomic_savefig
from volve.models import RollingCausalDCABaseline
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
NORNE_SCORED_WELLS: tuple[str, ...] = (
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
NORNE_CONTINUOUS_WELLS: tuple[str, ...] = (
    "B-2H",
    "B-4DH",
    "D-1CH",
    "D-2H",
    "E-1H",
    "E-3CH",
)
NORNE_INTERMITTENT_WELLS: tuple[str, ...] = (
    "B-1H",
    "B-3H",
    "D-4AH",
    "E-2AH",
)
NORNE_EXCLUDED_WELLS: tuple[str, ...] = (
    "B-1AH",
    "B-1BH",
    "D-3BH",
    "K-3H",
)
NORNE_INJECTOR_WELLS: tuple[str, ...] = (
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
NORNE_REGIME_MAP: dict[str, str] = {
    w: ("continuous" if w in NORNE_CONTINUOUS_WELLS else "intermittent") for w in NORNE_SCORED_WELLS
}

# Approximate reservoir gas formation volume factor (rm3/Sm3) at ~250 bar for WAG voidage equivalence
BG_RES_EQUIV: float = 0.004

# Reference Colab CPU High-RAM wall-clock seconds: (history_ckpt_sec, restart_sec, total_sec)
OPM_RUNTIME_SEC: dict[str, tuple[float, float, float]] = {
    "wconhist_oracle": (215.42, 0.0, 215.42),
    "opm_blind_bhp_frozen_inj": (215.42, 24.83, 240.25),
    "opm_blind_lrat_frozen_inj": (215.42, 34.21, 249.63),
    "opm_oracle_inj_bhp": (215.42, 39.85, 255.27),
}


def _load_opm_runtime_sec(opm_dir: Path | str | None) -> dict[str, tuple[float, float, float]]:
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


# ---------------------------------------------------------------------------
# Data Loading, Injector Extraction & Ground-Truth Conservation
# ---------------------------------------------------------------------------


def extract_norne_injector_monthly(
    raw_summary_csv: Path | str,
    out_csv: Path | str | None = None,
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
    raw_summary_csv: Path | str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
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
) -> dict[str, float]:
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
) -> dict[str, Any]:
    """Construct a standardized prediction row compatible with ``compute_norne_opm_scoreboard``."""
    o = max(0.0, float(oil_rate)) if np.isfinite(oil_rate) else 0.0
    liq = max(o, float(liq_rate)) if np.isfinite(liq_rate) else o
    w = max(0.0, liq - o)
    has_wc = (liq > 1e-9 or allow_zero_liq_wc) and np.isfinite(wc)
    wc_out = float(np.clip(wc, 0.0, 1.0)) if has_wc else np.nan
    return {
        "month_start": month_start,
        "days_in_period": float(days_in_period),
        "well": well,
        "oil_rate_sim": o,
        "water_rate_sim": w,
        "liq_rate_sim": liq,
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
    f_weights: dict[str, float]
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

    tau_grid: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 6.0, 12.0, 18.0, 24.0)
    min_crm_active_months: int = 6
    min_koval_active_months: int = 4
    k_bounds: tuple[float, float] = (1.05, 25.0)
    fit_cutoff: str = ""
    injector_wells: list[str] = field(default_factory=list)
    params: dict[str, MonthlyCRMPKovalParams] = field(default_factory=dict)

    @staticmethod
    def _inj_cols(inj_df: pd.DataFrame) -> list[str]:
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
    ) -> MonthlyCRMPKovalModel:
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
            bool(np.max(np.abs(I_mat[:, j])) > 1e-12 and np.std(I_mat[:, j]) > 1e-12) for j in range(n_inj)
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
        temp_info: dict[str, dict[str, Any]] = {}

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
                        lambda theta, W=W_fit, y=wc_fit: (
                            KovalFractionalFlowModel.koval_fw(W / np.exp(theta[1]), theta[0]) - y
                        ),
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
                q0_hat = (
                    float(max(0.0, np.dot(d_fit, y_fit - inj_term[act_sub]) / denom_d))
                    if denom_d > 1e-9
                    else float(ti["q0"])
                )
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

        rows: list[dict[str, Any]] = []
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
                        i_vec = np.array(
                            [float(inj_by_m.loc[m, c]) if (m in inj_by_m.index) else 0.0 for c in inj_cols],
                            dtype=np.float64,
                        )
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

        rows: list[dict[str, Any]] = []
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

                wc_step = (
                    wc_cur
                    if p.koval_fallback
                    else float(np.clip(KovalFractionalFlowModel.koval_fw(td_cur, p.K_val), 0.0, 1.0))
                )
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

    rows: list[dict[str, Any]] = []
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
    opm_dir: Path | str | None = "outputs/norne",
    eval_wells: Sequence[str] = NORNE_SCORED_WELLS,
    excluded_wells: Sequence[str] = NORNE_EXCLUDED_WELLS,
    t_cut: str | dt.date | pd.Timestamp = NORNE_TCUT,
    regime_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run Mode 1 pure 15-month open-loop benchmark (OPM Flow vs Naive, Arps DCA, CRMP+Koval)."""
    t_cut_ts = pd.Timestamp(t_cut)
    eff_regimes = regime_map or NORNE_REGIME_MAP
    obs = obs_monthly.copy()
    obs["month_start"] = pd.to_datetime(obs["month_start"], format="mixed")
    blind_months = sorted(obs.loc[obs["month_start"] >= t_cut_ts, "month_start"].unique())
    days_map = obs.groupby("month_start")["days_in_period"].first().to_dict()

    sb_rows: list[dict[str, Any]] = []
    pw_parts: list[pd.DataFrame] = []
    pred_panels: dict[str, pd.DataFrame] = {}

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
    exact_obs_ksm3 = assert_norne_obs_conservation(
        scoreboard_df, obs, eval_wells=eval_wells, t_cut=t_cut_ts, tol_ksm3=1e-3
    )

    return {
        "scoreboard_df": scoreboard_df,
        "per_well_df": per_well_df,
        "pred_panels": pred_panels,
        "crmp_model": crmp,
        "exact_obs_ksm3": exact_obs_ksm3,
    }


def _plot_mode1_figure(
    obs_monthly: pd.DataFrame,
    mode1_res: dict[str, Any],
    mode2_res: dict[str, Any] | None,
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
            ax.scatter(
                [obs_cum.index[-1]], [val], color=col, marker=mk, s=78, zorder=5, label=f"{lbl_base}, {val:,.1f})"
            )
    ax.set_title("(a) 15-Month Field Cumulative Oil (kSm³)", fontweight="bold", fontsize=10.5)
    ax.set_ylabel("Cumulative oil (kSm³)")
    ax.legend(fontsize=7.6, loc="upper left")
    ax.grid(alpha=0.3)

    # (b) Mode 1 Cont (6) & Vol-Weighted (10) Oil WAPE (%)
    ax = axes[0, 1]
    m1_elig = sb1.loc[sb1["blind_oil_eligible"].eq(True)].copy()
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
    ax.bar(
        x + w_bar / 2, m1_elig["oil_wape_vol_weighted_pct"], w_bar, label="Volume-weighted (10 wells)", color="#ff7f0e"
    )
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
            ax.plot(
                d1_b["target_date"],
                d1_b["wc_P50_mid"] * 100.0,
                color="#9b59b6",
                lw=2.0,
                label="Final ensemble (1-month)",
            )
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
    atomic_savefig(fig, out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
