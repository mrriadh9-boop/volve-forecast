"""Strictly causal Capacitance-Resistance Model (CRMP) and Koval fractional-flow physics."""

from __future__ import annotations

import os
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize
from scipy.signal import lfilter


def injector_short_tag(well: str) -> str:
    """Convert well name to compact alphanumeric tag (e.g. '15/9-F-4' -> 'F4')."""
    s = str(well).strip()
    if s.startswith("15/9-"):
        s = s[5:]
    s = re.sub(r"[^A-Za-z0-9]", "", s)
    return s or "INJ"


def get_injector_wells(inj_df: pd.DataFrame) -> list[str]:
    """Extract sorted injector well names from `wi::<well>` columns."""
    wells = [str(c).split("wi::", 1)[1] for c in inj_df.columns if str(c).startswith("wi::")]
    return sorted(wells)


def build_per_injector_daily(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Build daily aligned per-injector water injection matrix with causal 7d/30d/60d smoothing.

    CRITICAL ZERO-LEAKAGE GUARD: filters strictly on `FLOW_KIND == 'injection'` so producer
    rows (and any future perturbation to producer `BORE_WI_VOL`) never enter injector columns.
    """
    dates = pd.to_datetime(raw_df["DATEPRD"])
    full_cal = pd.date_range(dates.min(), dates.max(), freq="D")

    flow_kind = raw_df["FLOW_KIND"].astype(str).str.strip()
    inj_raw = raw_df.loc[flow_kind == "injection"].copy()
    inj_raw["DATEPRD"] = pd.to_datetime(inj_raw["DATEPRD"])
    inj_raw["NPD_WELL_BORE_NAME"] = inj_raw["NPD_WELL_BORE_NAME"].astype(str).str.strip()
    inj_raw["BORE_WI_VOL"] = pd.to_numeric(inj_raw["BORE_WI_VOL"], errors="coerce").fillna(0.0).clip(lower=0.0)

    inj_wells = sorted(inj_raw["NPD_WELL_BORE_NAME"].unique().tolist())
    data: dict[str, np.ndarray] = {}
    for w in inj_wells:
        s = (
            inj_raw.loc[inj_raw["NPD_WELL_BORE_NAME"] == w]
            .groupby("DATEPRD")["BORE_WI_VOL"]
            .sum()
            .sort_index()
            .reindex(full_cal, fill_value=0.0)
        )
        data[f"wi::{w}"] = s.to_numpy(dtype=np.float64, copy=True)
        data[f"wi_7d::{w}"] = s.rolling(7, min_periods=1).mean().to_numpy(dtype=np.float64, copy=True)
        data[f"wi_30d::{w}"] = s.rolling(30, min_periods=1).mean().to_numpy(dtype=np.float64, copy=True)
        data[f"wi_60d::{w}"] = s.rolling(60, min_periods=1).mean().to_numpy(dtype=np.float64, copy=True)

    out = pd.DataFrame(data, index=full_cal)
    out.index.name = "DATEPRD"
    out.attrs["injector_wells"] = inj_wells
    return out


def _crm_exp_filter(arr: np.ndarray, tau: float) -> np.ndarray:
    """Exact discrete Sayarpour (2009) causal filter starting from 0 at index 0.

    Matches `y[k] = y[k-1] * exp(-1/tau) + (1 - exp(-1/tau)) * arr[k]` for all `k >= 1`,
    with `y[0] = 0.0`.
    """
    n = len(arr)
    out = np.zeros(n, dtype=np.float64)
    if n <= 1:
        return out
    a = float(np.exp(-1.0 / max(float(tau), 1e-6)))
    out[1:] = lfilter([1.0 - a], [1.0, -a], np.asarray(arr[1:], dtype=np.float64))
    return out


def _project_capped_simplex(v: np.ndarray, cap: float = 1.0) -> np.ndarray:
    """Euclidean projection of vector `v` onto `{x >= 0, sum(x) <= cap}`."""
    x = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    if float(x.sum()) <= cap:
        return x
    u = np.sort(x)[::-1]
    cssv = np.cumsum(u) - cap
    ind = np.arange(1, len(u) + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    if not np.any(cond):
        return np.zeros_like(x)
    rho = int(np.nonzero(cond)[0][-1])
    theta = float(cssv[rho]) / float(rho + 1)
    return np.maximum(x - theta, 0.0)


@dataclass
class CRMPProducerParams:
    """Fitted CRMP parameters for a single producer well."""

    producer: str
    tau_days: float
    q0: float
    f_weights: dict[str, float]
    J_bhp: float
    use_bhp: bool
    r2_liq_train: float
    n_active_fit: int
    converged: bool = True
    opt_status: int = 0


@dataclass
class CRMPModel:
    """Producer-based Capacitance-Resistance Model (Sayarpour et al., 2009).

    Solves discrete liquid-rate material balance strictly on history `< fit_cutoff`:
      q_liq_j(t_k) = q_liq_j(t_{k-1}) * exp(-dt/tau_j)
                     + (1 - exp(-dt/tau_j)) * [sum_i f_ij * I_i(t_k) - J_j * tau_j * dP_j/dt]

    Enforces `tau_j in [5.0, 365.0]`, `f_ij >= 0`, column mass-balance `sum_j f_ij <= 1.0`,
    and optional PDG-gated BHP productivity index `J_j >= 0` (falling back to `J_j = 0.0`
    when downhole gauge coverage fails, e.g. 15/9-F-12 post-2010-10-11).
    """

    tau_bounds: tuple[float, float] = (5.0, 365.0)
    j_max: float = 50.0
    pdg_min_uptime: float = 0.70
    pdg_recent_min_uptime: float = 0.50
    refine_tau: bool = False
    fit_cutoff: str = ""
    injector_wells: list[str] = field(default_factory=list)
    producer_params: dict[str, CRMPProducerParams] = field(default_factory=dict)

    def fit(
        self,
        prod_df: pd.DataFrame,
        inj_df: pd.DataFrame,
        fit_cutoff: str | pd.Timestamp,
    ) -> CRMPModel:
        cutoff = pd.Timestamp(fit_cutoff)
        self.fit_cutoff = cutoff.strftime("%Y-%m-%d")

        prod_work = prod_df.copy()
        prod_work["DATEPRD"] = pd.to_datetime(prod_work["DATEPRD"])
        prod_pre = prod_work.loc[prod_work["DATEPRD"] < cutoff].copy()

        inj_idx = pd.to_datetime(inj_df.index)
        inj_pre = inj_df.loc[inj_idx < cutoff].copy()
        inj_pre.index = pd.to_datetime(inj_pre.index)

        all_inj = get_injector_wells(inj_df)
        inj_wells = [w for w in all_inj if float(inj_pre[f"wi::{w}"].sum()) > 0.0] if len(inj_pre) > 0 else []
        if not inj_wells:
            inj_wells = list(all_inj)
        self.injector_wells = list(inj_wells)
        n_inj = len(inj_wells)

        if len(prod_pre) == 0:
            raise ValueError(f"CRMPModel.fit found zero producer rows before fit_cutoff={self.fit_cutoff}.")

        cal_start = prod_pre["DATEPRD"].min()
        if len(inj_pre) > 0:
            cal_start = min(cal_start, inj_pre.index.min())
        cal_end = cutoff - pd.Timedelta(days=1)
        cal_pre = pd.date_range(cal_start, cal_end, freq="D")

        I_full = np.zeros((len(cal_pre), n_inj), dtype=np.float64)
        for ii, iw in enumerate(inj_wells):
            col = f"wi::{iw}"
            if col in inj_pre.columns:
                I_full[:, ii] = inj_pre[col].reindex(cal_pre, fill_value=0.0).to_numpy(dtype=np.float64, copy=True)

        global_inj_active = [bool(np.max(np.abs(I_full[:, ii])) > 1e-12) for ii in range(n_inj)]
        if n_inj > 0 and not all(global_inj_active):
            zero_injs = [inj_wells[ii] for ii, ok in enumerate(global_inj_active) if not ok]
            warnings.warn(
                f"CRMPModel.fit detected zero-injection column(s) before {self.fit_cutoff}: "
                f"{zero_injs}. Forcing connectivity weights f_ij = 0.0 for these injectors.",
                UserWarning,
                stacklevel=2,
            )

        tau_lo, tau_hi = float(self.tau_bounds[0]), float(self.tau_bounds[1])
        tau_starts = tuple(float(np.clip(t0, tau_lo, tau_hi)) for t0 in (15.0, 45.0, 120.0, 250.0))

        wells = sorted(prod_pre["NPD_WELL_BORE_NAME"].astype(str).unique().tolist())
        fitted_stage1: dict[str, tuple[float, float, np.ndarray, float, bool, bool, int, list[bool]]] = {}
        well_linear: dict[str, tuple[np.ndarray, np.ndarray, bool, float, int]] = {}
        fallback_params: dict[str, CRMPProducerParams] = {}

        for w in wells:
            grp = prod_pre.loc[prod_pre["NPD_WELL_BORE_NAME"].astype(str) == w]
            act_mask_raw = (grp["is_active"] == 1.0) & grp["oil_24h"].notna() & grp["wat_24h"].notna()
            act_dates = grp.loc[act_mask_raw, "DATEPRD"]
            if len(act_dates) < 15:
                med_liq = (
                    float((grp.loc[act_mask_raw, "oil_24h"] + grp.loc[act_mask_raw, "wat_24h"]).median())
                    if len(act_dates) > 0
                    else 0.0
                )
                fallback_params[w] = CRMPProducerParams(
                    producer=w,
                    tau_days=float(np.clip(90.0, tau_lo, tau_hi)),
                    q0=max(0.0, med_liq),
                    f_weights={iw: 0.0 for iw in inj_wells},
                    J_bhp=0.0,
                    use_bhp=False,
                    r2_liq_train=0.0,
                    n_active_fit=int(len(act_dates)),
                )
                continue

            t_start = act_dates.min()
            idx = pd.date_range(t_start, cal_end, freq="D")
            pos0 = int(cal_pre.get_loc(t_start))
            pos1 = int(cal_pre.get_loc(cal_end)) + 1

            g = grp.drop_duplicates("DATEPRD").set_index("DATEPRD").reindex(idx)
            is_act = ((g["is_active"] == 1.0) & g["oil_24h"].notna() & g["wat_24h"].notna()).to_numpy(
                dtype=bool, copy=True
            )
            q_liq = (g["oil_24h"].fillna(0.0) + g["wat_24h"].fillna(0.0)).to_numpy(dtype=np.float64, copy=True)
            y_obs = q_liq[is_act]
            n_act = int(is_act.sum())
            q0_init = float(np.median(y_obs[: min(14, n_act)]))
            q_max = max(float(np.max(y_obs)), 100.0)

            pdg = g["AVG_DOWNHOLE_PRESSURE"].where(g["AVG_DOWNHOLE_PRESSURE"] > 0)
            pdg_act_ok = pdg.to_numpy(dtype=np.float64, copy=True)[is_act]
            overall_ok = float(np.isfinite(pdg_act_ok).mean()) if n_act > 0 else 0.0
            recent_ok = float(np.isfinite(pdg_act_ok[-min(90, n_act) :]).mean()) if n_act > 0 else 0.0
            use_bhp = (overall_ok >= self.pdg_min_uptime) and (recent_ok >= self.pdg_recent_min_uptime)

            if use_bhp:
                pdg_sm = pdg.ffill(limit=7).rolling(7, min_periods=1).mean()
                dp_dt = pdg_sm.diff().fillna(0.0).clip(-5.0, 5.0).to_numpy(dtype=np.float64, copy=True)
                dp_dt[pdg.isna().to_numpy(dtype=bool, copy=True)] = 0.0
            else:
                dp_dt = np.zeros(len(idx), dtype=np.float64)

            t_arr = np.arange(len(idx), dtype=np.float64)
            well_inj_active = [bool(np.max(np.abs(I_full[:pos1, ii])) > 1e-12) for ii in range(n_inj)]

            def _resid(
                params: np.ndarray,
                *,
                use_bhp: bool = use_bhp,
                t_arr: np.ndarray = t_arr,
                well_inj_active: list[bool] = well_inj_active,
                pos0: int = pos0,
                pos1: int = pos1,
                dp_dt: np.ndarray = dp_dt,
                is_act: np.ndarray = is_act,
                y_obs: np.ndarray = y_obs,
            ) -> np.ndarray:
                tau = float(params[0])
                q0 = float(params[1])
                fs = params[2 : 2 + n_inj]
                J = float(params[-1]) if use_bhp else 0.0
                qh = q0 * np.exp(-t_arr / tau)
                for ii in range(n_inj):
                    if well_inj_active[ii] and fs[ii] != 0.0:
                        qh += float(fs[ii]) * _crm_exp_filter(I_full[:, ii], tau)[pos0:pos1]
                if use_bhp and J != 0.0:
                    qh += J * _crm_exp_filter(-tau * dp_dt, tau)
                return qh[is_act] - y_obs

            x0_f = [0.15 if well_inj_active[ii] else 0.0 for ii in range(n_inj)]
            best_res = None
            for tau0 in tau_starts:
                x0 = [tau0, q0_init] + x0_f + ([1.0] if use_bhp else [])
                lb = [tau_lo, 0.0] + [0.0] * n_inj + ([0.0] if use_bhp else [])
                ub = [tau_hi, max(3.0 * q_max, 100.0)] + [1.0] * n_inj + ([self.j_max] if use_bhp else [])
                res = least_squares(_resid, x0, bounds=(lb, ub), max_nfev=250)
                if best_res is None or res.cost < best_res.cost:
                    best_res = res

            stage1_ok = bool(best_res.success)  # type: ignore[union-attr]
            stage1_status = int(best_res.status)  # type: ignore[union-attr]
            if not stage1_ok:
                warnings.warn(
                    f"CRMPModel Stage-1 least_squares did not converge for well '{w}' "
                    f"(status={stage1_status}, message={getattr(best_res, 'message', '')!r}).",
                    UserWarning,
                    stacklevel=2,
                )

            p = best_res.x  # type: ignore[union-attr]
            tau_fit = float(np.clip(p[0], tau_lo, tau_hi))
            q0_fit = float(max(0.0, p[1]))
            f_fit = np.clip(p[2 : 2 + n_inj].astype(np.float64), 0.0, 1.0)
            for ii in range(n_inj):
                if not well_inj_active[ii]:
                    f_fit[ii] = 0.0
            J_fit = float(max(0.0, p[-1])) if use_bhp else 0.0
            fitted_stage1[w] = (tau_fit, q0_fit, f_fit, J_fit, use_bhp, stage1_ok, stage1_status, well_inj_active)

            cols = [np.exp(-t_arr / tau_fit)[is_act]]
            for ii in range(n_inj):
                if well_inj_active[ii]:
                    cols.append(_crm_exp_filter(I_full[:, ii], tau_fit)[pos0:pos1][is_act])
                else:
                    cols.append(np.zeros(n_act, dtype=np.float64))
            cols.append(_crm_exp_filter(-tau_fit * dp_dt, tau_fit)[is_act] if use_bhp else np.zeros(n_act))
            A = np.column_stack(cols)
            well_linear[w] = (A, y_obs, use_bhp, q_max, n_act)

        # Stage 2: Coupled O(1) column-scaled, objective-normalized bounded SLSQP
        # enforcing sum_j f_ij <= 1.0 per injector (with optional tau_j refinement pass)
        opt_wells = sorted(well_linear.keys())
        self.producer_params = dict(fallback_params)
        if opt_wells:
            n_w = len(opt_wells)
            stride = 2 + n_inj

            def _solve_stage2_slsqp(
                wl_map: dict[str, tuple[np.ndarray, np.ndarray, bool, float, int]],
                init_theta: dict[str, tuple[float, np.ndarray, float]],
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, int]:
                x0_u: list[float] = []
                bounds_u: list[tuple[float, float]] = []
                scaled_data: list[tuple[np.ndarray, np.ndarray, float, np.ndarray]] = []

                for w in opt_wells:
                    A, y_obs, use_bhp, q_max, n_act = wl_map[w]
                    _, _, _, _, _, _, _, well_inj_active = fitted_stage1[w]
                    q0_i, f_i, J_i = init_theta[w]

                    y_scale = max(float(np.mean(y_obs)), 1.0)
                    y_norm = y_obs / y_scale
                    s_col = np.ones(stride, dtype=np.float64)
                    for k in range(1, stride):
                        mk = float(np.mean(np.abs(A[:, k])))
                        s_col[k] = max(mk, 1.0)
                    s_rel = np.ones(stride, dtype=np.float64)
                    s_rel[1:] = s_col[1:] / y_scale

                    A_sc = np.empty_like(A, dtype=np.float64)
                    A_sc[:, 0] = A[:, 0]
                    for k in range(1, stride):
                        A_sc[:, k] = A[:, k] / s_col[k]

                    scaled_data.append((A_sc, y_norm, float(max(n_act, 1)), s_rel))

                    x0_u.append(float(q0_i) / y_scale)
                    bounds_u.append((0.0, max(3.0 * q_max, 100.0) / y_scale))
                    for ii in range(n_inj):
                        if well_inj_active[ii]:
                            x0_u.append(float(f_i[ii]) * float(s_rel[1 + ii]))
                            bounds_u.append((0.0, float(s_rel[1 + ii])))
                        else:
                            x0_u.append(0.0)
                            bounds_u.append((0.0, 0.0))
                    if use_bhp:
                        x0_u.append(float(J_i) * float(s_rel[-1]))
                        bounds_u.append((0.0, float(self.j_max) * float(s_rel[-1])))
                    else:
                        x0_u.append(0.0)
                        bounds_u.append((0.0, 0.0))

                if n_inj > 0:

                    def _obj_and_grad(u: np.ndarray) -> tuple[float, np.ndarray]:
                        loss = 0.0
                        grad = np.zeros_like(u)
                        for wi_idx in range(n_w):
                            s = wi_idx * stride
                            uw = u[s : s + stride]
                            A_sc, y_norm, nf, _ = scaled_data[wi_idx]
                            r = A_sc @ uw - y_norm
                            loss += 0.5 * float(np.dot(r, r)) / nf
                            grad[s : s + stride] = (A_sc.T @ r) / nf
                        return loss, grad

                    well_active_mat = [fitted_stage1[w][7] for w in opt_wells]
                    cons = []
                    for ii in range(n_inj):

                        def _con(u: np.ndarray, ii: int = ii) -> float:
                            total = 0.0
                            for wi_idx in range(n_w):
                                if not well_active_mat[wi_idx][ii]:
                                    continue
                                sr = float(scaled_data[wi_idx][3][1 + ii])
                                total += float(u[wi_idx * stride + 1 + ii]) / max(sr, 1e-12)
                            return 1.0 - total

                        def _jac(u: np.ndarray, ii: int = ii) -> np.ndarray:
                            g = np.zeros_like(u)
                            for wi_idx in range(n_w):
                                if not well_active_mat[wi_idx][ii]:
                                    continue
                                sr = float(scaled_data[wi_idx][3][1 + ii])
                                g[wi_idx * stride + 1 + ii] = -1.0 / max(sr, 1e-12)
                            return g

                        cons.append({"type": "ineq", "fun": _con, "jac": _jac})

                    res_c = minimize(
                        _obj_and_grad,
                        np.asarray(x0_u, dtype=np.float64),
                        method="SLSQP",
                        jac=True,
                        bounds=bounds_u,
                        constraints=cons,
                        options={"maxiter": 300, "ftol": 1e-10},
                    )
                    s2_ok = bool(res_c.success)
                    s2_status = int(res_c.status)
                    if not s2_ok:
                        warnings.warn(
                            f"CRMPModel Stage-2 SLSQP did not converge "
                            f"(status={s2_status}, message={getattr(res_c, 'message', '')!r}).",
                            UserWarning,
                            stacklevel=2,
                        )
                    u_sol = np.asarray(res_c.x, dtype=np.float64)
                else:
                    s2_ok = True
                    s2_status = 0
                    u_sol = np.asarray(x0_u, dtype=np.float64)

                f_m = np.zeros((n_w, n_inj), dtype=np.float64)
                q0_v = np.zeros(n_w, dtype=np.float64)
                J_v = np.zeros(n_w, dtype=np.float64)
                for wi_idx, w in enumerate(opt_wells):
                    _, y_obs, use_bhp, _, _ = wl_map[w]
                    _, _, _, _, _, _, _, well_inj_active = fitted_stage1[w]
                    s = wi_idx * stride
                    uw = u_sol[s : s + stride]
                    y_scale = max(float(np.mean(y_obs)), 1.0)
                    s_rel = scaled_data[wi_idx][3]
                    q0_v[wi_idx] = max(0.0, float(uw[0]) * y_scale)
                    if n_inj > 0:
                        for ii in range(n_inj):
                            if global_inj_active[ii] and well_inj_active[ii]:
                                f_m[wi_idx, ii] = float(
                                    np.clip(float(uw[1 + ii]) / max(float(s_rel[1 + ii]), 1e-12), 0.0, 1.0)
                                )
                    J_v[wi_idx] = max(0.0, float(uw[-1]) / max(float(s_rel[-1]), 1e-12)) if use_bhp else 0.0

                for ii in range(n_inj):
                    if float(f_m[:, ii].sum()) > 1.0:
                        f_m[:, ii] = _project_capped_simplex(f_m[:, ii], cap=1.0)
                return q0_v, f_m, J_v, s2_ok, s2_status

            init_th_1 = {w: (fitted_stage1[w][1], fitted_stage1[w][2], fitted_stage1[w][3]) for w in opt_wells}
            q0_vec, f_mat, J_vec, stage2_ok, stage2_status = _solve_stage2_slsqp(well_linear, init_th_1)
            tau_final: dict[str, float] = {w: float(fitted_stage1[w][0]) for w in opt_wells}
            tau_ref_status_map: dict[str, tuple[bool, int]] = {w: (True, 0) for w in opt_wells}

            if self.refine_tau:
                well_linear_ref: dict[str, tuple[np.ndarray, np.ndarray, bool, float, int]] = {}
                init_th_2: dict[str, tuple[float, np.ndarray, float]] = {}
                for wi_idx, w in enumerate(opt_wells):
                    tau_cur = tau_final[w]
                    _, _, _, _, use_bhp, _, _, well_inj_active = fitted_stage1[w]
                    _, y_obs, _, q_max, n_act = well_linear[w]
                    f_fixed = f_mat[wi_idx].copy()

                    grp = prod_pre.loc[prod_pre["NPD_WELL_BORE_NAME"].astype(str) == w]
                    act_dates = grp.loc[
                        (grp["is_active"] == 1.0) & grp["oil_24h"].notna() & grp["wat_24h"].notna(),
                        "DATEPRD",
                    ]
                    t_start = act_dates.min()
                    idx = pd.date_range(t_start, cal_end, freq="D")
                    pos0 = int(cal_pre.get_loc(t_start))
                    pos1 = int(cal_pre.get_loc(cal_end)) + 1
                    g = grp.drop_duplicates("DATEPRD").set_index("DATEPRD").reindex(idx)
                    is_act = ((g["is_active"] == 1.0) & g["oil_24h"].notna() & g["wat_24h"].notna()).to_numpy(
                        dtype=bool, copy=True
                    )
                    if use_bhp:
                        pdg = g["AVG_DOWNHOLE_PRESSURE"].where(g["AVG_DOWNHOLE_PRESSURE"] > 0)
                        pdg_sm = pdg.ffill(limit=7).rolling(7, min_periods=1).mean()
                        dp_dt = pdg_sm.diff().fillna(0.0).clip(-5.0, 5.0).to_numpy(dtype=np.float64, copy=True)
                        dp_dt[pdg.isna().to_numpy(dtype=bool, copy=True)] = 0.0
                    else:
                        dp_dt = np.zeros(len(idx), dtype=np.float64)
                    t_arr = np.arange(len(idx), dtype=np.float64)
                    eff_inj_w = I_full @ f_fixed

                    def _resid_tau(
                        par: np.ndarray,
                        *,
                        use_bhp: bool = use_bhp,
                        t_arr: np.ndarray = t_arr,
                        eff_inj_w: np.ndarray = eff_inj_w,
                        pos0: int = pos0,
                        pos1: int = pos1,
                        dp_dt: np.ndarray = dp_dt,
                        is_act: np.ndarray = is_act,
                        y_obs: np.ndarray = y_obs,
                    ) -> np.ndarray:
                        tau_p = float(par[0])
                        q0_p = float(par[1])
                        J_p = float(par[-1]) if use_bhp else 0.0
                        qh = q0_p * np.exp(-t_arr / tau_p) + _crm_exp_filter(eff_inj_w, tau_p)[pos0:pos1]
                        if use_bhp and J_p != 0.0:
                            qh += J_p * _crm_exp_filter(-tau_p * dp_dt, tau_p)
                        return qh[is_act] - y_obs

                    x0_t = [float(np.clip(tau_cur, tau_lo, tau_hi)), float(q0_vec[wi_idx])] + (
                        [float(J_vec[wi_idx])] if use_bhp else []
                    )
                    lb_t = [tau_lo, 0.0] + ([0.0] if use_bhp else [])
                    ub_t = [tau_hi, max(3.0 * q_max, 100.0)] + ([self.j_max] if use_bhp else [])
                    res_t = least_squares(_resid_tau, x0_t, bounds=(lb_t, ub_t), max_nfev=150)
                    ref_ok = bool(res_t.success)
                    ref_status = int(res_t.status)
                    if not ref_ok:
                        warnings.warn(
                            f"CRMPModel Stage-2 tau refinement least_squares did not converge for well '{w}' "
                            f"(status={ref_status}, message={getattr(res_t, 'message', '')!r}).",
                            UserWarning,
                            stacklevel=2,
                        )
                    tau_ref_status_map[w] = (ref_ok, ref_status)
                    tau_new = float(np.clip(res_t.x[0], tau_lo, tau_hi))
                    q0_new = float(max(0.0, res_t.x[1]))
                    J_new = float(max(0.0, res_t.x[-1])) if use_bhp else 0.0
                    tau_final[w] = tau_new
                    init_th_2[w] = (q0_new, f_fixed, J_new)

                    cols = [np.exp(-t_arr / tau_new)[is_act]]
                    for ii in range(n_inj):
                        if well_inj_active[ii]:
                            cols.append(_crm_exp_filter(I_full[:, ii], tau_new)[pos0:pos1][is_act])
                        else:
                            cols.append(np.zeros(n_act, dtype=np.float64))
                    cols.append(_crm_exp_filter(-tau_new * dp_dt, tau_new)[is_act] if use_bhp else np.zeros(n_act))
                    well_linear_ref[w] = (np.column_stack(cols), y_obs, use_bhp, q_max, n_act)

                well_linear = well_linear_ref
                q0_vec, f_mat, J_vec, stage2_ok, stage2_status = _solve_stage2_slsqp(well_linear, init_th_2)

            for wi_idx, w in enumerate(opt_wells):
                tau_fit = tau_final[w]
                use_bhp = fitted_stage1[w][4]
                stage1_ok = fitted_stage1[w][5]
                stage1_status = fitted_stage1[w][6]
                ref_ok, ref_status = tau_ref_status_map[w]
                well_conv = bool(stage1_ok and ref_ok and stage2_ok)
                if well_conv:
                    well_status = 0
                elif not stage2_ok:
                    well_status = stage2_status
                elif not ref_ok:
                    well_status = ref_status
                else:
                    well_status = stage1_status
                A, y_obs, _, _, n_act = well_linear[w]
                th = np.concatenate([[q0_vec[wi_idx]], f_mat[wi_idx], [J_vec[wi_idx]]])
                r = A @ th - y_obs
                sst = float(np.sum((y_obs - np.mean(y_obs)) ** 2))
                r2 = float(1.0 - float(np.dot(r, r)) / sst) if sst > 1e-9 else float("nan")
                f_dict = {inj_wells[ii]: float(f_mat[wi_idx, ii]) for ii in range(n_inj)}
                self.producer_params[w] = CRMPProducerParams(
                    producer=w,
                    tau_days=float(tau_fit),
                    q0=float(q0_vec[wi_idx]),
                    f_weights=f_dict,
                    J_bhp=float(J_vec[wi_idx]),
                    use_bhp=bool(use_bhp),
                    r2_liq_train=float(r2),
                    n_active_fit=int(n_act),
                    converged=well_conv,
                    opt_status=well_status,
                )

        # Strict invariant assertions
        for iw in self.injector_wells:
            col_sum = sum(p.f_weights.get(iw, 0.0) for p in self.producer_params.values())
            assert col_sum <= 1.0 + 1e-8, f"CRMP mass balance violated for {iw}: sum={col_sum}"
        for p in self.producer_params.values():
            assert p.tau_days > 0.0
            assert p.J_bhp >= 0.0
            assert all(v >= -1e-9 for v in p.f_weights.values())

        return self

    def to_parameters_df(self) -> pd.DataFrame:
        """Export fitted connectivity & timescale diagnostics to standardized DataFrame."""
        rows = []
        for w in sorted(self.producer_params.keys()):
            p = self.producer_params[w]
            row: dict[str, object] = {
                "producer": p.producer,
                "tau_days": float(p.tau_days),
            }
            sum_f = 0.0
            for iw in self.injector_wells:
                val = float(p.f_weights.get(iw, 0.0))
                row[f"f_{injector_short_tag(iw)}"] = val
                sum_f += val
            row["sum_f_j"] = float(sum_f)
            row["J_bhp"] = float(p.J_bhp)
            row["fit_cutoff"] = self.fit_cutoff
            row["r2_liq_train"] = float(p.r2_liq_train)
            rows.append(row)
        return pd.DataFrame(rows)

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
        joblib.dump(self, tmp)
        os.replace(tmp, p)

    @staticmethod
    def load(path: Path | str) -> CRMPModel:
        return joblib.load(Path(path))


@dataclass
class KovalProducerParams:
    """Fitted Koval fractional-flow parameters for a single producer well."""

    producer: str
    K_val: float
    V_p: float
    W_max_fit: float
    wc_mae_train_pts: float
    n_active_fit: int
    converged: bool = True
    opt_status: int = 0


@dataclass
class KovalFractionalFlowModel:
    """Bounded per-well Koval fractional-flow model fit strictly `< fit_cutoff`.

    Models water cut `f_w(t_D)` as a function of dimensionless throughput `t_D = W / V_p`
    with Koval heterogeneity factor `K_val >= 1.0` and breakthrough pore-volume scale `V_p > 0`.
    """

    k_bounds: tuple[float, float] = (1.05, 25.0)
    throughput_mode: str = "produced_liquid"  # "produced_liquid" | "allocated_injection"
    k_ridge: float = 0.0
    fit_cutoff: str = ""
    producer_params: dict[str, KovalProducerParams] = field(default_factory=dict)

    @staticmethod
    def koval_fw(t_d: np.ndarray | float, K_val: float) -> np.ndarray:
        """Evaluate Koval fractional flow strictly inside `[0.0, 1.0]`."""
        K = max(float(K_val), 1.0 + 1e-6)
        td = np.asarray(t_d, dtype=np.float64)
        fw = np.zeros_like(td, dtype=np.float64)
        lo = 1.0 / K
        mid = (td > lo) & (td < K)
        if np.any(mid):
            fw[mid] = (K - np.sqrt(K / td[mid])) / (K - 1.0)
        fw[td >= K] = 1.0
        return np.clip(fw, 0.0, 1.0)

    @staticmethod
    def koval_invert_td(wc: float, K_val: float) -> float:
        """Analytical inverse `t_D(f_w)` of Koval fractional flow for `wc in (0, 1)`."""
        K = max(float(K_val), 1.0 + 1e-6)
        fw = float(np.clip(wc, 0.0, 1.0))
        denom = K - fw * (K - 1.0)
        return float(K / max(denom * denom, 1e-12))

    def fit(
        self,
        prod_df: pd.DataFrame,
        crmp_model: CRMPModel | None,
        inj_df: pd.DataFrame | None,
        fit_cutoff: str | pd.Timestamp,
    ) -> KovalFractionalFlowModel:
        cutoff = pd.Timestamp(fit_cutoff)
        self.fit_cutoff = cutoff.strftime("%Y-%m-%d")

        prod_work = prod_df.copy()
        prod_work["DATEPRD"] = pd.to_datetime(prod_work["DATEPRD"])
        prod_pre = prod_work.loc[prod_work["DATEPRD"] < cutoff].copy()
        if len(prod_pre) == 0:
            raise ValueError(f"KovalFractionalFlowModel.fit found zero rows before {self.fit_cutoff}.")

        if self.throughput_mode not in {"produced_liquid", "allocated_injection"}:
            raise ValueError(
                f"Unsupported throughput_mode={self.throughput_mode!r}; "
                "expected 'produced_liquid' or 'allocated_injection'."
            )

        inj_pre: pd.DataFrame | None = None
        if self.throughput_mode == "allocated_injection" and inj_df is not None:
            inj_idx = pd.to_datetime(inj_df.index)
            inj_pre = inj_df.loc[inj_idx < cutoff].copy()
            inj_pre.index = pd.to_datetime(inj_pre.index)

        k_lo, k_hi = float(self.k_bounds[0]), float(self.k_bounds[1])
        k_ridge_w = float(max(0.0, self.k_ridge))
        k_ridge_sqrt = float(np.sqrt(k_ridge_w))
        self.producer_params = {}

        for w, grp in prod_pre.groupby("NPD_WELL_BORE_NAME", sort=True):
            ws = str(w)
            g = grp.drop_duplicates("DATEPRD").sort_values("DATEPRD")
            liq_vol = g["BORE_OIL_VOL"].fillna(0.0).clip(lower=0.0) + g["BORE_WAT_VOL"].fillna(0.0).clip(lower=0.0)
            cum_liq = liq_vol.cumsum().to_numpy(dtype=np.float64, copy=True)
            act = ((g["is_active"] == 1.0) & g["water_cut"].notna()).to_numpy(dtype=bool, copy=True)
            n_act = int(act.sum())

            cum_w = cum_liq
            if (
                self.throughput_mode == "allocated_injection"
                and crmp_model is not None
                and inj_pre is not None
                and ws in crmp_model.producer_params
                and len(g) > 0
            ):
                cp = crmp_model.producer_params[ws]
                cum_inj_s = _compute_well_allocated_injection_cum(
                    g, inj_pre, cp, end_date=pd.Timestamp(g["DATEPRD"].max())
                )
                if len(cum_inj_s) > 0:
                    g_dates = pd.DatetimeIndex(g["DATEPRD"])
                    cum_inj = cum_inj_s.reindex(g_dates, fill_value=0.0).to_numpy(dtype=np.float64, copy=True)
                    w_inj_max = float(cum_inj[act][-1]) if n_act > 0 else 0.0
                    if w_inj_max > 1.0:
                        cum_w = cum_inj

            W = cum_w[act]
            wc = g["water_cut"].to_numpy(dtype=np.float64, copy=True)[act]
            W_max = float(W[-1]) if n_act > 0 else 0.0

            if n_act < 15 or W_max <= 1.0:
                self.producer_params[ws] = KovalProducerParams(
                    producer=ws,
                    K_val=2.0,
                    V_p=max(W_max, 1e5),
                    W_max_fit=max(W_max, 0.0),
                    wc_mae_train_pts=0.0,
                    n_active_fit=n_act,
                )
                continue

            vp_lo = max(W_max * 0.02, 1.0)
            vp_hi = max(W_max * 50.0, 100.0)
            best_res = None
            for K0 in (1.5, 4.0, 12.0):
                k_init = float(np.clip(K0, k_lo, k_hi))
                for vp_mult in (0.3, 1.0, 3.0):
                    vp_init = float(np.clip(W_max * vp_mult, vp_lo, vp_hi))

                    def _r_kov(
                        par: np.ndarray,
                        *,
                        W: np.ndarray = W,
                        wc: np.ndarray = wc,
                    ) -> np.ndarray:
                        res_vec = self.koval_fw(W / max(float(par[1]), 1e-6), float(par[0])) - wc
                        if k_ridge_sqrt > 0.0:
                            pen = k_ridge_sqrt * np.log(max(float(par[0]), 1e-6) / 2.0)
                            return np.append(res_vec, pen)
                        return res_vec

                    res = least_squares(
                        _r_kov,
                        [k_init, vp_init],
                        bounds=([k_lo, vp_lo], [k_hi, vp_hi]),
                        max_nfev=150,
                    )
                    if best_res is None or res.cost < best_res.cost:
                        best_res = res

            kov_ok = bool(best_res.success)  # type: ignore[union-attr]
            kov_status = int(best_res.status)  # type: ignore[union-attr]
            if not kov_ok:
                warnings.warn(
                    f"KovalFractionalFlowModel least_squares did not converge for well '{ws}' "
                    f"(status={kov_status}, message={getattr(best_res, 'message', '')!r}).",
                    UserWarning,
                    stacklevel=2,
                )

            K_fit = float(best_res.x[0])  # type: ignore[union-attr]
            Vp_fit = float(best_res.x[1])  # type: ignore[union-attr]
            pred_wc = self.koval_fw(W / max(Vp_fit, 1e-6), K_fit)
            wc_mae = float(np.mean(np.abs(pred_wc - wc)) * 100.0)
            self.producer_params[ws] = KovalProducerParams(
                producer=ws,
                K_val=K_fit,
                V_p=Vp_fit,
                W_max_fit=W_max,
                wc_mae_train_pts=wc_mae,
                n_active_fit=n_act,
                converged=kov_ok,
                opt_status=kov_status,
            )
        return self

    def to_parameters_df(self) -> pd.DataFrame:
        rows = []
        for w in sorted(self.producer_params.keys()):
            p = self.producer_params[w]
            rows.append(
                {
                    "producer": p.producer,
                    "K_val": float(p.K_val),
                    "V_p_mm3": float(p.V_p / 1e6),
                    "W_max_mm3": float(p.W_max_fit / 1e6),
                    "wc_mae_train_pts": float(p.wc_mae_train_pts),
                    "fit_cutoff": self.fit_cutoff,
                }
            )
        return pd.DataFrame(rows)

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
        joblib.dump(self, tmp)
        os.replace(tmp, p)

    @staticmethod
    def load(path: Path | str) -> KovalFractionalFlowModel:
        return joblib.load(Path(path))


def _well_eff_inj_series(
    inj_df: pd.DataFrame,
    crmp_p: CRMPProducerParams | None,
    idx: pd.DatetimeIndex,
    smooth_prefix: str = "wi_30d::",
) -> np.ndarray:
    """Strictly causal effective allocated injection `sum_i f_ij * I_i_smooth(t)`."""
    if crmp_p is None or not crmp_p.f_weights:
        return np.zeros(len(idx), dtype=np.float64)
    eff = np.zeros(len(idx), dtype=np.float64)
    for iw, f_val in crmp_p.f_weights.items():
        if f_val <= 0.0:
            continue
        col = f"{smooth_prefix}{iw}"
        if col in inj_df.columns:
            eff += float(f_val) * inj_df[col].reindex(idx, fill_value=0.0).to_numpy(dtype=np.float64, copy=True)
    return eff


def _well_first_oil_date(grp: pd.DataFrame) -> pd.Timestamp | None:
    """Return earliest date with `BORE_OIL_VOL > 0`, falling back to `DATEPRD.min()`."""
    if len(grp) == 0:
        return None
    dates = pd.to_datetime(grp["DATEPRD"])
    oil_vals = pd.to_numeric(grp["BORE_OIL_VOL"], errors="coerce").fillna(0.0)
    oil_pos = oil_vals > 0.0
    if bool(oil_pos.any()):
        return pd.Timestamp(dates.loc[oil_pos].min())
    return pd.Timestamp(dates.min())


def _compute_well_allocated_injection_cum(
    grp: pd.DataFrame,
    inj_df: pd.DataFrame | None,
    crmp_p: CRMPProducerParams | None,
    end_date: pd.Timestamp,
) -> pd.Series:
    """Compute cumulative daily allocated injection on a contiguous daily grid from `first_oil`."""
    if inj_df is None or crmp_p is None or len(grp) == 0:
        return pd.Series(dtype=np.float64)
    first_oil = _well_first_oil_date(grp)
    end_ts = pd.Timestamp(end_date)
    if first_oil is None or end_ts < first_oil:
        return pd.Series(dtype=np.float64)
    idx = pd.date_range(first_oil, end_ts, freq="D")
    alloc_daily = _well_eff_inj_series(inj_df, crmp_p, idx, smooth_prefix="wi::")
    return pd.Series(np.cumsum(np.maximum(alloc_daily, 0.0)), index=idx, dtype=np.float64)


def _has_causal_allocated_injection(cum_inj_s: pd.Series, fit_cutoff: str) -> bool:
    """Check whether cumulative allocated injection exceeds 1.0 using strictly pre-cutoff history."""
    if len(cum_inj_s) == 0:
        return False
    if fit_cutoff:
        chk = cum_inj_s.loc[cum_inj_s.index < pd.Timestamp(fit_cutoff)]
        if len(chk) > 0:
            return bool(float(chk.max()) > 1.0)
    return bool(float(cum_inj_s.max()) > 1.0)


def compute_crmp_features(
    prod_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    crmp_model: CRMPModel,
    koval_model: KovalFractionalFlowModel,
    horizon_days: int = 30,
    min_on_stream_hrs: float = 6.0,
) -> dict[str, pd.DataFrame]:
    """Compute strictly causal daily CRMP + Koval feature tables per producer well.

    Every entry at calendar date `t` depends ONLY on `prod_df[DATEPRD <= t]`,
    `inj_df[index <= t]`, and pre-cutoff fitted `(crmp_model, koval_model)`.
    """
    inj_idx_df = inj_df.copy()
    inj_idx_df.index = pd.to_datetime(inj_idx_df.index)
    H = float(max(horizon_days, 1))

    out: dict[str, pd.DataFrame] = {}
    prod_work = prod_df.copy()
    prod_work["DATEPRD"] = pd.to_datetime(prod_work["DATEPRD"])

    for w, grp in prod_work.groupby("NPD_WELL_BORE_NAME", sort=True):
        ws = str(w)
        active_dates = grp.loc[grp["BORE_OIL_VOL"] > 0, "DATEPRD"]
        if len(active_dates) == 0:
            continue
        first_oil = active_dates.min()
        idx = pd.date_range(first_oil, grp["DATEPRD"].max(), freq="D")
        g = grp.drop_duplicates("DATEPRD").set_index("DATEPRD").reindex(idx)

        on_hrs = g["ON_STREAM_HRS"].fillna(0.0).clip(0.0, 24.0)
        is_act = ((on_hrs >= min_on_stream_hrs) & (g["BORE_OIL_VOL"] > 0)).astype(float)
        oil_raw = pd.Series(
            np.where(is_act == 1.0, (g["BORE_OIL_VOL"] / np.maximum(on_hrs, 1e-6)) * 24.0, np.nan),
            index=idx,
        )
        wat_pos = g["BORE_WAT_VOL"].fillna(0.0).clip(lower=0.0)
        wat_valid = g["BORE_WAT_VOL"].notna()
        wat_raw = pd.Series(
            np.where((is_act == 1.0) & wat_valid, (wat_pos / np.maximum(on_hrs, 1e-6)) * 24.0, np.nan),
            index=idx,
        )
        liq_raw = oil_raw + wat_raw
        wc_raw = wat_raw / np.maximum(liq_raw, 1e-6)

        oil_7d = oil_raw.dropna().rolling(7, min_periods=1).median().reindex(idx).ffill().fillna(0.0)
        wc_7d = wc_raw.dropna().rolling(7, min_periods=1).median().reindex(idx).ffill().fillna(0.0).clip(0.0, 1.0)
        liq_7d = liq_raw.dropna().rolling(7, min_periods=1).median().reindex(idx).ffill().fillna(0.0)
        liq_30d = liq_raw.dropna().rolling(30, min_periods=1).mean().reindex(idx).ffill().fillna(liq_7d).clip(lower=1.0)

        cum_liq = (
            (g["BORE_OIL_VOL"].fillna(0.0).clip(lower=0.0) + g["BORE_WAT_VOL"].fillna(0.0).clip(lower=0.0))
            .cumsum()
            .to_numpy(dtype=np.float64, copy=True)
        )

        cp = crmp_model.producer_params.get(ws)
        kp = koval_model.producer_params.get(ws)
        tau_j = float(cp.tau_days) if cp is not None else 90.0
        K_val = float(kp.K_val) if kp is not None else 2.0
        V_p = float(max(kp.V_p, 1.0)) if kp is not None else 1e5

        eff_inj = _well_eff_inj_series(inj_idx_df, cp, idx, smooth_prefix="wi_30d::")
        liq_30_arr = liq_30d.to_numpy(dtype=np.float64, copy=True)
        liq_7_arr = liq_7d.to_numpy(dtype=np.float64, copy=True)
        oil_7_arr = oil_7d.to_numpy(dtype=np.float64, copy=True)
        wc_7_arr = wc_7d.to_numpy(dtype=np.float64, copy=True)

        throughput_mode = getattr(koval_model, "throughput_mode", "produced_liquid")
        cum_w = cum_liq
        if throughput_mode == "allocated_injection" and cp is not None:
            cum_inj_s = _compute_well_allocated_injection_cum(grp, inj_idx_df, cp, end_date=idx[-1])
            if _has_causal_allocated_injection(cum_inj_s, getattr(koval_model, "fit_cutoff", "")):
                cum_w = cum_inj_s.reindex(idx, fill_value=0.0).to_numpy(dtype=np.float64, copy=True)

        vrr_30d = np.clip(eff_inj / np.maximum(liq_30_arr, 1.0), 0.0, 5.0)
        e_h = float(np.exp(-H / max(tau_j, 1e-6)))
        q_liq_pred = np.maximum(0.0, liq_7_arr * e_h + (1.0 - e_h) * eff_inj)
        if throughput_mode == "allocated_injection":
            dW_h = np.maximum(H * eff_inj, 0.0)
        else:
            dW_h = np.maximum(H * eff_inj + tau_j * (liq_7_arr - eff_inj) * (1.0 - e_h), 0.0)

        koval_wc_at_t = koval_model.koval_fw(cum_w / V_p, K_val)
        td_eq = np.where(
            wc_7_arr > 0.005,
            K_val / np.maximum((K_val - wc_7_arr * (K_val - 1.0)) ** 2, 1e-12),
            cum_w / V_p,
        )
        koval_wc_pred = koval_model.koval_fw(td_eq + dW_h / V_p, K_val)
        koval_wc_delta = np.clip(koval_wc_pred - wc_7_arr, 0.0, 0.5)
        koval_wc_resid = np.clip(wc_7_arr - koval_wc_at_t, -1.0, 1.0)
        q_oil_pred = np.maximum(0.0, q_liq_pred * (1.0 - koval_wc_pred))
        crm_log_oil_ratio = np.clip(
            np.log(np.maximum(q_oil_pred, 1.0) / np.maximum(oil_7_arr, 1.0)),
            -1.5,
            1.5,
        )

        out[ws] = pd.DataFrame(
            {
                "crm_eff_inj": eff_inj,
                "crm_vrr_30d": vrr_30d,
                "crm_q_liq_pred": q_liq_pred,
                "koval_wc_at_t": koval_wc_at_t,
                "koval_wc_pred": koval_wc_pred,
                "koval_wc_delta": koval_wc_delta,
                "koval_wc_resid": koval_wc_resid,
                "crm_q_oil_pred": q_oil_pred,
                "crm_log_oil_ratio": crm_log_oil_ratio,
                "cum_liq": cum_w,
                "q_liq_30d": liq_30_arr,
            },
            index=idx,
        )
    return out


def predict_crmp_koval_baseline(
    meta_df: pd.DataFrame,
    prod_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    crmp_model: CRMPModel,
    koval_model: KovalFractionalFlowModel,
) -> pd.DataFrame:
    """Strictly causal row-level CRMP + Koval baseline predictions for `meta_df`.

    Holds injection at `win_end_date` (30d trailing smooth) and BHP constant over `[lag_date, target_date]`.
    """
    we_ts = pd.to_datetime(meta_df["win_end_date"])
    td_ts = pd.to_datetime(meta_df["target_date"])
    lg_ts = pd.to_datetime(meta_df["lag_date"])
    assert (we_ts < td_ts).all(), "Causal CRMP violation: win_end_date >= target_date!"
    assert (lg_ts <= we_ts).all(), "Causal CRMP violation: lag_date > win_end_date!"

    inj_work = inj_df.copy()
    inj_work.index = pd.to_datetime(inj_work.index)
    full_cal = pd.date_range(
        min(inj_work.index.min(), pd.to_datetime(prod_df["DATEPRD"]).min(), we_ts.min()),
        max(inj_work.index.max(), pd.to_datetime(prod_df["DATEPRD"]).max(), we_ts.max()),
        freq="D",
    )

    # Precompute causal per-well cumulative throughput & 30d liquid rate lookup
    throughput_mode = getattr(koval_model, "throughput_mode", "produced_liquid")
    prod_work = prod_df.copy()
    prod_work["DATEPRD"] = pd.to_datetime(prod_work["DATEPRD"])
    cum_liq_map: dict[str, pd.Series] = {}
    q_liq_30_map: dict[str, pd.Series] = {}
    for w, grp in prod_work.groupby("NPD_WELL_BORE_NAME", sort=True):
        ws = str(w)
        g = grp.drop_duplicates("DATEPRD").set_index("DATEPRD").reindex(full_cal)
        cl = (g["BORE_OIL_VOL"].fillna(0.0).clip(lower=0.0) + g["BORE_WAT_VOL"].fillna(0.0).clip(lower=0.0)).cumsum()
        if throughput_mode == "allocated_injection":
            cp_w = crmp_model.producer_params.get(ws)
            if cp_w is not None:
                cum_inj_s = _compute_well_allocated_injection_cum(grp, inj_work, cp_w, end_date=full_cal.max())
                if _has_causal_allocated_injection(cum_inj_s, getattr(koval_model, "fit_cutoff", "")):
                    cl = cum_inj_s.reindex(full_cal, fill_value=0.0)
        liq_act = (g["oil_24h"] + g["wat_24h"]).where(g["is_active"] == 1.0)
        l30 = liq_act.dropna().rolling(30, min_periods=1).mean().reindex(full_cal).ffill().fillna(1.0).clip(lower=1.0)
        cum_liq_map[ws] = cl
        q_liq_30_map[ws] = l30

    inj_30d_cols = {
        iw: inj_work[f"wi_30d::{iw}"].reindex(full_cal, fill_value=0.0)
        for iw in crmp_model.injector_wells
        if f"wi_30d::{iw}" in inj_work.columns
    }

    n = len(meta_df)
    crm_eff_inj = np.zeros(n, dtype=np.float64)
    crm_vrr_30d = np.zeros(n, dtype=np.float64)
    crm_q_liq_pred = np.zeros(n, dtype=np.float64)
    koval_wc_at_lag = np.zeros(n, dtype=np.float64)
    koval_wc_pred = np.zeros(n, dtype=np.float64)
    koval_wc_delta = np.zeros(n, dtype=np.float64)
    koval_wc_resid = np.zeros(n, dtype=np.float64)
    crm_q_oil_pred = np.zeros(n, dtype=np.float64)
    crm_log_oil_ratio = np.zeros(n, dtype=np.float64)

    for i, row in enumerate(meta_df.itertuples(index=False)):
        w = str(row.well)
        we_d = pd.Timestamp(row.win_end_date)
        lg_d = pd.Timestamp(row.lag_date)
        td_d = pd.Timestamp(row.target_date)
        dt = max(0.0, float((td_d - lg_d).days))

        anc_oil = max(0.0, float(row.anchor_oil))
        anc_wc = float(np.clip(row.anchor_wc, 0.0, 0.999))
        q_anc_liq = anc_oil / max(1.0 - anc_wc, 0.02)

        cp = crmp_model.producer_params.get(w)
        kp = koval_model.producer_params.get(w)
        tau_j = float(cp.tau_days) if cp is not None else 90.0
        eff = 0.0
        if cp is not None:
            for iw, fv in cp.f_weights.items():
                if fv > 0.0 and iw in inj_30d_cols:
                    eff += float(fv) * float(inj_30d_cols[iw].loc[we_d])

        liq_30_val = float(q_liq_30_map[w].loc[we_d]) if w in q_liq_30_map else max(q_anc_liq, 1.0)
        vrr = float(np.clip(eff / max(liq_30_val, 1.0), 0.0, 5.0))

        e = float(np.exp(-dt / max(tau_j, 1e-6)))
        q_liq_p = max(0.0, q_anc_liq * e + (1.0 - e) * eff)
        if throughput_mode == "allocated_injection":
            dW = max(dt * eff, 0.0)
        else:
            dW = max(dt * eff + tau_j * (q_anc_liq - eff) * (1.0 - e), 0.0)

        K_val = float(kp.K_val) if kp is not None else 2.0
        V_p = float(max(kp.V_p, 1.0)) if kp is not None else 1e6
        W_lag = float(cum_liq_map[w].loc[lg_d]) if w in cum_liq_map else 0.0
        wc_at_lag = float(koval_model.koval_fw(W_lag / V_p, K_val))

        td_eq = koval_model.koval_invert_td(anc_wc, K_val) if anc_wc > 0.005 else (W_lag / V_p)
        wc_p = float(koval_model.koval_fw(td_eq + dW / V_p, K_val))
        wc_del = float(np.clip(wc_p - anc_wc, 0.0, 0.5))
        wc_res = float(np.clip(anc_wc - wc_at_lag, -1.0, 1.0))
        q_oil_p = max(0.0, q_liq_p * (1.0 - wc_p))
        log_ratio = float(np.clip(np.log(max(q_oil_p, 1.0) / max(anc_oil, 1.0)), -1.5, 1.5))

        crm_eff_inj[i] = eff
        crm_vrr_30d[i] = vrr
        crm_q_liq_pred[i] = q_liq_p
        koval_wc_at_lag[i] = wc_at_lag
        koval_wc_pred[i] = wc_p
        koval_wc_delta[i] = wc_del
        koval_wc_resid[i] = wc_res
        crm_q_oil_pred[i] = q_oil_p
        crm_log_oil_ratio[i] = log_ratio

    return pd.DataFrame(
        {
            "crm_eff_inj": crm_eff_inj,
            "crm_vrr_30d": crm_vrr_30d,
            "crm_q_liq_pred": crm_q_liq_pred,
            "koval_wc_at_lag": koval_wc_at_lag,
            "koval_wc_pred": koval_wc_pred,
            "koval_wc_delta": koval_wc_delta,
            "koval_wc_resid": koval_wc_resid,
            "crm_q_oil_pred": crm_q_oil_pred,
            "crm_log_oil_ratio": crm_log_oil_ratio,
        }
    )
