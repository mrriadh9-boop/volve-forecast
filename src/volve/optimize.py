"""State-anchored risk-adjusted waterflood injection optimizer.

Pure Python/NumPy/SciPy/Pandas implementation with zero optional simulator imports.
Fits a chronological Bayesian block-weighted bootstrap ensemble of step-aware CRMP
and oil-cut-weighted Koval fractional-flow models strictly on pre-cutoff data, anchored
seamlessly at the observed ``T_cut`` state, and optimizes budget-neutral / staged
injection schedules via CVaR-aware SLSQP.
"""

from __future__ import annotations

import datetime as dt
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize
from scipy.signal import lfilter

from volve.evaluation import atomic_save_csv, atomic_write_json
from volve.physics import KovalFractionalFlowModel

__all__ = [
    "OptimizationConfig",
    "SurrogateMember",
    "OptimizationResult",
    "WaterfloodSurrogateEnsemble",
    "optimize_waterflood_allocation",
    "optimize_field_dataset",
]


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class OptimizationConfig:
    """Configuration for surrogate fitting and risk-adjusted injection allocation."""

    horizon_days: int = 1440
    step_days: Optional[float] = 10.0
    n_control_blocks: int = 1
    inj_min_sm3d: float = 40.0
    inj_max_sm3d: float = 120.0
    inj_bounds: Optional[Dict[str, Tuple[float, float]]] = None
    total_inj_cap_sm3d: Optional[float] = None
    max_ramp_sm3d: Optional[float] = None
    water_cost_ratio: float = 0.0
    risk_aversion: float = 0.5
    cvar_alpha: float = 0.10
    n_bootstrap: int = 32
    block_size_steps: Optional[int] = None
    l2_f_reg: float = 1e-3
    seed: int = 2026
    point_estimate_only: bool = False
    fractional_flow_model: str = "gentil_wor"  # "gentil_wor" | "koval"
    equality_total_inj: bool = True

    def __post_init__(self) -> None:
        if self.fractional_flow_model not in {"gentil_wor", "koval"}:
            raise ValueError(
                f"Unsupported fractional_flow_model={self.fractional_flow_model!r}. "
                "Expected 'gentil_wor' or 'koval'."
            )
        if self.horizon_days < 1:
            raise ValueError(f"horizon_days must be >= 1, got {self.horizon_days!r}.")
        if self.step_days is not None and self.step_days <= 0.0:
            raise ValueError(f"step_days must be positive, got {self.step_days!r}.")
        if self.n_control_blocks < 1:
            raise ValueError(f"n_control_blocks must be >= 1, got {self.n_control_blocks!r}.")
        if self.inj_min_sm3d < 0.0 or self.inj_max_sm3d <= self.inj_min_sm3d:
            raise ValueError(
                f"Expected 0 <= inj_min_sm3d < inj_max_sm3d, got "
                f"({self.inj_min_sm3d}, {self.inj_max_sm3d})."
            )
        if self.total_inj_cap_sm3d is not None and self.total_inj_cap_sm3d < 0.0:
            raise ValueError(f"total_inj_cap_sm3d must be non-negative, got {self.total_inj_cap_sm3d!r}.")
        if self.max_ramp_sm3d is not None and self.max_ramp_sm3d < 0.0:
            raise ValueError(f"max_ramp_sm3d must be non-negative, got {self.max_ramp_sm3d!r}.")
        if self.water_cost_ratio < 0.0:
            raise ValueError(f"water_cost_ratio must be non-negative, got {self.water_cost_ratio!r}.")
        if not (0.0 <= self.risk_aversion <= 1.0):
            raise ValueError(f"risk_aversion must lie in [0, 1], got {self.risk_aversion!r}.")
        if not (0.0 < self.cvar_alpha <= 1.0):
            raise ValueError(f"cvar_alpha must lie in (0, 1], got {self.cvar_alpha!r}.")
        if self.n_bootstrap < 1:
            raise ValueError(f"n_bootstrap must be >= 1, got {self.n_bootstrap!r}.")
        if self.l2_f_reg < 0.0:
            raise ValueError(f"l2_f_reg must be non-negative, got {self.l2_f_reg!r}.")


@dataclass
class SurrogateMember:
    """Single fitted CRMP+Koval surrogate realization anchored at the cutoff state."""

    member_id: int
    tau_days: Dict[str, float]
    q0: Dict[str, float]
    f_weights: Dict[str, Dict[str, float]]
    K_val: Dict[str, float]
    V_p: Dict[str, float]
    q_liq_0: Dict[str, float]
    wc_0: Dict[str, float]
    td_0: Dict[str, float]
    frozen_inj_rates: Dict[str, float]
    use_allocated_inj: Dict[str, bool]
    producers: Tuple[str, ...]
    injectors: Tuple[str, ...]
    wor_alpha: Dict[str, float] = field(default_factory=dict)
    wor_beta: Dict[str, float] = field(default_factory=dict)
    cum_liq_0: Dict[str, float] = field(default_factory=dict)
    fractional_flow_model: str = "gentil_wor"


@dataclass
class OptimizationResult:
    """Optimized injection schedule, bootstrap surrogate summary, and connectivity table."""

    policy_name: str
    cutoff_date: str
    horizon_days: int
    n_control_blocks: int
    injectors: Tuple[str, ...]
    producers: Tuple[str, ...]
    frozen_rates_sm3d: Dict[str, float]
    optimal_schedule_df: pd.DataFrame
    step_schedule_df: pd.DataFrame
    surrogate_summary: Dict[str, float]
    member_outcomes_df: pd.DataFrame
    connectivity_df: pd.DataFrame


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _as_dt64_ns(values: Any) -> pd.Series:
    if isinstance(values, pd.Series) and isinstance(values.dtype, pd.DatetimeTZDtype):
        return values.dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[ns]")
    if isinstance(values, pd.Series) and pd.api.types.is_datetime64_any_dtype(values):
        return values.astype("datetime64[ns]")
    s = pd.to_datetime(values, format="mixed", errors="coerce")
    if not isinstance(s, pd.Series):
        s = pd.Series(s)
    if isinstance(s.dtype, pd.DatetimeTZDtype):
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    return s.astype("datetime64[ns]")


def _is_numeric_cutoff(cutoff: Union[int, float, str, dt.date, pd.Timestamp]) -> bool:
    return isinstance(cutoff, (int, float, np.integer, np.floating)) and not isinstance(cutoff, bool)


def _koval_fw_vec(t_d: np.ndarray, k_val: np.ndarray) -> np.ndarray:
    """Vectorized Koval fractional flow strictly inside ``[0, 1]``."""
    k = np.maximum(k_val, 1.0 + 1e-6)
    lo = 1.0 / k
    fw = np.zeros_like(t_d, dtype=np.float64)
    mid = (t_d > lo) & (t_d < k)
    if np.any(mid):
        k_m = np.broadcast_to(k, t_d.shape)[mid] if k.shape != t_d.shape else k[mid]
        fw[mid] = (k_m - np.sqrt(k_m / t_d[mid])) / (k_m - 1.0)
    fw[t_d >= k] = 1.0
    return np.clip(fw, 0.0, 1.0)


def _project_capped_simplex(v: np.ndarray, cap: float) -> np.ndarray:
    """Euclidean projection onto ``{x >= 0, sum(x) <= cap}``."""
    x = np.maximum(np.asarray(v, dtype=np.float64), 0.0)
    if float(np.sum(x)) <= cap:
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


def _project_box_cap(
    x: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    cap: float,
    equality: bool = False,
) -> np.ndarray:
    """Exact projection onto ``{lo <= x <= hi, sum(x) <= cap}`` (or ``== cap`` when ``equality=True``)."""
    xc = np.clip(np.asarray(x, dtype=np.float64), lo, hi)
    if float(np.sum(lo)) > cap + 1e-9:
        raise ValueError(
            f"Infeasible capacity: sum(inj_min)={float(np.sum(lo)):.3f} > total_inj_cap={cap:.3f}."
        )
    if equality:
        if float(np.sum(hi)) < cap - 1e-9:
            raise ValueError(
                f"Infeasible equality capacity: sum(inj_max)={float(np.sum(hi)):.3f} < total_inj_cap={cap:.3f}."
            )
        if abs(float(np.sum(xc)) - cap) <= 1e-12:
            return xc
        lam_lo = float(np.min(xc - hi)) - 1.0
        lam_hi = float(np.max(xc - lo)) + 1.0
        for _ in range(80):
            mid = 0.5 * (lam_lo + lam_hi)
            s = float(np.sum(np.clip(xc - mid, lo, hi)))
            if s > cap:
                lam_lo = mid
            else:
                lam_hi = mid
        return np.clip(xc - 0.5 * (lam_lo + lam_hi), lo, hi)

    if float(np.sum(xc)) <= cap + 1e-12:
        return xc
    # Find lambda >= 0 such that sum(clip(x - lambda, lo, hi)) == cap.
    lam_lo = 0.0
    lam_hi = float(np.max(xc - lo)) + 1.0
    for _ in range(80):
        mid = 0.5 * (lam_lo + lam_hi)
        s = float(np.sum(np.clip(xc - mid, lo, hi)))
        if s > cap:
            lam_lo = mid
        else:
            lam_hi = mid
    return np.clip(xc - lam_hi, lo, hi)


def _project_schedule(
    x_mat: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    cap: float,
    max_ramp: Optional[float],
    equality: bool = False,
    anchor_rates: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Project a ``(K, I)`` block schedule onto box, capacity (ineq or eq), and optional ramp constraints."""
    k_blocks = x_mat.shape[0]
    out = x_mat.copy()
    if max_ramp is None:
        for k in range(k_blocks):
            out[k] = _project_box_cap(out[k], lo, hi, cap, equality=equality)
        return out

    r_max = float(max_ramp)
    n_iters = 8 if (k_blocks > 1 or anchor_rates is not None) else 1
    for _ in range(n_iters):
        changed = False
        if anchor_rates is not None:
            lo_0 = np.maximum(lo, anchor_rates - r_max)
            hi_0 = np.minimum(hi, anchor_rates + r_max)
            if (
                bool(np.all(lo_0 <= hi_0 + 1e-12))
                and float(np.sum(lo_0)) <= cap + 1e-9
                and (not equality or float(np.sum(hi_0)) >= cap - 1e-9)
            ):
                cand0 = _project_box_cap(out[0], lo_0, np.maximum(lo_0, hi_0), cap, equality=equality)
            else:
                cand0 = _project_box_cap(np.clip(out[0], lo_0, np.maximum(lo_0, hi_0)), lo, hi, cap, equality=equality)
        else:
            cand0 = _project_box_cap(out[0], lo, hi, cap, equality=equality)
        if float(np.max(np.abs(cand0 - out[0]))) > 1e-8:
            changed = True
        out[0] = cand0
        for k in range(1, k_blocks):
            lo_r = np.maximum(lo, out[k - 1] - r_max)
            hi_r = np.minimum(hi, out[k - 1] + r_max)
            if float(np.sum(lo_r)) <= cap + 1e-9 and (not equality or float(np.sum(hi_r)) >= cap - 1e-9):
                cand = _project_box_cap(out[k], lo_r, hi_r, cap, equality=equality)
            else:
                cand = _project_box_cap(np.clip(out[k], lo_r, hi_r), lo, hi, cap, equality=equality)
            if float(np.max(np.abs(cand - out[k]))) > 1e-8:
                changed = True
            out[k] = cand
        if not changed:
            break
    return out


def _crmp_bases(dt_vec: np.ndarray, inj_mat: np.ndarray, tau: float) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact Sayarpour decay basis ``E (T,)`` and injector response basis ``B (T, I)``."""
    t_len, n_inj = inj_mat.shape
    e_vec = np.empty(t_len, dtype=np.float64)
    b_mat = np.zeros((t_len, n_inj), dtype=np.float64)
    e_vec[0] = 1.0
    tau_safe = max(float(tau), 1e-6)
    if t_len > 1 and np.allclose(dt_vec[1:], dt_vec[1], rtol=1e-9, atol=1e-9):
        a = float(np.exp(-max(float(dt_vec[1]), 0.0) / tau_safe))
        e_vec[:] = a ** np.arange(t_len, dtype=np.float64)
        b_mat[1:] = lfilter([1.0 - a], [1.0, -a], np.asarray(inj_mat[1:], dtype=np.float64), axis=0)
        return e_vec, b_mat
    for k in range(1, t_len):
        a = float(np.exp(-max(float(dt_vec[k]), 0.0) / tau_safe))
        e_vec[k] = e_vec[k - 1] * a
        b_mat[k] = b_mat[k - 1] * a + (1.0 - a) * inj_mat[k]
    return e_vec, b_mat


def _build_block_weights(
    t_len: int,
    n_bootstrap: int,
    block_size_steps: Optional[int],
    seed: int,
) -> np.ndarray:
    """Build deterministic chronological Gamma(1,1) block weights ``(B, T)`` with member 0 unweighted."""
    weights = np.ones((n_bootstrap, t_len), dtype=np.float64)
    if n_bootstrap <= 1:
        return weights
    b_size = int(block_size_steps) if block_size_steps is not None else max(3, t_len // 12)
    b_size = max(1, min(b_size, t_len))
    n_blocks = int(np.ceil(t_len / b_size))
    block_ids = np.minimum(np.arange(t_len) // b_size, n_blocks - 1)
    rng = np.random.default_rng(int(seed))
    for b in range(1, n_bootstrap):
        bw = rng.gamma(shape=1.0, scale=1.0, size=n_blocks)
        sw = bw[block_ids]
        mean_w = float(np.mean(sw))
        weights[b] = sw / mean_w if mean_w > 1e-12 else 1.0
    return weights


def _resolve_bounds(
    injectors: Sequence[str],
    config: OptimizationConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    lo = np.zeros(len(injectors), dtype=np.float64)
    hi = np.zeros(len(injectors), dtype=np.float64)
    for i, iw in enumerate(injectors):
        if config.inj_bounds and iw in config.inj_bounds:
            l_i, h_i = config.inj_bounds[iw]
            if l_i < 0.0 or h_i < l_i:
                raise ValueError(f"Invalid inj_bounds for {iw!r}: ({l_i}, {h_i}).")
            lo[i], hi[i] = float(l_i), float(h_i)
        else:
            lo[i], hi[i] = float(config.inj_min_sm3d), float(config.inj_max_sm3d)
    return lo, hi


def _cvar_value(vals: np.ndarray, alpha: float) -> float:
    arr = np.sort(np.asarray(vals, dtype=np.float64))
    k_tail = max(1, int(np.ceil(float(alpha) * len(arr))))
    return float(np.mean(arr[:k_tail]))


def _block_to_step_matrix(block_rates: np.ndarray, n_steps: int) -> np.ndarray:
    """Expand ``(K, I)`` block control rates evenly across ``n_steps`` forecast steps."""
    k_blocks, n_inj = block_rates.shape
    step_mat = np.empty((n_steps, n_inj), dtype=np.float64)
    base_sz = n_steps // k_blocks
    rem = n_steps % k_blocks
    pos = 0
    for k in range(k_blocks):
        sz = base_sz + (1 if k < rem else 0)
        if sz <= 0:
            continue
        step_mat[pos : pos + sz] = block_rates[k]
        pos += sz
    if pos < n_steps:
        step_mat[pos:] = block_rates[-1]
    return step_mat


# ---------------------------------------------------------------------------
# WaterfloodSurrogateEnsemble
# ---------------------------------------------------------------------------


class WaterfloodSurrogateEnsemble:
    """Chronological bootstrap ensemble of step-aware CRMP + state-anchored Koval surrogates."""

    def __init__(self) -> None:
        self.members: List[SurrogateMember] = []
        self.producers: Tuple[str, ...] = ()
        self.injectors: Tuple[str, ...] = ()
        self.cutoff_days: float = 0.0
        self.cutoff_date: str = ""
        self.step_days: float = 10.0
        self.water_cost_ratio: float = 0.0
        self.fractional_flow_model: str = "gentil_wor"
        self.frozen_inj_rates: Dict[str, float] = {}
        self.is_fitted: bool = False
        self.crmp_converged_count: int = 0
        self.crmp_total_fits: int = 0
        self.koval_converged_count: int = 0
        self.koval_total_fits: int = 0

        # Pre-stacked dense tensors for fast vectorized simulation
        self._tau: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._f_mat: np.ndarray = np.empty((0, 0, 0), dtype=np.float64)
        self._k_mat: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._vp_mat: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._q0_mat: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._td0_mat: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._wor_alpha: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._wor_beta: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._cum_liq0: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._use_alloc: np.ndarray = np.empty((0, 0), dtype=bool)
        self._cutoff_ts: Optional[pd.Timestamp] = None

    def fit(
        self,
        obs_panel_df: pd.DataFrame,
        inj_panel_df: pd.DataFrame,
        cutoff: Union[int, float, str, dt.date, pd.Timestamp],
        config: Optional[OptimizationConfig] = None,
    ) -> "WaterfloodSurrogateEnsemble":
        """Fit bootstrap CRMP + fractional-flow ensemble strictly on observations with ``t <= cutoff``."""
        cfg = config if config is not None else OptimizationConfig()
        self.water_cost_ratio = float(cfg.water_cost_ratio)
        self.fractional_flow_model = str(cfg.fractional_flow_model)
        self.crmp_converged_count = 0
        self.crmp_total_fits = 0
        self.koval_converged_count = 0
        self.koval_total_fits = 0

        if obs_panel_df.empty:
            raise ValueError("obs_panel_df is empty.")
        if inj_panel_df.empty:
            raise ValueError("inj_panel_df is empty; waterflood optimization requires injector data.")

        obs = obs_panel_df.copy()
        inj = inj_panel_df.copy()
        obs["date"] = _as_dt64_ns(obs["date"])
        inj["date"] = _as_dt64_ns(inj["date"])

        if _is_numeric_cutoff(cutoff):
            cut_d = float(cutoff)
            obs_pre = obs.loc[obs["days"] <= cut_d].copy()
            inj_pre = inj.loc[inj["days"] <= cut_d].copy()
            # Hard causality assertions.
            if not obs_pre.empty:
                assert float(obs_pre["days"].max()) <= cut_d
            if not inj_pre.empty:
                assert float(inj_pre["days"].max()) <= cut_d
            self.cutoff_days = cut_d
            self._cutoff_ts = pd.Timestamp(obs_pre["date"].max()) if not obs_pre.empty else pd.Timestamp("1970-01-01")
            self.cutoff_date = self._cutoff_ts.strftime("%Y-%m-%d")
            time_col = "days"
        else:
            cut_ts = pd.Timestamp(cutoff)
            obs_pre = obs.loc[obs["date"] <= cut_ts].copy()
            inj_pre = inj.loc[inj["date"] <= cut_ts].copy()
            if not obs_pre.empty:
                assert obs_pre["date"].max() <= cut_ts
            if not inj_pre.empty:
                assert inj_pre["date"].max() <= cut_ts
            if obs_pre.empty:
                raise ValueError(f"Zero producer rows found at or before cutoff={cutoff!r}.")
            if inj_pre.empty:
                raise ValueError(f"Zero injector rows found at or before cutoff={cutoff!r}.")
            self._cutoff_ts = cut_ts
            self.cutoff_date = cut_ts.strftime("%Y-%m-%d")
            if "days" in obs_pre.columns:
                d0_obs = obs_pre["date"].iloc[0] - pd.Timedelta(days=float(obs_pre["days"].iloc[0]))
                if "days" in inj_pre.columns:
                    d0_inj = inj_pre["date"].iloc[0] - pd.Timedelta(days=float(inj_pre["days"].iloc[0]))
                    if abs((d0_obs - d0_inj).total_seconds()) > 1.0:
                        raise ValueError(
                            f"Inconsistent 'days' origin between obs_panel_df ({d0_obs}) "
                            f"and inj_panel_df ({d0_inj})."
                        )
                d0 = d0_obs
                if "days" not in inj_pre.columns:
                    inj_pre["days"] = (inj_pre["date"] - d0).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0
            elif "days" in inj_pre.columns:
                d0 = inj_pre["date"].iloc[0] - pd.Timedelta(days=float(inj_pre["days"].iloc[0]))
                obs_pre["days"] = (obs_pre["date"] - d0).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0
            else:
                d0 = min(obs_pre["date"].min(), inj_pre["date"].min())
                obs_pre["days"] = (obs_pre["date"] - d0).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0
                inj_pre["days"] = (inj_pre["date"] - d0).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0
            self.cutoff_days = float((cut_ts - d0).total_seconds() / 86400.0)
            time_col = "days"

        if obs_pre.empty:
            raise ValueError(f"Zero producer rows found at or before cutoff={cutoff!r}.")
        if inj_pre.empty:
            raise ValueError(f"Zero injector rows found at or before cutoff={cutoff!r}.")

        # Exclude startup day-0 row if positive steps exist.
        if (obs_pre["days"] > 0.0).any():
            obs_pre = obs_pre.loc[obs_pre["days"] > 0.0].copy()
        if (inj_pre["days"] > 0.0).any():
            inj_pre = inj_pre.loc[inj_pre["days"] > 0.0].copy()

        producers = tuple(sorted(obs_pre["well"].astype(str).unique().tolist()))
        injectors = tuple(sorted(inj_pre["well"].astype(str).unique().tolist()))
        self.producers = producers
        self.injectors = injectors
        n_prod = len(producers)
        n_inj = len(injectors)

        grid_days = np.sort(obs_pre[time_col].unique().astype(np.float64))
        t_len = len(grid_days)
        if t_len < 4:
            raise ValueError(f"At least 4 pre-cutoff time steps are required, got {t_len}.")

        diffs = np.diff(grid_days)
        pos_diffs = diffs[diffs > 1e-6]
        inferred_step = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 10.0
        self.step_days = float(cfg.step_days) if cfg.step_days is not None else inferred_step
        dt_vec = np.full(t_len, inferred_step, dtype=np.float64)
        dt_vec[1:] = np.where(diffs > 1e-6, diffs, inferred_step)

        # Build backward-only aligned injection matrix (T, n_inj).
        inj_piv = (
            inj_pre.pivot_table(index="days", columns="well", values="winj_rate_sm3d", aggfunc="mean")
            .reindex(columns=list(injectors))
            .sort_index()
        )
        union_idx = inj_piv.index.union(pd.Index(grid_days)).sort_values()
        i_mat = (
            inj_piv.reindex(union_idx)
            .ffill()
            .fillna(0.0)
            .reindex(grid_days)
            .to_numpy(dtype=np.float64)
        )
        i_mat = np.maximum(i_mat, 0.0)

        # Build producer liquid rate and water-cut matrices (T, n_prod).
        q_mat = np.zeros((t_len, n_prod), dtype=np.float64)
        wc_mat = np.zeros((t_len, n_prod), dtype=np.float64)
        valid_mask = np.zeros((t_len, n_prod), dtype=bool)
        for pj, p_name in enumerate(producers):
            gp = obs_pre.loc[obs_pre["well"].astype(str) == p_name].sort_values("days")
            d_p = gp["days"].to_numpy(dtype=np.float64)
            liq_p = np.maximum(gp["liq_rate_sm3d"].to_numpy(dtype=np.float64), 0.0)
            wc_p = np.clip(gp["wc_frac"].to_numpy(dtype=np.float64), 0.0, 1.0)
            s_liq = pd.Series(liq_p, index=d_p).groupby(level=0).mean().reindex(grid_days)
            s_wc = pd.Series(wc_p, index=d_p).groupby(level=0).mean().reindex(grid_days)
            ok = s_liq.notna().to_numpy() & s_wc.notna().to_numpy() & (s_liq.fillna(0.0).to_numpy() > 1e-6)
            q_mat[:, pj] = s_liq.fillna(0.0).to_numpy(dtype=np.float64)
            wc_mat[:, pj] = np.clip(s_wc.fillna(0.0).to_numpy(dtype=np.float64), 0.0, 1.0)
            valid_mask[:, pj] = ok

        # Trailing 30-day pre-cutoff observed anchor (zero post-cutoff access).
        trail_lo = self.cutoff_days - 30.0
        frozen_rates: Dict[str, float] = {}
        for iw in injectors:
            gi = inj_pre.loc[inj_pre["well"].astype(str) == iw]
            tr = gi.loc[(gi["days"] > trail_lo) & (gi["days"] <= self.cutoff_days)]
            if tr.empty:
                tr = gi.tail(1)
            frozen_rates[iw] = float(max(0.0, tr["winj_rate_sm3d"].mean())) if not tr.empty else 0.0
        self.frozen_inj_rates = frozen_rates

        q_liq_0: Dict[str, float] = {}
        wc_0: Dict[str, float] = {}
        for p_name in producers:
            gp = obs_pre.loc[obs_pre["well"].astype(str) == p_name].sort_values("days")
            tr = gp.loc[(gp["days"] > trail_lo) & (gp["days"] <= self.cutoff_days)]
            if tr.empty:
                tr = gp.tail(1)
            q_liq_0[p_name] = float(max(0.0, tr["liq_rate_sm3d"].mean())) if not tr.empty else 0.0
            wc_0[p_name] = float(np.clip(tr["wc_frac"].mean(), 0.0, 1.0)) if not tr.empty else 0.0

        # Pre-compute correlation-informed initialization for f_ij.
        f_corr_init = np.full((n_prod, n_inj), 1.0 / max(n_prod, 1) * 0.8, dtype=np.float64)
        for ii in range(n_inj):
            ic = i_mat[:, ii]
            if float(np.std(ic)) > 1e-6:
                scores = np.zeros(n_prod, dtype=np.float64)
                for pj in range(n_prod):
                    ok = valid_mask[:, pj]
                    if int(ok.sum()) >= 5 and float(np.std(q_mat[ok, pj])) > 1e-6:
                        r = float(np.corrcoef(ic[ok], q_mat[ok, pj])[0, 1])
                        scores[pj] = max(r, 0.05) if np.isfinite(r) else 0.2
                    else:
                        scores[pj] = 0.2
                s_sum = float(np.sum(scores))
                if s_sum > 1e-9:
                    f_corr_init[:, ii] = 0.9 * scores / s_sum

        q_scales = np.array(
            [
                max(float(np.nanmedian(q_mat[valid_mask[:, pj], pj])), 10.0)
                if np.any(valid_mask[:, pj])
                else 10.0
                for pj in range(n_prod)
            ],
            dtype=np.float64,
        )

        # Build chronological block weights (member 0 = unweighted point estimate).
        n_boot = int(cfg.n_bootstrap)
        step_weights = _build_block_weights(t_len, n_boot, cfg.block_size_steps, cfg.seed)

        self.members = []
        fit_diag: Dict[str, int] = {
            "crmp_total": 0,
            "crmp_converged": 0,
            "koval_total": 0,
            "koval_converged": 0,
        }
        pt_tau: Optional[np.ndarray] = None
        pt_q0: Optional[np.ndarray] = None
        pt_f: Optional[np.ndarray] = None
        pt_k: Optional[np.ndarray] = None
        pt_vp: Optional[np.ndarray] = None

        for b in range(n_boot):
            w_step = step_weights[b]
            tau_b, q0_b, f_b = self._fit_crmp_coupled(
                dt_vec,
                i_mat,
                q_mat,
                valid_mask,
                w_step,
                q_scales,
                l2_f_reg=cfg.l2_f_reg,
                init_tau=pt_tau,
                init_q0=pt_q0,
                init_f=pt_f if pt_f is not None else f_corr_init,
                is_point=(b == 0),
                diag=fit_diag,
            )
            k_b, vp_b, td0_b, use_alloc_b = self._fit_koval_all(
                dt_vec,
                i_mat,
                q_mat,
                wc_mat,
                valid_mask,
                w_step,
                f_b,
                producers,
                wc_0,
                init_k=pt_k,
                init_vp=pt_vp,
                is_point=(b == 0),
                diag=fit_diag,
            )
            wa_b, wb_b, cl0_b = self._fit_gentil_wor_all(
                dt_vec,
                q_mat,
                wc_mat,
                valid_mask,
                w_step,
                producers,
                wc_0,
            )
            if b == 0:
                pt_tau, pt_q0, pt_f, pt_k, pt_vp = tau_b.copy(), q0_b.copy(), f_b.copy(), k_b.copy(), vp_b.copy()

            f_dict: Dict[str, Dict[str, float]] = {}
            for pj, p_name in enumerate(producers):
                f_dict[p_name] = {iw: float(f_b[pj, ii]) for ii, iw in enumerate(injectors)}

            self.members.append(
                SurrogateMember(
                    member_id=b,
                    tau_days={p: float(tau_b[pj]) for pj, p in enumerate(producers)},
                    q0={p: float(q0_b[pj]) for pj, p in enumerate(producers)},
                    f_weights=f_dict,
                    K_val={p: float(k_b[pj]) for pj, p in enumerate(producers)},
                    V_p={p: float(vp_b[pj]) for pj, p in enumerate(producers)},
                    q_liq_0=dict(q_liq_0),
                    wc_0=dict(wc_0),
                    td_0={p: float(td0_b[pj]) for pj, p in enumerate(producers)},
                    frozen_inj_rates=dict(frozen_rates),
                    use_allocated_inj={p: bool(use_alloc_b[pj]) for pj, p in enumerate(producers)},
                    producers=producers,
                    injectors=injectors,
                    wor_alpha={p: float(wa_b[pj]) for pj, p in enumerate(producers)},
                    wor_beta={p: float(wb_b[pj]) for pj, p in enumerate(producers)},
                    cum_liq_0={p: float(cl0_b[pj]) for pj, p in enumerate(producers)},
                    fractional_flow_model=self.fractional_flow_model,
                )
            )

        # Stack dense simulation tensors (B, P) / (B, P, I).
        self._tau = np.array([[m.tau_days[p] for p in producers] for m in self.members], dtype=np.float64)
        self._f_mat = np.array(
            [[[m.f_weights[p][iw] for iw in injectors] for p in producers] for m in self.members],
            dtype=np.float64,
        )
        self._k_mat = np.array([[m.K_val[p] for p in producers] for m in self.members], dtype=np.float64)
        self._vp_mat = np.array([[m.V_p[p] for p in producers] for m in self.members], dtype=np.float64)
        self._q0_mat = np.array([[m.q_liq_0[p] for p in producers] for m in self.members], dtype=np.float64)
        self._td0_mat = np.array([[m.td_0[p] for p in producers] for m in self.members], dtype=np.float64)
        self._wor_alpha = np.array([[m.wor_alpha[p] for p in producers] for m in self.members], dtype=np.float64)
        self._wor_beta = np.array([[m.wor_beta[p] for p in producers] for m in self.members], dtype=np.float64)
        self._cum_liq0 = np.array([[m.cum_liq_0[p] for p in producers] for m in self.members], dtype=np.float64)
        self._use_alloc = np.array([[m.use_allocated_inj[p] for p in producers] for m in self.members], dtype=bool)
        self.crmp_total_fits = int(fit_diag["crmp_total"])
        self.crmp_converged_count = int(fit_diag["crmp_converged"])
        self.koval_total_fits = int(fit_diag["koval_total"])
        self.koval_converged_count = int(fit_diag["koval_converged"])
        self.is_fitted = True
        return self

    @staticmethod
    def _fit_crmp_coupled(
        dt_vec: np.ndarray,
        i_mat: np.ndarray,
        q_mat: np.ndarray,
        valid_mask: np.ndarray,
        w_step: np.ndarray,
        q_scales: np.ndarray,
        l2_f_reg: float,
        init_tau: Optional[np.ndarray],
        init_q0: Optional[np.ndarray],
        init_f: np.ndarray,
        is_point: bool,
        diag: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solve coupled step-aware CRMP with column mass-balance ``sum_j f_ij <= 1.0``."""
        _, n_prod = q_mat.shape
        _, n_inj = i_mat.shape
        tau_lo, tau_hi = 5.0, 180.0
        # Parameter vector: [tau_norm (P), q0_norm (P), f_flat (P * I)].
        bounds: List[Tuple[float, float]] = (
            [(tau_lo / 100.0, tau_hi / 100.0)] * n_prod
            + [(0.0, 5.0)] * n_prod
            + [(0.0, 1.0)] * (n_prod * n_inj)
        )

        # Column mass-balance constraints: 1.0 - sum_j f_{j, i} >= 0 for each injector i.
        constraints = []
        for ii in range(n_inj):
            col_indices = [2 * n_prod + pj * n_inj + ii for pj in range(n_prod)]

            def _con(theta: np.ndarray, idxs: List[int] = col_indices) -> float:
                return 1.0 - float(np.sum(theta[idxs]))

            constraints.append({"type": "ineq", "fun": _con})

        # Effective normalized step weights per producer.
        w_eff = w_step[:, None] * valid_mask.astype(np.float64)
        w_sum = np.maximum(np.sum(w_eff, axis=0), 1e-9)

        def _obj(theta: np.ndarray) -> float:
            taus = theta[:n_prod] * 100.0
            q0s = theta[n_prod : 2 * n_prod] * q_scales
            f_mat = theta[2 * n_prod :].reshape(n_prod, n_inj)
            loss = 0.0
            for pj in range(n_prod):
                if not np.any(valid_mask[:, pj]):
                    continue
                e_vec, b_mat = _crmp_bases(dt_vec, i_mat, float(taus[pj]))
                q_hat = q0s[pj] * e_vec + b_mat @ f_mat[pj]
                res = (q_hat - q_mat[:, pj]) / q_scales[pj]
                loss += float(np.sum(w_eff[:, pj] * res * res) / w_sum[pj])
            if l2_f_reg > 0.0:
                loss += float(l2_f_reg * np.sum(f_mat * f_mat))
            return loss

        starts: List[np.ndarray] = []
        if is_point:
            t1 = np.full(n_prod, 1.2, dtype=np.float64)
            q1 = np.array(
                [
                    np.clip(float(q_mat[valid_mask[:, pj], pj][0]) / q_scales[pj], 0.0, 4.0)
                    if np.any(valid_mask[:, pj])
                    else 1.0
                    for pj in range(n_prod)
                ],
                dtype=np.float64,
            )
            f_eq = np.full((n_prod, n_inj), min(0.8 / max(n_prod, 1), 1.0), dtype=np.float64)
            starts.append(np.concatenate([t1, q1, f_eq.ravel()]))
            starts.append(np.concatenate([np.full(n_prod, 0.7), q1, np.clip(init_f, 0.0, 1.0).ravel()]))
        else:
            assert init_tau is not None and init_q0 is not None
            starts.append(
                np.concatenate([
                    np.clip(init_tau / 100.0, tau_lo / 100.0, tau_hi / 100.0),
                    np.clip(init_q0 / q_scales, 0.0, 5.0),
                    np.clip(init_f, 0.0, 1.0).ravel(),
                ])
            )

        best_x = starts[0].copy()
        best_val = float("inf")
        best_success = False
        best_status = -1
        best_msg = ""
        max_it = 120 if is_point else 60
        ftol = 1e-7 if is_point else 1e-6
        for x0 in starts:
            res = minimize(
                _obj,
                x0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": max_it, "ftol": ftol},
            )
            raw_x = np.asarray(res.x, dtype=np.float64)
            cand_taus_norm = np.clip(raw_x[:n_prod], tau_lo / 100.0, tau_hi / 100.0)
            cand_q0_norm = np.clip(raw_x[n_prod : 2 * n_prod], 0.0, 5.0)
            cand_f = np.clip(raw_x[2 * n_prod :].reshape(n_prod, n_inj), 0.0, 1.0)
            for ii in range(n_inj):
                cand_f[:, ii] = _project_capped_simplex(cand_f[:, ii], cap=1.0)
            cand_x = np.concatenate([cand_taus_norm, cand_q0_norm, cand_f.ravel()])
            val = float(_obj(cand_x))
            if np.isfinite(val) and val < best_val:
                best_val = val
                best_x = cand_x
                best_success = bool(res.success)
                best_status = int(res.status)
                best_msg = str(res.message)

        if not best_success:
            warnings.warn(
                f"CRMP coupled SLSQP fit did not report convergence (status={best_status}): {best_msg}",
                UserWarning,
                stacklevel=2,
            )
        if diag is not None:
            diag["crmp_total"] = int(diag.get("crmp_total", 0)) + 1
            diag["crmp_converged"] = int(diag.get("crmp_converged", 0)) + int(best_success)

        taus_out = np.clip(best_x[:n_prod] * 100.0, tau_lo, tau_hi)
        q0_out = np.maximum(best_x[n_prod : 2 * n_prod] * q_scales, 0.0)
        f_out = np.clip(best_x[2 * n_prod :].reshape(n_prod, n_inj), 0.0, 1.0)
        for ii in range(n_inj):
            f_out[:, ii] = _project_capped_simplex(f_out[:, ii], cap=1.0)
        return taus_out, q0_out, f_out

    @staticmethod
    def _fit_koval_all(
        dt_vec: np.ndarray,
        i_mat: np.ndarray,
        q_mat: np.ndarray,
        wc_mat: np.ndarray,
        valid_mask: np.ndarray,
        w_step: np.ndarray,
        f_mat: np.ndarray,
        producers: Sequence[str],
        wc_0: Dict[str, float],
        init_k: Optional[np.ndarray],
        init_vp: Optional[np.ndarray],
        is_point: bool,
        diag: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Fit oil-cut-weighted Koval ``(K, V_p)`` strictly pre-cutoff and anchor ``td_0`` at ``T_cut``."""
        n_prod = len(producers)
        k_lo, k_hi = 1.05, 40.0
        k_out = np.full(n_prod, 2.5, dtype=np.float64)
        vp_out = np.full(n_prod, 1e5, dtype=np.float64)
        td0_out = np.full(n_prod, 0.5, dtype=np.float64)
        use_alloc = np.ones(n_prod, dtype=bool)

        for pj, p_name in enumerate(producers):
            alloc_rate = np.maximum(i_mat @ f_mat[pj], 0.0)
            cum_alloc = np.cumsum(alloc_rate * dt_vec)
            if float(cum_alloc[-1]) > 1.0:
                w_cum = cum_alloc
                use_alloc[pj] = True
            else:
                w_cum = np.cumsum(np.maximum(q_mat[:, pj], 0.0) * dt_vec)
                use_alloc[pj] = False

            ok = valid_mask[:, pj]
            if int(np.sum(ok)) < 4 or float(w_cum[-1]) <= 1.0:
                k_val = 2.5
                vp_val = max(float(w_cum[-1]), 1e4)
                k_out[pj] = k_val
                vp_out[pj] = vp_val
                td0_out[pj] = KovalFractionalFlowModel.koval_invert_td(wc_0[p_name], k_val)
                continue

            w_ok = w_cum[ok]
            wc_ok = np.clip(wc_mat[ok, pj], 0.0, 1.0)
            sw_ok = np.sqrt(np.maximum(w_step[ok], 0.0))
            w_max = max(float(np.max(w_ok)), 10.0)
            log_vp_lo = float(np.log(max(w_max * 0.05, 1.0)))
            log_vp_hi = float(np.log(max(w_max * 20.0, 100.0)))

            # Anchor initial dimensionless time if producer already had water cut > 0.02 at history start.
            wc_start = float(wc_ok[0])

            def _res(params: np.ndarray) -> np.ndarray:
                k_val = float(params[0])
                vp_val = float(np.exp(params[1]))
                td_init = (
                    KovalFractionalFlowModel.koval_invert_td(wc_start, k_val)
                    if wc_start > 0.02
                    else 0.0
                )
                td = td_init + (w_ok - w_ok[0]) / max(vp_val, 1.0) if wc_start > 0.02 else w_ok / max(vp_val, 1.0)
                fw = KovalFractionalFlowModel.koval_fw(td, k_val)
                r_lin = sw_ok * (fw - wc_ok)
                r_oil = sw_ok * 0.5 * (
                    np.log(np.maximum(1.0 - fw, 1e-3)) - np.log(np.maximum(1.0 - wc_ok, 1e-3))
                )
                return np.concatenate([r_lin, r_oil])

            if is_point or init_k is None or init_vp is None:
                p0 = np.array([2.5, float(np.clip(np.log(w_max * 0.6), log_vp_lo, log_vp_hi))], dtype=np.float64)
            else:
                p0 = np.array(
                    [
                        float(np.clip(init_k[pj], k_lo, k_hi)),
                        float(np.clip(np.log(max(init_vp[pj], 1.0)), log_vp_lo, log_vp_hi)),
                    ],
                    dtype=np.float64,
                )
            sol = least_squares(
                _res,
                p0,
                bounds=([k_lo, log_vp_lo], [k_hi, log_vp_hi]),
                loss="soft_l1",
                f_scale=0.05,
                max_nfev=80 if is_point else 45,
            )
            ok_conv = bool(sol.success)
            if not ok_conv:
                warnings.warn(
                    f"Koval least_squares fit for producer {p_name!r} did not report convergence "
                    f"(status={sol.status}): {sol.message}",
                    UserWarning,
                    stacklevel=2,
                )
            if diag is not None:
                diag["koval_total"] = int(diag.get("koval_total", 0)) + 1
                diag["koval_converged"] = int(diag.get("koval_converged", 0)) + int(ok_conv)
            k_val = float(np.clip(sol.x[0], k_lo, k_hi))
            vp_val = float(np.exp(np.clip(sol.x[1], log_vp_lo, log_vp_hi)))
            k_out[pj] = k_val
            vp_out[pj] = vp_val
            td0_out[pj] = KovalFractionalFlowModel.koval_invert_td(wc_0[p_name], k_val)

        return k_out, vp_out, td0_out, use_alloc

    @staticmethod
    def _fit_gentil_wor_all(
        dt_vec: np.ndarray,
        q_mat: np.ndarray,
        wc_mat: np.ndarray,
        valid_mask: np.ndarray,
        w_step: np.ndarray,
        producers: Sequence[str],
        wc_0: Dict[str, float],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fit Gentil (2005) power-law WOR ``log(WOR) = a + beta * log(W)`` anchored at ``T_cut``."""
        n_prod = len(producers)
        alpha_out = np.zeros(n_prod, dtype=np.float64)
        beta_out = np.full(n_prod, 2.0, dtype=np.float64)
        cl0_out = np.ones(n_prod, dtype=np.float64)

        for pj, p_name in enumerate(producers):
            w_cum = np.cumsum(np.maximum(q_mat[:, pj], 0.0) * dt_vec)
            w_0 = max(float(w_cum[-1]), 1.0)
            cl0_out[pj] = w_0

            wc_col = np.clip(wc_mat[:, pj], 0.0, 1.0)
            ok = valid_mask[:, pj] & (wc_col >= 0.02) & (wc_col <= 0.995) & (w_cum > 0.0)
            if int(np.sum(ok)) < 4:
                ok = valid_mask[:, pj] & (w_cum > 0.0)

            beta_val = 2.0
            if int(np.sum(ok)) >= 2:
                x = np.log(np.maximum(w_cum[ok], 1.0))
                wc_clip = np.clip(wc_col[ok], 1e-4, 0.999)
                y = np.log(wc_clip / (1.0 - wc_clip))
                wts = np.maximum(w_step[ok], 0.0)
                w_sum = float(np.sum(wts))
                if w_sum > 1e-12:
                    x_mu = float(np.sum(wts * x) / w_sum)
                    y_mu = float(np.sum(wts * y) / w_sum)
                    dx = x - x_mu
                    denom = float(np.sum(wts * dx * dx))
                    if denom > 1e-10:
                        slope = float(np.sum(wts * dx * (y - y_mu)) / denom)
                        if np.isfinite(slope):
                            beta_val = float(np.clip(slope, 0.5, 6.0))

            wc0_clip = float(np.clip(wc_0[p_name], 1e-4, 0.995))
            wor_0 = wc0_clip / (1.0 - wc0_clip)
            alpha_val = float(wor_0 / (w_0 ** beta_val))
            alpha_out[pj] = alpha_val
            beta_out[pj] = beta_val

        return alpha_out, beta_out, cl0_out

    def simulate_schedule(
        self,
        inj_rates_matrix: np.ndarray,
        dt_steps: np.ndarray,
        include_trajectories: bool = True,
        water_cost_ratio: Optional[float] = None,
        fractional_flow_model: Optional[str] = None,
    ) -> Dict[str, np.ndarray]:
        """Vectorized forward rollout across all bootstrap members and producers."""
        if not self.is_fitted:
            raise RuntimeError("WaterfloodSurrogateEnsemble must be fitted before simulate_schedule().")
        wcr = self.water_cost_ratio if water_cost_ratio is None else float(water_cost_ratio)
        ff_model = self.fractional_flow_model if fractional_flow_model is None else str(fractional_flow_model)
        if ff_model not in {"gentil_wor", "koval"}:
            raise ValueError(
                f"Unsupported fractional_flow_model={ff_model!r}. Expected 'gentil_wor' or 'koval'."
            )
        inj_arr = np.asarray(inj_rates_matrix, dtype=np.float64)
        dt_arr = np.asarray(dt_steps, dtype=np.float64).reshape(-1)
        if inj_arr.ndim != 2 or inj_arr.shape[1] != len(self.injectors):
            raise ValueError(
                f"Expected inj_rates_matrix shape (S, {len(self.injectors)}), got {inj_arr.shape}."
            )
        if inj_arr.shape[0] != dt_arr.shape[0]:
            raise ValueError(
                f"Step count mismatch: inj_rates_matrix has {inj_arr.shape[0]}, dt_steps has {dt_arr.shape[0]}."
            )

        n_boot, n_prod = self._tau.shape
        n_steps = len(dt_arr)
        q_liq = self._q0_mat.copy()
        td = self._td0_mat.copy()
        cum_liq = self._cum_liq0.copy()
        use_gentil = ff_model == "gentil_wor"
        log_alpha = np.log(np.maximum(self._wor_alpha, 1e-300))
        log_wor_lo = float(np.log(1e-6))
        log_wor_hi = float(np.log(1e6))
        cum_oil = np.zeros((n_boot, n_prod), dtype=np.float64)
        cum_wat = np.zeros((n_boot, n_prod), dtype=np.float64)

        oil_traj = np.empty((n_boot, n_steps, n_prod), dtype=np.float64) if include_trajectories else None
        wat_traj = np.empty((n_boot, n_steps, n_prod), dtype=np.float64) if include_trajectories else None

        for s in range(n_steps):
            dt_s = max(float(dt_arr[s]), 0.0)
            i_s = np.maximum(inj_arr[s], 0.0)
            drive = np.einsum("bpi,i->bp", self._f_mat, i_s)
            a = np.exp(-dt_s / np.maximum(self._tau, 1e-6))
            q_liq = np.maximum(q_liq * a + (1.0 - a) * drive, 0.0)
            if use_gentil:
                cum_liq = cum_liq + q_liq * dt_s
                log_wor = np.clip(log_alpha + self._wor_beta * np.log(np.maximum(cum_liq, 1.0)), log_wor_lo, log_wor_hi)
                wor = np.exp(log_wor)
                fw = wor / (1.0 + wor)
                q_oil = q_liq / (1.0 + wor)
                q_wat = q_liq * fw
            else:
                d_w = np.where(self._use_alloc, np.maximum(drive, 0.0) * dt_s, q_liq * dt_s)
                td = td + d_w / np.maximum(self._vp_mat, 1.0)
                fw = _koval_fw_vec(td, self._k_mat)
                q_oil = q_liq * (1.0 - fw)
                q_wat = q_liq * fw
            cum_oil += q_oil * dt_s / 1000.0
            cum_wat += q_wat * dt_s / 1000.0
            if oil_traj is not None and wat_traj is not None:
                oil_traj[:, s, :] = q_oil
                wat_traj[:, s, :] = q_wat

        tot_oil = np.sum(cum_oil, axis=1)
        tot_wat = np.sum(cum_wat, axis=1)
        net_val = tot_oil - wcr * tot_wat
        out: Dict[str, np.ndarray] = {
            "cum_oil_ksm3": tot_oil,
            "cum_wat_ksm3": tot_wat,
            "net_value_ksm3": net_val,
        }
        if oil_traj is not None and wat_traj is not None:
            out["oil_traj"] = oil_traj
            out["wat_traj"] = wat_traj
        return out

    def to_connectivity_df(self) -> pd.DataFrame:
        """Summarize mean and std of CRMP connectivity weights, tau, K, and V_p across members."""
        rows: List[Dict[str, Any]] = []
        for pj, p_name in enumerate(self.producers):
            row: Dict[str, Any] = {
                "producer": p_name,
                "tau_days_mean": float(np.mean(self._tau[:, pj])),
                "tau_days_std": float(np.std(self._tau[:, pj])),
                "K_val_mean": float(np.mean(self._k_mat[:, pj])),
                "K_val_std": float(np.std(self._k_mat[:, pj])),
                "V_p_mean": float(np.mean(self._vp_mat[:, pj])),
                "V_p_std": float(np.std(self._vp_mat[:, pj])),
                "wor_beta_mean": float(np.mean(self._wor_beta[:, pj])),
                "wor_beta_std": float(np.std(self._wor_beta[:, pj])),
                "cum_liq_0_sm3": float(self._cum_liq0[0, pj]),
                "q_liq_0_sm3d": float(self._q0_mat[0, pj]),
                "wc_0_frac": float(self.members[0].wc_0[p_name]),
            }
            for ii, iw in enumerate(self.injectors):
                row[f"f_{iw}_mean"] = float(np.mean(self._f_mat[:, pj, ii]))
                row[f"f_{iw}_std"] = float(np.std(self._f_mat[:, pj, ii]))
            rows.append(row)
        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Risk-Adjusted Waterflood Optimizer
# ---------------------------------------------------------------------------


def optimize_waterflood_allocation(
    obs_panel_df: pd.DataFrame,
    inj_panel_df: pd.DataFrame,
    cutoff: Union[int, float, str, dt.date, pd.Timestamp],
    config: Optional[OptimizationConfig] = None,
    surrogate: Optional[WaterfloodSurrogateEnsemble] = None,
    policy_name: Optional[str] = None,
) -> OptimizationResult:
    """Optimize budget-neutral / staged post-cutoff water injection rates strictly from pre-cutoff history."""
    t0 = time.perf_counter()
    cfg = config if config is not None else OptimizationConfig()

    if surrogate is None:
        surrogate = WaterfloodSurrogateEnsemble().fit(obs_panel_df, inj_panel_df, cutoff=cutoff, config=cfg)
    else:
        if not surrogate.is_fitted:
            raise ValueError("Supplied surrogate ensemble is not fitted.")

    wcr = float(cfg.water_cost_ratio)
    ff_model = str(cfg.fractional_flow_model)
    injectors = surrogate.injectors
    producers = surrogate.producers
    n_inj = len(injectors)
    k_blocks = int(cfg.n_control_blocks)
    step_d = float(cfg.step_days) if cfg.step_days is not None else float(surrogate.step_days)
    n_steps = max(1, int(round(float(cfg.horizon_days) / max(step_d, 1e-6))))
    dt_steps = np.full(n_steps, float(cfg.horizon_days) / float(n_steps), dtype=np.float64)

    lo_vec, hi_vec = _resolve_bounds(injectors, cfg)
    frozen_raw = np.array([surrogate.frozen_inj_rates.get(iw, 0.0) for iw in injectors], dtype=np.float64)
    frozen_clipped = np.clip(frozen_raw, lo_vec, hi_vec)
    cap = float(cfg.total_inj_cap_sm3d) if cfg.total_inj_cap_sm3d is not None else float(np.sum(frozen_clipped))
    equality = bool(cfg.equality_total_inj)
    if float(np.sum(lo_vec)) > cap + 1e-9:
        raise ValueError(
            f"Infeasible optimization budget: sum(inj_min)={float(np.sum(lo_vec)):.3f} > total_inj_cap={cap:.3f}."
        )
    if equality and float(np.sum(hi_vec)) < cap - 1e-9:
        raise ValueError(
            f"Infeasible equality budget: sum(inj_max)={float(np.sum(hi_vec)):.3f} < total_inj_cap={cap:.3f}."
        )
    frozen_proj = _project_box_cap(frozen_clipped, lo_vec, hi_vec, cap, equality=equality)
    base_block_mat = np.tile(frozen_proj[None, :], (k_blocks, 1))

    lam = float(cfg.risk_aversion)
    alpha = float(cfg.cvar_alpha)
    point_only = bool(cfg.point_estimate_only)

    def _risk_score(vals: np.ndarray) -> float:
        target_vals = vals[:1] if point_only else vals
        mean_v = float(np.mean(target_vals))
        if point_only or lam <= 0.0 or len(target_vals) == 1:
            return mean_v
        return (1.0 - lam) * mean_v + lam * _cvar_value(target_vals, alpha)

    def _obj(x_flat: np.ndarray) -> float:
        x_mat = x_flat.reshape(k_blocks, n_inj)
        step_mat = _block_to_step_matrix(x_mat, n_steps)
        out = surrogate.simulate_schedule(
            step_mat,
            dt_steps,
            include_trajectories=False,
            water_cost_ratio=wcr,
            fractional_flow_model=ff_model,
        )
        return -_risk_score(out["net_value_ksm3"])

    # SLSQP box bounds and linear capacity constraints (equality for VRR=1 or inequality for water throttling).
    slsqp_bounds = [(float(lo_vec[i]), float(hi_vec[i])) for _ in range(k_blocks) for i in range(n_inj)]
    if cfg.max_ramp_sm3d is not None:
        r_max = float(cfg.max_ramp_sm3d)
        for i in range(n_inj):
            b_lo = max(float(lo_vec[i]), float(frozen_proj[i]) - r_max)
            b_hi = min(float(hi_vec[i]), float(frozen_proj[i]) + r_max)
            slsqp_bounds[i] = (b_lo, max(b_lo, b_hi))
    constraints: List[Dict[str, Any]] = []
    for k in range(k_blocks):
        s_idx = k * n_inj
        if equality:
            constraints.append(
                {
                    "type": "eq",
                    "fun": lambda x, s=s_idx: float(np.sum(x[s : s + n_inj])) - cap,
                }
            )
        else:
            constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda x, s=s_idx: cap - float(np.sum(x[s : s + n_inj])),
                }
            )
    if cfg.max_ramp_sm3d is not None and k_blocks > 1:
        r_max = float(cfg.max_ramp_sm3d)
        for k in range(1, k_blocks):
            for i in range(n_inj):
                i_cur = k * n_inj + i
                i_prev = (k - 1) * n_inj + i
                constraints.append({"type": "ineq", "fun": lambda x, a=i_cur, b=i_prev: r_max - float(x[a] - x[b])})
                constraints.append({"type": "ineq", "fun": lambda x, a=i_cur, b=i_prev: r_max - float(x[b] - x[a])})

    # Multi-starts: frozen baseline, equal allocation, oil-sensitivity weighted.
    eq_vec = _project_box_cap(np.full(n_inj, cap / max(n_inj, 1), dtype=np.float64), lo_vec, hi_vec, cap, equality=equality)
    eq_mat = np.tile(eq_vec[None, :], (k_blocks, 1))
    if cfg.max_ramp_sm3d is not None:
        eq_mat = _project_schedule(
            eq_mat, lo_vec, hi_vec, cap, cfg.max_ramp_sm3d, equality=equality, anchor_rates=frozen_proj
        )

    # Oil sensitivity wrt each injector around frozen baseline (strictly surrogate-based).
    sens = np.zeros(n_inj, dtype=np.float64)
    base_val = _risk_score(
        surrogate.simulate_schedule(
            _block_to_step_matrix(base_block_mat, n_steps),
            dt_steps,
            include_trajectories=False,
            water_cost_ratio=wcr,
            fractional_flow_model=ff_model,
        )["net_value_ksm3"]
    )
    eps = 1.0
    for i in range(n_inj):
        p_vec = frozen_proj.copy()
        p_vec[i] = min(hi_vec[i], p_vec[i] + eps)
        if p_vec[i] - frozen_proj[i] > 1e-6:
            p_val = _risk_score(
                surrogate.simulate_schedule(
                    np.tile(p_vec[None, :], (n_steps, 1)),
                    dt_steps,
                    include_trajectories=False,
                    water_cost_ratio=wcr,
                    fractional_flow_model=ff_model,
                )["net_value_ksm3"]
            )
            sens[i] = (p_val - base_val) / (p_vec[i] - frozen_proj[i])
    s_pos = np.maximum(sens - np.min(sens), 0.0) + 1e-3
    sens_vec = _project_box_cap(
        lo_vec + (cap - float(np.sum(lo_vec))) * s_pos / float(np.sum(s_pos)),
        lo_vec,
        hi_vec,
        cap,
        equality=equality,
    )
    sens_mat = np.tile(sens_vec[None, :], (k_blocks, 1))
    if cfg.max_ramp_sm3d is not None:
        sens_mat = _project_schedule(
            sens_mat, lo_vec, hi_vec, cap, cfg.max_ramp_sm3d, equality=equality, anchor_rates=frozen_proj
        )

    best_mat = base_block_mat.copy()
    best_score = base_val
    opt_converged_starts = 0
    opt_total_starts = 0
    best_opt_success = True
    best_opt_status = 0
    best_opt_msg = ""

    for x0_mat in (base_block_mat, eq_mat, sens_mat):
        res = minimize(
            _obj,
            x0_mat.ravel(),
            method="SLSQP",
            bounds=slsqp_bounds,
            constraints=constraints,
            options={"maxiter": 100, "ftol": 1e-6},
        )
        opt_total_starts += 1
        if bool(res.success):
            opt_converged_starts += 1
        cand = _project_schedule(
            res.x.reshape(k_blocks, n_inj),
            lo_vec,
            hi_vec,
            cap,
            cfg.max_ramp_sm3d,
            equality=equality,
            anchor_rates=frozen_proj,
        )
        cand_score = _risk_score(
            surrogate.simulate_schedule(
                _block_to_step_matrix(cand, n_steps),
                dt_steps,
                include_trajectories=False,
                water_cost_ratio=wcr,
                fractional_flow_model=ff_model,
            )["net_value_ksm3"]
        )
        if np.isfinite(cand_score) and cand_score > best_score + 1e-9:
            best_score = cand_score
            best_mat = cand.copy()
            best_opt_success = bool(res.success)
            best_opt_status = int(res.status)
            best_opt_msg = str(res.message)

    if opt_converged_starts == 0 or not best_opt_success:
        warnings.warn(
            f"Waterflood SLSQP optimizer did not converge cleanly "
            f"(converged_starts={opt_converged_starts}/{opt_total_starts}, "
            f"best_status={best_opt_status}): {best_opt_msg}",
            UserWarning,
            stacklevel=2,
        )

    # Final hard feasibility assertions.
    for k in range(k_blocks):
        assert np.all(best_mat[k] >= lo_vec - 1e-6), "Lower bound violation in optimal schedule."
        assert np.all(best_mat[k] <= hi_vec + 1e-6), "Upper bound violation in optimal schedule."
        if equality:
            assert abs(float(np.sum(best_mat[k])) - cap) <= 1e-5, (
                f"Equality total injection violation in block {k}: "
                f"sum={float(np.sum(best_mat[k])):.6f} vs cap={cap:.6f}."
            )
        else:
            assert float(np.sum(best_mat[k])) <= cap + 1e-6, "Total injection cap violation in optimal schedule."
    if cfg.max_ramp_sm3d is not None:
        assert np.all(np.abs(best_mat[0] - frozen_proj) <= float(cfg.max_ramp_sm3d) + 1e-6), (
            "Initial block-0 ramp-rate cap violation in optimal schedule."
        )
        for k in range(1, k_blocks):
            assert np.all(np.abs(best_mat[k] - best_mat[k - 1]) <= float(cfg.max_ramp_sm3d) + 1e-6), (
                "Ramp-rate cap violation in optimal schedule."
            )

    base_step_mat = _block_to_step_matrix(base_block_mat, n_steps)
    opt_step_mat = _block_to_step_matrix(best_mat, n_steps)
    base_sim = surrogate.simulate_schedule(
        base_step_mat,
        dt_steps,
        include_trajectories=False,
        water_cost_ratio=wcr,
        fractional_flow_model=ff_model,
    )
    opt_sim = surrogate.simulate_schedule(
        opt_step_mat,
        dt_steps,
        include_trajectories=False,
        water_cost_ratio=wcr,
        fractional_flow_model=ff_model,
    )

    runtime_sec = float(time.perf_counter() - t0)
    b_oil, o_oil = base_sim["cum_oil_ksm3"], opt_sim["cum_oil_ksm3"]
    b_wat, o_wat = base_sim["cum_wat_ksm3"], opt_sim["cum_wat_ksm3"]
    b_net, o_net = base_sim["net_value_ksm3"], opt_sim["net_value_ksm3"]

    surrogate_summary: Dict[str, float] = {
        "total_inj_cap_sm3d": float(cap),
        "baseline_oil_mean_ksm3": float(np.mean(b_oil)),
        "baseline_oil_p90_ksm3": float(np.quantile(b_oil, 0.10)),
        "baseline_oil_cvar10_ksm3": _cvar_value(b_oil, alpha),
        "baseline_oil_p50_ksm3": float(np.quantile(b_oil, 0.50)),
        "baseline_oil_p10_ksm3": float(np.quantile(b_oil, 0.90)),
        "baseline_wat_mean_ksm3": float(np.mean(b_wat)),
        "baseline_net_mean_ksm3": float(np.mean(b_net)),
        "baseline_risk_obj_ksm3": float(_risk_score(b_net)),
        "optimized_oil_mean_ksm3": float(np.mean(o_oil)),
        "optimized_oil_p90_ksm3": float(np.quantile(o_oil, 0.10)),
        "optimized_oil_cvar10_ksm3": _cvar_value(o_oil, alpha),
        "optimized_oil_p50_ksm3": float(np.quantile(o_oil, 0.50)),
        "optimized_oil_p10_ksm3": float(np.quantile(o_oil, 0.90)),
        "optimized_wat_mean_ksm3": float(np.mean(o_wat)),
        "optimized_net_mean_ksm3": float(np.mean(o_net)),
        "optimized_risk_obj_ksm3": float(_risk_score(o_net)),
        "delta_oil_mean_ksm3": float(np.mean(o_oil) - np.mean(b_oil)),
        "delta_oil_pct": float(100.0 * (np.mean(o_oil) - np.mean(b_oil)) / max(float(np.mean(b_oil)), 1e-9)),
        "delta_wat_mean_ksm3": float(np.mean(o_wat) - np.mean(b_wat)),
        "delta_net_mean_ksm3": float(np.mean(o_net) - np.mean(b_net)),
        "crmp_converged_count": float(surrogate.crmp_converged_count),
        "crmp_total_fits": float(surrogate.crmp_total_fits),
        "koval_converged_count": float(surrogate.koval_converged_count),
        "koval_total_fits": float(surrogate.koval_total_fits),
        "opt_converged_starts": float(opt_converged_starts),
        "opt_total_starts": float(opt_total_starts),
        "runtime_sec": runtime_sec,
    }

    # Assemble block-level & step-level schedule DataFrames.
    cut_ts = surrogate._cutoff_ts if surrogate._cutoff_ts is not None else pd.Timestamp("1970-01-01")
    step_end_days = surrogate.cutoff_days + np.cumsum(dt_steps)
    step_dates = [cut_ts + pd.Timedelta(days=float(d - surrogate.cutoff_days)) for d in step_end_days]

    opt_rows: List[Dict[str, Any]] = []
    base_sz = n_steps // k_blocks
    rem = n_steps % k_blocks
    pos = 0
    for k in range(k_blocks):
        sz = base_sz + (1 if k < rem else 0)
        if sz <= 0:
            continue
        d_start = surrogate.cutoff_days if pos == 0 else float(step_end_days[pos - 1])
        d_end = float(step_end_days[pos + sz - 1])
        row: Dict[str, Any] = {
            "block": int(k),
            "days_start": d_start,
            "days_end": d_end,
            "date_start": (cut_ts + pd.Timedelta(days=float(d_start - surrogate.cutoff_days))).strftime("%Y-%m-%d"),
            "date_end": (cut_ts + pd.Timedelta(days=float(d_end - surrogate.cutoff_days))).strftime("%Y-%m-%d"),
        }
        for i, iw in enumerate(injectors):
            row[iw] = float(np.round(best_mat[k, i], 6))
        row["total_inj_sm3d"] = float(np.sum(best_mat[k]))
        opt_rows.append(row)
        pos += sz
    optimal_schedule_df = pd.DataFrame(opt_rows)

    step_data: Dict[str, Any] = {
        "days": step_end_days,
        "date": _as_dt64_ns(step_dates),
    }
    for i, iw in enumerate(injectors):
        step_data[iw] = np.round(opt_step_mat[:, i], 6)
    step_schedule_df = pd.DataFrame(step_data)

    member_outcomes_df = pd.DataFrame(
        {
            "member_id": np.arange(len(b_oil), dtype=int),
            "baseline_cum_oil_ksm3": b_oil,
            "optimized_cum_oil_ksm3": o_oil,
            "baseline_cum_wat_ksm3": b_wat,
            "optimized_cum_wat_ksm3": o_wat,
            "baseline_net_value_ksm3": b_net,
            "optimized_net_value_ksm3": o_net,
        }
    )

    p_name = policy_name or (
        f"CRMP+Koval Opt (lambda={lam:.1f}, c_w={cfg.water_cost_ratio:.2f}, K={k_blocks})"
    )

    return OptimizationResult(
        policy_name=p_name,
        cutoff_date=surrogate.cutoff_date,
        horizon_days=int(cfg.horizon_days),
        n_control_blocks=k_blocks,
        injectors=injectors,
        producers=producers,
        frozen_rates_sm3d={iw: float(frozen_proj[i]) for i, iw in enumerate(injectors)},
        optimal_schedule_df=optimal_schedule_df,
        step_schedule_df=step_schedule_df,
        surrogate_summary=surrogate_summary,
        member_outcomes_df=member_outcomes_df,
        connectivity_df=surrogate.to_connectivity_df(),
    )


def optimize_field_dataset(
    dataset: Any,
    cutoff_date: Optional[str] = None,
    config: Optional[OptimizationConfig] = None,
    output_dir: Optional[Path | str] = None,
) -> OptimizationResult:
    """Run waterflood optimization directly from a loaded ``FieldDataset`` and optionally save artifacts."""
    if not dataset.has_injectors or dataset.inj_panel_df.empty:
        raise ValueError("FieldDataset has no positive injector data; cannot optimize waterflood allocation.")

    if cutoff_date is None:
        u_dates = sorted(pd.Timestamp(d) for d in _as_dt64_ns(dataset.obs_panel_df["date"]).dropna().unique())
        c_idx = int(np.clip(round(0.70 * (len(u_dates) - 1)), 2, len(u_dates) - 1))
        cut_str = u_dates[c_idx].strftime("%Y-%m-%d")
    else:
        cut_str = str(cutoff_date)

    cfg = config if config is not None else OptimizationConfig(step_days=float(dataset.step_days))
    result = optimize_waterflood_allocation(
        dataset.obs_panel_df,
        dataset.inj_panel_df,
        cutoff=cut_str,
        config=cfg,
    )

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        atomic_save_csv(result.optimal_schedule_df, out_path / "optimal_schedule.csv")
        atomic_save_csv(result.connectivity_df, out_path / "connectivity_bootstrap.csv")
        atomic_save_csv(result.member_outcomes_df, out_path / "member_outcomes.csv")
        atomic_write_json(
            {
                "policy_name": result.policy_name,
                "cutoff_date": result.cutoff_date,
                "horizon_days": result.horizon_days,
                "n_control_blocks": result.n_control_blocks,
                "injectors": list(result.injectors),
                "producers": list(result.producers),
                "frozen_rates_sm3d": result.frozen_rates_sm3d,
                **result.surrogate_summary,
            },
            out_path / "optimization_summary.json",
        )
    return result
