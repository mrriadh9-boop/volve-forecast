"""Strictly causal H-day sequence/tabular feature builders, targets, and pre-cutoff scaler."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from volve.config import PRUNING_PRESETS

V1_SEQ_NAMES = [
    "on_hrs",
    "log_oil_rel",
    "wc_rel",
    "wc_ff",
    "pdg_ff",
    "whp_ff",
    "wht_ff",
    "chk_ff",
    "field_wi_30d",
    "log_age_days",
    "shut_in_30d",
    "log_dsr",
    "log_psl",
    "is_active",
    "pdg_miss",
]
V1_BINARY_SEQ_IDX = [13, 14]
V1_STATIC_NAMES = [
    "log_anchor_oil",
    "anchor_wc",
    "gap_norm",
    "shut_in_30d",
    "log_dsr",
    "log_psl",
]
V1_SCALE_STATIC_IDX = [0, 4, 5]

V2_EXTRA_SEQ_NAMES = [
    "delta_whp_7d",
    "delta_choke_7d",
    "choke_vol_14d",
    "dp_choke_ff",
    "cum_wor_log",
    "days_since_peak_log",
    "ratio_to_peak_log",
    "shut_in_90d",
    "restart_transient",
]
V2_EXTRA_STATIC_NAMES = [
    "choke_vol_14d",
    "dp_choke_ff",
    "cum_wor_log",
    "days_since_peak_log",
    "ratio_to_peak_log",
    "shut_in_90d",
    "restart_transient",
]

V1_TAB_COLS = [
    "anchor_oil",
    "anchor_wc",
    "oil_trend_30d",
    "pdg",
    "choke",
    "whp",
    "wht",
    "field_wi_30d",
    "cum_wi_mm3",
    "cum_oil_mm3",
    "age_days",
    "gap_days",
    "shut_in_30d",
    "days_since_restart",
    "prev_shutin_len",
]

V2_EXTRA_TAB_COLS = [
    "delta_whp_7d",
    "delta_choke_7d",
    "choke_vol_14d",
    "dp_choke",
    "cum_wor_log",
    "days_since_peak_log",
    "ratio_to_peak_log",
    "shut_in_90d",
    "restart_transient",
    "wc_trend_30d",
    "oil_std_30d_rel",
    "whp_std_14d",
]

V3_CRM_SEQ_NAMES = [
    "crm_eff_inj",
    "crm_vrr_30d",
    "crm_log_oil_ratio",
    "koval_wc_delta",
]
V3_CRM_STATIC_NAMES = [
    "crm_eff_inj",
    "crm_vrr_30d",
    "crm_log_oil_ratio",
    "koval_wc_delta",
    "koval_wc_resid",
]
V3_CRM_TAB_COLS = [
    "crm_eff_inj",
    "crm_vrr_30d",
    "crm_log_oil_ratio",
    "koval_wc_delta",
    "koval_wc_resid",
]


@dataclass
class HorizonDataset:
    X_seq_raw: np.ndarray
    static_raw: np.ndarray
    X_tab: pd.DataFrame
    meta: pd.DataFrame
    seq_feature_names: List[str]
    binary_seq_indices: List[int]
    static_feature_names: List[str]
    scale_static_indices: List[int]
    horizon_days: int
    feature_set: str
    well_names: List[str]


@dataclass(frozen=True)
class TargetFeatureSlice:
    """Column-index slice mapping full scaled arrays to a single target's pruned feature view."""

    target: str
    pruning_preset: str
    seq_idx: List[int]
    static_idx: List[int]
    seq_names: List[str]
    static_names: List[str]
    tab_cols: List[str]


def build_target_feature_slices(
    seq_names: List[str],
    static_names: List[str],
    n_wells_oh: int,
    tab_cols: List[str],
    pruning_preset: str = "none",
    oil_pruning_preset: Optional[str] = None,
    wc_pruning_preset: Optional[str] = None,
    custom_pruning_spec: Optional[Dict[str, Any]] = None,
) -> Dict[str, TargetFeatureSlice]:
    """Build strictly causal target-specific feature slices preserving leading well one-hot columns."""
    preset_map = {
        "oil": oil_pruning_preset or pruning_preset,
        "wc": wc_pruning_preset or pruning_preset,
    }
    valid_names = sorted(list(PRUNING_PRESETS) + ["cv_derived"])
    for t_name, p_name in preset_map.items():
        if p_name == "cv_derived":
            if (
                custom_pruning_spec is None
                or not isinstance(custom_pruning_spec, dict)
                or t_name not in custom_pruning_spec
            ):
                raise ValueError(
                    f"pruning_preset='cv_derived' for {t_name} requires `custom_pruning_spec` "
                    f"containing key {t_name!r}."
                )
            cfg_t_check = custom_pruning_spec[t_name]
            for key in ("drop_seq", "drop_static", "drop_tab"):
                entries = cfg_t_check.get(key, ())
                if not all(isinstance(x, str) for x in entries):
                    raise TypeError(
                        f"custom_pruning_spec[{t_name!r}][{key!r}] must contain only str feature names, "
                        f"got {list(entries)!r}."
                    )
        elif p_name not in PRUNING_PRESETS:
            raise ValueError(
                f"Unsupported pruning_preset for {t_name}: {p_name!r}. "
                f"Expected one of {valid_names}."
            )
    slices: Dict[str, TargetFeatureSlice] = {}
    for target in ("oil", "wc"):
        p_name = preset_map[target]
        if p_name == "cv_derived":
            cfg_t = custom_pruning_spec[target]  # type: ignore[index]
            drop_seq = set(cfg_t.get("drop_seq", ()))
            drop_static = set(cfg_t.get("drop_static", ()))
            drop_tab = set(cfg_t.get("drop_tab", ()))
        else:
            cfg_t = PRUNING_PRESETS[p_name][target]
            drop_seq = set(cfg_t["drop_seq"])
            drop_static = set(cfg_t["drop_static"])
            drop_tab = set(cfg_t["drop_tab"])

        seq_idx = [i for i, n in enumerate(seq_names) if n not in drop_seq]
        kept_seq_names = [seq_names[i] for i in seq_idx]

        kept_stat_rel = [i for i, n in enumerate(static_names) if n not in drop_static]
        static_idx = list(range(n_wells_oh)) + [n_wells_oh + i for i in kept_stat_rel]
        kept_stat_names = [f"well_oh_{i}" for i in range(n_wells_oh)] + [
            static_names[i] for i in kept_stat_rel
        ]

        kept_tab = [c for c in tab_cols if (c == "well_id") or (c not in drop_tab)]

        assert len(seq_idx) > 0, f"Pruning preset {p_name!r} dropped all seq features for {target}."
        assert len(static_idx) > 0, f"Pruning preset {p_name!r} dropped all static features for {target}."
        assert len(kept_tab) > 0, f"Pruning preset {p_name!r} dropped all tab features for {target}."

        slices[target] = TargetFeatureSlice(
            target=target,
            pruning_preset=p_name,
            seq_idx=seq_idx,
            static_idx=static_idx,
            seq_names=kept_seq_names,
            static_names=kept_stat_names,
            tab_cols=kept_tab,
        )
    return slices


def slice_features_for_target(
    X_seq: np.ndarray,
    static_all: np.ndarray,
    X_tab: pd.DataFrame,
    target_slice: TargetFeatureSlice,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Slice scaled `(X_seq, static_all, X_tab)` strictly post-scaling for a single target."""
    return (
        X_seq[:, :, target_slice.seq_idx],
        static_all[:, target_slice.static_idx],
        X_tab[target_slice.tab_cols],
    )


def _causal_cyclic_arrays(is_act_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal days_since_restart and prev_shutin_len arrays."""
    n = len(is_act_arr)
    dsr = np.zeros(n, dtype=np.float32)
    psl = np.zeros(n, dtype=np.float32)
    cur_active = 0
    cur_shutin = 0
    last_shutin = 0
    for k in range(n):
        if is_act_arr[k] == 1.0:
            if cur_shutin > 0:
                last_shutin = cur_shutin
                cur_shutin = 0
            cur_active += 1
            dsr[k] = float(cur_active)
            psl[k] = float(last_shutin)
        else:
            cur_active = 0
            cur_shutin += 1
            dsr[k] = 0.0
            psl[k] = float(cur_shutin)
    return dsr, psl


def _causal_days_since_peak(series_arr: np.ndarray) -> np.ndarray:
    """Strictly causal day counter since the running maximum was last achieved."""
    n = len(series_arr)
    dsp = np.zeros(n, dtype=np.float32)
    running_max = -np.inf
    peak_idx = 0
    for k in range(n):
        val = series_arr[k]
        if np.isfinite(val) and val >= running_max:
            running_max = val
            peak_idx = k
        dsp[k] = float(max(0, k - peak_idx))
    return dsp


def _resolve_physics_models_for_v3(
    prod_filtered: pd.DataFrame,
    inj_df: Optional[pd.DataFrame],
    crmp_model: Optional[Any],
    koval_model: Optional[Any],
    physics_fit_cutoff: Optional[str],
    horizon_days: int,
    min_on_stream_hrs: float,
    crmp_refine_tau: bool = False,
    koval_throughput_mode: str = "produced_liquid",
    koval_k_ridge: float = 0.0,
) -> Tuple[Any, Any, Dict[str, pd.DataFrame]]:
    """Validate zero-leakage preconditions and compute causal CRMP+Koval daily tables."""
    from volve.physics import CRMPModel, KovalFractionalFlowModel, compute_crmp_features

    if inj_df is None:
        raise ValueError("feature_set='v3_crm_physics' requires `inj_df` from build_per_injector_daily().")
    if crmp_model is None or koval_model is None:
        if physics_fit_cutoff is None:
            raise ValueError(
                "feature_set='v3_crm_physics' requires either pre-fitted `(crmp_model, koval_model)` "
                "or an explicit `physics_fit_cutoff` to prevent full-series leakage."
            )
        crmp_model = CRMPModel(refine_tau=crmp_refine_tau).fit(
            prod_filtered, inj_df, fit_cutoff=physics_fit_cutoff
        )
        koval_model = KovalFractionalFlowModel(
            throughput_mode=koval_throughput_mode,
            k_ridge=koval_k_ridge,
        ).fit(prod_filtered, crmp_model, inj_df, fit_cutoff=physics_fit_cutoff)
    phys_daily = compute_crmp_features(
        prod_filtered,
        inj_df,
        crmp_model,
        koval_model,
        horizon_days=horizon_days,
        min_on_stream_hrs=min_on_stream_hrs,
    )
    return crmp_model, koval_model, phys_daily


def _row_crmp_koval_features_with_pred(
    well: str,
    dt_days: float,
    anchor_oil: float,
    anchor_wc: float,
    eff_inj_we: float,
    vrr_we: float,
    cum_liq_lag: float,
    crmp_model: Any,
    koval_model: Any,
) -> Tuple[float, float, float, float, float, float]:
    """Row-level strictly causal `(crm_eff_inj, crm_vrr_30d, crm_log_oil_ratio, koval_wc_delta, koval_wc_resid, koval_wc_pred)`."""
    anc_o = max(0.0, float(anchor_oil))
    anc_w = float(np.clip(anchor_wc, 0.0, 0.999))
    q_anc_liq = anc_o / max(1.0 - anc_w, 0.02)

    cp = crmp_model.producer_params.get(well)
    kp = koval_model.producer_params.get(well)
    tau_j = float(cp.tau_days) if cp is not None else 90.0
    e = float(np.exp(-max(0.0, dt_days) / max(tau_j, 1e-6)))
    q_liq_p = max(0.0, q_anc_liq * e + (1.0 - e) * eff_inj_we)
    throughput_mode = getattr(koval_model, "throughput_mode", "produced_liquid")
    if throughput_mode == "allocated_injection":
        dW = max(max(0.0, dt_days) * eff_inj_we, 0.0)
    else:
        dW = max(max(0.0, dt_days) * eff_inj_we + tau_j * (q_anc_liq - eff_inj_we) * (1.0 - e), 0.0)

    K_val = float(kp.K_val) if kp is not None else 2.0
    V_p = float(max(kp.V_p, 1.0)) if kp is not None else 1e6
    wc_at_lag = float(koval_model.koval_fw(cum_liq_lag / V_p, K_val))
    td_eq = koval_model.koval_invert_td(anc_w, K_val) if anc_w > 0.005 else (cum_liq_lag / V_p)
    wc_p = float(koval_model.koval_fw(td_eq + dW / V_p, K_val))
    wc_del = float(np.clip(wc_p - anc_w, 0.0, 0.5))
    wc_res = float(np.clip(anc_w - wc_at_lag, -1.0, 1.0))
    q_oil_p = max(0.0, q_liq_p * (1.0 - wc_p))
    log_ratio = float(np.clip(np.log(max(q_oil_p, 1.0) / max(anc_o, 1.0)), -1.5, 1.5))
    return float(eff_inj_we), float(vrr_we), log_ratio, wc_del, wc_res, float(np.clip(wc_p, 0.0, 1.0))


def _row_crmp_koval_features(
    well: str,
    dt_days: float,
    anchor_oil: float,
    anchor_wc: float,
    eff_inj_we: float,
    vrr_we: float,
    cum_liq_lag: float,
    crmp_model: Any,
    koval_model: Any,
) -> Tuple[float, float, float, float, float]:
    """Row-level strictly causal (crm_eff_inj, crm_vrr_30d, crm_log_oil_ratio, koval_wc_delta, koval_wc_resid)."""
    eff, vrr, lr, wcd, wcr, _ = _row_crmp_koval_features_with_pred(
        well, dt_days, anchor_oil, anchor_wc, eff_inj_we, vrr_we, cum_liq_lag, crmp_model, koval_model
    )
    return eff, vrr, lr, wcd, wcr


def build_horizon_dataset(
    prod_all: pd.DataFrame,
    field_wi_df: pd.DataFrame,
    horizon_days: int = 30,
    feature_set: str = "v1_baseline",
    seq_len: int = 30,
    lag_tolerance_days: int = 10,
    min_well_samples: int = 100,
    min_on_stream_hrs: float = 6.0,
    excluded_producers: Tuple[str, ...] = ("15/9-F-5",),
    inj_df: Optional[pd.DataFrame] = None,
    crmp_model: Optional[Any] = None,
    koval_model: Optional[Any] = None,
    physics_fit_cutoff: Optional[str] = None,
    crmp_refine_tau: bool = False,
    koval_throughput_mode: str = "produced_liquid",
    koval_k_ridge: float = 0.0,
    require_surface_sensors: bool = True,
) -> HorizonDataset:
    """Build strictly causal H-day-ahead sequence + tabular dataset across producers.

    Enforces:
      - win_end_date == target_date - horizon_days
      - horizon_days <= (target_date - lag_date).days <= horizon_days + lag_tolerance_days
      - excluded_producers (e.g. 15/9-F-5) are never included
    """
    if feature_set not in {"v1_baseline", "v2_physics", "v3_crm_physics"}:
        raise ValueError(f"Unsupported feature_set: {feature_set}")

    use_v2 = feature_set == "v2_physics"
    use_v3 = feature_set == "v3_crm_physics"
    extra_seq = list(V2_EXTRA_SEQ_NAMES) if use_v2 else (list(V3_CRM_SEQ_NAMES) if use_v3 else [])
    extra_stat = list(V2_EXTRA_STATIC_NAMES) if use_v2 else (list(V3_CRM_STATIC_NAMES) if use_v3 else [])
    extra_tab = list(V2_EXTRA_TAB_COLS) if use_v2 else (list(V3_CRM_TAB_COLS) if use_v3 else [])

    seq_names = list(V1_SEQ_NAMES) + extra_seq
    static_names = list(V1_STATIC_NAMES) + extra_stat
    scale_static_idx = list(V1_SCALE_STATIC_IDX) + (
        list(range(len(V1_STATIC_NAMES), len(static_names))) if extra_stat else []
    )
    tab_cols = list(V1_TAB_COLS) + extra_tab

    x_seq_list: List[np.ndarray] = []
    static_list: List[List[float]] = []
    tab_list: List[List[float]] = []
    meta_list: List[Dict[str, object]] = []

    prod_filtered = prod_all[~prod_all["NPD_WELL_BORE_NAME"].isin(excluded_producers)]
    phys_daily_map: Dict[str, pd.DataFrame] = {}
    if use_v3:
        crmp_model, koval_model, phys_daily_map = _resolve_physics_models_for_v3(
            prod_filtered,
            inj_df,
            crmp_model,
            koval_model,
            physics_fit_cutoff,
            horizon_days,
            min_on_stream_hrs,
            crmp_refine_tau=crmp_refine_tau,
            koval_throughput_mode=koval_throughput_mode,
            koval_k_ridge=koval_k_ridge,
        )

    for name, grp in prod_filtered.groupby("NPD_WELL_BORE_NAME", sort=True):
        active_dates = grp.loc[grp["BORE_OIL_VOL"] > 0, "DATEPRD"]
        if len(active_dates) < min_well_samples:
            continue

        first_oil = active_dates.min()
        idx = pd.date_range(first_oil, grp["DATEPRD"].max(), freq="D")
        g = grp.drop_duplicates("DATEPRD").set_index("DATEPRD").reindex(idx)

        on_hrs = g["ON_STREAM_HRS"].fillna(0.0).clip(0.0, 24.0)
        is_active = ((on_hrs >= min_on_stream_hrs) & (g["BORE_OIL_VOL"] > 0)).astype(float)

        oil_raw = pd.Series(
            np.where(is_active == 1.0, (g["BORE_OIL_VOL"] / np.maximum(on_hrs, 1e-6)) * 24.0, np.nan),
            index=idx,
        )
        wat_pos = g["BORE_WAT_VOL"].fillna(0.0).clip(lower=0.0)
        wat_valid = g["BORE_WAT_VOL"].notna()
        wat_raw = pd.Series(
            np.where((is_active == 1.0) & wat_valid, (wat_pos / np.maximum(on_hrs, 1e-6)) * 24.0, np.nan),
            index=idx,
        )
        wc_raw = wat_raw / (oil_raw + wat_raw)

        pdg_ff = g["AVG_DOWNHOLE_PRESSURE"].where(g["AVG_DOWNHOLE_PRESSURE"] > 0).ffill(limit=7)
        pdg_miss = pdg_ff.isna().astype(float)
        whp_ff = g["AVG_WHP_P"].ffill(limit=7)
        wht_ff = g["AVG_WHT_P"].ffill(limit=7)
        chk_ff = g["AVG_CHOKE_SIZE_P"].ffill(limit=7)
        oil_ff = oil_raw.ffill(limit=14)
        wc_ff = wc_raw.ffill(limit=14)

        oil_7d_act = oil_raw.dropna().rolling(7, min_periods=1).median().reindex(idx)
        wc_7d_act = wc_raw.dropna().rolling(7, min_periods=1).median().reindex(idx)
        oil_30d_act = oil_raw.dropna().rolling(30, min_periods=5).median().reindex(idx)

        cum_oil_mm3 = (g["BORE_OIL_VOL"].fillna(0.0).clip(lower=0.0).cumsum() / 1e6).to_numpy(dtype=np.float64)
        age_days = (idx - first_oil).days.astype(np.float64).to_numpy()
        log_age_days = np.log1p(age_days)
        wi_sub = field_wi_df.reindex(idx)
        wi_30_arr = wi_sub["field_wi_30d"].fillna(0.0).to_numpy(dtype=np.float64)
        cum_wi_arr = wi_sub["cum_wi_mm3"].fillna(0.0).to_numpy(dtype=np.float64)

        is_act_arr = is_active.to_numpy(dtype=np.float64)
        on_hrs_arr = on_hrs.to_numpy(dtype=np.float64)
        oil_raw_arr = oil_raw.to_numpy(dtype=np.float64)
        wc_raw_arr = wc_raw.to_numpy(dtype=np.float64)
        oil_ff_arr = oil_ff.to_numpy(dtype=np.float64)
        wc_ff_arr = wc_ff.to_numpy(dtype=np.float64)
        oil_7d_arr = oil_7d_act.to_numpy(dtype=np.float64)
        wc_7d_arr = wc_7d_act.to_numpy(dtype=np.float64)
        oil_30d_arr = oil_30d_act.to_numpy(dtype=np.float64)
        pdg_arr = pdg_ff.to_numpy(dtype=np.float64)
        pdg_miss_arr = pdg_miss.to_numpy(dtype=np.float64)
        whp_arr = whp_ff.to_numpy(dtype=np.float64)
        wht_arr = wht_ff.to_numpy(dtype=np.float64)
        chk_arr = chk_ff.to_numpy(dtype=np.float64)

        shut_in_30d_arr = (1.0 - is_active).rolling(30, min_periods=1).mean().to_numpy(dtype=np.float32)
        dsr, psl = _causal_cyclic_arrays(is_act_arr)
        log_dsr = np.log1p(dsr)
        log_psl = np.log1p(psl)

        # Strictly causal v2 physics & cyclic features (zero row drops, safe defaults)
        if use_v2:
            delta_whp_7d = (whp_ff - whp_ff.rolling(7, min_periods=1).mean()).fillna(0.0).to_numpy(dtype=np.float64)
            delta_chk_7d = (chk_ff - chk_ff.rolling(7, min_periods=1).mean()).fillna(0.0).to_numpy(dtype=np.float64)
            chk_vol_14d = chk_ff.rolling(14, min_periods=2).std().fillna(0.0).to_numpy(dtype=np.float64)
            if "DP_CHOKE_SIZE" in g.columns:
                dp_choke_arr = g["DP_CHOKE_SIZE"].ffill(limit=7).to_numpy(dtype=np.float64)
            else:
                dp_choke_arr = np.full(len(idx), np.nan, dtype=np.float64)
            cum_wat_mm3 = (wat_pos.cumsum() / 1e6).to_numpy(dtype=np.float64)
            cum_wor_log = np.log1p(cum_wat_mm3 / np.maximum(cum_oil_mm3, 1e-4))
            peak_src = oil_30d_act.ffill().fillna(oil_7d_act.ffill())
            running_peak = peak_src.cummax().clip(lower=1.0).to_numpy(dtype=np.float64)
            days_since_peak_log = np.log1p(_causal_days_since_peak(peak_src.to_numpy(dtype=np.float64)))
            ratio_to_peak_log = np.where(
                np.isfinite(oil_ff_arr) & np.isfinite(running_peak),
                np.clip(np.log(np.clip(oil_ff_arr, 1.0, None) / np.clip(running_peak, 1.0, None)), -4.0, 1.0),
                0.0,
            )
            shut_in_90d_arr = (1.0 - is_active).rolling(90, min_periods=1).mean().to_numpy(dtype=np.float32)
            restart_transient = np.where(
                (psl > 0) & (is_act_arr == 1.0),
                np.exp(-dsr / 14.0),
                0.0,
            ).astype(np.float64)
            wc_30d_arr = wc_raw.dropna().rolling(30, min_periods=5).median().reindex(idx).to_numpy(dtype=np.float64)
            oil_std_30d_arr = oil_raw.dropna().rolling(30, min_periods=5).std().reindex(idx).to_numpy(dtype=np.float64)
            whp_std_14d_arr = whp_ff.rolling(14, min_periods=2).std().fillna(0.0).to_numpy(dtype=np.float64)
        if use_v3:
            pf = phys_daily_map[name].reindex(idx)
            p_eff_inj = pf["crm_eff_inj"].fillna(0.0).to_numpy(dtype=np.float64, copy=True)
            p_vrr = pf["crm_vrr_30d"].fillna(0.0).to_numpy(dtype=np.float64, copy=True)
            p_log_ratio = pf["crm_log_oil_ratio"].fillna(0.0).to_numpy(dtype=np.float64, copy=True)
            p_wc_delta = pf["koval_wc_delta"].fillna(0.0).to_numpy(dtype=np.float64, copy=True)
            p_cum_liq = pf["cum_liq"].fillna(0.0).to_numpy(dtype=np.float64, copy=True)

        w_seq: List[np.ndarray] = []
        w_stat: List[List[float]] = []
        w_tab: List[List[float]] = []
        w_meta: List[Dict[str, object]] = []

        start_pos = horizon_days + seq_len - 1
        for pos in range(start_pos, len(idx)):
            if is_act_arr[pos] != 1.0 or not np.isfinite(wc_raw_arr[pos]):
                continue

            lag_lo = max(0, pos - horizon_days - lag_tolerance_days)
            lag_hi = pos - horizon_days + 1
            recent = oil_7d_arr[lag_lo:lag_hi]
            valid = np.where(np.isfinite(recent))[0]
            if len(valid) == 0:
                continue
            lag_pos = lag_lo + int(valid[-1])

            if require_surface_sensors and not (
                np.isfinite(whp_arr[lag_pos]) and np.isfinite(wht_arr[lag_pos]) and np.isfinite(chk_arr[lag_pos])
            ):
                continue

            anchor_oil = float(oil_7d_arr[lag_pos])
            anchor_wc = float(wc_7d_arr[lag_pos])
            if not (np.isfinite(anchor_oil) and np.isfinite(anchor_wc)):
                continue

            last_oil = float(oil_ff_arr[lag_pos]) if np.isfinite(oil_ff_arr[lag_pos]) else anchor_oil
            last_wc = float(wc_ff_arr[lag_pos]) if np.isfinite(wc_ff_arr[lag_pos]) else anchor_wc

            w_s = pos - horizon_days - (seq_len - 1)
            w_e = pos - horizon_days + 1

            log_oil_rel = np.clip(
                np.log(np.clip(oil_ff_arr[w_s:w_e], 1.0, None) / max(anchor_oil, 1.0)),
                -2.5,
                2.5,
            )
            wc_rel = wc_ff_arr[w_s:w_e] - anchor_wc

            channels = [
                on_hrs_arr[w_s:w_e],
                log_oil_rel,
                wc_rel,
                wc_ff_arr[w_s:w_e],
                pdg_arr[w_s:w_e],
                whp_arr[w_s:w_e],
                wht_arr[w_s:w_e],
                chk_arr[w_s:w_e],
                wi_30_arr[w_s:w_e],
                log_age_days[w_s:w_e],
                shut_in_30d_arr[w_s:w_e],
                log_dsr[w_s:w_e],
                log_psl[w_s:w_e],
                is_act_arr[w_s:w_e],
                pdg_miss_arr[w_s:w_e],
            ]
            if use_v2:
                channels.extend([
                    delta_whp_7d[w_s:w_e],
                    delta_chk_7d[w_s:w_e],
                    chk_vol_14d[w_s:w_e],
                    dp_choke_arr[w_s:w_e],
                    cum_wor_log[w_s:w_e],
                    days_since_peak_log[w_s:w_e],
                    ratio_to_peak_log[w_s:w_e],
                    shut_in_90d_arr[w_s:w_e],
                    restart_transient[w_s:w_e],
                ])
            if use_v3:
                channels.extend([
                    p_eff_inj[w_s:w_e],
                    p_vrr[w_s:w_e],
                    p_log_ratio[w_s:w_e],
                    p_wc_delta[w_s:w_e],
                ])

            seq = np.stack(channels, axis=-1).astype(np.float32)

            o30 = oil_30d_arr[lag_pos]
            trend = float(np.log(max(anchor_oil, 1.0) / max(o30, 1.0))) if np.isfinite(o30) else 0.0
            gap_d = float(pos - lag_pos)
            gap_norm = (gap_d - horizon_days) / max(float(lag_tolerance_days), 1.0)

            stat_row = [
                np.log(max(anchor_oil, 1.0)),
                anchor_wc,
                gap_norm,
                float(shut_in_30d_arr[lag_pos]),
                float(log_dsr[lag_pos]),
                float(log_psl[lag_pos]),
            ]
            tab_row = [
                anchor_oil,
                anchor_wc,
                trend,
                pdg_arr[lag_pos],
                chk_arr[lag_pos],
                whp_arr[lag_pos],
                wht_arr[lag_pos],
                wi_30_arr[lag_pos],
                cum_wi_arr[lag_pos],
                cum_oil_mm3[lag_pos],
                age_days[lag_pos],
                gap_d,
                float(shut_in_30d_arr[lag_pos]),
                float(dsr[lag_pos]),
                float(psl[lag_pos]),
            ]
            if use_v2:
                dp_chk_val = float(dp_choke_arr[lag_pos]) if np.isfinite(dp_choke_arr[lag_pos]) else 0.0
                wc30 = wc_30d_arr[lag_pos]
                wc_trend = float(anchor_wc - wc30) if np.isfinite(wc30) else 0.0
                o_std30 = oil_std_30d_arr[lag_pos]
                o_std_rel = float(o_std30 / max(anchor_oil, 1.0)) if np.isfinite(o_std30) else 0.0

                stat_row.extend([
                    float(chk_vol_14d[lag_pos]),
                    dp_chk_val,
                    float(cum_wor_log[lag_pos]),
                    float(days_since_peak_log[lag_pos]),
                    float(ratio_to_peak_log[lag_pos]),
                    float(shut_in_90d_arr[lag_pos]),
                    float(restart_transient[lag_pos]),
                ])
                tab_row.extend([
                    float(delta_whp_7d[lag_pos]),
                    float(delta_chk_7d[lag_pos]),
                    float(chk_vol_14d[lag_pos]),
                    dp_choke_arr[lag_pos],
                    float(cum_wor_log[lag_pos]),
                    float(days_since_peak_log[lag_pos]),
                    float(ratio_to_peak_log[lag_pos]),
                    float(shut_in_90d_arr[lag_pos]),
                    float(restart_transient[lag_pos]),
                    wc_trend,
                    o_std_rel,
                    float(whp_std_14d_arr[lag_pos]),
                ])
            koval_wc_pred_val: Optional[float] = None
            if use_v3:
                w_end_pos_h = pos - horizon_days
                r_eff, r_vrr, r_lr, r_wcd, r_wcr, r_wcp = _row_crmp_koval_features_with_pred(
                    name,
                    gap_d,
                    anchor_oil,
                    anchor_wc,
                    float(p_eff_inj[w_end_pos_h]),
                    float(p_vrr[w_end_pos_h]),
                    float(p_cum_liq[lag_pos]),
                    crmp_model,
                    koval_model,
                )
                v3_vals = [r_eff, r_vrr, r_lr, r_wcd, r_wcr]
                stat_row.extend(v3_vals)
                tab_row.extend(v3_vals)
                koval_wc_pred_val = r_wcp

            w_seq.append(seq)
            w_stat.append(stat_row)
            w_tab.append(tab_row)
            row_meta = {
                "well": name,
                "target_date": idx[pos],
                "win_end_date": idx[pos - horizon_days],
                "lag_date": idx[lag_pos],
                "oil_actual": float(oil_raw_arr[pos]),
                "wc_actual": float(wc_raw_arr[pos]),
                "anchor_oil": anchor_oil,
                "anchor_wc": anchor_wc,
                "last_oil": last_oil,
                "last_wc": last_wc,
                "shut_in_30d_lag": float(shut_in_30d_arr[lag_pos]),
            }
            if use_v3 and koval_wc_pred_val is not None:
                row_meta["koval_wc_pred"] = float(koval_wc_pred_val)
            w_meta.append(row_meta)

        if len(w_meta) >= min_well_samples:
            x_seq_list.extend(w_seq)
            static_list.extend(w_stat)
            tab_list.extend(w_tab)
            meta_list.extend(w_meta)

    if not meta_list:
        raise ValueError(f"No samples constructed for horizon={horizon_days}d.")

    X_seq_raw = np.stack(x_seq_list, axis=0)
    static_raw = np.asarray(static_list, dtype=np.float32)
    X_tab = pd.DataFrame(tab_list, columns=tab_cols)
    meta = pd.DataFrame(meta_list)

    # Zero-leakage assertions
    expected_win_end = meta["target_date"] - pd.Timedelta(days=horizon_days)
    assert (meta["win_end_date"] == expected_win_end).all(), "LEAK: win_end_date != target_date - H!"
    lag_gaps = (meta["target_date"] - meta["lag_date"]).dt.days
    assert lag_gaps.between(horizon_days, horizon_days + lag_tolerance_days).all(), (
        f"LEAK: lag gap outside [{horizon_days}, {horizon_days + lag_tolerance_days}]!"
    )

    well_names = sorted(meta["well"].unique().tolist())
    well_to_idx = {w: i for i, w in enumerate(well_names)}
    X_tab["well_id"] = meta["well"].map(well_to_idx).astype(int).to_numpy()

    return HorizonDataset(
        X_seq_raw=X_seq_raw,
        static_raw=static_raw,
        X_tab=X_tab,
        meta=meta,
        seq_feature_names=seq_names,
        binary_seq_indices=list(V1_BINARY_SEQ_IDX),
        static_feature_names=static_names,
        scale_static_indices=scale_static_idx,
        horizon_days=horizon_days,
        feature_set=feature_set,
        well_names=well_names,
    )


def build_calendar_stage2_dataset(
    prod_all: pd.DataFrame,
    field_wi_df: pd.DataFrame,
    horizon_days: int = 30,
    feature_set: str = "v1_baseline",
    seq_len: int = 30,
    lag_tolerance_days: int = 10,
    min_well_samples: int = 100,
    min_on_stream_hrs: float = 6.0,
    excluded_producers: Tuple[str, ...] = ("15/9-F-5",),
    inj_df: Optional[pd.DataFrame] = None,
    crmp_model: Optional[Any] = None,
    koval_model: Optional[Any] = None,
    physics_fit_cutoff: Optional[str] = None,
    crmp_refine_tau: bool = False,
    koval_throughput_mode: str = "produced_liquid",
    koval_k_ridge: float = 0.0,
) -> HorizonDataset:
    """Build strictly causal Stage-2 feature dataset across ALL calendar days (including shut-ins).

    Matches `build_horizon_dataset` bit-for-bit on active days with `lag_gap <= horizon_days + lag_tolerance_days`
    and uses strictly causal forward-filled anchor fallbacks when `t - H` falls inside an extended shut-in,
    so Stage-2 inference never peeks at `is_active_target`.
    """
    if feature_set not in {"v1_baseline", "v2_physics", "v3_crm_physics"}:
        raise ValueError(f"Unsupported feature_set: {feature_set}")

    use_v2 = feature_set == "v2_physics"
    use_v3 = feature_set == "v3_crm_physics"
    extra_seq = list(V2_EXTRA_SEQ_NAMES) if use_v2 else (list(V3_CRM_SEQ_NAMES) if use_v3 else [])
    extra_stat = list(V2_EXTRA_STATIC_NAMES) if use_v2 else (list(V3_CRM_STATIC_NAMES) if use_v3 else [])
    extra_tab = list(V2_EXTRA_TAB_COLS) if use_v2 else (list(V3_CRM_TAB_COLS) if use_v3 else [])

    seq_names = list(V1_SEQ_NAMES) + extra_seq
    static_names = list(V1_STATIC_NAMES) + extra_stat
    scale_static_idx = list(V1_SCALE_STATIC_IDX) + (
        list(range(len(V1_STATIC_NAMES), len(static_names))) if extra_stat else []
    )
    tab_cols = list(V1_TAB_COLS) + extra_tab

    x_seq_list: List[np.ndarray] = []
    static_list: List[List[float]] = []
    tab_list: List[List[float]] = []
    meta_list: List[Dict[str, object]] = []

    prod_filtered = prod_all[~prod_all["NPD_WELL_BORE_NAME"].isin(excluded_producers)]
    phys_daily_map: Dict[str, pd.DataFrame] = {}
    if use_v3:
        crmp_model, koval_model, phys_daily_map = _resolve_physics_models_for_v3(
            prod_filtered,
            inj_df,
            crmp_model,
            koval_model,
            physics_fit_cutoff,
            horizon_days,
            min_on_stream_hrs,
            crmp_refine_tau=crmp_refine_tau,
            koval_throughput_mode=koval_throughput_mode,
            koval_k_ridge=koval_k_ridge,
        )

    for name, grp in prod_filtered.groupby("NPD_WELL_BORE_NAME", sort=True):
        active_dates = grp.loc[grp["BORE_OIL_VOL"] > 0, "DATEPRD"]
        if len(active_dates) < min_well_samples:
            continue

        first_oil = active_dates.min()
        idx = pd.date_range(first_oil, grp["DATEPRD"].max(), freq="D")
        g = grp.drop_duplicates("DATEPRD").set_index("DATEPRD").reindex(idx)

        on_hrs = g["ON_STREAM_HRS"].fillna(0.0).clip(0.0, 24.0)
        booked_oil = g["BORE_OIL_VOL"].fillna(0.0).clip(lower=0.0)
        is_active = ((on_hrs >= min_on_stream_hrs) & (booked_oil > 0)).astype(float)

        oil_raw = pd.Series(
            np.where(is_active == 1.0, (booked_oil / np.maximum(on_hrs, 1e-6)) * 24.0, np.nan),
            index=idx,
        )
        wat_pos = g["BORE_WAT_VOL"].fillna(0.0).clip(lower=0.0)
        wat_valid = g["BORE_WAT_VOL"].notna()
        wat_raw = pd.Series(
            np.where((is_active == 1.0) & wat_valid, (wat_pos / np.maximum(on_hrs, 1e-6)) * 24.0, np.nan),
            index=idx,
        )
        wc_raw = wat_raw / (oil_raw + wat_raw)

        pdg_ff = g["AVG_DOWNHOLE_PRESSURE"].where(g["AVG_DOWNHOLE_PRESSURE"] > 0).ffill(limit=7)
        pdg_miss = pdg_ff.isna().astype(float)
        whp_ff = g["AVG_WHP_P"].ffill(limit=7)
        wht_ff = g["AVG_WHT_P"].ffill(limit=7)
        chk_ff = g["AVG_CHOKE_SIZE_P"].ffill(limit=7)
        whp_ff_inf = g["AVG_WHP_P"].ffill()
        wht_ff_inf = g["AVG_WHT_P"].ffill()
        chk_ff_inf = g["AVG_CHOKE_SIZE_P"].ffill()
        oil_ff = oil_raw.ffill(limit=14)
        wc_ff = wc_raw.ffill(limit=14)
        oil_ff_inf = oil_raw.ffill()
        wc_ff_inf = wc_raw.ffill()

        oil_7d_act = oil_raw.dropna().rolling(7, min_periods=1).median().reindex(idx)
        wc_7d_act = wc_raw.dropna().rolling(7, min_periods=1).median().reindex(idx)
        oil_30d_act = oil_raw.dropna().rolling(30, min_periods=5).median().reindex(idx)

        cum_oil_mm3 = (booked_oil.cumsum() / 1e6).to_numpy(dtype=np.float64)
        age_days = (idx - first_oil).days.astype(np.float64).to_numpy()
        log_age_days = np.log1p(age_days)
        wi_sub = field_wi_df.reindex(idx)
        wi_30_arr = wi_sub["field_wi_30d"].fillna(0.0).to_numpy(dtype=np.float64)
        cum_wi_arr = wi_sub["cum_wi_mm3"].fillna(0.0).to_numpy(dtype=np.float64)

        is_act_arr = is_active.to_numpy(dtype=np.float64)
        on_hrs_arr = on_hrs.to_numpy(dtype=np.float64)
        booked_oil_arr = booked_oil.to_numpy(dtype=np.float64)
        oil_raw_arr = oil_raw.to_numpy(dtype=np.float64)
        wc_raw_arr = wc_raw.to_numpy(dtype=np.float64)
        oil_ff_arr = oil_ff.to_numpy(dtype=np.float64)
        wc_ff_arr = wc_ff.to_numpy(dtype=np.float64)
        oil_ff_inf_arr = oil_ff_inf.to_numpy(dtype=np.float64)
        wc_ff_inf_arr = wc_ff_inf.to_numpy(dtype=np.float64)
        oil_7d_arr = oil_7d_act.to_numpy(dtype=np.float64)
        wc_7d_arr = wc_7d_act.to_numpy(dtype=np.float64)
        oil_30d_arr = oil_30d_act.to_numpy(dtype=np.float64)
        pdg_arr = pdg_ff.to_numpy(dtype=np.float64)
        pdg_miss_arr = pdg_miss.to_numpy(dtype=np.float64)
        whp_arr = whp_ff.to_numpy(dtype=np.float64)
        wht_arr = wht_ff.to_numpy(dtype=np.float64)
        chk_arr = chk_ff.to_numpy(dtype=np.float64)
        whp_inf_arr = whp_ff_inf.to_numpy(dtype=np.float64)
        wht_inf_arr = wht_ff_inf.to_numpy(dtype=np.float64)
        chk_inf_arr = chk_ff_inf.to_numpy(dtype=np.float64)

        shut_in_30d_arr = (1.0 - is_active).rolling(30, min_periods=1).mean().to_numpy(dtype=np.float32)
        dsr, psl = _causal_cyclic_arrays(is_act_arr)
        log_dsr = np.log1p(dsr)
        log_psl = np.log1p(psl)

        if use_v2:
            delta_whp_7d = (whp_ff - whp_ff.rolling(7, min_periods=1).mean()).fillna(0.0).to_numpy(dtype=np.float64)
            delta_chk_7d = (chk_ff - chk_ff.rolling(7, min_periods=1).mean()).fillna(0.0).to_numpy(dtype=np.float64)
            chk_vol_14d = chk_ff.rolling(14, min_periods=2).std().fillna(0.0).to_numpy(dtype=np.float64)
            if "DP_CHOKE_SIZE" in g.columns:
                dp_choke_arr = g["DP_CHOKE_SIZE"].ffill(limit=7).to_numpy(dtype=np.float64)
            else:
                dp_choke_arr = np.full(len(idx), np.nan, dtype=np.float64)
            cum_wat_mm3 = (wat_pos.cumsum() / 1e6).to_numpy(dtype=np.float64)
            cum_wor_log = np.log1p(cum_wat_mm3 / np.maximum(cum_oil_mm3, 1e-4))
            peak_src = oil_30d_act.ffill().fillna(oil_7d_act.ffill())
            running_peak = peak_src.cummax().clip(lower=1.0).to_numpy(dtype=np.float64)
            days_since_peak_log = np.log1p(_causal_days_since_peak(peak_src.to_numpy(dtype=np.float64)))
            ratio_to_peak_log = np.where(
                np.isfinite(oil_ff_arr) & np.isfinite(running_peak),
                np.clip(np.log(np.clip(oil_ff_arr, 1.0, None) / np.clip(running_peak, 1.0, None)), -4.0, 1.0),
                0.0,
            )
            shut_in_90d_arr = (1.0 - is_active).rolling(90, min_periods=1).mean().to_numpy(dtype=np.float32)
            restart_transient = np.where(
                (psl > 0) & (is_act_arr == 1.0),
                np.exp(-dsr / 14.0),
                0.0,
            ).astype(np.float64)
            wc_30d_arr = wc_raw.dropna().rolling(30, min_periods=5).median().reindex(idx).to_numpy(dtype=np.float64)
            oil_std_30d_arr = oil_raw.dropna().rolling(30, min_periods=5).std().reindex(idx).to_numpy(dtype=np.float64)
            whp_std_14d_arr = whp_ff.rolling(14, min_periods=2).std().fillna(0.0).to_numpy(dtype=np.float64)
        if use_v3:
            pf = phys_daily_map[name].reindex(idx)
            p_eff_inj = pf["crm_eff_inj"].fillna(0.0).to_numpy(dtype=np.float64, copy=True)
            p_vrr = pf["crm_vrr_30d"].fillna(0.0).to_numpy(dtype=np.float64, copy=True)
            p_log_ratio = pf["crm_log_oil_ratio"].fillna(0.0).to_numpy(dtype=np.float64, copy=True)
            p_wc_delta = pf["koval_wc_delta"].fillna(0.0).to_numpy(dtype=np.float64, copy=True)
            p_cum_liq = pf["cum_liq"].fillna(0.0).to_numpy(dtype=np.float64, copy=True)

        w_seq: List[np.ndarray] = []
        w_stat: List[List[float]] = []
        w_tab: List[List[float]] = []
        w_meta: List[Dict[str, object]] = []

        start_pos = horizon_days + seq_len - 1
        for pos in range(start_pos, len(idx)):
            w_end_pos = pos - horizon_days
            lag_lo = max(0, w_end_pos - lag_tolerance_days)
            lag_hi = w_end_pos + 1
            recent = oil_7d_arr[lag_lo:lag_hi]
            valid = np.where(np.isfinite(recent))[0]

            used_fallback = False
            lag_pos: Optional[int] = None
            if len(valid) > 0:
                cand_pos = lag_lo + int(valid[-1])
                if (
                    np.isfinite(whp_arr[cand_pos])
                    and np.isfinite(wht_arr[cand_pos])
                    and np.isfinite(chk_arr[cand_pos])
                    and np.isfinite(oil_7d_arr[cand_pos])
                    and np.isfinite(wc_7d_arr[cand_pos])
                ):
                    lag_pos = cand_pos

            if lag_pos is None:
                used_fallback = True
                all_valid = np.where(np.isfinite(oil_7d_arr[:lag_hi]) & np.isfinite(wc_7d_arr[:lag_hi]))[0]
                if len(all_valid) == 0:
                    continue
                lag_pos = int(all_valid[-1])

            anchor_oil = float(oil_7d_arr[lag_pos])
            anchor_wc = float(wc_7d_arr[lag_pos])
            last_oil_src = oil_ff_arr[lag_pos] if not used_fallback else oil_ff_inf_arr[lag_pos]
            last_wc_src = wc_ff_arr[lag_pos] if not used_fallback else wc_ff_inf_arr[lag_pos]
            last_oil = float(last_oil_src) if np.isfinite(last_oil_src) else anchor_oil
            last_wc = float(last_wc_src) if np.isfinite(last_wc_src) else anchor_wc

            w_s = w_end_pos - (seq_len - 1)
            w_e = w_end_pos + 1

            log_oil_rel = np.clip(
                np.log(np.clip(oil_ff_arr[w_s:w_e], 1.0, None) / max(anchor_oil, 1.0)),
                -2.5,
                2.5,
            )
            wc_rel = wc_ff_arr[w_s:w_e] - anchor_wc

            channels = [
                on_hrs_arr[w_s:w_e],
                log_oil_rel,
                wc_rel,
                wc_ff_arr[w_s:w_e],
                pdg_arr[w_s:w_e],
                whp_arr[w_s:w_e],
                wht_arr[w_s:w_e],
                chk_arr[w_s:w_e],
                wi_30_arr[w_s:w_e],
                log_age_days[w_s:w_e],
                shut_in_30d_arr[w_s:w_e],
                log_dsr[w_s:w_e],
                log_psl[w_s:w_e],
                is_act_arr[w_s:w_e],
                pdg_miss_arr[w_s:w_e],
            ]
            if use_v2:
                channels.extend([
                    delta_whp_7d[w_s:w_e],
                    delta_chk_7d[w_s:w_e],
                    chk_vol_14d[w_s:w_e],
                    dp_choke_arr[w_s:w_e],
                    cum_wor_log[w_s:w_e],
                    days_since_peak_log[w_s:w_e],
                    ratio_to_peak_log[w_s:w_e],
                    shut_in_90d_arr[w_s:w_e],
                    restart_transient[w_s:w_e],
                ])
            if use_v3:
                channels.extend([
                    p_eff_inj[w_s:w_e],
                    p_vrr[w_s:w_e],
                    p_log_ratio[w_s:w_e],
                    p_wc_delta[w_s:w_e],
                ])

            seq = np.stack(channels, axis=-1).astype(np.float32)

            o30 = oil_30d_arr[lag_pos]
            trend = float(np.log(max(anchor_oil, 1.0) / max(o30, 1.0))) if np.isfinite(o30) else 0.0
            gap_d = float(pos - lag_pos)
            gap_norm = (gap_d - horizon_days) / max(float(lag_tolerance_days), 1.0)
            if used_fallback:
                gap_norm = min(gap_norm, 1.5)

            whp_t = whp_arr[lag_pos] if not used_fallback else (whp_inf_arr[lag_pos] if np.isfinite(whp_inf_arr[lag_pos]) else 0.0)
            wht_t = wht_arr[lag_pos] if not used_fallback else (wht_inf_arr[lag_pos] if np.isfinite(wht_inf_arr[lag_pos]) else 0.0)
            chk_t = chk_arr[lag_pos] if not used_fallback else (chk_inf_arr[lag_pos] if np.isfinite(chk_inf_arr[lag_pos]) else 0.0)

            stat_row = [
                np.log(max(anchor_oil, 1.0)),
                anchor_wc,
                gap_norm,
                float(shut_in_30d_arr[lag_pos]),
                float(log_dsr[lag_pos]),
                float(log_psl[lag_pos]),
            ]
            tab_row = [
                anchor_oil,
                anchor_wc,
                trend,
                pdg_arr[lag_pos],
                chk_t,
                whp_t,
                wht_t,
                wi_30_arr[lag_pos],
                cum_wi_arr[lag_pos],
                cum_oil_mm3[lag_pos],
                age_days[lag_pos],
                gap_d,
                float(shut_in_30d_arr[lag_pos]),
                float(dsr[lag_pos]),
                float(psl[lag_pos]),
            ]
            if use_v2:
                dp_chk_val = float(dp_choke_arr[lag_pos]) if np.isfinite(dp_choke_arr[lag_pos]) else 0.0
                wc30 = wc_30d_arr[lag_pos]
                wc_trend = float(anchor_wc - wc30) if np.isfinite(wc30) else 0.0
                o_std30 = oil_std_30d_arr[lag_pos]
                o_std_rel = float(o_std30 / max(anchor_oil, 1.0)) if np.isfinite(o_std30) else 0.0

                stat_row.extend([
                    float(chk_vol_14d[lag_pos]),
                    dp_chk_val,
                    float(cum_wor_log[lag_pos]),
                    float(days_since_peak_log[lag_pos]),
                    float(ratio_to_peak_log[lag_pos]),
                    float(shut_in_90d_arr[lag_pos]),
                    float(restart_transient[lag_pos]),
                ])
                tab_row.extend([
                    float(delta_whp_7d[lag_pos]),
                    float(delta_chk_7d[lag_pos]),
                    float(chk_vol_14d[lag_pos]),
                    dp_choke_arr[lag_pos],
                    float(cum_wor_log[lag_pos]),
                    float(days_since_peak_log[lag_pos]),
                    float(ratio_to_peak_log[lag_pos]),
                    float(shut_in_90d_arr[lag_pos]),
                    float(restart_transient[lag_pos]),
                    wc_trend,
                    o_std_rel,
                    float(whp_std_14d_arr[lag_pos]),
                ])
            koval_wc_pred_val_s2: Optional[float] = None
            if use_v3:
                w_end_pos_h = pos - horizon_days
                r_eff, r_vrr, r_lr, r_wcd, r_wcr, r_wcp = _row_crmp_koval_features_with_pred(
                    name,
                    gap_d,
                    anchor_oil,
                    anchor_wc,
                    float(p_eff_inj[w_end_pos_h]),
                    float(p_vrr[w_end_pos_h]),
                    float(p_cum_liq[lag_pos]),
                    crmp_model,
                    koval_model,
                )
                v3_vals = [r_eff, r_vrr, r_lr, r_wcd, r_wcr]
                stat_row.extend(v3_vals)
                tab_row.extend(v3_vals)
                koval_wc_pred_val_s2 = r_wcp

            w_seq.append(seq)
            w_stat.append(stat_row)
            w_tab.append(tab_row)
            row_meta_s2 = {
                "well": name,
                "target_date": idx[pos],
                "win_end_date": idx[w_end_pos],
                "lag_date": idx[lag_pos],
                "oil_actual": float(oil_raw_arr[pos]),
                "wc_actual": float(wc_raw_arr[pos]),
                "anchor_oil": anchor_oil,
                "anchor_wc": anchor_wc,
                "last_oil": last_oil,
                "last_wc": last_wc,
                "shut_in_30d_lag": float(shut_in_30d_arr[lag_pos]),
                "is_active_target": int(is_act_arr[pos]),
                "booked_oil_actual": float(booked_oil_arr[pos]),
                "on_stream_hrs": float(on_hrs_arr[pos]),
                "used_anchor_fallback": bool(used_fallback),
            }
            if use_v3 and koval_wc_pred_val_s2 is not None:
                row_meta_s2["koval_wc_pred"] = float(koval_wc_pred_val_s2)
            w_meta.append(row_meta_s2)

        if len(w_meta) >= min_well_samples:
            x_seq_list.extend(w_seq)
            static_list.extend(w_stat)
            tab_list.extend(w_tab)
            meta_list.extend(w_meta)

    if not meta_list:
        raise ValueError(f"No calendar Stage-2 samples constructed for horizon={horizon_days}d.")

    X_seq_raw = np.stack(x_seq_list, axis=0)
    static_raw = np.asarray(static_list, dtype=np.float32)
    X_tab = pd.DataFrame(tab_list, columns=tab_cols)
    meta = pd.DataFrame(meta_list)

    expected_win_end = meta["target_date"] - pd.Timedelta(days=horizon_days)
    assert (meta["win_end_date"] == expected_win_end).all(), "LEAK: win_end_date != target_date - H!"
    assert (meta["lag_date"] <= meta["win_end_date"]).all(), "LEAK: lag_date > win_end_date!"
    assert not meta["well"].isin(excluded_producers).any(), "LEAK: excluded producer in calendar Stage-2!"

    well_names = sorted(meta["well"].unique().tolist())
    well_to_idx = {w: i for i, w in enumerate(well_names)}
    X_tab["well_id"] = meta["well"].map(well_to_idx).astype(int).to_numpy()

    return HorizonDataset(
        X_seq_raw=X_seq_raw,
        static_raw=static_raw,
        X_tab=X_tab,
        meta=meta,
        seq_feature_names=seq_names,
        binary_seq_indices=list(V1_BINARY_SEQ_IDX),
        static_feature_names=static_names,
        scale_static_indices=scale_static_idx,
        horizon_days=horizon_days,
        feature_set=feature_set,
        well_names=well_names,
    )


def _resolve_wc_bound(wc_target_mode: str, wc_residual_bound: Optional[float]) -> Optional[float]:
    """Validate and resolve symmetric water-cut residual bound (default 0.15 for koval_residual_bounded)."""
    if wc_residual_bound is not None:
        bound = float(wc_residual_bound)
        if not np.isfinite(bound) or bound <= 0.0:
            raise ValueError(f"wc_residual_bound must be a finite positive number, got {wc_residual_bound!r}.")
        return bound
    if wc_target_mode == "koval_residual_bounded":
        return 0.15
    return None


def _resolve_wc_base(meta: pd.DataFrame, target_mode: str, wc_target_mode: str) -> np.ndarray:
    """Resolve base water-cut array for target/inverse computation."""
    wc_col = "anchor_wc" if target_mode in {"median_log", "median_log1p"} else "last_wc"
    fallback = meta[wc_col].to_numpy(dtype=np.float64)
    if wc_target_mode == "anchor_delta":
        return fallback
    if wc_target_mode in {"koval_residual", "koval_residual_bounded"}:
        if "koval_wc_pred" not in meta.columns:
            return fallback
        kp = meta["koval_wc_pred"].to_numpy(dtype=np.float64)
        return np.where(np.isfinite(kp), kp, fallback)
    raise ValueError(f"Unsupported wc_target_mode: {wc_target_mode}")


def make_targets(
    meta: pd.DataFrame,
    target_mode: str = "median_log",
    wc_target_mode: str = "anchor_delta",
    wc_residual_bound: Optional[float] = None,
) -> np.ndarray:
    """Compute clipped delta targets (oil, water cut) relative to anchor, last value, or Koval prediction."""
    oil_act = meta["oil_actual"].to_numpy(dtype=np.float64)
    wc_act = meta["wc_actual"].to_numpy(dtype=np.float64)

    if target_mode == "median_log":
        base_oil = meta["anchor_oil"].to_numpy(dtype=np.float64)
        y_oil = np.log(np.clip(oil_act, 1.0, None) / np.clip(base_oil, 1.0, None))
    elif target_mode == "median_log1p":
        base_oil = meta["anchor_oil"].to_numpy(dtype=np.float64)
        y_oil = np.log1p(np.clip(oil_act, 0.0, None)) - np.log1p(np.clip(base_oil, 0.0, None))
    elif target_mode == "last_log1p":
        base_oil = meta["last_oil"].to_numpy(dtype=np.float64)
        y_oil = np.log1p(np.clip(oil_act, 0.0, None)) - np.log1p(np.clip(base_oil, 0.0, None))
    else:
        raise ValueError(f"Unsupported target_mode: {target_mode}")

    base_wc = _resolve_wc_base(meta, target_mode=target_mode, wc_target_mode=wc_target_mode)
    wc_bound = _resolve_wc_bound(wc_target_mode, wc_residual_bound)
    wc_clip = wc_bound if wc_bound is not None else 0.5
    y_oil = np.clip(y_oil, -1.5, 1.5).astype(np.float32)
    y_wc = np.clip(wc_act - base_wc, -wc_clip, wc_clip).astype(np.float32)
    return np.stack([y_oil, y_wc], axis=1)


def invert_predictions(
    pred_raw: np.ndarray,
    meta: pd.DataFrame,
    target_mode: str = "median_log",
    wc_target_mode: str = "anchor_delta",
    wc_residual_bound: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Invert predicted deltas back to oil (Sm3/24h) and water cut ([0, 1]).

    Supports both point arrays `(N, 2)` and quantile arrays `(N, 2, Q)`.
    """
    arr = np.asarray(pred_raw, dtype=np.float64)
    if arr.ndim == 2:
        d_oil = np.clip(arr[:, 0], -1.5, 1.5)
        d_wc = arr[:, 1]
        expand = False
    elif arr.ndim == 3:
        d_oil = np.clip(arr[:, 0, :], -1.5, 1.5)
        d_wc = arr[:, 1, :]
        expand = True
    else:
        raise ValueError(f"Expected 2D or 3D predictions, got shape {arr.shape}")

    if target_mode == "median_log":
        base_oil = meta["anchor_oil"].to_numpy(dtype=np.float64)
        if expand:
            base_oil = base_oil[:, None]
        oil_pred = np.clip(base_oil * np.exp(d_oil), 0.0, None)
    elif target_mode in {"median_log1p", "last_log1p"}:
        oil_col = "anchor_oil" if target_mode == "median_log1p" else "last_oil"
        base_oil = meta[oil_col].to_numpy(dtype=np.float64)
        if expand:
            base_oil = base_oil[:, None]
        oil_pred = np.clip(np.expm1(np.clip(np.log1p(np.clip(base_oil, 0.0, None)) + d_oil, 0.0, 15.0)), 0.0, None)
    else:
        raise ValueError(f"Unsupported target_mode: {target_mode}")

    base_wc = _resolve_wc_base(meta, target_mode=target_mode, wc_target_mode=wc_target_mode)
    wc_bound = _resolve_wc_bound(wc_target_mode, wc_residual_bound)
    if wc_bound is not None:
        d_wc = np.clip(d_wc, -wc_bound, wc_bound)
    if expand:
        base_wc = base_wc[:, None]
    wc_pred = np.clip(base_wc + d_wc, 0.0, 1.0)
    return oil_pred, wc_pred


@dataclass
class PreCutoffScaler:
    """Scaler, well vocabulary, sample weights, and regime classifier fit strictly pre-cutoff."""

    cont_seq_idx: List[int] = field(default_factory=list)
    scale_static_idx: List[int] = field(default_factory=list)
    seq_mean: Optional[np.ndarray] = None
    seq_std: Optional[np.ndarray] = None
    static_mean: Optional[np.ndarray] = None
    static_std: Optional[np.ndarray] = None
    well_names: List[str] = field(default_factory=list)
    well_to_idx: Dict[str, int] = field(default_factory=dict)
    well_weight_map: Dict[str, float] = field(default_factory=dict)
    well_regime: Dict[str, str] = field(default_factory=dict)
    fit_max_date: str = ""
    regime_max_date: str = ""

    def fit(
        self,
        dataset: HorizonDataset,
        fit_mask: np.ndarray,
        regime_mask: Optional[np.ndarray] = None,
        cutoff_date: Optional[str] = None,
        shutin_threshold: float = 0.15,
    ) -> "PreCutoffScaler":
        fit_mask = np.asarray(fit_mask, dtype=bool)
        if regime_mask is None:
            regime_mask = fit_mask
        else:
            regime_mask = np.asarray(regime_mask, dtype=bool)

        if fit_mask.sum() == 0:
            raise ValueError("fit_mask selects zero samples.")

        fit_max = dataset.meta.loc[fit_mask, "target_date"].max()
        reg_max = dataset.meta.loc[regime_mask, "target_date"].max()
        if cutoff_date is not None:
            cutoff_ts = pd.Timestamp(cutoff_date)
            assert fit_max < cutoff_ts, f"Scaler leakage: fit_max={fit_max} >= cutoff={cutoff_ts}"
            assert reg_max < cutoff_ts, f"Regime leakage: reg_max={reg_max} >= cutoff={cutoff_ts}"

        self.fit_max_date = fit_max.strftime("%Y-%m-%d")
        self.regime_max_date = reg_max.strftime("%Y-%m-%d")

        n_seq = dataset.X_seq_raw.shape[2]
        bin_set = set(dataset.binary_seq_indices)
        self.cont_seq_idx = [i for i in range(n_seq) if i not in bin_set]
        self.scale_static_idx = list(dataset.scale_static_indices)

        x_fit = dataset.X_seq_raw[fit_mask][:, :, self.cont_seq_idx]
        n_cont = x_fit.shape[2]
        mean_s = np.zeros(n_cont, dtype=x_fit.dtype)
        std_s = np.ones(n_cont, dtype=x_fit.dtype)
        for ci in range(n_cont):
            col = x_fit[:, :, ci]
            if np.isfinite(col).any():
                mu = np.nanmean(col)
                sd = np.nanstd(col)
                if np.isfinite(mu):
                    mean_s[ci] = mu
                if np.isfinite(sd) and sd >= 1e-6:
                    std_s[ci] = sd
        self.seq_mean = mean_s.astype(np.float32)
        self.seq_std = std_s.astype(np.float32)

        st_fit = dataset.static_raw[fit_mask]
        st_mean = np.zeros(st_fit.shape[1], dtype=np.float32)
        st_std = np.ones(st_fit.shape[1], dtype=np.float32)
        for ci in self.scale_static_idx:
            col = st_fit[:, ci]
            if np.isfinite(col).any():
                mu = float(np.nanmean(col))
                sd = float(np.nanstd(col))
                st_mean[ci] = mu if np.isfinite(mu) else 0.0
                st_std[ci] = sd if (np.isfinite(sd) and sd >= 1e-6) else 1.0
        self.static_mean = st_mean
        self.static_std = st_std

        self.well_names = sorted(dataset.meta.loc[fit_mask, "well"].unique().tolist())
        self.well_to_idx = {w: i for i, w in enumerate(self.well_names)}

        counts = dataset.meta.loc[fit_mask, "well"].value_counts()
        raw_w = {w: 1.0 / float(np.sqrt(max(int(counts.get(w, 1)), 1))) for w in self.well_names}
        fit_wells = dataset.meta.loc[fit_mask, "well"]
        mean_w = float(np.mean([raw_w.get(w, 1.0) for w in fit_wells]))
        self.well_weight_map = {w: v / mean_w for w, v in raw_w.items()}

        shut_rate = dataset.meta.loc[regime_mask].groupby("well")["shut_in_30d_lag"].mean()
        self.well_regime = {
            w: ("Cyclic" if float(r) >= shutin_threshold else "Continuous")
            for w, r in shut_rate.items()
        }
        return self

    def transform(
        self,
        dataset: HorizonDataset,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series]:
        if (
            self.seq_mean is None
            or self.seq_std is None
            or self.static_mean is None
            or self.static_std is None
        ):
            raise RuntimeError("PreCutoffScaler must be fitted before transform().")

        X_seq = dataset.X_seq_raw.copy()
        X_seq[:, :, self.cont_seq_idx] = np.clip(
            (dataset.X_seq_raw[:, :, self.cont_seq_idx] - self.seq_mean) / self.seq_std,
            -5.0,
            5.0,
        )
        X_seq = np.nan_to_num(X_seq, nan=0.0).astype(np.float32)

        static_scaled = dataset.static_raw.copy()
        for ci in self.scale_static_idx:
            static_scaled[:, ci] = (dataset.static_raw[:, ci] - self.static_mean[ci]) / self.static_std[ci]
        static_scaled = np.nan_to_num(static_scaled, nan=0.0).astype(np.float32)

        n_wells = len(self.well_names)
        well_oh = np.zeros((len(dataset.meta), n_wells), dtype=np.float32)
        for row_i, w in enumerate(dataset.meta["well"].to_numpy()):
            wi = self.well_to_idx.get(w)
            if wi is not None:
                well_oh[row_i, wi] = 1.0
        static_all = np.concatenate([well_oh, static_scaled], axis=1).astype(np.float32)

        sample_weights = np.array(
            [self.well_weight_map.get(w, 1.0) for w in dataset.meta["well"]],
            dtype=np.float32,
        )
        regimes = dataset.meta["well"].map(self.well_regime).fillna("Continuous")
        return X_seq, static_all, sample_weights, regimes

    def save(self, path: Path | str) -> None:
        joblib.dump(self, Path(path))

    @staticmethod
    def load(path: Path | str) -> "PreCutoffScaler":
        return joblib.load(Path(path))
