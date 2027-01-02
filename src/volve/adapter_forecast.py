"""Dual-cadence zero-leakage forecaster, calibration, and Portfolio MC for generic fields."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor

from volve.adapter_io import (
    FieldDataset,
    _as_dt64_ns,
    _build_obs_panel_df,
    _compute_backward_dt_days,
    _infer_cadence,
)
from volve.calibration import (
    MC_LOG_CLIP_HI,
    MC_LOG_CLIP_LO,
    SM3_TO_BBL,
    Z_90,
    _cap_mc_log_scales,
    _clipped_split_lognormal_log_shift,
    _project_psd_corr,
    _project_psd_cov,
    apply_causal_cqr_aci,
    simulate_correlated_cumulative_oil,
)
from volve.config import ModelConfig, resolve_device, seed_everything
from volve.features import (
    PreCutoffScaler,
    build_horizon_dataset,
    make_targets,
)
from volve.io_utils import atomic_write_csv, atomic_write_json
from volve.metrics import (
    _preds_to_df,
    build_calibration_scoreboard,
    build_test_scoreboard,
)
from volve.models import (
    PooledQuantileHistGBR,
    QuantileMultiWellGRU,
    QuantileMultiWellTCN,
    RollingCausalDCABaseline,
    SingleTargetQuantileGRU,
    SingleTargetQuantileTCN,
    blend_quantile_predictions,
    fit_convex_blend_weights,
    pinball_loss,
    predict_torch_model,
    stack_quantile_predictions,
    train_torch_model,
)
from volve.physics import CRMPModel, KovalFractionalFlowModel

_MULTIDAY_TAB_COLS: tuple[str, ...] = (
    "well_idx",
    "f_oil_cur",
    "f_oil_r3",
    "f_oil_med3",
    "f_oil_r6",
    "f_oil_r12",
    "f_oil_trend",
    "f_wc_cur",
    "f_wc_r3",
    "f_wc_med3",
    "f_wc_r6",
    "f_wc_trend",
    "f_liq_r3",
    "f_inj_cur",
    "f_inj_r3",
    "f_inj_r6",
    "f_log_age",
)


@dataclass
class FieldForecastConfig:
    """Configuration for generic zero-leakage field forecasting and calibration."""

    cutoff_date: str | None = None
    val_start: str | None = None
    horizon_days: int = 30
    seq_len: int = 30
    lag_tolerance_days: int = 10
    min_well_samples: int = 30
    model_family: str = "blend_all"  # "blend_all" | "gbr" | "gru" | "tcn"
    ensemble_seeds: tuple[int, ...] = (42, 43, 44)
    max_epochs: int = 40
    alpha: float = 0.20
    aci_gamma: float = 0.01
    mc_n_sims: int = 1000
    mc_seed: int = 42
    device: str = "auto"
    smoke: bool = False
    stacking_mode: str = "cv_convex"  # "cv_convex" | "fixed"

    def __post_init__(self) -> None:
        if self.model_family not in {"blend_all", "gbr", "gru", "tcn"}:
            raise ValueError(
                f"Unsupported model_family={self.model_family!r}. Expected one of ('blend_all', 'gbr', 'gru', 'tcn')."
            )
        if self.stacking_mode not in {"cv_convex", "fixed"}:
            raise ValueError(f"Unsupported stacking_mode={self.stacking_mode!r}. Expected 'cv_convex' or 'fixed'.")
        if self.horizon_days < 1:
            raise ValueError(f"horizon_days must be >= 1, got {self.horizon_days!r}.")
        if self.seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {self.seq_len!r}.")
        if not (0.0 < self.alpha < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {self.alpha!r}.")
        if self.mc_n_sims < 1:
            raise ValueError(f"mc_n_sims must be >= 1, got {self.mc_n_sims!r}.")
        if not self.ensemble_seeds:
            raise ValueError("ensemble_seeds must be non-empty.")


@dataclass
class FieldForecastResult:
    """Forecasting outputs, diagnostics, and optional artifact directory."""

    cadence: str
    step_days: float
    cutoff_date: str
    val_start: str
    horizon_days: int
    feature_set: str
    predictions_df: pd.DataFrame
    scoreboard_df: pd.DataFrame
    calibration_scoreboard_df: pd.DataFrame
    portfolio_mc_df: pd.DataFrame
    crmp_params_df: pd.DataFrame
    koval_params_df: pd.DataFrame
    metadata: dict[str, Any] = field(default_factory=dict)
    output_dir: Path | None = None


def _finite_zero(arr: Any) -> np.ndarray:
    """Convert array-like values to float64 with NaN and ±Inf replaced by 0.0."""
    return np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)


def _enforce_calibrated_non_crossing(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce strict non-crossing and physical bounds on raw and calibrated quantiles."""
    out = df.copy()
    o_raw = np.sort(
        np.clip(_finite_zero(out[["oil_P90_low", "oil_P50_mid", "oil_P10_high"]].to_numpy()), 0.0, None),
        axis=1,
    )
    out["oil_P90_low"], out["oil_P50_mid"], out["oil_P10_high"] = o_raw[:, 0], o_raw[:, 1], o_raw[:, 2]

    w_raw = np.sort(
        np.clip(_finite_zero(out[["wc_P90_low", "wc_P50_mid", "wc_P10_high"]].to_numpy()), 0.0, 1.0),
        axis=1,
    )
    out["wc_P90_low"], out["wc_P50_mid"], out["wc_P10_high"] = w_raw[:, 0], w_raw[:, 1], w_raw[:, 2]

    if "oil_P90_cal" in out.columns and "oil_P10_cal" in out.columns:
        o50 = out["oil_P50_mid"].to_numpy(dtype=np.float64)
        o90 = np.clip(np.minimum(_finite_zero(out["oil_P90_cal"].to_numpy()), o50), 0.0, None)
        o10 = np.maximum(_finite_zero(out["oil_P10_cal"].to_numpy()), o50)
        out["oil_P90_cal"], out["oil_P10_cal"] = o90, o10

    if "wc_P90_cal" in out.columns and "wc_P10_cal" in out.columns:
        w50 = out["wc_P50_mid"].to_numpy(dtype=np.float64)
        w90 = np.clip(np.minimum(_finite_zero(out["wc_P90_cal"].to_numpy()), w50), 0.0, 1.0)
        w10 = np.clip(np.maximum(_finite_zero(out["wc_P10_cal"].to_numpy()), w50), 0.0, 1.0)
        out["wc_P90_cal"], out["wc_P10_cal"] = w90, w10
    return out


# ---------------------------------------------------------------------------
# Internal Helpers: Chronological Split Resolution
# ---------------------------------------------------------------------------


def _resolve_splits(
    dates: pd.Series,
    cutoff_date: str | None,
    val_start: str | None,
) -> tuple[str, str]:
    """Resolve and validate strictly ordered chronological splits (min < val_start < cutoff < max)."""
    d_norm = _as_dt64_ns(dates)
    u_dates = sorted(pd.Timestamp(d) for d in d_norm.dropna().unique())
    if len(u_dates) < 4:
        raise ValueError(f"At least 4 distinct dates are required for splitting, got {len(u_dates)}.")
    min_d, max_d = u_dates[0], u_dates[-1]

    if cutoff_date is None:
        c_idx = int(np.clip(round(0.75 * (len(u_dates) - 1)), 2, len(u_dates) - 2))
        cut_ts = u_dates[c_idx]
    else:
        cut_ts = pd.Timestamp(cutoff_date)

    if val_start is None:
        pre_dates = [d for d in u_dates if d < cut_ts]
        if len(pre_dates) < 2:
            raise ValueError(
                f"Insufficient dates before cutoff_date={cut_ts.strftime('%Y-%m-%d')} (found {len(pre_dates)})."
            )
        # Target ~20% of pre-cutoff window (≈15% of total timeline for a 75% split) without peeking post-cutoff.
        target_len = max(1, int(round(0.20 * len(pre_dates))))
        v_idx = max(1, len(pre_dates) - target_len)
        val_ts = pre_dates[v_idx]
    else:
        val_ts = pd.Timestamp(val_start)

    if not (min_d < val_ts < cut_ts < max_d):
        raise ValueError(
            f"Invalid split ordering: require min_date ({min_d.strftime('%Y-%m-%d')}) "
            f"< --val-start ({val_ts.strftime('%Y-%m-%d')}) "
            f"< --cutoff ({cut_ts.strftime('%Y-%m-%d')}) "
            f"< max_date ({max_d.strftime('%Y-%m-%d')})."
        )
    return val_ts.strftime("%Y-%m-%d"), cut_ts.strftime("%Y-%m-%d")


def _family_weights(model_family: str) -> tuple[float, float, float]:
    if model_family == "blend_all":
        return (0.50, 0.25, 0.25)
    if model_family == "gru":
        return (1.0, 0.0, 0.0)
    if model_family == "tcn":
        return (0.0, 1.0, 0.0)
    if model_family == "gbr":
        return (0.0, 0.0, 1.0)
    raise ValueError(f"Unsupported model_family={model_family!r}.")


def _fit_field_stacking(
    validation: pd.DataFrame,
    oil_predictions: list[np.ndarray],
    wc_predictions: list[np.ndarray],
    names: list[str],
    step_days: float,
    cutoff_date: str,
) -> tuple[np.ndarray, np.ndarray]:
    fit_args = {
        "wells": validation["well"],
        "oof_dates": validation["target_date"],
        "cutoff_date": cutoff_date,
        "candidate_names": names,
        "step_days": step_days,
    }
    oil_fit = fit_convex_blend_weights(oil_predictions, validation["oil_actual"], target="oil", **fit_args)
    wc_fit = fit_convex_blend_weights(wc_predictions, validation["wc_actual"], target="wc", **fit_args)
    return oil_fit["weights"], wc_fit["weights"]


def _blend_metadata(
    use_convex: bool, names: list[str], oil_weights: Sequence[float], wc_weights: Sequence[float]
) -> dict[str, Any]:
    return {
        "stacking_mode": "cv_convex" if use_convex else "fixed",
        "blend_candidates": names,
        "blend_oil_weights": [float(w) for w in oil_weights],
        "blend_wc_weights": [float(w) for w in wc_weights],
    }


# ---------------------------------------------------------------------------
# Daily Cadence Forecaster
# ---------------------------------------------------------------------------


def _run_daily_forecast(
    dataset: FieldDataset,
    cfg: FieldForecastConfig,
    val_start: str,
    cutoff_date: str,
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, str, dict[str, Any]]:
    cutoff_ts = pd.Timestamp(cutoff_date)
    val_start_ts = pd.Timestamp(val_start)
    use_convex = cfg.model_family == "blend_all" and cfg.stacking_mode == "cv_convex"

    # Auto-select feature set using strictly pre-cutoff injection availability.
    inj_cols = [c for c in dataset.inj_df.columns if str(c).startswith("wi::")]
    has_pre_inj = False
    if dataset.has_injectors and inj_cols and len(dataset.inj_df) > 0:
        inj_pre = dataset.inj_df.loc[pd.to_datetime(dataset.inj_df.index) < cutoff_ts, inj_cols]
        if len(inj_pre) > 0 and float(inj_pre.to_numpy(dtype=np.float64).sum()) > 0.0:
            has_pre_inj = True

    crmp_model: CRMPModel | None = None
    koval_model: KovalFractionalFlowModel | None = None
    crmp_params_df = pd.DataFrame()
    koval_params_df = pd.DataFrame()

    prod_pre = dataset.prod_df.loc[pd.to_datetime(dataset.prod_df["DATEPRD"]) < cutoff_ts]
    has_pre_surface_sensors = bool(
        len(prod_pre) > 0 and all(prod_pre[c].notna().any() for c in ("AVG_WHP_P", "AVG_WHT_P", "AVG_CHOKE_SIZE_P"))
    )

    if has_pre_inj:
        feature_set = "v3_crm_physics"
        physics_cutoff = val_start if use_convex else cutoff_date
        crmp_model = CRMPModel().fit(dataset.prod_df, dataset.inj_df, fit_cutoff=physics_cutoff)
        koval_model = KovalFractionalFlowModel().fit(
            dataset.prod_df, crmp_model, dataset.inj_df, fit_cutoff=physics_cutoff
        )
        crmp_params_df = crmp_model.to_parameters_df()
        koval_params_df = koval_model.to_parameters_df()
    elif has_pre_surface_sensors:
        feature_set = "v2_physics"
    else:
        feature_set = "v1_baseline"

    ds = build_horizon_dataset(
        dataset.prod_df,
        dataset.field_wi_df,
        horizon_days=cfg.horizon_days,
        feature_set=feature_set,
        seq_len=cfg.seq_len,
        lag_tolerance_days=cfg.lag_tolerance_days,
        min_well_samples=cfg.min_well_samples,
        min_on_stream_hrs=dataset.schema.min_on_stream_hrs,
        excluded_producers=dataset.schema.excluded_producers,
        inj_df=dataset.inj_df if has_pre_inj else None,
        crmp_model=crmp_model,
        koval_model=koval_model,
        physics_fit_cutoff=physics_cutoff if has_pre_inj else None,
        require_surface_sensors=has_pre_surface_sensors,
    )

    td = pd.to_datetime(ds.meta["target_date"])
    tr_mask = (td < val_start_ts).to_numpy()
    va_mask = ((td >= val_start_ts) & (td < cutoff_ts)).to_numpy()
    te_mask = (td >= cutoff_ts).to_numpy()
    if use_convex:
        # Match the dataset minimum using only pre-cutoff production and forecast rows.
        active_counts = prod_pre.loc[prod_pre["BORE_OIL_VOL"] > 0, "NPD_WELL_BORE_NAME"].value_counts()
        sample_counts = ds.meta.loc[tr_mask | va_mask, "well"].value_counts()
        eligible_wells = active_counts[active_counts >= cfg.min_well_samples].index.intersection(
            sample_counts[sample_counts >= cfg.min_well_samples].index
        )
        eligible = ds.meta["well"].isin(eligible_wells).to_numpy()
        tr_mask = tr_mask & eligible
        va_mask = va_mask & eligible
    tr_gbr_mask = tr_mask | va_mask

    if not tr_mask.any() or not va_mask.any() or not te_mask.any():
        raise ValueError(
            f"Empty daily split after windowing (train={int(tr_mask.sum())}, "
            f"val={int(va_mask.sum())}, test={int(te_mask.sum())}). "
            f"Adjust --val-start ({val_start}), --cutoff ({cutoff_date}), --horizon ({cfg.horizon_days}), "
            f"or --seq-len ({cfg.seq_len})."
        )

    scaler = PreCutoffScaler().fit(
        ds,
        fit_mask=tr_mask,
        regime_mask=tr_gbr_mask,
        cutoff_date=cutoff_date,
    )
    X_seq, static_all, w_all, regimes = scaler.transform(ds)
    Y_all = make_targets(ds.meta, target_mode="median_log")

    wg, wt, wb = _family_weights(cfg.model_family)
    seeds = (cfg.ensemble_seeds[0],) if cfg.smoke else tuple(cfg.ensemble_seeds)
    max_epochs = min(cfg.max_epochs, 3) if cfg.smoke else int(cfg.max_epochs)
    mc_n_sims = min(cfg.mc_n_sims, 100) if cfg.smoke else int(cfg.mc_n_sims)
    n_tr = int(tr_mask.sum())

    neural_train, neural_stop = tr_mask, va_mask
    if use_convex:
        train_dates = pd.DatetimeIndex(td.loc[tr_mask].unique()).sort_values()
        neural_stop = tr_mask
        if len(train_dates) > 1:
            stop_start = train_dates[max(1, int(0.85 * len(train_dates)))]
            neural_train = tr_mask & (td < stop_start).to_numpy()
            neural_stop = tr_mask & (td >= stop_start).to_numpy()

    n_neural_train = int(neural_train.sum())
    batch_size = min(128, max(2, n_neural_train))
    if batch_size > 2 and (n_neural_train % batch_size == 1):
        batch_size -= 1

    model_cfg = ModelConfig(
        ensemble_seeds=seeds,
        max_epochs=max_epochs,
        early_stop_patience=2 if cfg.smoke else 10,
        lr_patience=1 if cfg.smoke else 4,
        batch_size=batch_size,
        device=str(device),
    )

    va_parts: list[np.ndarray] = []
    te_parts: list[np.ndarray] = []
    part_weights: list[float] = []
    names: list[str] = []

    if wg > 0.0:
        gru_va_list: list[np.ndarray] = []
        gru_te_list: list[np.ndarray] = []
        for sd in seeds:
            seed_everything(int(sd), deterministic=True)
            m_gru = QuantileMultiWellGRU(
                X_seq.shape[2],
                static_all.shape[1],
                hidden=model_cfg.hidden_size,
                num_layers=model_cfg.num_layers,
                n_q=3,
                gru_dropout=model_cfg.gru_dropout,
                head_dropout=model_cfg.head_dropout,
            )
            m_gru, _ = train_torch_model(
                m_gru,
                X_seq[neural_train],
                static_all[neural_train],
                Y_all[neural_train],
                w_all[neural_train],
                X_seq[neural_stop],
                static_all[neural_stop],
                Y_all[neural_stop],
                model_cfg,
                device=device,
                is_quantile=True,
                seed=int(sd),
            )
            p_va, _ = predict_torch_model(m_gru, X_seq[va_mask], static_all[va_mask], device)
            p_te, _ = predict_torch_model(m_gru, X_seq[te_mask], static_all[te_mask], device)
            gru_va_list.append(p_va)
            gru_te_list.append(p_te)
        va_parts.append(np.sort(np.mean(gru_va_list, axis=0), axis=-1))
        te_parts.append(np.sort(np.mean(gru_te_list, axis=0), axis=-1))
        part_weights.append(wg)
        names.append("Q-GRU")

    if wt > 0.0:
        tcn_va_list: list[np.ndarray] = []
        tcn_te_list: list[np.ndarray] = []
        for sd in seeds:
            seed_everything(int(sd), deterministic=False)
            m_tcn = QuantileMultiWellTCN(
                X_seq.shape[2],
                static_all.shape[1],
                hidden=48,
                dilations=(1, 2, 4),
                n_q=3,
                dropout=0.2,
                head_dropout=0.15,
            )
            m_tcn, _ = train_torch_model(
                m_tcn,
                X_seq[neural_train],
                static_all[neural_train],
                Y_all[neural_train],
                w_all[neural_train],
                X_seq[neural_stop],
                static_all[neural_stop],
                Y_all[neural_stop],
                model_cfg,
                device=device,
                is_quantile=True,
                seed=int(sd),
            )
            p_va, _ = predict_torch_model(m_tcn, X_seq[va_mask], static_all[va_mask], device)
            p_te, _ = predict_torch_model(m_tcn, X_seq[te_mask], static_all[te_mask], device)
            tcn_va_list.append(p_va)
            tcn_te_list.append(p_te)
        va_parts.append(np.sort(np.mean(tcn_va_list, axis=0), axis=-1))
        te_parts.append(np.sort(np.mean(tcn_te_list, axis=0), axis=-1))
        part_weights.append(wt)
        names.append("Q-TCN")

    if wb > 0.0:
        gbr_max_iter = 40 if cfg.smoke else 200
        min_leaf = max(5, min(25, n_tr // 10))
        gbr_oof = PooledQuantileHistGBR(
            quantiles=(0.10, 0.50, 0.90),
            max_iter=gbr_max_iter,
            min_samples_leaf=min_leaf,
            random_state=int(seeds[0]),
        )
        gbr_oof.fit(ds.X_tab.loc[tr_mask], Y_all[tr_mask], sample_weight=w_all[tr_mask])
        va_parts.append(gbr_oof.predict(ds.X_tab.loc[va_mask]))

        gbr_prod = PooledQuantileHistGBR(
            quantiles=(0.10, 0.50, 0.90),
            max_iter=gbr_max_iter,
            min_samples_leaf=max(5, min(25, int(tr_gbr_mask.sum()) // 10)),
            random_state=int(seeds[0]),
        )
        gbr_prod.fit(ds.X_tab.loc[tr_gbr_mask], Y_all[tr_gbr_mask], sample_weight=w_all[tr_gbr_mask])
        te_parts.append(gbr_prod.predict(ds.X_tab.loc[te_mask]))
        part_weights.append(wb)
        names.append("Q-HistGBR")

    def prediction_frames(mask: np.ndarray, parts: list[np.ndarray]) -> list[pd.DataFrame]:
        meta = ds.meta.loc[mask].reset_index(drop=True)
        reg = regimes.loc[mask].reset_index(drop=True)
        if not use_convex:
            parts = [blend_quantile_predictions(parts, part_weights)] if len(parts) > 1 else parts
        return [_preds_to_df(meta, reg, part, target_mode="median_log") for part in parts]

    va_frames = prediction_frames(va_mask, va_parts)
    te_frames = prediction_frames(te_mask, te_parts)
    val_oof_df, pred_te_df = va_frames[0], te_frames[0]
    oil_weights = wc_weights = part_weights
    if use_convex:
        # The rolling fit selects history through each row's forecast origin.
        dca = RollingCausalDCABaseline(mode="exponential").fit(dataset.prod_df)
        names.extend(("Last-Median", "Rolling-DCA"))
        oil_cols = ["oil_P90_low", "oil_P50_mid", "oil_P10_high"]
        wc_cols = ["wc_P90_low", "wc_P50_mid", "wc_P10_high"]

        def physical_candidates(
            frames: list[pd.DataFrame], mask: np.ndarray
        ) -> tuple[list[np.ndarray], list[np.ndarray]]:
            meta = ds.meta.loc[mask]
            oil = [f[oil_cols].to_numpy() for f in frames]
            wc = [f[wc_cols].to_numpy() for f in frames]
            oil.extend((meta["anchor_oil"].to_numpy(), dca.predict(meta)))
            wc_anchor = meta["anchor_wc"].to_numpy()
            wc.extend((wc_anchor, wc_anchor))
            return oil, wc

        va_oil, va_wc = physical_candidates(va_frames, va_mask)
        oil_weights, wc_weights = _fit_field_stacking(val_oof_df, va_oil, va_wc, names, dataset.step_days, cutoff_date)
        te_oil, te_wc = physical_candidates(te_frames, te_mask)
        for frame, oil, wc in ((val_oof_df, va_oil, va_wc), (pred_te_df, te_oil, te_wc)):
            stacked = stack_quantile_predictions(oil, wc, oil_weights, wc_weights, candidate_names=names)
            frame[oil_cols], frame[wc_cols] = stacked[:, 0], stacked[:, 1]
    val_oof_df = _enforce_calibrated_non_crossing(val_oof_df)
    pred_te_df = _enforce_calibrated_non_crossing(pred_te_df)

    cal_df = apply_causal_cqr_aci(
        pred_te_df,
        horizon_days=cfg.horizon_days,
        alpha=cfg.alpha,
        aci_gamma=cfg.aci_gamma,
        warmup_df=val_oof_df,
    )
    cal_df = _enforce_calibrated_non_crossing(cal_df)

    scoreboard_df = build_test_scoreboard(cal_df)
    cal_scoreboard_df = build_calibration_scoreboard(cal_df)
    portfolio_mc_df, _ = simulate_correlated_cumulative_oil(
        cal_df,
        val_oof_df,
        n_sims=mc_n_sims,
        seed=cfg.mc_seed,
        method="gaussian_ar1",
    )

    extra_meta = {
        "n_train": int(tr_mask.sum()),
        "n_val": int(va_mask.sum()),
        "n_test": int(te_mask.sum()),
        "eff_horizon_days": int(cfg.horizon_days),
        "has_pre_cutoff_injection": bool(has_pre_inj),
        **_blend_metadata(use_convex, names, oil_weights, wc_weights),
    }
    return (
        cal_df,
        scoreboard_df,
        cal_scoreboard_df,
        portfolio_mc_df,
        crmp_params_df,
        koval_params_df,
        feature_set,
        extra_meta,
    )


# ---------------------------------------------------------------------------
# Multi-Day Cadence Forecaster
# ---------------------------------------------------------------------------


def _align_series_causal(src: pd.Series, target_dates: pd.DatetimeIndex) -> np.ndarray:
    """Align a time-indexed series onto ``target_dates`` using backward-only ffill (zero bfill)."""
    if src.empty or len(target_dates) == 0:
        return np.zeros(len(target_dates), dtype=np.float64)
    s = src.copy()
    s.index = _as_dt64_ns(s.index)
    s = s.sort_index()
    u_idx = s.index.union(target_dates).sort_values()
    return s.reindex(u_idx).ffill().fillna(0.0).reindex(target_dates).to_numpy(dtype=np.float64)


def _build_multiday_features(
    obs_panel_df: pd.DataFrame,
    inj_panel_df: pd.DataFrame,
    horizon_steps: int,
    lookback_steps: int,
    wells: Sequence[str],
    encode_wells: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Build strictly causal step-level features and H-step targets from multi-day panels."""
    if not inj_panel_df.empty:
        inj_wide = (
            inj_panel_df.pivot_table(index="date", columns="well", values="winj_rate_sm3d", aggfunc="mean")
            .fillna(0.0)
            .sort_index()
        )
        inj_total = inj_wide.sum(axis=1)
        inj_roll3 = inj_total.rolling(3, min_periods=1).mean()
        inj_roll6 = inj_total.rolling(6, min_periods=1).mean()
    else:
        inj_total = pd.Series(dtype=np.float64)
        inj_roll3 = pd.Series(dtype=np.float64)
        inj_roll6 = pd.Series(dtype=np.float64)

    enc_wells = list(wells) if encode_wells is None else list(encode_wells)
    well_to_idx = {str(w): i for i, w in enumerate(enc_wells)}
    unknown_well_idx = len(enc_wells)

    rows: list[dict[str, Any]] = []
    for w in wells:
        wi = well_to_idx.get(str(w), unknown_well_idx)
        gw = obs_panel_df.loc[obs_panel_df["well"] == w].sort_values("date").reset_index(drop=True)
        n = len(gw)
        if n <= horizon_steps:
            continue
        days = gw["days"].to_numpy(dtype=np.float64)
        d_idx = pd.DatetimeIndex(_as_dt64_ns(gw["date"]).to_numpy())
        dates = d_idx.to_numpy()
        oil = np.maximum(_finite_zero(gw["oil_rate_sm3d"].to_numpy()), 0.0)
        wc = np.clip(_finite_zero(gw["wc_frac"].to_numpy()), 0.0, 1.0)
        liq = np.maximum(_finite_zero(gw["liq_rate_sm3d"].to_numpy()), 0.0)
        dt_arr = gw["dt_days"].to_numpy(dtype=np.float64)
        inj_cur_arr = _align_series_causal(inj_total, d_idx)
        inj_r3_arr = _align_series_causal(inj_roll3, d_idx)
        inj_r6_arr = _align_series_causal(inj_roll6, d_idx)

        for i in range(n - horizon_steps):
            d_orig_ts = pd.Timestamp(dates[i])
            d_targ_ts = pd.Timestamp(dates[i + horizon_steps])
            s0 = max(0, i - 3 + 1)
            s1 = max(0, i - 6 + 1)
            s2 = max(0, i - lookback_steps + 1)
            rows.append(
                {
                    "well": w,
                    "well_idx": int(wi),
                    "origin_days": float(days[i]),
                    "lag_date": d_orig_ts,
                    "days": float(days[i + horizon_steps]),
                    "target_date": d_targ_ts,
                    "dt_days": float(dt_arr[i + horizon_steps]),
                    "f_oil_cur": float(oil[i]),
                    "f_oil_r3": float(np.mean(oil[s0 : i + 1])),
                    "f_oil_med3": float(np.median(oil[s0 : i + 1])),
                    "f_oil_r6": float(np.mean(oil[s1 : i + 1])),
                    "f_oil_r12": float(np.mean(oil[s2 : i + 1])),
                    "f_oil_trend": float(oil[i] - oil[s0]),
                    "f_wc_cur": float(wc[i]),
                    "f_wc_r3": float(np.mean(wc[s0 : i + 1])),
                    "f_wc_med3": float(np.median(wc[s0 : i + 1])),
                    "f_wc_r6": float(np.mean(wc[s1 : i + 1])),
                    "f_wc_trend": float(wc[i] - wc[s0]),
                    "f_liq_r3": float(np.mean(liq[s0 : i + 1])),
                    "f_inj_cur": float(inj_cur_arr[i]),
                    "f_inj_r3": float(inj_r3_arr[i]),
                    "f_inj_r6": float(inj_r6_arr[i]),
                    "f_log_age": float(np.log1p(max(days[i], 0.0) / 365.0)),
                    "oil_actual": float(oil[i + horizon_steps]),
                    "wc_actual": float(wc[i + horizon_steps]),
                    "anchor_oil": float(oil[i]),
                    "anchor_wc": float(wc[i]),
                }
            )
    if not rows:
        raise ValueError(f"No multi-day samples constructed for horizon_steps={horizon_steps}.")
    out = pd.DataFrame(rows).sort_values(["well", "target_date"]).reset_index(drop=True)
    out["lag_date"] = _as_dt64_ns(out["lag_date"])
    out["target_date"] = _as_dt64_ns(out["target_date"])
    return out


def _build_multiday_sequences(
    obs_panel_df: pd.DataFrame,
    inj_panel_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    seq_len: int,
    wells: Sequence[str],
    encode_wells: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build causal 3D sequences `(N, seq_len, 5)` and static `(N, W + 4)` for multi-day cadence."""
    if not inj_panel_df.empty:
        inj_total = (
            inj_panel_df.pivot_table(index="date", columns="well", values="winj_rate_sm3d", aggfunc="mean")
            .fillna(0.0)
            .sum(axis=1)
            .sort_index()
        )
    else:
        inj_total = pd.Series(dtype=np.float64)

    enc_wells = list(wells) if encode_wells is None else list(encode_wells)
    n_wells = len(enc_wells)
    well_to_oh = {str(w): i for i, w in enumerate(enc_wells)}
    per_well_mat: dict[str, np.ndarray] = {}
    per_well_idx: dict[str, dict[pd.Timestamp, int]] = {}
    for w in wells:
        gw = obs_panel_df.loc[obs_panel_df["well"] == w].sort_values("date").reset_index(drop=True)
        d_idx = pd.DatetimeIndex(_as_dt64_ns(gw["date"]).to_numpy())
        d_ts = [pd.Timestamp(x) for x in d_idx.to_numpy()]
        d_days = gw["days"].to_numpy(dtype=np.float64)
        oil = np.maximum(_finite_zero(gw["oil_rate_sm3d"].to_numpy()), 0.0)
        wc = np.clip(_finite_zero(gw["wc_frac"].to_numpy()), 0.0, 1.0)
        liq = np.maximum(_finite_zero(gw["liq_rate_sm3d"].to_numpy()), 0.0)
        inj = _align_series_causal(inj_total, d_idx)
        log_age = np.log1p(np.maximum(d_days, 0.0) / 365.0)
        per_well_mat[w] = np.column_stack([oil, wc, liq, inj, log_age])
        per_well_idx[w] = {dt_k: i for i, dt_k in enumerate(d_ts)}

    n_rows = len(meta_df)
    x_seq = np.zeros((n_rows, int(seq_len), 5), dtype=np.float64)
    x_stat = np.zeros((n_rows, n_wells + 4), dtype=np.float64)
    w_arr = meta_df["well"].to_numpy()
    orig_arr = _as_dt64_ns(meta_df["lag_date"]).to_numpy()

    for r_i in range(n_rows):
        w = str(w_arr[r_i])
        orig_ts = pd.Timestamp(orig_arr[r_i])
        mat = per_well_mat[w]
        end_i = per_well_idx[w][orig_ts]
        start_i = end_i - int(seq_len) + 1
        if start_i >= 0:
            x_seq[r_i] = mat[start_i : end_i + 1]
        else:
            pad_n = -start_i
            x_seq[r_i, :pad_n] = mat[0]
            x_seq[r_i, pad_n:] = mat[0 : end_i + 1]
        s0 = max(0, end_i - 3 + 1)
        oh_idx = well_to_oh.get(w)
        if oh_idx is not None:
            x_stat[r_i, oh_idx] = 1.0
        x_stat[r_i, n_wells] = mat[end_i, 0]
        x_stat[r_i, n_wells + 1] = mat[end_i, 1]
        x_stat[r_i, n_wells + 2] = float(np.mean(mat[s0 : end_i + 1, 2]))
        x_stat[r_i, n_wells + 3] = float(np.mean(mat[s0 : end_i + 1, 3]))
    return x_seq, x_stat


def _train_predict_multiday_torch(
    model_cls: Any,
    X_seq_tr: np.ndarray,
    X_stat_tr: np.ndarray,
    y_tr: np.ndarray,
    dates_tr: np.ndarray,
    X_seq_eval_list: Sequence[np.ndarray],
    X_stat_eval_list: Sequence[np.ndarray],
    n_wells_oh: int,
    seed: int,
    max_epochs: int,
    device: torch.device,
    batch_size: int = 64,
    val_frac: float = 0.15,
    patience: int = 8,
    wc_residual_bound: float | None = None,
) -> list[np.ndarray]:
    """Train a single-target quantile GRU/TCN strictly on training split and predict on eval arrays."""
    is_conv = model_cls is SingleTargetQuantileTCN
    seed_everything(int(seed), deterministic=not is_conv)

    n_all = len(X_seq_tr)
    d_arr = pd.to_datetime(dates_tr).to_numpy()
    uniq_d = np.sort(np.unique(d_arr))
    if len(uniq_d) >= 6:
        cut_idx = max(1, min(len(uniq_d) - 1, int(len(uniq_d) * (1.0 - float(val_frac)))))
        tr_m = d_arr < uniq_d[cut_idx]
        va_m = d_arr >= uniq_d[cut_idx]
    else:
        split_i = max(1, int(n_all * (1.0 - float(val_frac))))
        tr_m = np.zeros(n_all, dtype=bool)
        tr_m[:split_i] = True
        va_m = ~tr_m
    if not np.any(tr_m) or not np.any(va_m):
        tr_m = np.ones(n_all, dtype=bool)
        va_m = np.ones(n_all, dtype=bool)

    seq_tr_raw = _finite_zero(X_seq_tr[tr_m])
    seq_va_raw = _finite_zero(X_seq_tr[va_m])
    seq_mu = np.mean(seq_tr_raw, axis=(0, 1), keepdims=True)
    seq_sd = np.maximum(np.std(seq_tr_raw, axis=(0, 1), keepdims=True), 1e-6)

    st_tr_np = _finite_zero(X_stat_tr[tr_m])
    st_va_np = _finite_zero(X_stat_tr[va_m])
    c_mu = np.mean(st_tr_np[:, n_wells_oh:], axis=0, keepdims=True) if st_tr_np.shape[1] > n_wells_oh else None
    c_sd = (
        np.maximum(np.std(st_tr_np[:, n_wells_oh:], axis=0, keepdims=True), 1e-6)
        if st_tr_np.shape[1] > n_wells_oh
        else None
    )
    if c_mu is not None and c_sd is not None:
        st_tr_np[:, n_wells_oh:] = _finite_zero((st_tr_np[:, n_wells_oh:] - c_mu) / c_sd)
        st_va_np[:, n_wells_oh:] = _finite_zero((st_va_np[:, n_wells_oh:] - c_mu) / c_sd)

    xs_tr = torch.tensor(_finite_zero((seq_tr_raw - seq_mu) / seq_sd).astype(np.float32), device=device)
    st_tr = torch.tensor(st_tr_np.astype(np.float32), device=device)
    yt_tr = torch.tensor(np.asarray(y_tr[tr_m], dtype=np.float32).reshape(-1), device=device)

    xs_va = torch.tensor(_finite_zero((seq_va_raw - seq_mu) / seq_sd).astype(np.float32), device=device)
    st_va = torch.tensor(st_va_np.astype(np.float32), device=device)
    yt_va = torch.tensor(np.asarray(y_tr[va_m], dtype=np.float32).reshape(-1), device=device)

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

    model = model_cls(**kwargs).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=3, factor=0.5)
    qs = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float32, device=device)

    n_tr = int(xs_tr.shape[0])
    bs = max(2, int(batch_size))
    gen = torch.Generator(device=device).manual_seed(int(seed))
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    bad_epochs = 0

    try:
        for epoch in range(max(int(max_epochs), 1)):
            model.train()
            perm = torch.randperm(n_tr, generator=gen, device=device)
            for start in range(0, n_tr, bs):
                idx = perm[start : start + bs]
                if is_conv and idx.numel() == 1 and start > 0:
                    continue
                opt.zero_grad(set_to_none=True)
                pred = model(xs_tr[idx], st_tr[idx])
                loss = pinball_loss(pred, yt_tr[idx], qs).mean()
                if not torch.isfinite(loss):
                    raise ValueError(
                        f"Non-finite training loss ({float(loss.item())!r}) encountered at epoch {epoch + 1}."
                    )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            model.eval()
            with torch.no_grad():
                vpred = model(xs_va, st_va)
                vloss = float(pinball_loss(vpred, yt_va, qs).mean().item())
            if not np.isfinite(vloss):
                raise ValueError(f"Non-finite validation loss ({vloss!r}) encountered at epoch {epoch + 1}.")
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
        outputs: list[np.ndarray] = []
        with torch.no_grad():
            for x_ev, s_ev in zip(X_seq_eval_list, X_stat_eval_list, strict=True):
                xs_ev = torch.tensor(
                    _finite_zero((_finite_zero(x_ev) - seq_mu) / seq_sd).astype(np.float32),
                    device=device,
                )
                s_np = _finite_zero(s_ev)
                if c_mu is not None and c_sd is not None:
                    s_np[:, n_wells_oh:] = _finite_zero((s_np[:, n_wells_oh:] - c_mu) / c_sd)
                st_ev = torch.tensor(s_np.astype(np.float32), device=device)
                outputs.append(model(xs_ev, st_ev).cpu().numpy())
    finally:
        if is_conv and torch.cuda.is_available():
            torch.backends.cudnn.deterministic = True
    return outputs


def _multiday_portfolio_mc_df(
    cal_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    step_days: float,
    n_sims: int,
    seed: int,
    shrinkage: float = 0.15,
    sm3_to_bbl: float = SM3_TO_BBL,
) -> pd.DataFrame:
    """Correlated AR(1) + cross-well Portfolio MC cumulative oil table with exact ``dt_days`` weighting."""
    oof_max = pd.to_datetime(oof_df["target_date"]).max()
    blind_min = pd.to_datetime(cal_df["target_date"]).min()
    if oof_max >= blind_min:
        raise ValueError(f"Multi-day MC leakage detected: oof max target_date ({oof_max}) >= blind min ({blind_min}).")

    wells = sorted(cal_df["well"].astype(str).unique().tolist())
    n_w = len(wells)
    rng = np.random.default_rng(int(seed))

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
        oof_c.pivot_table(index="target_date", columns="well", values="_z", aggfunc="mean")
        .reindex(columns=wells)
        .sort_index()
    )
    z_mat = piv.to_numpy(dtype=np.float64)

    phi_vec = np.full(n_w, 0.50, dtype=np.float64)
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
    corr_psd = _project_psd_corr((1.0 - shrinkage) * corr_raw + shrinkage * np.eye(n_w, dtype=np.float64))
    sigma_eta = _project_psd_cov(corr_psd * (1.0 - np.outer(phi_vec, phi_vec)), eps=1e-5)
    chol_init = np.linalg.cholesky(corr_psd)
    chol_innov = np.linalg.cholesky(sigma_eta)

    blind_dates_u = np.sort(pd.to_datetime(cal_df["target_date"]).unique())
    t_len = len(blind_dates_u)
    date_to_ti = {pd.Timestamp(d): i for i, d in enumerate(blind_dates_u)}

    z_sim = np.empty((int(n_sims), t_len, n_w), dtype=np.float64)
    cur = rng.standard_normal((int(n_sims), n_w)) @ chol_init.T
    z_sim[:, 0, :] = cur
    for t in range(1, t_len):
        eps = rng.standard_normal((int(n_sims), n_w)) @ chol_innov.T
        cur = cur * phi_vec + eps
        z_sim[:, t, :] = cur
    z_sim = np.clip(z_sim, -4.0, 4.0)

    field_totals = np.zeros(int(n_sims), dtype=np.float64)
    tot_act = 0.0
    tot_p50_sum = 0.0
    tot_nlo = 0.0
    tot_nhi = 0.0
    rows: list[dict[str, Any]] = []
    for wi, w in enumerate(wells):
        gw = cal_df.loc[cal_df["well"].astype(str) == w].sort_values("target_date")
        ti = np.array([date_to_ti[pd.Timestamp(d)] for d in gw["target_date"]], dtype=np.int64)
        dt_a = (
            gw["dt_days"].to_numpy(dtype=np.float64)
            if "dt_days" in gw.columns
            else np.full(len(gw), float(step_days), dtype=np.float64)
        )
        act = gw["oil_actual"].to_numpy(dtype=np.float64)
        p50 = np.maximum(gw["oil_P50_mid"].to_numpy(dtype=np.float64), 0.0)
        p90 = np.maximum(gw["oil_P90_cal"].to_numpy(dtype=np.float64), 0.0)
        p10 = np.maximum(gw["oil_P10_cal"].to_numpy(dtype=np.float64), p50)

        act_k = float(np.sum(act * dt_a)) / 1000.0
        p50_sum_k = float(np.sum(p50 * dt_a)) / 1000.0
        nlo_k = float(np.sum(p90 * dt_a)) / 1000.0
        nhi_k = float(np.sum(p10 * dt_a)) / 1000.0
        n_wid = nhi_k - nlo_k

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
        w_draws = np.sum(rate_sim * dt_a[None, :], axis=1) / 1000.0
        field_totals += w_draws

        p90_mc = float(np.quantile(w_draws, 0.10))
        p50_mc = float(np.quantile(w_draws, 0.50))
        p10_mc = float(np.quantile(w_draws, 0.90))
        mc_wid = p10_mc - p90_mc

        tot_act += act_k
        tot_p50_sum += p50_sum_k
        tot_nlo += nlo_k
        tot_nhi += nhi_k
        rows.append(
            {
                "Well": w,
                "Regime": str(gw["regime"].iloc[0]),
                "Test Days": int(np.sum(dt_a)),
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
                "Method": "gaussian_ar1",
                "Phi_AR1": float(phi_vec[wi]),
                "Gamma_Bias": 0.0,
            }
        )

    tot_n_wid = tot_nhi - tot_nlo
    tot_p90_mc = float(np.quantile(field_totals, 0.10))
    tot_p50_mc = float(np.quantile(field_totals, 0.50))
    tot_p10_mc = float(np.quantile(field_totals, 0.90))
    tot_mc_wid = tot_p10_mc - tot_p90_mc
    rows.append(
        {
            "Well": f"FIELD TOTAL ({n_w} wells)",
            "Regime": "All",
            "Test Days": int(np.sum(cal_df["dt_days"].to_numpy(dtype=np.float64))),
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
            "Method": "gaussian_ar1",
            "Phi_AR1": float(np.mean(phi_vec)),
            "Gamma_Bias": 0.0,
        }
    )
    return pd.DataFrame(rows)


def _multiday_rolling_dca(dataset: FieldDataset) -> RollingCausalDCABaseline:
    """Build a per-well rolling Arps baseline on observed multi-day oil rates."""
    history = dataset.obs_panel_df[["well", "date", "oil_rate_sm3d"]].rename(
        columns={"well": "NPD_WELL_BORE_NAME", "date": "DATEPRD", "oil_rate_sm3d": "oil_24h"}
    )
    # Use approximately a year of active observations, with enough steps to estimate a trend.
    window_steps = max(6, round(365.0 / dataset.step_days))
    return RollingCausalDCABaseline(window_active_days=window_steps, min_fit_days=6, mode="exponential").fit(history)


def _run_multiday_forecast(
    dataset: FieldDataset,
    cfg: FieldForecastConfig,
    val_start: str,
    cutoff_date: str,
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, str, dict[str, Any]]:
    cutoff_ts = pd.Timestamp(cutoff_date)
    val_start_ts = pd.Timestamp(val_start)
    use_convex = cfg.model_family == "blend_all" and cfg.stacking_mode == "cv_convex"

    obs_dates = _as_dt64_ns(dataset.obs_panel_df["date"])
    pre_obs_df = dataset.obs_panel_df.loc[obs_dates < cutoff_ts]
    pre_wells = sorted(pre_obs_df["well"].astype(str).unique().tolist())
    if not pre_wells:
        raise ValueError(f"No pre-cutoff producer observations found before cutoff_date={cutoff_date}.")
    all_wells = list(dataset.producers)

    step_days = float(dataset.step_days)
    horizon_steps = max(1, int(round(cfg.horizon_days / max(step_days, 1e-6))))
    eff_horizon_days = int(round(horizon_steps * step_days))
    lookback_steps = max(2, min(int(cfg.seq_len), 12))
    feat_cols = list(_MULTIDAY_TAB_COLS)

    panel_df = _build_multiday_features(
        dataset.obs_panel_df,
        dataset.inj_panel_df,
        horizon_steps=horizon_steps,
        lookback_steps=lookback_steps,
        wells=all_wells,
        encode_wells=pre_wells,
    )
    td = pd.to_datetime(panel_df["target_date"])
    tr_mask = (td < val_start_ts).to_numpy()
    va_mask = ((td >= val_start_ts) & (td < cutoff_ts)).to_numpy()
    te_mask = (td >= cutoff_ts).to_numpy()
    tr_gbr_mask = tr_mask | va_mask

    if not tr_mask.any() or not va_mask.any() or not te_mask.any():
        raise ValueError(
            f"Empty multi-day split after windowing (train={int(tr_mask.sum())}, "
            f"val={int(va_mask.sum())}, test={int(te_mask.sum())}). "
            f"Adjust --val-start ({val_start}), --cutoff ({cutoff_date}), or --horizon ({cfg.horizon_days})."
        )

    tr_df = panel_df.loc[tr_mask].reset_index(drop=True)
    va_df = panel_df.loc[va_mask].reset_index(drop=True)
    te_df = panel_df.loc[te_mask].reset_index(drop=True)
    tr_gbr_df = panel_df.loc[tr_gbr_mask].reset_index(drop=True)

    wg, wt, wb = _family_weights(cfg.model_family)
    seeds = (cfg.ensemble_seeds[0],) if cfg.smoke else tuple(cfg.ensemble_seeds)
    max_epochs = min(cfg.max_epochs, 3) if cfg.smoke else int(cfg.max_epochs)
    mc_n_sims = min(cfg.mc_n_sims, 100) if cfg.smoke else int(cfg.mc_n_sims)
    wc_bound = 0.15 if eff_horizon_days >= 90 else None

    o_base_tr = tr_df["anchor_oil"].to_numpy(dtype=np.float64)
    o_base_va = va_df["anchor_oil"].to_numpy(dtype=np.float64)
    o_base_te = te_df["anchor_oil"].to_numpy(dtype=np.float64)
    o_base_tr_g = tr_gbr_df["anchor_oil"].to_numpy(dtype=np.float64)

    w_base_tr = tr_df["anchor_wc"].to_numpy(dtype=np.float64)
    w_base_va = va_df["anchor_wc"].to_numpy(dtype=np.float64)
    w_base_te = te_df["anchor_wc"].to_numpy(dtype=np.float64)
    w_base_tr_g = tr_gbr_df["anchor_wc"].to_numpy(dtype=np.float64)

    y_do_tr = tr_df["oil_actual"].to_numpy(dtype=np.float64) - o_base_tr
    y_dw_tr = tr_df["wc_actual"].to_numpy(dtype=np.float64) - w_base_tr
    y_do_tr_g = tr_gbr_df["oil_actual"].to_numpy(dtype=np.float64) - o_base_tr_g
    y_dw_tr_g = tr_gbr_df["wc_actual"].to_numpy(dtype=np.float64) - w_base_tr_g

    va_o_parts: list[np.ndarray] = []
    va_w_parts: list[np.ndarray] = []
    te_o_parts: list[np.ndarray] = []
    te_w_parts: list[np.ndarray] = []
    part_weights: list[float] = []
    names: list[str] = []

    if wb > 0.0:
        gbr_max_iter = 40 if cfg.smoke else 100

        def _fit_pred_gbr(
            df_fit: pd.DataFrame,
            do_fit: np.ndarray,
            dw_fit: np.ndarray,
            df_ev: pd.DataFrame,
            ob_ev: np.ndarray,
            wb_ev: np.ndarray,
        ) -> tuple[np.ndarray, np.ndarray]:
            X_fit = _finite_zero(df_fit[feat_cols].to_numpy())
            X_ev = _finite_zero(df_ev[feat_cols].to_numpy())
            mu = np.mean(X_fit[:, 1:], axis=0, keepdims=True)
            sd = np.maximum(np.std(X_fit[:, 1:], axis=0, keepdims=True), 1e-6)
            X_fit[:, 1:] = _finite_zero((X_fit[:, 1:] - mu) / sd)
            X_ev[:, 1:] = _finite_zero((X_ev[:, 1:] - mu) / sd)
            min_leaf = max(5, min(20, len(df_fit) // 10))
            oq = np.zeros((len(df_ev), 3), dtype=np.float64)
            wq = np.zeros((len(df_ev), 3), dtype=np.float64)
            for qi, q_lvl in enumerate((0.10, 0.50, 0.90)):
                mo = HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=q_lvl,
                    max_iter=gbr_max_iter,
                    max_depth=4,
                    min_samples_leaf=min_leaf,
                    categorical_features=[0],
                    random_state=int(seeds[0]) + qi,
                )
                mo.fit(X_fit, do_fit)
                oq[:, qi] = np.maximum(ob_ev + mo.predict(X_ev), 0.0)

                mw = HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=q_lvl,
                    max_iter=gbr_max_iter,
                    max_depth=4,
                    min_samples_leaf=min_leaf,
                    categorical_features=[0],
                    random_state=int(seeds[0]) + 10 + qi,
                )
                mw.fit(X_fit, dw_fit)
                dw = mw.predict(X_ev)
                if wc_bound is not None:
                    dw = np.clip(dw, -wc_bound, wc_bound)
                wq[:, qi] = np.clip(wb_ev + dw, 0.0, 1.0)
            return np.sort(oq, axis=-1), np.sort(wq, axis=-1)

        vo, vw = _fit_pred_gbr(tr_df, y_do_tr, y_dw_tr, va_df, o_base_va, w_base_va)
        to, tw = _fit_pred_gbr(tr_gbr_df, y_do_tr_g, y_dw_tr_g, te_df, o_base_te, w_base_te)
        va_o_parts.append(vo)
        va_w_parts.append(vw)
        te_o_parts.append(to)
        te_w_parts.append(tw)
        part_weights.append(wb)
        names.append("Q-HistGBR")

    if wg > 0.0 or wt > 0.0:
        x_seq_tr, x_stat_tr = _build_multiday_sequences(
            dataset.obs_panel_df,
            dataset.inj_panel_df,
            tr_df,
            seq_len=lookback_steps,
            wells=all_wells,
            encode_wells=pre_wells,
        )
        x_seq_va, x_stat_va = _build_multiday_sequences(
            dataset.obs_panel_df,
            dataset.inj_panel_df,
            va_df,
            seq_len=lookback_steps,
            wells=all_wells,
            encode_wells=pre_wells,
        )
        x_seq_te, x_stat_te = _build_multiday_sequences(
            dataset.obs_panel_df,
            dataset.inj_panel_df,
            te_df,
            seq_len=lookback_steps,
            wells=all_wells,
            encode_wells=pre_wells,
        )
        o_scale = max(float(np.std(y_do_tr)), 1.0)
        y_do_tr_s = y_do_tr / o_scale
        dates_tr = tr_df["target_date"].to_numpy()
        n_w_oh = len(pre_wells)

        for fam_w, model_cls, name in (
            (wg, SingleTargetQuantileGRU, "Q-GRU"),
            (wt, SingleTargetQuantileTCN, "Q-TCN"),
        ):
            if fam_w <= 0.0:
                continue
            vo_list, vw_list, to_list, tw_list = [], [], [], []
            for sd in seeds:
                po_va, po_te = _train_predict_multiday_torch(
                    model_cls,
                    x_seq_tr,
                    x_stat_tr,
                    y_do_tr_s,
                    dates_tr,
                    [x_seq_va, x_seq_te],
                    [x_stat_va, x_stat_te],
                    n_wells_oh=n_w_oh,
                    seed=int(sd),
                    max_epochs=max_epochs,
                    device=device,
                    wc_residual_bound=None,
                )
                pw_va, pw_te = _train_predict_multiday_torch(
                    model_cls,
                    x_seq_tr,
                    x_stat_tr,
                    y_dw_tr,
                    dates_tr,
                    [x_seq_va, x_seq_te],
                    [x_stat_va, x_stat_te],
                    n_wells_oh=n_w_oh,
                    seed=int(sd) + 1000,
                    max_epochs=max_epochs,
                    device=device,
                    wc_residual_bound=wc_bound,
                )
                vo_list.append(np.sort(np.maximum(o_base_va[:, None] + po_va * o_scale, 0.0), axis=-1))
                to_list.append(np.sort(np.maximum(o_base_te[:, None] + po_te * o_scale, 0.0), axis=-1))
                vw_list.append(np.sort(np.clip(w_base_va[:, None] + pw_va, 0.0, 1.0), axis=-1))
                tw_list.append(np.sort(np.clip(w_base_te[:, None] + pw_te, 0.0, 1.0), axis=-1))
            va_o_parts.append(np.mean(vo_list, axis=0))
            va_w_parts.append(np.mean(vw_list, axis=0))
            te_o_parts.append(np.mean(to_list, axis=0))
            te_w_parts.append(np.mean(tw_list, axis=0))
            part_weights.append(fam_w)
            names.append(name)

    if use_convex:
        names.extend(("Last-Median", "Rolling-DCA"))
        dca = _multiday_rolling_dca(dataset)
        for rows, oil, wc in ((va_df, va_o_parts, va_w_parts), (te_df, te_o_parts, te_w_parts)):
            med_oil, med_wc = rows["f_oil_med3"].to_numpy(), rows["f_wc_med3"].to_numpy()
            # lag_date is the origin_date on the multi-day grid. DCA predicts oil
            # only, so the rolling median is also its WC estimate.
            oil.extend((med_oil, dca.predict(rows.assign(anchor_oil=med_oil))))
            wc.extend((med_wc, med_wc))
        oil_weights, wc_weights = _fit_field_stacking(va_df, va_o_parts, va_w_parts, names, step_days, cutoff_date)
        va_q = stack_quantile_predictions(va_o_parts, va_w_parts, oil_weights, wc_weights, candidate_names=names)
        te_q = stack_quantile_predictions(te_o_parts, te_w_parts, oil_weights, wc_weights, candidate_names=names)
        va_oil_q, va_wc_q = va_q[:, 0], va_q[:, 1]
        te_oil_q, te_wc_q = te_q[:, 0], te_q[:, 1]
    else:
        w_norm = np.asarray(part_weights, dtype=np.float64)
        w_norm = w_norm / np.sum(w_norm)
        oil_weights = wc_weights = w_norm
        va_oil_q = np.sort(sum(wi * a for wi, a in zip(w_norm, va_o_parts, strict=True)), axis=-1)
        va_wc_q = np.sort(sum(wi * a for wi, a in zip(w_norm, va_w_parts, strict=True)), axis=-1)
        te_oil_q = np.sort(sum(wi * a for wi, a in zip(w_norm, te_o_parts, strict=True)), axis=-1)
        te_wc_q = np.sort(sum(wi * a for wi, a in zip(w_norm, te_w_parts, strict=True)), axis=-1)

    def _assemble_df(df_sub: pd.DataFrame, oq: np.ndarray, wq: np.ndarray) -> pd.DataFrame:
        out = df_sub[
            ["well", "target_date", "lag_date", "dt_days", "oil_actual", "wc_actual", "anchor_oil", "anchor_wc"]
        ].copy()
        out.insert(1, "regime", "Continuous")
        out["oil_P90_low"], out["oil_P50_mid"], out["oil_P10_high"] = oq[:, 0], oq[:, 1], oq[:, 2]
        out["wc_P90_low"], out["wc_P50_mid"], out["wc_P10_high"] = wq[:, 0], wq[:, 1], wq[:, 2]
        return _enforce_calibrated_non_crossing(out)

    val_oof_df = _assemble_df(va_df, va_oil_q, va_wc_q)
    pred_te_df = _assemble_df(te_df, te_oil_q, te_wc_q)

    cal_df = apply_causal_cqr_aci(
        pred_te_df,
        horizon_days=eff_horizon_days,
        alpha=cfg.alpha,
        aci_gamma=cfg.aci_gamma,
        warmup_df=val_oof_df,
    )
    cal_df = _enforce_calibrated_non_crossing(cal_df)

    scoreboard_df = build_test_scoreboard(cal_df)
    cal_scoreboard_df = build_calibration_scoreboard(cal_df)
    portfolio_mc_df = _multiday_portfolio_mc_df(
        cal_df,
        val_oof_df,
        step_days=step_days,
        n_sims=mc_n_sims,
        seed=cfg.mc_seed,
    )

    has_pre_inj_md = False
    if not dataset.inj_panel_df.empty:
        inj_pre_md = dataset.inj_panel_df.loc[
            pd.to_datetime(dataset.inj_panel_df["date"]) < cutoff_ts,
            "winj_rate_sm3d",
        ]
        if len(inj_pre_md) > 0 and float(inj_pre_md.to_numpy(dtype=np.float64).sum()) > 0.0:
            has_pre_inj_md = True
    feature_set = "multiday_causal_inj" if has_pre_inj_md else "multiday_causal_rates"
    extra_meta = {
        "n_train": int(tr_mask.sum()),
        "n_val": int(va_mask.sum()),
        "n_test": int(te_mask.sum()),
        "horizon_steps": int(horizon_steps),
        "eff_horizon_days": int(eff_horizon_days),
        "lookback_steps": int(lookback_steps),
        **_blend_metadata(use_convex, names, oil_weights, wc_weights),
    }
    return (
        cal_df,
        scoreboard_df,
        cal_scoreboard_df,
        portfolio_mc_df,
        pd.DataFrame(),
        pd.DataFrame(),
        feature_set,
        extra_meta,
    )


# ---------------------------------------------------------------------------
# Public Entrypoint: run_field_forecast
# ---------------------------------------------------------------------------


def _realign_dataset_cadence_pre_cutoff(dataset: FieldDataset, cutoff_date: str) -> FieldDataset:
    """Re-infer cadence/step_days strictly from pre-cutoff rows and rebuild panels if shifted."""
    cadence, step_days = _infer_cadence(
        dataset.prod_df["NPD_WELL_BORE_NAME"],
        dataset.prod_df["DATEPRD"],
        cutoff_date=cutoff_date,
    )
    if cadence == dataset.cadence and np.isclose(step_days, float(dataset.step_days), rtol=0.0, atol=1e-12):
        return dataset

    all_min_date = pd.to_datetime(dataset.prod_df["DATEPRD"]).min()
    if not dataset.inj_panel_df.empty:
        all_min_date = min(all_min_date, pd.to_datetime(dataset.inj_panel_df["date"]).min())

    default_basis = dataset.schema.input_basis if dataset.schema.input_basis in {"rate", "volume"} else "rate"
    oil_basis = str(dataset.obs_panel_df.attrs.get("oil_basis", default_basis))
    obs_panel_df = _build_obs_panel_df(
        dataset.prod_df,
        all_min_date=all_min_date,
        cadence=cadence,
        step_days=step_days,
        oil_basis=oil_basis,
    )

    inj_panel_df = dataset.inj_panel_df
    if not dataset.inj_panel_df.empty:
        wi_basis = str(dataset.inj_panel_df.attrs.get("wi_basis", default_basis))
        inj_parts: list[pd.DataFrame] = []
        for iw, grp in dataset.inj_panel_df.groupby("well", sort=True):
            gi = grp.sort_values("date").reset_index(drop=True)
            old_rate = gi["winj_rate_sm3d"].to_numpy(dtype=np.float64)
            old_dt = np.maximum(gi["dt_days"].to_numpy(dtype=np.float64), 1e-6)
            raw_wi = old_rate * old_dt if (dataset.cadence == "multi_day" and wi_basis == "volume") else old_rate
            dt_i = _compute_backward_dt_days(gi["date"], fallback_step=step_days)
            wi_rate = raw_wi / np.maximum(dt_i, 1e-6) if (cadence == "multi_day" and wi_basis == "volume") else raw_wi
            inj_parts.append(
                pd.DataFrame(
                    {
                        "well": str(iw),
                        "date": gi["date"].to_numpy(),
                        "days": gi["days"].to_numpy(dtype=np.float64),
                        "dt_days": dt_i,
                        "winj_rate_sm3d": np.maximum(wi_rate, 0.0),
                    }
                )
            )
        inj_panel_df = pd.concat(inj_parts, ignore_index=True)
        inj_panel_df["date"] = _as_dt64_ns(inj_panel_df["date"])
        inj_panel_df.attrs["wi_basis"] = wi_basis

    return replace(
        dataset,
        obs_panel_df=obs_panel_df,
        inj_panel_df=inj_panel_df,
        cadence=cadence,
        step_days=step_days,
    )


def run_field_forecast(
    dataset: FieldDataset,
    config: FieldForecastConfig | None = None,
    output_dir: Path | str | None = None,
) -> FieldForecastResult:
    """Run zero-leakage forecasting, causal CQR+ACI calibration, and Portfolio MC on a ``FieldDataset``."""
    cfg = config if config is not None else FieldForecastConfig()
    device = resolve_device(cfg.device)

    val_start, cutoff_date = _resolve_splits(
        dataset.prod_df["DATEPRD"],
        cutoff_date=cfg.cutoff_date,
        val_start=cfg.val_start,
    )
    dataset = _realign_dataset_cadence_pre_cutoff(dataset, cutoff_date)

    if dataset.cadence == "daily":
        (
            cal_df,
            scoreboard_df,
            cal_scoreboard_df,
            portfolio_mc_df,
            crmp_params_df,
            koval_params_df,
            feature_set,
            extra_meta,
        ) = _run_daily_forecast(dataset, cfg, val_start, cutoff_date, device)
    else:
        (
            cal_df,
            scoreboard_df,
            cal_scoreboard_df,
            portfolio_mc_df,
            crmp_params_df,
            koval_params_df,
            feature_set,
            extra_meta,
        ) = _run_multiday_forecast(dataset, cfg, val_start, cutoff_date, device)

    out_path: Path | None = Path(output_dir) if output_dir is not None else None
    metadata: dict[str, Any] = {
        "cadence": dataset.cadence,
        "step_days": float(dataset.step_days),
        "val_start": val_start,
        "cutoff_date": cutoff_date,
        "horizon_days": int(cfg.horizon_days),
        "feature_set": feature_set,
        "model_family": cfg.model_family,
        "smoke": bool(cfg.smoke),
        "device": str(device),
        "producers": list(dataset.producers),
        "injectors": list(dataset.injectors),
        "has_injectors": bool(dataset.has_injectors),
        "has_bhp": bool(dataset.has_bhp),
        "has_surface_sensors": bool(dataset.has_surface_sensors),
        "has_uptime": bool(dataset.has_uptime),
        **extra_meta,
    }

    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        atomic_write_csv(cal_df, out_path / "calibrated_predictions.csv", index=False)
        atomic_write_csv(scoreboard_df, out_path / "test_scoreboard.csv", index=False)
        atomic_write_csv(cal_scoreboard_df, out_path / "calibration_scoreboard.csv", index=False)
        atomic_write_csv(portfolio_mc_df, out_path / "portfolio_mc.csv", index=False)
        atomic_write_json(metadata, out_path / "run_metadata.json")
        if not crmp_params_df.empty:
            atomic_write_csv(crmp_params_df, out_path / "crmp_parameters.csv", index=False)
        if not koval_params_df.empty:
            atomic_write_csv(koval_params_df, out_path / "koval_parameters.csv", index=False)

    return FieldForecastResult(
        cadence=dataset.cadence,
        step_days=float(dataset.step_days),
        cutoff_date=cutoff_date,
        val_start=val_start,
        horizon_days=int(cfg.horizon_days),
        feature_set=feature_set,
        predictions_df=cal_df,
        scoreboard_df=scoreboard_df,
        calibration_scoreboard_df=cal_scoreboard_df,
        portfolio_mc_df=portfolio_mc_df,
        crmp_params_df=crmp_params_df,
        koval_params_df=koval_params_df,
        metadata=metadata,
        output_dir=out_path,
    )
