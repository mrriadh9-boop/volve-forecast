"""Multi-horizon benchmark, multi-origin backtest, and summary report generation."""

from __future__ import annotations

import hashlib
import json
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch.nn as nn
from sklearn.metrics import mean_absolute_error

from volve.calibration import apply_causal_cqr_aci
from volve.config import PipelineConfig, resolve_device, resolve_horizon_config, seed_everything
from volve.features import (
    PreCutoffScaler,
    build_horizon_dataset,
    build_target_feature_slices,
    invert_predictions,
    make_targets,
    slice_features_for_target,
)
from volve.io_utils import atomic_write_text
from volve.metrics import (
    _hash_pruning_spec,
    _preds_to_df,
    atomic_save_csv,
    block_bootstrap_ci,
    compute_well_mase,
    hydrate_artifact,
    sync_artifact,
)
from volve.models import (
    PooledQuantileHistGBR,
    QuantileMultiWellGRU,
    QuantileMultiWellTCN,
    SingleTargetQuantileGRU,
    SingleTargetQuantileTCN,
    blend_quantile_predictions,
    predict_torch_model,
    train_torch_model,
)
from volve.physics import (
    CRMPModel,
    KovalFractionalFlowModel,
    predict_crmp_koval_baseline,
)


def merge_horizon_benchmark_df(
    existing_df: pd.DataFrame,
    new_df: pd.DataFrame,
    cfg: PipelineConfig,
) -> pd.DataFrame:
    """Replace only horizons present in `new_df` inside `existing_df` and annotate routing columns."""
    new_h_num = pd.to_numeric(new_df["Horizon (days)"], errors="coerce")
    new_valid = new_h_num.notna() & np.isfinite(new_h_num.to_numpy(dtype=np.float64))
    new_clean = new_df.loc[new_valid].copy()
    new_h = set(new_h_num.loc[new_valid].astype(int).tolist())

    exist_h_num = pd.to_numeric(existing_df["Horizon (days)"], errors="coerce")
    exist_valid = exist_h_num.notna() & np.isfinite(exist_h_num.to_numpy(dtype=np.float64))
    kept_mask = exist_valid & ~exist_h_num.isin(new_h)
    kept = existing_df.loc[kept_mask].copy()
    if len(kept) > 0:
        kept_h_ints = exist_h_num.loc[kept_mask].astype(int).tolist()
        if "Config" not in kept.columns:
            kept.insert(
                list(kept.columns).index("Scope") + 1 if "Scope" in kept.columns else len(kept.columns),
                "Config",
                [resolve_horizon_config(cfg, h)["config_label"] for h in kept_h_ints],
            )
        else:
            kept["Config"] = [
                resolve_horizon_config(cfg, h)["config_label"] if pd.isna(c) else str(c)
                for h, c in zip(kept_h_ints, kept["Config"], strict=True)
            ]
        if "Feature_Set" not in kept.columns:
            kept.insert(
                list(kept.columns).index("Config") + 1,
                "Feature_Set",
                [resolve_horizon_config(cfg, h)["feature_set"] for h in kept_h_ints],
            )
        else:
            kept["Feature_Set"] = [
                resolve_horizon_config(cfg, h)["feature_set"] if pd.isna(f) else str(f)
                for h, f in zip(kept_h_ints, kept["Feature_Set"], strict=True)
            ]

    merged = pd.concat([kept, new_clean], ignore_index=True)
    scope_order = {"Continuous": 0, "All 5 wells": 1}
    merged["_h_sort"] = pd.to_numeric(merged["Horizon (days)"], errors="coerce").fillna(9999).astype(int)
    merged["_s_sort"] = merged["Scope"].astype(str).map(scope_order).fillna(99).astype(int)
    merged = merged.sort_values(["_h_sort", "_s_sort"]).drop(columns=["_h_sort", "_s_sort"]).reset_index(drop=True)
    return merged


def run_horizon_benchmark(
    prod_all: pd.DataFrame,
    field_wi_df: pd.DataFrame,
    cfg: PipelineConfig,
    well_regime_ref: dict[str, str],
    resume: bool = False,
    sync_dir: Path | None = None,
    inj_df: pd.DataFrame | None = None,
    horizons_override: Sequence[int] | None = None,
    smoke: bool = False,
    n_boot: int | None = None,
    merge_existing_ci: bool = False,
) -> pd.DataFrame:
    """Multi-horizon forecast decay benchmark with pre-cutoff horizon routing, MASE, and paired CIs."""
    device = resolve_device(cfg.model.device)
    horizons_to_run = (
        tuple(int(h) for h in horizons_override)
        if horizons_override is not None
        else tuple(int(h) for h in cfg.model.horizons)
    )
    n_boot_eff = int(n_boot) if n_boot is not None else (50 if smoke else 1000)
    needs_v3 = any(resolve_horizon_config(cfg, H)["feature_set"] == "v3_crm_physics" for H in horizons_to_run)

    crmp_tr = koval_tr = crmp_pre = koval_pre = None
    refine_tau_h = bool(cfg.features.crmp_refine_tau)
    throughput_mode_h = str(cfg.features.koval_throughput_mode)
    k_ridge_h = float(cfg.features.koval_k_ridge)
    prspec_hash_h = _hash_pruning_spec(cfg.model.cv_pruning_spec)
    if inj_df is not None:
        crmp_pre = CRMPModel(refine_tau=refine_tau_h).fit(prod_all, inj_df, fit_cutoff=cfg.splits.test_cutoff)
        koval_pre = KovalFractionalFlowModel(
            throughput_mode=throughput_mode_h,
            k_ridge=k_ridge_h,
        ).fit(prod_all, crmp_pre, inj_df, fit_cutoff=cfg.splits.test_cutoff)
        if needs_v3:
            crmp_tr = CRMPModel(refine_tau=refine_tau_h).fit(prod_all, inj_df, fit_cutoff=cfg.splits.val_start)
            koval_tr = KovalFractionalFlowModel(
                throughput_mode=throughput_mode_h,
                k_ridge=k_ridge_h,
            ).fit(prod_all, crmp_tr, inj_df, fit_cutoff=cfg.splits.val_start)

    rows: list[dict[str, Any]] = []
    ci_rows: list[dict[str, Any]] = []
    for H in horizons_to_run:
        h_cfg = resolve_horizon_config(cfg, H)
        h_label = str(h_cfg["config_label"])
        h_fs = str(h_cfg["feature_set"])
        decoupled = bool(h_cfg["decoupled_targets"])
        oil_pr = str(h_cfg["oil_pruning_preset"])
        wc_pr = str(h_cfg["wc_pruning_preset"])
        oil_mono = bool(h_cfg["oil_monotonic_quantiles"])
        wc_mono = bool(h_cfg["wc_monotonic_quantiles"])
        wc_reg = float(h_cfg["wc_physics_reg_weight"])
        wc_drop_tol = float(h_cfg["wc_physics_drop_tol"])
        wc_tm = str(h_cfg["wc_target_mode"])
        wc_bound: float | None = h_cfg.get("wc_residual_bound")
        wc_bw: tuple[float, float, float] | None = h_cfg.get("wc_blend_weights")
        mono_map = {"oil": oil_mono, "wc": wc_mono}

        sig_base_h = (
            f"tm={cfg.features.target_mode}|wctm={wc_tm}|wcb={wc_bound}|wcbw={wc_bw}|fs={h_fs}|dec={decoupled}|"
            f"opr={oil_pr}|wpr={wc_pr}|omono={oil_mono}|wmono={wc_mono}|wreg={wc_reg}|"
            f"rtau={refine_tau_h}|ktm={throughput_mode_h}|kridge={k_ridge_h}|prspec={prspec_hash_h}|"
            f"seeds={cfg.model.horizon_seeds}|ep={cfg.model.horizon_max_epochs}|"
            f"w=({cfg.model.blend_gru_weight},{cfg.model.blend_tcn_weight},{cfg.model.blend_gbr_weight})"
        )
        sig_h = hashlib.sha256(f"{sig_base_h}|H={H}".encode()).hexdigest()[:12]
        ckpt_path = cfg.paths.models_dir / f"horizon_ckpt_H{H}_{sig_h}.csv"
        ci_ckpt_path = cfg.paths.models_dir / f"horizon_ci_ckpt_H{H}_{sig_h}.csv"
        print(
            f"  [Horizons] H={H}d -> config={h_label} | fs={h_fs} | decoupled={decoupled} | "
            f"wctm={wc_tm} | wcb={wc_bound} | oil={oil_pr}/mono={oil_mono} | wc={wc_pr}/mono={wc_mono}",
            flush=True,
        )
        if resume:
            hydrate_artifact(ckpt_path, cfg.paths.models_dir, sync_dir)
            hydrate_artifact(ci_ckpt_path, cfg.paths.models_dir, sync_dir)
            if ckpt_path.exists():
                cached_df = pd.read_csv(ckpt_path)
                if "Config" not in cached_df.columns:
                    cached_df.insert(
                        list(cached_df.columns).index("Scope") + 1
                        if "Scope" in cached_df.columns
                        else len(cached_df.columns),
                        "Config",
                        h_label,
                    )
                if "Feature_Set" not in cached_df.columns:
                    cached_df.insert(
                        list(cached_df.columns).index("Config") + 1,
                        "Feature_Set",
                        h_fs,
                    )
                rows.extend(cached_df.to_dict(orient="records"))
                if ci_ckpt_path.exists():
                    ci_rows.extend(pd.read_csv(ci_ckpt_path).to_dict(orient="records"))
                print(f"  [resume] Loaded horizon H={H}d from {ckpt_path.name}", flush=True)
                continue

        use_v3_h = h_fs == "v3_crm_physics"
        ds_h = build_horizon_dataset(
            prod_all,
            field_wi_df,
            horizon_days=H,
            feature_set=h_fs,
            seq_len=cfg.features.seq_len,
            lag_tolerance_days=cfg.features.lag_tolerance_days,
            min_well_samples=cfg.features.min_well_samples,
            min_on_stream_hrs=cfg.features.min_on_stream_hrs,
            excluded_producers=cfg.features.excluded_producers,
            inj_df=inj_df if use_v3_h else None,
            crmp_model=crmp_tr if use_v3_h else None,
            koval_model=koval_tr if use_v3_h else None,
        )
        assert "15/9-F-5" not in ds_h.meta["well"].unique(), "15/9-F-5 leaked into horizon benchmark!"

        td = ds_h.meta["target_date"]
        tr_m = (td < pd.Timestamp(cfg.splits.val_start)).to_numpy()
        va_m = ((td >= pd.Timestamp(cfg.splits.val_start)) & (td < pd.Timestamp(cfg.splits.test_cutoff))).to_numpy()
        te_m = (td >= pd.Timestamp(cfg.splits.test_cutoff)).to_numpy()
        tr_g = tr_m | va_m

        # Pre-cutoff per-well oil series for scale-free MASE denominator
        in_sample_oil_by_well: dict[str, np.ndarray] = {}
        for w_name, g_pre in ds_h.meta.loc[tr_g].groupby("well"):
            g_s = g_pre.sort_values("target_date")
            in_sample_oil_by_well[str(w_name)] = g_s["oil_actual"].to_numpy(dtype=np.float64)

        scaler_h = PreCutoffScaler().fit(
            ds_h,
            fit_mask=tr_m,
            regime_mask=tr_g,
            cutoff_date=cfg.splits.test_cutoff,
            shutin_threshold=cfg.features.regime_shutin_threshold,
        )
        xs_h, st_h, wt_h, _ = scaler_h.transform(ds_h)
        Y_h = make_targets(
            ds_h.meta,
            target_mode=cfg.features.target_mode,
            wc_target_mode=wc_tm,
            wc_residual_bound=wc_bound,
        )
        slices_h = build_target_feature_slices(
            ds_h.seq_feature_names,
            ds_h.static_feature_names,
            len(scaler_h.well_names),
            list(ds_h.X_tab.columns),
            pruning_preset="none",
            oil_pruning_preset=oil_pr,
            wc_pruning_preset=wc_pr,
            custom_pruning_spec=cfg.model.cv_pruning_spec,
        )

        # Pooled Quantile HistGBR (P50 used for point error)
        gbr_h = PooledQuantileHistGBR(quantiles=cfg.model.quantiles, random_state=42)
        gbr_h.fit(
            ds_h.X_tab.loc[tr_g],
            Y_h[tr_g],
            sample_weight=wt_h[tr_g],
            oil_feature_cols=slices_h["oil"].tab_cols if decoupled else None,
            wc_feature_cols=slices_h["wc"].tab_cols if decoupled else None,
        )
        gbr_pred_q = gbr_h.predict(ds_h.X_tab.loc[te_m])

        # GRU ensemble (joint or asymmetric decoupled) with pre-instantiation seeding
        if decoupled:
            tgt_preds = []
            for t_name, t_col in (("oil", 0), ("wc", 1)):
                t_mono = mono_map[t_name]
                t_bound = wc_bound if t_name == "wc" else None
                xs_t, st_t, _ = slice_features_for_target(xs_h, st_h, ds_h.X_tab, slices_h[t_name])
                s_preds = []
                for sd in cfg.model.horizon_seeds:
                    sd_eff = sd + (1000 if t_name == "wc" else 0)
                    seed_everything(sd_eff, deterministic=True)
                    mh: nn.Module = SingleTargetQuantileGRU(
                        xs_t.shape[2],
                        st_t.shape[1],
                        hidden=cfg.model.hidden_size,
                        num_layers=cfg.model.num_layers,
                        n_q=len(cfg.model.quantiles),
                        gru_dropout=cfg.model.gru_dropout,
                        head_dropout=cfg.model.head_dropout,
                        monotonic_quantiles=t_mono,
                        wc_residual_bound=t_bound,
                    )
                    mh, _ = train_torch_model(
                        mh,
                        xs_t[tr_m],
                        st_t[tr_m],
                        Y_h[tr_m, t_col],
                        wt_h[tr_m],
                        xs_t[va_m],
                        st_t[va_m],
                        Y_h[va_m, t_col],
                        cfg.model,
                        device=device,
                        is_quantile=True,
                        seed=sd_eff,
                        max_epochs=cfg.model.horizon_max_epochs,
                        early_stop_patience=cfg.model.horizon_early_stop_patience,
                        lr_patience=cfg.model.horizon_lr_patience,
                        wc_physics_reg_weight=wc_reg if t_name == "wc" else 0.0,
                        wc_physics_drop_tol=wc_drop_tol,
                        target_kind=t_name,
                    )
                    pr_t, _ = predict_torch_model(mh, xs_t[te_m], st_t[te_m], device)
                    s_preds.append(pr_t)
                pm = np.mean(s_preds, axis=0)
                tgt_preds.append(pm if t_mono else np.sort(pm, axis=-1))
            gru_pred_q = np.stack(tgt_preds, axis=1).astype(np.float32)
        else:
            seed_preds = []
            for sd in cfg.model.horizon_seeds:
                seed_everything(sd, deterministic=True)
                mh = QuantileMultiWellGRU(
                    xs_h.shape[2],
                    st_h.shape[1],
                    hidden=cfg.model.hidden_size,
                    num_layers=cfg.model.num_layers,
                    n_q=len(cfg.model.quantiles),
                    gru_dropout=cfg.model.gru_dropout,
                    head_dropout=cfg.model.head_dropout,
                    wc_residual_bound=wc_bound,
                )
                mh, _ = train_torch_model(
                    mh,
                    xs_h[tr_m],
                    st_h[tr_m],
                    Y_h[tr_m],
                    wt_h[tr_m],
                    xs_h[va_m],
                    st_h[va_m],
                    Y_h[va_m],
                    cfg.model,
                    device=device,
                    is_quantile=True,
                    seed=sd,
                    max_epochs=cfg.model.horizon_max_epochs,
                    early_stop_patience=cfg.model.horizon_early_stop_patience,
                    lr_patience=cfg.model.horizon_lr_patience,
                    wc_physics_reg_weight=wc_reg,
                    wc_physics_drop_tol=wc_drop_tol,
                    target_kind="joint",
                )
                pr_h, _ = predict_torch_model(mh, xs_h[te_m], st_h[te_m], device)
                seed_preds.append(pr_h)
            gru_pred_q = np.sort(np.mean(seed_preds, axis=0), axis=-1)

        m_te_h = ds_h.meta.loc[te_m].copy().reset_index(drop=True)
        m_te_h["regime"] = m_te_h["well"].map(well_regime_ref).fillna("Continuous")

        oil_gbr, wc_gbr = invert_predictions(
            gbr_pred_q, m_te_h, target_mode=cfg.features.target_mode, wc_target_mode=wc_tm, wc_residual_bound=wc_bound
        )
        oil_gru, wc_gru = invert_predictions(
            gru_pred_q, m_te_h, target_mode=cfg.features.target_mode, wc_target_mode=wc_tm, wc_residual_bound=wc_bound
        )
        m_te_h["oil_gbr"] = oil_gbr[:, 1]
        m_te_h["wc_gbr"] = wc_gbr[:, 1]
        m_te_h["oil_gru"] = oil_gru[:, 1]
        m_te_h["wc_gru"] = wc_gru[:, 1]

        has_phys = False
        if inj_df is not None and crmp_pre is not None and koval_pre is not None:
            phys_te = predict_crmp_koval_baseline(m_te_h, prod_all, inj_df, crmp_pre, koval_pre)
            m_te_h["oil_phys"] = phys_te["crm_q_oil_pred"].to_numpy(dtype=np.float64)
            m_te_h["wc_phys"] = phys_te["koval_wc_pred"].to_numpy(dtype=np.float64)
            has_phys = True

        blend_wg = cfg.model.blend_gru_weight
        blend_wt = cfg.model.blend_tcn_weight
        blend_wb = cfg.model.blend_gbr_weight
        if blend_wt > 0.0:
            if decoupled:
                tcn_tgts = []
                for t_name, t_col in (("oil", 0), ("wc", 1)):
                    t_mono = mono_map[t_name]
                    t_bound = wc_bound if t_name == "wc" else None
                    xs_t, st_t, _ = slice_features_for_target(xs_h, st_h, ds_h.X_tab, slices_h[t_name])
                    ts_preds = []
                    for sd in cfg.model.horizon_seeds:
                        sd_eff = sd + (1000 if t_name == "wc" else 0)
                        seed_everything(sd_eff, deterministic=False)
                        mt: nn.Module = SingleTargetQuantileTCN(
                            xs_t.shape[2],
                            st_t.shape[1],
                            hidden=48,
                            dilations=(1, 2, 4),
                            n_q=len(cfg.model.quantiles),
                            dropout=0.2,
                            head_dropout=0.15,
                            monotonic_quantiles=t_mono,
                            wc_residual_bound=t_bound,
                        )
                        mt, _ = train_torch_model(
                            mt,
                            xs_t[tr_m],
                            st_t[tr_m],
                            Y_h[tr_m, t_col],
                            wt_h[tr_m],
                            xs_t[va_m],
                            st_t[va_m],
                            Y_h[va_m, t_col],
                            cfg.model,
                            device=device,
                            is_quantile=True,
                            seed=sd_eff,
                            max_epochs=cfg.model.horizon_max_epochs,
                            early_stop_patience=cfg.model.horizon_early_stop_patience,
                            lr_patience=cfg.model.horizon_lr_patience,
                            wc_physics_reg_weight=wc_reg if t_name == "wc" else 0.0,
                            wc_physics_drop_tol=wc_drop_tol,
                            target_kind=t_name,
                        )
                        pt_t, _ = predict_torch_model(mt, xs_t[te_m], st_t[te_m], device)
                        ts_preds.append(pt_t)
                    pm = np.mean(ts_preds, axis=0)
                    tcn_tgts.append(pm if t_mono else np.sort(pm, axis=-1))
                tcn_pred_q = np.stack(tcn_tgts, axis=1).astype(np.float32)
            else:
                tcn_seeds_h = []
                for sd in cfg.model.horizon_seeds:
                    seed_everything(sd, deterministic=False)
                    mt = QuantileMultiWellTCN(
                        xs_h.shape[2],
                        st_h.shape[1],
                        hidden=48,
                        dilations=(1, 2, 4),
                        n_q=len(cfg.model.quantiles),
                        dropout=0.2,
                        head_dropout=0.15,
                        wc_residual_bound=wc_bound,
                    )
                    mt, _ = train_torch_model(
                        mt,
                        xs_h[tr_m],
                        st_h[tr_m],
                        Y_h[tr_m],
                        wt_h[tr_m],
                        xs_h[va_m],
                        st_h[va_m],
                        Y_h[va_m],
                        cfg.model,
                        device=device,
                        is_quantile=True,
                        seed=sd,
                        max_epochs=cfg.model.horizon_max_epochs,
                        early_stop_patience=cfg.model.horizon_early_stop_patience,
                        lr_patience=cfg.model.horizon_lr_patience,
                        wc_physics_reg_weight=wc_reg,
                        wc_physics_drop_tol=wc_drop_tol,
                        target_kind="joint",
                    )
                    pt_h, _ = predict_torch_model(mt, xs_h[te_m], st_h[te_m], device)
                    tcn_seeds_h.append(pt_h)
                tcn_pred_q = np.sort(np.mean(tcn_seeds_h, axis=0), axis=-1)
            bl_q = blend_quantile_predictions(
                [gru_pred_q, tcn_pred_q, gbr_pred_q],
                [blend_wg, blend_wt, blend_wb],
                wc_weights=wc_bw,
            )
            oil_bl, wc_bl = invert_predictions(
                bl_q, m_te_h, target_mode=cfg.features.target_mode, wc_target_mode=wc_tm, wc_residual_bound=wc_bound
            )
            m_te_h["oil_blend"] = oil_bl[:, 1]
            m_te_h["wc_blend"] = wc_bl[:, 1]
            has_blend = True
        elif 0.0 < blend_wg < 1.0:
            wc_wb_pair = (wc_bw[0], wc_bw[2]) if wc_bw is not None else None
            bl_q = blend_quantile_predictions(
                [gru_pred_q, gbr_pred_q],
                [blend_wg, 1.0 - blend_wg],
                wc_weights=wc_wb_pair,
            )
            oil_bl, wc_bl = invert_predictions(
                bl_q, m_te_h, target_mode=cfg.features.target_mode, wc_target_mode=wc_tm, wc_residual_bound=wc_bound
            )
            m_te_h["oil_blend"] = oil_bl[:, 1]
            m_te_h["wc_blend"] = wc_bl[:, 1]
            has_blend = True
        else:
            has_blend = False

        ens_oil_col = "oil_blend" if has_blend else "oil_gru"
        ens_wc_col = "wc_blend" if has_blend else "wc_gru"

        h_rows = []
        h_ci_rows = []
        for scope_name, sub_df in [
            ("Continuous", m_te_h[m_te_h["regime"] == "Continuous"]),
            ("All 5 wells", m_te_h),
        ]:
            o_nai, o_gbr, o_gru, o_bl, o_ph, o_mase = [], [], [], [], [], []
            w_nai, w_gbr, w_gru, w_bl, w_ph = [], [], [], [], []
            for w_name, gw in sub_df.groupby("well"):
                ao = max(float(gw["oil_actual"].mean()), 1e-6)
                o_nai.append(mean_absolute_error(gw["oil_actual"], gw["anchor_oil"]) / ao * 100.0)
                o_gbr.append(mean_absolute_error(gw["oil_actual"], gw["oil_gbr"]) / ao * 100.0)
                o_gru.append(mean_absolute_error(gw["oil_actual"], gw["oil_gru"]) / ao * 100.0)
                o_mase.append(
                    compute_well_mase(
                        gw["oil_actual"],
                        gw[ens_oil_col],
                        in_sample_oil_by_well.get(str(w_name), np.array([], dtype=np.float64)),
                        seasonal_lag=1,
                    )
                )
                w_nai.append(mean_absolute_error(gw["wc_actual"], gw["anchor_wc"]) * 100.0)
                w_gbr.append(mean_absolute_error(gw["wc_actual"], gw["wc_gbr"]) * 100.0)
                w_gru.append(mean_absolute_error(gw["wc_actual"], gw["wc_gru"]) * 100.0)
                if has_blend:
                    o_bl.append(mean_absolute_error(gw["oil_actual"], gw["oil_blend"]) / ao * 100.0)
                    w_bl.append(mean_absolute_error(gw["wc_actual"], gw["wc_blend"]) * 100.0)
                if has_phys:
                    o_ph.append(mean_absolute_error(gw["oil_actual"], gw["oil_phys"]) / ao * 100.0)
                    w_ph.append(mean_absolute_error(gw["wc_actual"], gw["wc_phys"]) * 100.0)

            if not o_nai:
                continue
            on_m, og_m, or_m = float(np.mean(o_nai)), float(np.mean(o_gbr)), float(np.mean(o_gru))
            mase_arr = np.asarray(o_mase, dtype=np.float64)
            mase_val = float(np.nanmean(mase_arr)) if np.isfinite(mase_arr).any() else float("nan")
            row: dict[str, Any] = {
                "Horizon (days)": H,
                "Scope": scope_name,
                "Config": h_label,
                "Feature_Set": h_fs,
                "Test Rows": int(len(sub_df)),
                "Oil Naive (%)": on_m,
                "Oil Q-HistGBR (%)": og_m,
                "Oil Q-GRU (%)": or_m,
                "GRU vs Naive (%)": (1.0 - or_m / on_m) * 100.0 if on_m > 1e-12 else np.nan,
                "Oil MASE": mase_val,
                "WC Naive (pts)": float(np.mean(w_nai)) if w_nai else np.nan,
                "WC Q-HistGBR (pts)": float(np.mean(w_gbr)) if w_gbr else np.nan,
                "WC Q-GRU (pts)": float(np.mean(w_gru)) if w_gru else np.nan,
            }
            if has_phys:
                row["Oil CRMP+Koval (%)"] = float(np.mean(o_ph)) if o_ph else np.nan
                row["WC Koval (pts)"] = float(np.mean(w_ph)) if w_ph else np.nan
            if has_blend:
                ob_m = float(np.mean(o_bl)) if o_bl else np.nan
                row["Oil Blend (%)"] = ob_m
                row["Blend vs Naive (%)"] = (
                    (1.0 - ob_m / on_m) * 100.0 if (on_m > 1e-12 and np.isfinite(ob_m)) else np.nan
                )
                row["WC Blend (pts)"] = float(np.mean(w_bl)) if w_bl else np.nan
            h_rows.append(row)

            # Paired 7-day block bootstrap CIs for Naive - Ensemble margin
            def _oil_margin(g: pd.DataFrame, _col: str = ens_oil_col) -> float:
                n_e, m_e = [], []
                for _, gw in g.groupby("well"):
                    denom = max(float(gw["oil_actual"].mean()), 1e-6)
                    n_e.append(mean_absolute_error(gw["oil_actual"], gw["anchor_oil"]) / denom * 100.0)
                    m_e.append(mean_absolute_error(gw["oil_actual"], gw[_col]) / denom * 100.0)
                return float(np.mean(n_e) - np.mean(m_e)) if n_e else float("nan")

            def _wc_margin(g: pd.DataFrame, _col: str = ens_wc_col) -> float:
                n_e, m_e = [], []
                for _, gw in g.groupby("well"):
                    n_e.append(mean_absolute_error(gw["wc_actual"], gw["anchor_wc"]) * 100.0)
                    m_e.append(mean_absolute_error(gw["wc_actual"], gw[_col]) * 100.0)
                return float(np.mean(n_e) - np.mean(m_e)) if n_e else float("nan")

            for m_label, m_fn in (
                ("Oil Naive - Ensemble Margin (% pts)", _oil_margin),
                ("WC Naive - Ensemble Margin (pts)", _wc_margin),
            ):
                pt, lo, hi = block_bootstrap_ci(sub_df, m_fn, block_days=7, n_boot=n_boot_eff, seed=42)
                h_ci_rows.append(
                    {
                        "Horizon (days)": int(H),
                        "Scope": scope_name,
                        "Metric": m_label,
                        "Estimate": pt,
                        "CI_95_Low": lo,
                        "CI_95_High": hi,
                        "N_Boot": int(n_boot_eff),
                        "Block_Days": 7,
                    }
                )

        if resume or sync_dir is not None:
            atomic_save_csv(pd.DataFrame(h_rows), ckpt_path)
            sync_artifact(ckpt_path, cfg.paths.models_dir, sync_dir)
            if h_ci_rows:
                atomic_save_csv(pd.DataFrame(h_ci_rows), ci_ckpt_path)
                sync_artifact(ci_ckpt_path, cfg.paths.models_dir, sync_dir)
        rows.extend(h_rows)
        ci_rows.extend(h_ci_rows)
        print(f"Completed Horizon H={H}d ({int(te_m.sum())} blind test rows, {len(ds_h.well_names)} wells)", flush=True)

    # Save paired multi-horizon bootstrap CIs (supporting --merge-existing)
    if ci_rows:
        ci_new = pd.DataFrame(ci_rows)
        ci_path = cfg.paths.tables_dir / "horizon_bootstrap_cis.csv"
        if merge_existing_ci and ci_path.exists():
            ci_old = pd.read_csv(ci_path)
            old_h_num = pd.to_numeric(ci_old["Horizon (days)"], errors="coerce")
            old_valid = old_h_num.notna() & np.isfinite(old_h_num.to_numpy(dtype=np.float64))
            new_hs = set(pd.to_numeric(ci_new["Horizon (days)"], errors="coerce").dropna().astype(int).tolist())
            ci_kept = ci_old.loc[old_valid & ~old_h_num.isin(new_hs)].copy()
            ci_out = pd.concat([ci_kept, ci_new], ignore_index=True) if len(ci_kept) > 0 else ci_new
            ci_out = ci_out.sort_values(["Horizon (days)", "Scope", "Metric"]).reset_index(drop=True)
        else:
            ci_out = ci_new.sort_values(["Horizon (days)", "Scope", "Metric"]).reset_index(drop=True)
        atomic_save_csv(ci_out, ci_path)

    return pd.DataFrame(rows)


DEFAULT_MULTI_ORIGINS: tuple[tuple[str, str, bool], ...] = (
    ("2014-03-01", "2014-06-01", False),  # pre-CV
    ("2014-09-01", "2014-12-01", True),  # CV Fold 1
    ("2015-03-01", "2015-06-01", True),  # CV Fold 3
    ("2015-06-01", "2015-12-01", False),  # blind early
    ("2015-12-01", "2016-09-17", False),  # blind late (inclusive)
)


def run_multi_origin_backtest(
    prod_all: pd.DataFrame,
    field_wi_df: pd.DataFrame,
    inj_df: pd.DataFrame | None,
    cfg: PipelineConfig,
    smoke: bool = False,
    origins: Sequence[tuple[str, str, bool]] | None = None,
    sync_dir: Path | None = None,
) -> pd.DataFrame:
    """Run expanding multi-origin backtest refitting scalers, physics, and models strictly < origin_date."""
    device = resolve_device(cfg.model.device)
    cfg.paths.ensure_dirs()
    origin_list = list(origins) if origins is not None else list(DEFAULT_MULTI_ORIGINS)
    seeds_use = (42,) if smoke else tuple(cfg.model.ensemble_seeds)
    max_ep = 3 if smoke else int(cfg.model.max_epochs)
    es_pat = 2 if smoke else int(cfg.model.early_stop_patience)
    lr_pat = 1 if smoke else int(cfg.model.lr_patience)

    wg = float(cfg.model.blend_gru_weight)
    wt = float(cfg.model.blend_tcn_weight)
    wb = float(cfg.model.blend_gbr_weight)
    if wg + wt + wb <= 0.0:
        wg, wt, wb = 1.0, 0.0, 0.0
    wc_bw_raw = getattr(cfg.model, "wc_blend_weights", None)
    if wc_bw_raw is None:
        wc_bw_raw = resolve_horizon_config(cfg, cfg.features.horizon_days).get("wc_blend_weights")
    wc_bw: tuple[float, float, float] | None = (
        (float(wc_bw_raw[0]), float(wc_bw_raw[1]), float(wc_bw_raw[2])) if wc_bw_raw is not None else None
    )

    fs = str(cfg.features.feature_set)
    tm = str(cfg.features.target_mode)
    wc_tm = str(cfg.features.wc_target_mode)
    wc_bound: float | None = (
        float(cfg.features.wc_residual_bound)
        if cfg.features.wc_residual_bound is not None
        else (0.15 if wc_tm == "koval_residual_bounded" else None)
    )
    decoupled = bool(cfg.model.decoupled_targets)
    oil_pr = cfg.model.resolved_oil_pruning() if decoupled else "none"
    wc_pr = cfg.model.resolved_wc_pruning() if decoupled else "none"
    oil_mono = cfg.model.resolved_oil_monotonic() if decoupled else False
    wc_mono = cfg.model.resolved_wc_monotonic() if decoupled else False
    mono_map = {"oil": oil_mono, "wc": wc_mono}
    wc_phys_reg = float(cfg.model.wc_physics_reg_weight)
    wc_drop_tol = float(cfg.model.wc_physics_drop_tol)

    rows: list[dict[str, Any]] = []
    n_origins = len(origin_list)
    for oi, (orig_str, end_str, in_cv_window) in enumerate(origin_list):
        orig_ts = pd.Timestamp(orig_str)
        end_ts = pd.Timestamp(end_str)
        is_last = oi == (n_origins - 1)

        crmp_o: CRMPModel | None = None
        koval_o: KovalFractionalFlowModel | None = None
        if fs == "v3_crm_physics":
            if inj_df is None:
                raise ValueError("feature_set='v3_crm_physics' requires inj_df for multi-origin backtest.")
            crmp_o = CRMPModel(refine_tau=cfg.features.crmp_refine_tau).fit(prod_all, inj_df, fit_cutoff=orig_str)
            koval_o = KovalFractionalFlowModel(
                throughput_mode=cfg.features.koval_throughput_mode,
                k_ridge=cfg.features.koval_k_ridge,
            ).fit(prod_all, crmp_o, inj_df, fit_cutoff=orig_str)
            assert pd.Timestamp(crmp_o.fit_cutoff) <= orig_ts
            assert pd.Timestamp(koval_o.fit_cutoff) <= orig_ts

        ds_o = build_horizon_dataset(
            prod_all,
            field_wi_df,
            horizon_days=cfg.features.horizon_days,
            feature_set=fs,
            seq_len=cfg.features.seq_len,
            lag_tolerance_days=cfg.features.lag_tolerance_days,
            min_well_samples=cfg.features.min_well_samples,
            min_on_stream_hrs=cfg.features.min_on_stream_hrs,
            excluded_producers=cfg.features.excluded_producers,
            inj_df=inj_df if fs == "v3_crm_physics" else None,
            crmp_model=crmp_o,
            koval_model=koval_o,
        )

        td = pd.to_datetime(ds_o.meta["target_date"])
        outer_tr = (td < orig_ts).to_numpy()
        eval_m = ((td >= orig_ts) & (td <= end_ts if is_last else td < end_ts)).to_numpy()
        if int(outer_tr.sum()) < 20 or int(eval_m.sum()) < 5:
            warnings.warn(
                f"Skipping origin {orig_str}..{end_str}: insufficient rows (train={int(outer_tr.sum())}, eval={int(eval_m.sum())}).",
                UserWarning,
                stacklevel=2,
            )
            continue

        assert pd.to_datetime(ds_o.meta.loc[outer_tr, "target_date"]).max() < orig_ts, (
            f"Multi-origin leakage: outer_tr max date >= origin {orig_str}"
        )

        # Strictly pre-origin inner early-stopping split
        es_start = orig_ts - pd.Timedelta(days=60)
        inner_tr = (td < es_start).to_numpy()
        inner_es = ((td >= es_start) & (td < orig_ts)).to_numpy()
        if int(inner_tr.sum()) < 15 or int(inner_es.sum()) < 5:
            tr_dates_sorted = np.sort(td.loc[outer_tr].unique())
            split_idx = max(1, int(0.8 * len(tr_dates_sorted)))
            cut_es = pd.Timestamp(tr_dates_sorted[split_idx])
            inner_tr = (td < cut_es).to_numpy()
            inner_es = ((td >= cut_es) & (td < orig_ts)).to_numpy()

        assert pd.to_datetime(ds_o.meta.loc[inner_tr, "target_date"]).max() < orig_ts
        assert pd.to_datetime(ds_o.meta.loc[inner_es, "target_date"]).max() < orig_ts

        scaler_o = PreCutoffScaler().fit(
            ds_o,
            fit_mask=inner_tr,
            regime_mask=outer_tr,
            cutoff_date=orig_str,
            shutin_threshold=cfg.features.regime_shutin_threshold,
        )
        xs_o, st_o, wt_o, reg_o = scaler_o.transform(ds_o)
        Y_o = make_targets(
            ds_o.meta,
            target_mode=tm,
            wc_target_mode=wc_tm,
            wc_residual_bound=wc_bound,
        )
        slices_o = build_target_feature_slices(
            ds_o.seq_feature_names,
            ds_o.static_feature_names,
            len(scaler_o.well_names),
            list(ds_o.X_tab.columns),
            pruning_preset="none",
            oil_pruning_preset=oil_pr,
            wc_pruning_preset=wc_pr,
            custom_pruning_spec=cfg.model.cv_pruning_spec,
        )

        # In-sample per-well oil series strictly < origin_start for MASE
        in_sample_oil: dict[str, np.ndarray] = {}
        for w_name, g_pre in ds_o.meta.loc[outer_tr].groupby("well"):
            in_sample_oil[str(w_name)] = g_pre.sort_values("target_date")["oil_actual"].to_numpy(dtype=np.float64)

        def _fit_pred_family(
            family: str,
            *,
            ds_o: Any = ds_o,
            inner_tr: np.ndarray = inner_tr,
            Y_o: np.ndarray = Y_o,
            wt_o: np.ndarray = wt_o,
            slices_o: dict[str, Any] = slices_o,
            inner_es: np.ndarray = inner_es,
            outer_tr: np.ndarray = outer_tr,
            eval_m: np.ndarray = eval_m,
            xs_o: np.ndarray = xs_o,
            st_o: np.ndarray = st_o,
        ) -> tuple[np.ndarray, np.ndarray]:
            if family == "gbr":
                gbr_es = PooledQuantileHistGBR(quantiles=cfg.model.quantiles, random_state=42)
                gbr_es.fit(
                    ds_o.X_tab.loc[inner_tr],
                    Y_o[inner_tr],
                    sample_weight=wt_o[inner_tr],
                    oil_feature_cols=slices_o["oil"].tab_cols if decoupled else None,
                    wc_feature_cols=slices_o["wc"].tab_cols if decoupled else None,
                )
                p_es = gbr_es.predict(ds_o.X_tab.loc[inner_es])

                gbr_full = PooledQuantileHistGBR(quantiles=cfg.model.quantiles, random_state=42)
                gbr_full.fit(
                    ds_o.X_tab.loc[outer_tr],
                    Y_o[outer_tr],
                    sample_weight=wt_o[outer_tr],
                    oil_feature_cols=slices_o["oil"].tab_cols if decoupled else None,
                    wc_feature_cols=slices_o["wc"].tab_cols if decoupled else None,
                )
                p_ev = gbr_full.predict(ds_o.X_tab.loc[eval_m])
                return p_es, p_ev

            is_conv = family == "tcn"
            if decoupled:
                es_tgts, ev_tgts = [], []
                for t_name, t_col in (("oil", 0), ("wc", 1)):
                    t_mono = mono_map[t_name]
                    t_bound = wc_bound if t_name == "wc" else None
                    xs_t, st_t, _ = slice_features_for_target(xs_o, st_o, ds_o.X_tab, slices_o[t_name])
                    es_s, ev_s = [], []
                    for sd in seeds_use:
                        sd_eff = sd + (1000 if t_name == "wc" else 0)
                        seed_everything(sd_eff, deterministic=not is_conv)
                        if family == "gru":
                            mdl: nn.Module = SingleTargetQuantileGRU(
                                xs_t.shape[2],
                                st_t.shape[1],
                                hidden=cfg.model.hidden_size,
                                num_layers=cfg.model.num_layers,
                                n_q=len(cfg.model.quantiles),
                                gru_dropout=cfg.model.gru_dropout,
                                head_dropout=cfg.model.head_dropout,
                                monotonic_quantiles=t_mono,
                                wc_residual_bound=t_bound,
                            )
                        else:
                            mdl = SingleTargetQuantileTCN(
                                xs_t.shape[2],
                                st_t.shape[1],
                                hidden=48,
                                dilations=(1, 2, 4),
                                n_q=len(cfg.model.quantiles),
                                dropout=0.2,
                                head_dropout=0.15,
                                monotonic_quantiles=t_mono,
                                wc_residual_bound=t_bound,
                            )
                        mdl, _ = train_torch_model(
                            mdl,
                            xs_t[inner_tr],
                            st_t[inner_tr],
                            Y_o[inner_tr, t_col],
                            wt_o[inner_tr],
                            xs_t[inner_es],
                            st_t[inner_es],
                            Y_o[inner_es, t_col],
                            cfg.model,
                            device=device,
                            is_quantile=True,
                            seed=sd_eff,
                            max_epochs=max_ep,
                            early_stop_patience=es_pat,
                            lr_patience=lr_pat,
                            wc_physics_reg_weight=wc_phys_reg if t_name == "wc" else 0.0,
                            wc_physics_drop_tol=wc_drop_tol,
                            target_kind=t_name,
                        )
                        pe, _ = predict_torch_model(mdl, xs_t[inner_es], st_t[inner_es], device)
                        pv, _ = predict_torch_model(mdl, xs_t[eval_m], st_t[eval_m], device)
                        es_s.append(pe)
                        ev_s.append(pv)
                    em = np.mean(es_s, axis=0)
                    vm = np.mean(ev_s, axis=0)
                    es_tgts.append(em if t_mono else np.sort(em, axis=-1))
                    ev_tgts.append(vm if t_mono else np.sort(vm, axis=-1))
                return np.stack(es_tgts, axis=1).astype(np.float32), np.stack(ev_tgts, axis=1).astype(np.float32)

            es_s, ev_s = [], []
            for sd in seeds_use:
                seed_everything(sd, deterministic=not is_conv)
                if family == "gru":
                    mdl = QuantileMultiWellGRU(
                        xs_o.shape[2],
                        st_o.shape[1],
                        hidden=cfg.model.hidden_size,
                        num_layers=cfg.model.num_layers,
                        n_q=len(cfg.model.quantiles),
                        gru_dropout=cfg.model.gru_dropout,
                        head_dropout=cfg.model.head_dropout,
                        wc_residual_bound=wc_bound,
                    )
                else:
                    mdl = QuantileMultiWellTCN(
                        xs_o.shape[2],
                        st_o.shape[1],
                        hidden=48,
                        dilations=(1, 2, 4),
                        n_q=len(cfg.model.quantiles),
                        dropout=0.2,
                        head_dropout=0.15,
                        wc_residual_bound=wc_bound,
                    )
                mdl, _ = train_torch_model(
                    mdl,
                    xs_o[inner_tr],
                    st_o[inner_tr],
                    Y_o[inner_tr],
                    wt_o[inner_tr],
                    xs_o[inner_es],
                    st_o[inner_es],
                    Y_o[inner_es],
                    cfg.model,
                    device=device,
                    is_quantile=True,
                    seed=sd,
                    max_epochs=max_ep,
                    early_stop_patience=es_pat,
                    lr_patience=lr_pat,
                    wc_physics_reg_weight=wc_phys_reg,
                    wc_physics_drop_tol=wc_drop_tol,
                    target_kind="joint",
                )
                pe, _ = predict_torch_model(mdl, xs_o[inner_es], st_o[inner_es], device)
                pv, _ = predict_torch_model(mdl, xs_o[eval_m], st_o[eval_m], device)
                es_s.append(pe)
                ev_s.append(pv)
            return np.sort(np.mean(es_s, axis=0), axis=-1), np.sort(np.mean(ev_s, axis=0), axis=-1)

        es_parts: list[np.ndarray] = []
        ev_parts: list[np.ndarray] = []
        w_parts: list[float] = []
        wc_w_parts: list[float] = []
        wg_w, wt_w, wb_w = wc_bw if wc_bw is not None else (0.0, 0.0, 0.0)
        if wg > 0.0 or wg_w > 0.0:
            pe, pv = _fit_pred_family("gru")
            es_parts.append(pe)
            ev_parts.append(pv)
            w_parts.append(wg)
            wc_w_parts.append(wg_w)
        if wt > 0.0 or wt_w > 0.0:
            pe, pv = _fit_pred_family("tcn")
            es_parts.append(pe)
            ev_parts.append(pv)
            w_parts.append(wt)
            wc_w_parts.append(wt_w)
        if wb > 0.0 or wb_w > 0.0:
            pe, pv = _fit_pred_family("gbr")
            es_parts.append(pe)
            ev_parts.append(pv)
            w_parts.append(wb)
            wc_w_parts.append(wb_w)

        es_raw = blend_quantile_predictions(es_parts, w_parts, wc_weights=wc_w_parts if wc_bw is not None else None)
        ev_raw = blend_quantile_predictions(ev_parts, w_parts, wc_weights=wc_w_parts if wc_bw is not None else None)

        meta_es = ds_o.meta.loc[inner_es].reset_index(drop=True)
        reg_es = reg_o.loc[inner_es].reset_index(drop=True)
        val_oof_o = _preds_to_df(
            meta_es, reg_es, es_raw, target_mode=tm, wc_target_mode=wc_tm, wc_residual_bound=wc_bound
        )

        meta_ev = ds_o.meta.loc[eval_m].reset_index(drop=True)
        reg_ev = reg_o.loc[eval_m].reset_index(drop=True)
        pred_ev = _preds_to_df(
            meta_ev, reg_ev, ev_raw, target_mode=tm, wc_target_mode=wc_tm, wc_residual_bound=wc_bound
        )

        warmup_use = val_oof_o if (cfg.calibration.causal_val_warmup and len(val_oof_o) > 0) else None
        cal_ev = apply_causal_cqr_aci(
            pred_ev,
            horizon_days=cfg.features.horizon_days,
            alpha=cfg.calibration.alpha,
            min_hist=cfg.calibration.min_hist,
            max_hist=cfg.calibration.max_hist,
            use_aci=cfg.calibration.use_aci,
            aci_gamma=cfg.calibration.aci_gamma,
            warmup_df=warmup_use,
            asymmetric=cfg.calibration.asymmetric,
        )

        o_nai, o_ens, o_mase, w_nai, w_ens, o_cov, w_cov = [], [], [], [], [], [], []
        for w_name, gw in cal_ev.groupby("well"):
            denom = max(float(gw["oil_actual"].mean()), 1e-6)
            o_nai.append(mean_absolute_error(gw["oil_actual"], gw["anchor_oil"]) / denom * 100.0)
            o_ens.append(mean_absolute_error(gw["oil_actual"], gw["oil_P50_mid"]) / denom * 100.0)
            o_mase.append(
                compute_well_mase(
                    gw["oil_actual"],
                    gw["oil_P50_mid"],
                    in_sample_oil.get(str(w_name), np.array([], dtype=np.float64)),
                    seasonal_lag=1,
                )
            )
            w_nai.append(mean_absolute_error(gw["wc_actual"], gw["anchor_wc"]) * 100.0)
            w_ens.append(mean_absolute_error(gw["wc_actual"], gw["wc_P50_mid"]) * 100.0)
            o_cov.append(
                ((gw["oil_actual"] >= gw["oil_P90_cal"]) & (gw["oil_actual"] <= gw["oil_P10_cal"])).mean() * 100.0
            )
            w_cov.append(((gw["wc_actual"] >= gw["wc_P90_cal"]) & (gw["wc_actual"] <= gw["wc_P10_cal"])).mean() * 100.0)

        mase_arr = np.asarray(o_mase, dtype=np.float64)
        oil_nai_m = float(np.mean(o_nai))
        oil_ens_m = float(np.mean(o_ens))
        wc_nai_m = float(np.mean(w_nai))
        wc_ens_m = float(np.mean(w_ens))
        rows.append(
            {
                "origin_start": str(orig_str),
                "eval_end": str(end_str),
                "n_wells": int(cal_ev["well"].nunique()),
                "n_rows": int(len(cal_ev)),
                "oil_naive_pct": oil_nai_m,
                "oil_ens_pct": oil_ens_m,
                "oil_margin_pct": oil_nai_m - oil_ens_m,
                "oil_mase": float(np.nanmean(mase_arr)) if np.isfinite(mase_arr).any() else float("nan"),
                "wc_naive_pts": wc_nai_m,
                "wc_ens_pts": wc_ens_m,
                "wc_margin_pts": wc_nai_m - wc_ens_m,
                "oil_cov_cal_pct": float(np.mean(o_cov)),
                "wc_cov_cal_pct": float(np.mean(w_cov)),
                "in_cv_window": bool(in_cv_window),
            }
        )
        print(
            f"  [Multi-Origin] {orig_str} -> {end_str} (in_cv={in_cv_window}) | "
            f"n={len(cal_ev)} | Oil={oil_ens_m:.1f}% (Naive={oil_nai_m:.1f}%) | "
            f"WC={wc_ens_m:.2f} pts (Naive={wc_nai_m:.2f}) | Cov={np.mean(o_cov):.1f}%/{np.mean(w_cov):.1f}%",
            flush=True,
        )

    out_df = pd.DataFrame(rows)
    out_path = cfg.paths.tables_dir / "multi_origin_backtest.csv"
    atomic_save_csv(out_df, out_path)
    if sync_dir is not None and out_path.exists():
        sync_artifact(out_path, cfg.paths.tables_dir, sync_dir)
    return out_df


def generate_summary_report(cfg: PipelineConfig, out_path: Path) -> Path:
    """Generate a concise summary report markdown from cached tables."""
    import subprocess

    import volve

    pkg_ver = str(getattr(volve, "__version__", "unknown"))
    ver_label = pkg_ver if pkg_ver.startswith("v") else f"v{pkg_ver}"
    try:
        branch = subprocess.check_output(
            ["git", "-C", str(cfg.paths.root), "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=2,
        ).strip()
        if branch and branch not in {"HEAD", "main", "master", ver_label, f"{ver_label}-dev"}:
            ver_label = f"{ver_label} ({branch})"
    except (OSError, subprocess.SubprocessError) as exc:
        warnings.warn(
            f"Could not determine git branch for summary report ({type(exc).__name__}: {exc}); omitting branch tag.",
            UserWarning,
            stacklevel=2,
        )

    tables = cfg.paths.tables_dir
    try:
        tables_display = tables.resolve().relative_to(cfg.paths.root.resolve()).as_posix()
    except ValueError:
        tables_display = str(tables)
    lines: list[str] = [
        f"# Summary Report — volve-forecast {ver_label}",
        "",
        f"**Test Cutoff:** `{cfg.splits.test_cutoff}` | **Tables Dir:** `{tables_display}`",
        "",
    ]
    sel_path = tables / "selected_config.json"
    if sel_path.exists():
        with open(sel_path, encoding="utf-8") as fh:
            sel = json.load(fh)
        lines.extend(
            [
                "## 1. Selected Configuration (Strictly Pre-Cutoff CV)",
                "",
                "```json",
                json.dumps(sel, indent=2),
                "```",
                "",
            ]
        )

    sec_num = 2

    def _append_csv(title: str, fname: str, max_rows: int = 30) -> None:
        nonlocal sec_num
        p = tables / fname
        if not p.exists():
            return
        df = pd.read_csv(p).head(max_rows)
        lines.extend(
            [f"## {sec_num}. {title}", "", f"Source: `{fname}`", "", "```text", df.to_string(index=False), "```", ""]
        )
        sec_num += 1

    _append_csv(f"CRMP Connectivity Parameters (< {cfg.splits.test_cutoff})", "crmp_parameters.csv")
    _append_csv(f"Koval Fractional-Flow Parameters (< {cfg.splits.test_cutoff})", "koval_parameters.csv")
    _append_csv(f"Pre-Cutoff CV Feature-Group Importance (< {cfg.splits.test_cutoff})", "pre_cutoff_cv_importance.csv")
    _append_csv("Pre-Cutoff CV Ablation (H=30)", "cv_ablation_h30.csv")
    _append_csv("Pre-Cutoff CV Check (H=90)", "cv_ablation_h90.csv")
    _append_csv("Stage-1 Calendar-Day Uptime CV", "uptime_cv.csv")
    _append_csv("Test Raw P50 Scoreboard (incl. CRMP+Koval)", "test_scoreboard.csv")
    _append_csv("Causal CQR + ACI Calibration Scoreboard", "calibration_scoreboard.csv")
    _append_csv("Active-Day Cumulative Oil", "cumulative_active_oil.csv")
    _append_csv("Calendar-Day Booked Oil & Error Decomposition", "calendar_oil_summary.csv")
    _append_csv("Pre-Cutoff Rolling OOF MC Calibration", "portfolio_mc_oof_validation.csv")
    _append_csv("Test Rolling Portfolio MC Calibration", "portfolio_mc_test_rolling.csv")
    _append_csv("Correlated Portfolio Cumulative MC (Test Split)", "portfolio_mc.csv")
    _append_csv("Blend Permutation Importance", "permutation_importance.csv")
    _append_csv("Multi-Horizon Forecast Decay (incl. CRMP+Koval)", "horizon_benchmark.csv")
    _append_csv("Multi-Horizon Paired Bootstrap 95% CIs", "horizon_bootstrap_cis.csv")
    _append_csv("Pre-Cutoff Coupled Calendar-Day MC Validation", "calendar_portfolio_mc_oof_validation.csv")
    _append_csv("Test Rolling Coupled Calendar-Day MC", "calendar_portfolio_mc_test_rolling.csv")
    _append_csv("Coupled Calendar-Day Portfolio MC (Test Split)", "calendar_portfolio_mc.csv")
    _append_csv("Multi-Origin Expanding Backtest", "multi_origin_backtest.csv")

    atomic_write_text("\n".join(lines) + "\n", out_path, encoding="utf-8")
    return out_path
