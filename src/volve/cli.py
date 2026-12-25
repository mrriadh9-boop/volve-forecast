"""Single CLI entrypoint for the Equinor Volve oil & water cut forecasting pipeline."""

from __future__ import annotations

import argparse
import json
import pickle
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from volve.calibration import (
    apply_causal_cqr_aci,
    compute_cumulative_oil,
    evaluate_blind_rolling_portfolio_mc,
    fit_residual_correlation_model,
    simulate_correlated_cumulative_oil,
    validate_portfolio_mc_calibration,
)
from volve.config import PipelineConfig, resolve_device
from volve.data import (
    audit_gauge_health,
    build_field_water_injection,
    load_raw_volve,
    prepare_producer_daily,
)
from volve.evaluation import (
    _preds_to_df,
    atomic_save_csv,
    atomic_save_joblib,
    atomic_save_torch_checkpoint,
    atomic_write_json,
    build_step5_scoreboard,
    build_step6_scoreboard,
    compare_cqr_modes,
    compute_bootstrap_summary,
    evaluate_h90_promotion_gate,
    generate_phase3a_handoff_report,
    hydrate_artifact,
    merge_step7b_horizons_df,
    predict_bundle_quantiles,
    run_blend_permutation_importance,
    run_horizon_benchmark,
    run_permutation_importance,
    run_phase2_cv,
    run_phase3_cv,
    run_pre_cutoff_cqr_and_dca_checks,
    run_pre_cutoff_cv,
    sync_artifact,
)
from volve.features import (
    HorizonDataset,
    PreCutoffScaler,
    build_calendar_stage2_dataset,
    build_horizon_dataset,
    build_target_feature_slices,
    invert_predictions,
    make_targets,
    slice_features_for_target,
)
from volve.models import (
    PeakAnchoredArpsBaseline,
    PooledQuantileHistGBR,
    QuantileMultiWellGRU,
    QuantileMultiWellTCN,
    RollingCausalDCABaseline,
    SingleTargetQuantileGRU,
    SingleTargetQuantileTCN,
    blend_quantile_predictions,
    count_parameters,
    load_torch_checkpoint,
    predict_torch_model,
    save_torch_checkpoint,
    train_torch_model,
)
from volve.physics import (
    CRMPModel,
    KovalFractionalFlowModel,
    build_per_injector_daily,
    predict_crmp_koval_baseline,
)
from volve.plotting import (
    plot_crmp_connectivity,
    plot_field_history_and_gauges,
    plot_step6_calibrated,
    plot_step6_highlight,
    plot_step6_portfolio_cumulative_mc,
    plot_step6c_booked_calendar_oil,
    plot_step7a_importance,
    plot_step7b_horizons,
)
from volve.uptime import (
    Stage1UptimePredictor,
    build_booked_calendar_oil_table,
    build_calendar_uptime_dataset,
)

ALL_STEPS = ("audit", "cv", "train", "eval", "calibrate", "step7a", "step7b")
PHASE2_EXTRA_STEPS = ("cqr_oof", "phase2_cv", "phase2_train", "step6c", "portfolio_mc")
PHASE3A_EXTRA_STEPS = ("physics", "phase3_cv", "phase3_train", "handoff")


def _apply_selected_config(cfg: PipelineConfig, selected: Dict[str, Any]) -> None:
    cfg.features.target_mode = str(selected.get("target_mode", cfg.features.target_mode))
    cfg.features.wc_target_mode = str(selected.get("wc_target_mode", cfg.features.wc_target_mode))
    cfg.features.feature_set = str(selected.get("feature_set", cfg.features.feature_set))
    if "crmp_refine_tau" in selected and selected["crmp_refine_tau"] is not None:
        cfg.features.crmp_refine_tau = bool(selected["crmp_refine_tau"])
    if "koval_throughput_mode" in selected and selected["koval_throughput_mode"] is not None:
        cfg.features.koval_throughput_mode = str(selected["koval_throughput_mode"])
    if "koval_k_ridge" in selected and selected["koval_k_ridge"] is not None:
        cfg.features.koval_k_ridge = float(selected["koval_k_ridge"])
    cfg.model.model_family = str(selected.get("model_family", cfg.model.model_family))
    if selected.get("model_label"):
        cfg.model.model_label = str(selected["model_label"])
    cfg.model.blend_gru_weight = float(selected.get("blend_gru_weight", cfg.model.blend_gru_weight))
    cfg.model.blend_tcn_weight = float(selected.get("blend_tcn_weight", cfg.model.blend_tcn_weight))
    cfg.model.blend_gbr_weight = float(selected.get("blend_gbr_weight", cfg.model.blend_gbr_weight))
    cfg.model.decoupled_targets = bool(selected.get("decoupled_targets", cfg.model.decoupled_targets))
    cfg.model.pruning_preset = str(selected.get("pruning_preset", cfg.model.pruning_preset))
    cfg.model.monotonic_quantiles = bool(selected.get("monotonic_quantiles", cfg.model.monotonic_quantiles))
    if "oil_pruning_preset" in selected and selected["oil_pruning_preset"] is not None:
        cfg.model.oil_pruning_preset = str(selected["oil_pruning_preset"])
    if "wc_pruning_preset" in selected and selected["wc_pruning_preset"] is not None:
        cfg.model.wc_pruning_preset = str(selected["wc_pruning_preset"])
    if "cv_pruning_spec" in selected and selected["cv_pruning_spec"] is not None:
        cfg.model.cv_pruning_spec = dict(selected["cv_pruning_spec"])
    if "oil_monotonic_quantiles" in selected and selected["oil_monotonic_quantiles"] is not None:
        cfg.model.oil_monotonic_quantiles = bool(selected["oil_monotonic_quantiles"])
    if "wc_monotonic_quantiles" in selected and selected["wc_monotonic_quantiles"] is not None:
        cfg.model.wc_monotonic_quantiles = bool(selected["wc_monotonic_quantiles"])
    cfg.model.wc_physics_reg_weight = float(selected.get("wc_physics_reg_weight", cfg.model.wc_physics_reg_weight))
    cfg.model.wc_physics_drop_tol = float(selected.get("wc_physics_drop_tol", cfg.model.wc_physics_drop_tol))
    cfg.calibration.aci_gamma = float(selected.get("aci_gamma", cfg.calibration.aci_gamma))
    cfg.calibration.min_hist = int(selected.get("min_hist", cfg.calibration.min_hist))
    cfg.calibration.max_hist = int(selected.get("max_hist", cfg.calibration.max_hist))
    cfg.calibration.causal_val_warmup = bool(selected.get("causal_val_warmup", cfg.calibration.causal_val_warmup))
    cfg.calibration.asymmetric = bool(selected.get("asymmetric", cfg.calibration.asymmetric))
    cfg.calibration.mc_method = str(selected.get("mc_method", cfg.calibration.mc_method))

    # Optional pre-cutoff horizon-routed H=90 configuration (nested `h90_config` or flat `h90_*` keys)
    h90_nested = selected.get("h90_config")
    h90_src = h90_nested if isinstance(h90_nested, dict) else {}
    h90_fs = h90_src.get("feature_set", selected.get("h90_feature_set"))
    if h90_fs is not None:
        cfg.model.h90_feature_set = str(h90_fs)
        cfg.model.h90_config_label = str(
            h90_src.get("config_label", selected.get("h90_config_label", ""))
        ) or None
        h90_dec = h90_src.get("decoupled_targets", selected.get("h90_decoupled_targets", False))
        cfg.model.h90_decoupled_targets = bool(h90_dec)
        cfg.model.h90_oil_pruning_preset = str(
            h90_src.get("oil_pruning_preset", selected.get("h90_oil_pruning_preset", "none"))
        )
        cfg.model.h90_wc_pruning_preset = str(
            h90_src.get("wc_pruning_preset", selected.get("h90_wc_pruning_preset", "none"))
        )
        cfg.model.h90_oil_monotonic_quantiles = bool(
            h90_src.get("oil_monotonic_quantiles", selected.get("h90_oil_monotonic_quantiles", False))
        )
        cfg.model.h90_wc_monotonic_quantiles = bool(
            h90_src.get("wc_monotonic_quantiles", selected.get("h90_wc_monotonic_quantiles", False))
        )
        cfg.model.h90_wc_physics_reg_weight = float(
            h90_src.get("wc_physics_reg_weight", selected.get("h90_wc_physics_reg_weight", 0.0))
        )
        h90_wctm = h90_src.get("wc_target_mode", selected.get("h90_wc_target_mode"))
        if h90_wctm is not None:
            cfg.model.h90_wc_target_mode = str(h90_wctm)


def _ensure_h90_routing_from_pre_cutoff_cv(
    cfg: PipelineConfig,
    saved_sel: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Auto-promote H=90 routing strictly from pre-cutoff `phase3_cv_h90.csv` if not yet recorded."""
    if cfg.model.h90_feature_set is not None:
        return saved_sel
    h90_path = cfg.paths.tables_dir / "phase3_cv_h90.csv"
    if not h90_path.exists():
        return saved_sel
    h90_df = pd.read_csv(h90_path)
    gate = evaluate_h90_promotion_gate(h90_df)
    if not gate.get("h90_promoted"):
        return saved_sel
    updated = dict(saved_sel) if saved_sel is not None else {}
    updated.update(gate)
    _apply_selected_config(cfg, updated)
    sel_path = cfg.paths.tables_dir / "selected_config.json"
    atomic_write_json(updated, sel_path)
    print(f"  [H=90 pre-cutoff gate] {gate['h90_promotion_note']}")
    return updated


def _load_saved_selection(cfg: PipelineConfig) -> Optional[Dict[str, Any]]:
    sel_path = cfg.paths.tables_dir / "selected_config.json"
    if sel_path.exists():
        with open(sel_path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return None


def _apply_cli_physics_overrides(cfg: PipelineConfig, args: argparse.Namespace) -> None:
    """Apply explicit CLI physics flags over config/selected_config defaults."""
    if getattr(args, "crmp_refine_tau", None) is not None:
        cfg.features.crmp_refine_tau = bool(args.crmp_refine_tau)
    if getattr(args, "koval_throughput_mode", None) is not None:
        cfg.features.koval_throughput_mode = str(args.koval_throughput_mode)
    if getattr(args, "koval_k_ridge", None) is not None:
        cfg.features.koval_k_ridge = float(args.koval_k_ridge)


def _build_main_dataset(
    prod_all: pd.DataFrame,
    wi_df: pd.DataFrame,
    cfg: PipelineConfig,
    inj_df: Optional[pd.DataFrame] = None,
    crmp_model: Optional[CRMPModel] = None,
    koval_model: Optional[KovalFractionalFlowModel] = None,
    physics_fit_cutoff: Optional[str] = None,
) -> HorizonDataset:
    return build_horizon_dataset(
        prod_all,
        wi_df,
        horizon_days=cfg.features.horizon_days,
        feature_set=cfg.features.feature_set,
        seq_len=cfg.features.seq_len,
        lag_tolerance_days=cfg.features.lag_tolerance_days,
        min_well_samples=cfg.features.min_well_samples,
        min_on_stream_hrs=cfg.features.min_on_stream_hrs,
        excluded_producers=cfg.features.excluded_producers,
        inj_df=inj_df if cfg.features.feature_set == "v3_crm_physics" else None,
        crmp_model=crmp_model,
        koval_model=koval_model,
        physics_fit_cutoff=physics_fit_cutoff,
        crmp_refine_tau=cfg.features.crmp_refine_tau,
        koval_throughput_mode=cfg.features.koval_throughput_mode,
        koval_k_ridge=cfg.features.koval_k_ridge,
    )


def _split_masks(dataset: HorizonDataset, cfg: PipelineConfig):
    td = dataset.meta["target_date"]
    vs = pd.Timestamp(cfg.splits.val_start)
    tc = pd.Timestamp(cfg.splits.test_cutoff)
    tr_mask = (td < vs).to_numpy()
    va_mask = ((td >= vs) & (td < tc)).to_numpy()
    te_mask = (td >= tc).to_numpy()
    tr_gbr_mask = tr_mask | va_mask
    assert dataset.meta.loc[tr_mask, "target_date"].max() < vs
    assert dataset.meta.loc[va_mask, "target_date"].max() < tc
    assert dataset.meta.loc[te_mask, "target_date"].min() >= tc
    return tr_mask, va_mask, te_mask, tr_gbr_mask


def _train_production(
    dataset: HorizonDataset,
    prod_all: pd.DataFrame,
    cfg: PipelineConfig,
    device,
) -> Dict[str, Any]:
    tr_mask, va_mask, te_mask, tr_gbr_mask = _split_masks(dataset, cfg)
    scaler = PreCutoffScaler().fit(
        dataset,
        fit_mask=tr_mask,
        regime_mask=tr_gbr_mask,
        cutoff_date=cfg.splits.test_cutoff,
        shutin_threshold=cfg.features.regime_shutin_threshold,
    )
    scaler.save(cfg.paths.models_dir / "scalers_h30.pkl")
    X_seq, static_all, w_all, regimes = scaler.transform(dataset)
    Y_all = make_targets(
        dataset.meta,
        target_mode=cfg.features.target_mode,
        wc_target_mode=cfg.features.wc_target_mode,
    )

    print(
        f"\n[Train] feature_set={cfg.features.feature_set} | target_mode={cfg.features.target_mode} | "
        f"model_family={cfg.model.model_family} | device={device} | amp={cfg.model.use_amp}"
    )
    print(
        f"  Samples | Train (<{cfg.splits.val_start}): {int(tr_mask.sum())} | "
        f"Val ({cfg.splits.val_start}..<{cfg.splits.test_cutoff}): {int(va_mask.sum())} | "
        f"Blind Test (>={cfg.splits.test_cutoff}): {int(te_mask.sum())}"
    )
    print(f"  Pre-cutoff regimes: {scaler.well_regime}")

    op_rows = []
    gru_models = []
    gru_va_preds = []
    for sd in cfg.model.ensemble_seeds:
        m = QuantileMultiWellGRU(
            X_seq.shape[2],
            static_all.shape[1],
            hidden=cfg.model.hidden_size,
            num_layers=cfg.model.num_layers,
            n_q=len(cfg.model.quantiles),
            gru_dropout=cfg.model.gru_dropout,
            head_dropout=cfg.model.head_dropout,
        )
        m, info = train_torch_model(
            m,
            X_seq[tr_mask],
            static_all[tr_mask],
            Y_all[tr_mask],
            w_all[tr_mask],
            X_seq[va_mask],
            static_all[va_mask],
            Y_all[va_mask],
            cfg.model,
            device=device,
            is_quantile=True,
            seed=sd,
        )
        ckpt_path = cfg.paths.models_dir / f"gru_h30_seed{sd}.pt"
        save_torch_checkpoint(m, ckpt_path, metadata=info | {"target_mode": cfg.features.target_mode, "feature_set": cfg.features.feature_set})
        p_va, _ = predict_torch_model(m, X_seq[va_mask], static_all[va_mask], device)
        _, inf_ms = predict_torch_model(m, X_seq[te_mask], static_all[te_mask], device)
        gru_va_preds.append(p_va)
        gru_models.append(m)
        op_rows.append(
            {
                "Model": f"QuantileGRU (seed {sd})",
                "Params": info["n_params"],
                "Best Epoch": info["best_epoch"],
                "Val Pinball": info["best_val_loss"],
                "Train Sec": info["train_sec"],
                "Test Inf (ms)": inf_ms,
                "AMP": info["amp"],
            }
        )
        print(
            f"  GRU seed {sd} | best_ep={info['best_epoch']:2d} | val_pinball={info['best_val_loss']:.4f} "
            f"| train={info['train_sec']:.2f}s | inf={inf_ms:.2f}ms"
        )

    # Optional TCN ensemble if selected by CV
    tcn_models = []
    tcn_va_preds = []
    if cfg.model.blend_tcn_weight > 0.0:
        for sd in cfg.model.ensemble_seeds:
            mt = QuantileMultiWellTCN(
                X_seq.shape[2],
                static_all.shape[1],
                hidden=48,
                dilations=(1, 2, 4),
                n_q=len(cfg.model.quantiles),
                dropout=0.2,
                head_dropout=0.15,
            )
            mt, info_t = train_torch_model(
                mt,
                X_seq[tr_mask],
                static_all[tr_mask],
                Y_all[tr_mask],
                w_all[tr_mask],
                X_seq[va_mask],
                static_all[va_mask],
                Y_all[va_mask],
                cfg.model,
                device=device,
                is_quantile=True,
                seed=sd,
            )
            save_torch_checkpoint(
                mt,
                cfg.paths.models_dir / f"tcn_h30_seed{sd}.pt",
                metadata=info_t | {"target_mode": cfg.features.target_mode, "feature_set": cfg.features.feature_set},
            )
            pt_va, _ = predict_torch_model(mt, X_seq[va_mask], static_all[va_mask], device)
            _, t_inf_ms = predict_torch_model(mt, X_seq[te_mask], static_all[te_mask], device)
            tcn_va_preds.append(pt_va)
            tcn_models.append(mt)
            op_rows.append(
                {
                    "Model": f"QuantileTCN (seed {sd})",
                    "Params": info_t["n_params"],
                    "Best Epoch": info_t["best_epoch"],
                    "Val Pinball": info_t["best_val_loss"],
                    "Train Sec": info_t["train_sec"],
                    "Test Inf (ms)": t_inf_ms,
                    "AMP": info_t["amp"],
                }
            )
            print(
                f"  TCN seed {sd} | best_ep={info_t['best_epoch']:2d} | val_pinball={info_t['best_val_loss']:.4f} "
                f"| train={info_t['train_sec']:.2f}s"
            )

    # Strictly OOF GBR on tr_mask -> va_mask (Guardrail 1: ONLY OOF pre-cutoff residuals for val warmup!)
    gbr_oof = PooledQuantileHistGBR(quantiles=cfg.model.quantiles, random_state=42)
    gbr_oof.fit(dataset.X_tab.loc[tr_mask], Y_all[tr_mask], sample_weight=w_all[tr_mask])
    gbr_va_pred = gbr_oof.predict(dataset.X_tab.loc[va_mask])

    # Production Pooled Quantile HistGBR trained on all pre-cutoff (< 2015-06-01)
    gbr_prod = PooledQuantileHistGBR(quantiles=cfg.model.quantiles, random_state=42)
    gbr_prod.fit(dataset.X_tab.loc[tr_gbr_mask], Y_all[tr_gbr_mask], sample_weight=w_all[tr_gbr_mask])
    gbr_prod.save(cfg.paths.models_dir / "gbr_h30.pkl")
    _, gbr_inf_ms = gbr_prod.predict_timed(dataset.X_tab.loc[te_mask])
    op_rows.append(
        {
            "Model": "PooledQuantileHistGBR (6 trees)",
            "Params": 0,
            "Best Epoch": 200,
            "Val Pinball": np.nan,
            "Train Sec": gbr_prod.train_sec,
            "Test Inf (ms)": gbr_inf_ms,
            "AMP": False,
        }
    )

    # Peak-anchored Arps baseline trained strictly on < 2015-06-01
    arps = PeakAnchoredArpsBaseline().fit(prod_all, cutoff_date=cfg.splits.test_cutoff)
    pd.to_pickle(arps, cfg.paths.models_dir / "arps_baseline.pkl")

    # Build strictly out-of-sample pre-cutoff validation predictions for causal_val_warmup (Guardrail 1)
    gru_va_ens = np.sort(np.mean(gru_va_preds, axis=0), axis=-1)
    if cfg.model.blend_tcn_weight > 0.0 and tcn_va_preds:
        tcn_va_ens = np.sort(np.mean(tcn_va_preds, axis=0), axis=-1)
        va_final_q = blend_quantile_predictions(
            [gru_va_ens, tcn_va_ens, gbr_va_pred],
            [cfg.model.blend_gru_weight, cfg.model.blend_tcn_weight, cfg.model.blend_gbr_weight],
        )
    elif cfg.model.blend_gbr_weight > 0.0:
        va_final_q = blend_quantile_predictions(
            [gru_va_ens, gbr_va_pred],
            [cfg.model.blend_gru_weight, cfg.model.blend_gbr_weight],
        )
    else:
        va_final_q = gru_va_ens

    meta_va = dataset.meta.loc[va_mask].reset_index(drop=True)
    reg_va = regimes.loc[va_mask].reset_index(drop=True)
    val_oof_df = _preds_to_df(
        meta_va,
        reg_va,
        va_final_q,
        target_mode=cfg.features.target_mode,
        wc_target_mode=cfg.features.wc_target_mode,
    )
    assert val_oof_df["target_date"].max() < pd.Timestamp(cfg.splits.test_cutoff)
    val_oof_df.to_csv(cfg.paths.models_dir / "val_oof_predictions.csv", index=False)

    op_df = pd.DataFrame(op_rows)
    op_df.to_csv(cfg.paths.tables_dir / "operational_metrics.csv", index=False)

    manifest = {
        "feature_set": cfg.features.feature_set,
        "target_mode": cfg.features.target_mode,
        "wc_target_mode": cfg.features.wc_target_mode,
        "model_family": cfg.model.model_family,
        "blend_weights": {
            "gru": cfg.model.blend_gru_weight,
            "tcn": cfg.model.blend_tcn_weight,
            "gbr": cfg.model.blend_gbr_weight,
        },
        "ensemble_seeds": list(cfg.model.ensemble_seeds),
        "n_seq_feats": int(X_seq.shape[2]),
        "n_static_feats": int(static_all.shape[1]),
        "gru_params": count_parameters(gru_models[0]),
        "test_cutoff": cfg.splits.test_cutoff,
        "device": str(device),
        "amp": bool(cfg.model.use_amp),
    }
    with open(cfg.paths.models_dir / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    return {
        "scaler": scaler,
        "gru_models": gru_models,
        "tcn_models": tcn_models,
        "gbr_model": gbr_prod,
        "arps_model": arps,
        "val_oof_df": val_oof_df,
    }


def _train_or_resume_torch(
    ckpt_path: Path,
    model_builder,
    X_tr, stat_tr, y_tr, w_tr,
    X_va, stat_va, y_va,
    cfg: PipelineConfig,
    device,
    seed: int,
    expected_meta: Dict[str, Any],
    resume: bool,
    sync_dir: Optional[Path],
    wc_physics_reg_weight: float = 0.0,
    wc_physics_drop_tol: float = 0.05,
    target_kind: str = "joint",
):
    if resume:
        hydrate_artifact(ckpt_path, cfg.paths.models_dir, sync_dir)
        if ckpt_path.exists():
            try:
                m_ld, meta_ld = load_torch_checkpoint(ckpt_path, device)
                if all(meta_ld.get(k) == v for k, v in expected_meta.items()):
                    print(f"  [resume] Loaded {ckpt_path.name}", flush=True)
                    return m_ld, meta_ld, True
            except (OSError, ValueError, KeyError, EOFError, RuntimeError, pickle.UnpicklingError) as exc:
                warnings.warn(
                    f"Failed to resume torch checkpoint {ckpt_path}: {type(exc).__name__}: {exc}. Retraining.",
                    UserWarning,
                    stacklevel=2,
                )
    m = model_builder()
    m, info = train_torch_model(
        m, X_tr, stat_tr, y_tr, w_tr, X_va, stat_va, y_va,
        cfg.model, device=device, is_quantile=True, seed=seed,
        wc_physics_reg_weight=wc_physics_reg_weight,
        wc_physics_drop_tol=wc_physics_drop_tol,
        target_kind=target_kind,
    )
    meta_out = info | expected_meta
    atomic_save_torch_checkpoint(m, ckpt_path, metadata=meta_out)
    sync_artifact(ckpt_path, cfg.paths.models_dir, sync_dir)
    return m, meta_out, False


def _export_pre_cutoff_physics(
    prod_all: pd.DataFrame,
    inj_df: pd.DataFrame,
    cfg: PipelineConfig,
    save_model_path: Optional[Path] = None,
    sync_dir: Optional[Path] = None,
) -> Tuple[CRMPModel, KovalFractionalFlowModel, pd.DataFrame, pd.DataFrame]:
    """Fit and export strictly pre-cutoff (< test_cutoff) CRMP + Koval diagnostics."""
    crmp_pre = CRMPModel(refine_tau=cfg.features.crmp_refine_tau).fit(
        prod_all, inj_df, fit_cutoff=cfg.splits.test_cutoff
    )
    koval_pre = KovalFractionalFlowModel(
        throughput_mode=cfg.features.koval_throughput_mode,
        k_ridge=cfg.features.koval_k_ridge,
    ).fit(prod_all, crmp_pre, inj_df, fit_cutoff=cfg.splits.test_cutoff)
    crmp_df = crmp_pre.to_parameters_df()
    koval_df = koval_pre.to_parameters_df()
    atomic_save_csv(crmp_df, cfg.paths.tables_dir / "crmp_parameters.csv")
    atomic_save_csv(koval_df, cfg.paths.tables_dir / "koval_parameters.csv")
    plot_crmp_connectivity(crmp_df, cfg.paths.figures_dir / "crmp_connectivity.png", show=False)
    if save_model_path is not None:
        atomic_save_joblib({"crmp": crmp_pre, "koval": koval_pre}, save_model_path)
        sync_artifact(save_model_path, cfg.paths.models_dir, sync_dir)
    return crmp_pre, koval_pre, crmp_df, koval_df


def _train_production_phase2(
    dataset: HorizonDataset,
    prod_all: pd.DataFrame,
    field_wi_df: pd.DataFrame,
    cfg: PipelineConfig,
    device,
    resume: bool = False,
    sync_dir: Optional[Path] = None,
    uptime_ml_mode: str = "hurdle_cls_cond",
    uptime_naive_mode: str = "naive_trailing_30d",
    inj_df: Optional[pd.DataFrame] = None,
    crmp_model_train: Optional[CRMPModel] = None,
    koval_model_train: Optional[KovalFractionalFlowModel] = None,
) -> Dict[str, Any]:
    """Train Phase 2 / 3A production ensemble (joint, decoupled, or asymmetric physics), GBR, DCA & uptime."""
    import sklearn

    tr_mask, va_mask, te_mask, tr_gbr_mask = _split_masks(dataset, cfg)
    scaler = PreCutoffScaler().fit(
        dataset,
        fit_mask=tr_mask,
        regime_mask=tr_gbr_mask,
        cutoff_date=cfg.splits.test_cutoff,
        shutin_threshold=cfg.features.regime_shutin_threshold,
    )
    scaler_path = cfg.paths.models_dir / "scalers_h30.pkl"
    atomic_save_joblib(scaler, scaler_path)
    sync_artifact(scaler_path, cfg.paths.models_dir, sync_dir)

    X_seq, static_all, w_all, regimes = scaler.transform(dataset)
    Y_all = make_targets(
        dataset.meta,
        target_mode=cfg.features.target_mode,
        wc_target_mode=cfg.features.wc_target_mode,
    )
    decoupled = bool(cfg.model.decoupled_targets)
    oil_pr = cfg.model.resolved_oil_pruning() if decoupled else "none"
    wc_pr = cfg.model.resolved_wc_pruning() if decoupled else "none"
    pruning = oil_pr if oil_pr == wc_pr else "asymmetric"
    oil_mono = cfg.model.resolved_oil_monotonic() if decoupled else False
    wc_mono = cfg.model.resolved_wc_monotonic() if decoupled else False
    monotonic = bool(oil_mono and wc_mono)
    wc_phys_reg = float(cfg.model.wc_physics_reg_weight)
    wc_drop_tol = float(cfg.model.wc_physics_drop_tol)
    mono_map = {"oil": oil_mono, "wc": wc_mono}

    slices = build_target_feature_slices(
        dataset.seq_feature_names,
        dataset.static_feature_names,
        n_wells_oh=len(scaler.well_names),
        tab_cols=list(dataset.X_tab.columns),
        pruning_preset="none",
        oil_pruning_preset=oil_pr,
        wc_pruning_preset=wc_pr,
        custom_pruning_spec=cfg.model.cv_pruning_spec,
    )

    print(
        f"\n[Train] feature_set={cfg.features.feature_set} | target_mode={cfg.features.target_mode} | "
        f"decoupled={decoupled} | oil={oil_pr}/mono={oil_mono} | wc={wc_pr}/mono={wc_mono} | "
        f"wc_phys_reg={wc_phys_reg} | device={device}"
    )

    op_rows = []
    gru_models: List[Any] = []
    tcn_models: List[Any] = []
    gru_oil_models: List[Any] = []
    gru_wc_models: List[Any] = []
    tcn_oil_models: List[Any] = []
    tcn_wc_models: List[Any] = []
    gru_va_preds: List[np.ndarray] = []
    tcn_va_preds: List[np.ndarray] = []

    base_meta = {
        "target_mode": cfg.features.target_mode,
        "wc_target_mode": cfg.features.wc_target_mode,
        "feature_set": cfg.features.feature_set,
        "decoupled_targets": decoupled,
        "pruning_preset": pruning,
        "oil_pruning_preset": oil_pr,
        "wc_pruning_preset": wc_pr,
        "monotonic_quantiles": monotonic,
        "oil_monotonic_quantiles": oil_mono,
        "wc_monotonic_quantiles": wc_mono,
        "wc_physics_reg_weight": wc_phys_reg,
    }

    if decoupled:
        xs_o, st_o, _ = slice_features_for_target(X_seq, static_all, dataset.X_tab, slices["oil"])
        xs_w, st_w, _ = slice_features_for_target(X_seq, static_all, dataset.X_tab, slices["wc"])
        for sd in cfg.model.ensemble_seeds:
            pair_va = []
            for t_name, t_col, xs_t, st_t, lst in (
                ("oil", 0, xs_o, st_o, gru_oil_models),
                ("wc", 1, xs_w, st_w, gru_wc_models),
            ):
                t_mono = mono_map[t_name]
                t_meta = base_meta | {"target_name": t_name, "target_monotonic": t_mono}
                m_t, info_t, _ = _train_or_resume_torch(
                    cfg.paths.models_dir / f"gru_{t_name}_h30_seed{sd}.pt",
                    lambda xs_t=xs_t, st_t=st_t, t_mono=t_mono: SingleTargetQuantileGRU(
                        xs_t.shape[2], st_t.shape[1],
                        hidden=cfg.model.hidden_size, num_layers=cfg.model.num_layers,
                        n_q=len(cfg.model.quantiles), gru_dropout=cfg.model.gru_dropout,
                        head_dropout=cfg.model.head_dropout, monotonic_quantiles=t_mono,
                    ),
                    xs_t[tr_mask], st_t[tr_mask], Y_all[tr_mask, t_col], w_all[tr_mask],
                    xs_t[va_mask], st_t[va_mask], Y_all[va_mask, t_col],
                    cfg, device, sd + (1000 if t_name == "wc" else 0),
                    t_meta, resume, sync_dir,
                    wc_physics_reg_weight=wc_phys_reg if t_name == "wc" else 0.0,
                    wc_physics_drop_tol=wc_drop_tol,
                    target_kind=t_name,
                )
                p_va, _ = predict_torch_model(m_t, xs_t[va_mask], st_t[va_mask], device)
                _, inf_ms = predict_torch_model(m_t, xs_t[te_mask], st_t[te_mask], device)
                pair_va.append(p_va)
                lst.append(m_t)
                op_rows.append({
                    "Model": f"SingleGRU_{t_name} (seed {sd})",
                    "Params": info_t["n_params"], "Best Epoch": info_t["best_epoch"],
                    "Val Pinball": info_t["best_val_loss"], "Train Sec": info_t["train_sec"],
                    "Test Inf (ms)": inf_ms, "AMP": info_t["amp"],
                })
            gru_va_preds.append(np.stack(pair_va, axis=1))

        if cfg.model.blend_tcn_weight > 0.0:
            for sd in cfg.model.ensemble_seeds:
                pair_va = []
                for t_name, t_col, xs_t, st_t, lst in (
                    ("oil", 0, xs_o, st_o, tcn_oil_models),
                    ("wc", 1, xs_w, st_w, tcn_wc_models),
                ):
                    t_mono = mono_map[t_name]
                    t_meta = base_meta | {"target_name": t_name, "target_monotonic": t_mono}
                    m_t, info_t, _ = _train_or_resume_torch(
                        cfg.paths.models_dir / f"tcn_{t_name}_h30_seed{sd}.pt",
                        lambda xs_t=xs_t, st_t=st_t, t_mono=t_mono: SingleTargetQuantileTCN(
                            xs_t.shape[2], st_t.shape[1],
                            hidden=48, dilations=(1, 2, 4),
                            n_q=len(cfg.model.quantiles), dropout=0.2, head_dropout=0.15,
                            monotonic_quantiles=t_mono,
                        ),
                        xs_t[tr_mask], st_t[tr_mask], Y_all[tr_mask, t_col], w_all[tr_mask],
                        xs_t[va_mask], st_t[va_mask], Y_all[va_mask, t_col],
                        cfg, device, sd + (1000 if t_name == "wc" else 0),
                        t_meta, resume, sync_dir,
                        wc_physics_reg_weight=wc_phys_reg if t_name == "wc" else 0.0,
                        wc_physics_drop_tol=wc_drop_tol,
                        target_kind=t_name,
                    )
                    p_va, _ = predict_torch_model(m_t, xs_t[va_mask], st_t[va_mask], device)
                    _, inf_ms = predict_torch_model(m_t, xs_t[te_mask], st_t[te_mask], device)
                    pair_va.append(p_va)
                    lst.append(m_t)
                    op_rows.append({
                        "Model": f"SingleTCN_{t_name} (seed {sd})",
                        "Params": info_t["n_params"], "Best Epoch": info_t["best_epoch"],
                        "Val Pinball": info_t["best_val_loss"], "Train Sec": info_t["train_sec"],
                        "Test Inf (ms)": inf_ms, "AMP": info_t["amp"],
                    })
                tcn_va_preds.append(np.stack(pair_va, axis=1))
    else:
        for sd in cfg.model.ensemble_seeds:
            m, info, _ = _train_or_resume_torch(
                cfg.paths.models_dir / f"gru_h30_seed{sd}.pt",
                lambda: QuantileMultiWellGRU(
                    X_seq.shape[2], static_all.shape[1],
                    hidden=cfg.model.hidden_size, num_layers=cfg.model.num_layers,
                    n_q=len(cfg.model.quantiles), gru_dropout=cfg.model.gru_dropout,
                    head_dropout=cfg.model.head_dropout,
                ),
                X_seq[tr_mask], static_all[tr_mask], Y_all[tr_mask], w_all[tr_mask],
                X_seq[va_mask], static_all[va_mask], Y_all[va_mask],
                cfg, device, sd, base_meta, resume, sync_dir,
                wc_physics_reg_weight=wc_phys_reg,
                wc_physics_drop_tol=wc_drop_tol,
                target_kind="joint",
            )
            p_va, _ = predict_torch_model(m, X_seq[va_mask], static_all[va_mask], device)
            _, inf_ms = predict_torch_model(m, X_seq[te_mask], static_all[te_mask], device)
            gru_va_preds.append(p_va)
            gru_models.append(m)
            op_rows.append({
                "Model": f"QuantileGRU (seed {sd})",
                "Params": info["n_params"], "Best Epoch": info["best_epoch"],
                "Val Pinball": info["best_val_loss"], "Train Sec": info["train_sec"],
                "Test Inf (ms)": inf_ms, "AMP": info["amp"],
            })

        if cfg.model.blend_tcn_weight > 0.0:
            for sd in cfg.model.ensemble_seeds:
                mt, info_t, _ = _train_or_resume_torch(
                    cfg.paths.models_dir / f"tcn_h30_seed{sd}.pt",
                    lambda: QuantileMultiWellTCN(
                        X_seq.shape[2], static_all.shape[1],
                        hidden=48, dilations=(1, 2, 4),
                        n_q=len(cfg.model.quantiles), dropout=0.2, head_dropout=0.15,
                    ),
                    X_seq[tr_mask], static_all[tr_mask], Y_all[tr_mask], w_all[tr_mask],
                    X_seq[va_mask], static_all[va_mask], Y_all[va_mask],
                    cfg, device, sd, base_meta, resume, sync_dir,
                    wc_physics_reg_weight=wc_phys_reg,
                    wc_physics_drop_tol=wc_drop_tol,
                    target_kind="joint",
                )
                pt_va, _ = predict_torch_model(mt, X_seq[va_mask], static_all[va_mask], device)
                _, t_inf_ms = predict_torch_model(mt, X_seq[te_mask], static_all[te_mask], device)
                tcn_va_preds.append(pt_va)
                tcn_models.append(mt)
                op_rows.append({
                    "Model": f"QuantileTCN (seed {sd})",
                    "Params": info_t["n_params"], "Best Epoch": info_t["best_epoch"],
                    "Val Pinball": info_t["best_val_loss"], "Train Sec": info_t["train_sec"],
                    "Test Inf (ms)": t_inf_ms, "AMP": info_t["amp"],
                })

    # Strictly OOF GBR + production GBR (target-sliced if decoupled)
    oil_cols = slices["oil"].tab_cols if decoupled else None
    wc_cols = slices["wc"].tab_cols if decoupled else None
    gbr_oof = PooledQuantileHistGBR(quantiles=cfg.model.quantiles, random_state=42)
    gbr_oof.fit(dataset.X_tab.loc[tr_mask], Y_all[tr_mask], sample_weight=w_all[tr_mask], oil_feature_cols=oil_cols, wc_feature_cols=wc_cols)
    gbr_va_pred = gbr_oof.predict(dataset.X_tab.loc[va_mask])

    gbr_prod = PooledQuantileHistGBR(quantiles=cfg.model.quantiles, random_state=42)
    gbr_prod.fit(dataset.X_tab.loc[tr_gbr_mask], Y_all[tr_gbr_mask], sample_weight=w_all[tr_gbr_mask], oil_feature_cols=oil_cols, wc_feature_cols=wc_cols)
    gbr_path = cfg.paths.models_dir / "gbr_h30.pkl"
    atomic_save_joblib(gbr_prod, gbr_path)
    sync_artifact(gbr_path, cfg.paths.models_dir, sync_dir)
    _, gbr_inf_ms = gbr_prod.predict_timed(dataset.X_tab.loc[te_mask])
    op_rows.append({
        "Model": "PooledQuantileHistGBR (6 trees)",
        "Params": 0, "Best Epoch": 200, "Val Pinball": np.nan,
        "Train Sec": gbr_prod.train_sec, "Test Inf (ms)": gbr_inf_ms, "AMP": False,
    })

    # Peak-anchored Arps baseline + cached RollingCausalDCABaseline
    arps = PeakAnchoredArpsBaseline().fit(prod_all, cutoff_date=cfg.splits.test_cutoff)
    arps_path = cfg.paths.models_dir / "arps_baseline.pkl"
    atomic_save_joblib(arps, arps_path)
    sync_artifact(arps_path, cfg.paths.models_dir, sync_dir)

    meta_te_dca = dataset.meta.loc[te_mask].copy().reset_index(drop=True)
    dca_cache_path = cfg.paths.models_dir / "rolling_dca_cache.pkl"
    RollingCausalDCABaseline(window_active_days=365, mode="hyperbolic", anchor_mode="win_end").predict_cached(
        prod_all, meta_te_dca, cache_path=dca_cache_path
    )
    sync_artifact(dca_cache_path, cfg.paths.models_dir, sync_dir)

    # Pre-cutoff (< test_cutoff) CRMP + Koval standalone baseline & diagnostics
    crmp_koval_baseline = None
    if inj_df is not None:
        cb_path = cfg.paths.models_dir / "crmp_koval_baseline.pkl"
        crmp_pre, koval_pre, _, _ = _export_pre_cutoff_physics(
            prod_all, inj_df, cfg, save_model_path=cb_path, sync_dir=sync_dir
        )
        crmp_koval_baseline = {"crmp": crmp_pre, "koval": koval_pre}
    if crmp_model_train is not None and koval_model_train is not None:
        ct_path = cfg.paths.models_dir / "crmp_model_train.pkl"
        kt_path = cfg.paths.models_dir / "koval_model_train.pkl"
        atomic_save_joblib(crmp_model_train, ct_path)
        atomic_save_joblib(koval_model_train, kt_path)
        sync_artifact(ct_path, cfg.paths.models_dir, sync_dir)
        sync_artifact(kt_path, cfg.paths.models_dir, sync_dir)

    # Workstream 2B: Stage-1 Uptime Hurdle model trained strictly < test_cutoff
    uptime_ds = build_calendar_uptime_dataset(
        prod_all,
        field_wi_df,
        horizon_days=cfg.features.horizon_days,
        seq_len=cfg.features.seq_len,
        min_on_stream_hrs=cfg.features.min_on_stream_hrs,
        min_well_samples=cfg.features.min_well_samples,
        excluded_producers=cfg.features.excluded_producers,
    )
    up_tr_mask = (pd.to_datetime(uptime_ds.meta["target_date"]) < pd.Timestamp(cfg.splits.test_cutoff)).to_numpy()
    uptime_ml = Stage1UptimePredictor(mode=uptime_ml_mode, random_state=42).fit(
        uptime_ds.X.loc[up_tr_mask], uptime_ds.meta.loc[up_tr_mask], cutoff_date=cfg.splits.test_cutoff
    )
    uptime_naive = Stage1UptimePredictor(mode=uptime_naive_mode, random_state=42).fit(
        uptime_ds.X.loc[up_tr_mask], uptime_ds.meta.loc[up_tr_mask], cutoff_date=cfg.splits.test_cutoff
    )
    uptime_bundle = {"ml": uptime_ml, "naive": uptime_naive, "ml_mode": uptime_ml_mode, "naive_mode": uptime_naive_mode}
    up_path = cfg.paths.models_dir / "uptime_model.pkl"
    atomic_save_joblib(uptime_bundle, up_path)
    sync_artifact(up_path, cfg.paths.models_dir, sync_dir)

    # Out-of-sample pre-cutoff validation predictions for causal_val_warmup
    gru_va_ens = np.sort(np.mean(gru_va_preds, axis=0), axis=-1)
    if cfg.model.blend_tcn_weight > 0.0 and tcn_va_preds:
        tcn_va_ens = np.sort(np.mean(tcn_va_preds, axis=0), axis=-1)
        va_final_q = blend_quantile_predictions(
            [gru_va_ens, tcn_va_ens, gbr_va_pred],
            [cfg.model.blend_gru_weight, cfg.model.blend_tcn_weight, cfg.model.blend_gbr_weight],
        )
    elif cfg.model.blend_gbr_weight > 0.0:
        va_final_q = blend_quantile_predictions(
            [gru_va_ens, gbr_va_pred],
            [cfg.model.blend_gru_weight, cfg.model.blend_gbr_weight],
        )
    else:
        va_final_q = gru_va_ens

    meta_va = dataset.meta.loc[va_mask].reset_index(drop=True)
    reg_va = regimes.loc[va_mask].reset_index(drop=True)
    val_oof_df = _preds_to_df(
        meta_va,
        reg_va,
        va_final_q,
        target_mode=cfg.features.target_mode,
        wc_target_mode=cfg.features.wc_target_mode,
    )
    assert val_oof_df["target_date"].max() < pd.Timestamp(cfg.splits.test_cutoff)
    val_oof_path = cfg.paths.models_dir / "val_oof_predictions.csv"
    atomic_save_csv(val_oof_df, val_oof_path)
    sync_artifact(val_oof_path, cfg.paths.models_dir, sync_dir)

    op_df = pd.DataFrame(op_rows)
    atomic_save_csv(op_df, cfg.paths.tables_dir / "operational_metrics.csv")

    manifest = {
        "feature_set": cfg.features.feature_set,
        "target_mode": cfg.features.target_mode,
        "wc_target_mode": cfg.features.wc_target_mode,
        "model_family": cfg.model.model_family,
        "decoupled_targets": decoupled,
        "pruning_preset": pruning,
        "oil_pruning_preset": oil_pr,
        "wc_pruning_preset": wc_pr,
        "monotonic_quantiles": monotonic,
        "oil_monotonic_quantiles": oil_mono,
        "wc_monotonic_quantiles": wc_mono,
        "wc_physics_reg_weight": wc_phys_reg,
        "wc_physics_drop_tol": wc_drop_tol,
        "crmp_refine_tau": bool(cfg.features.crmp_refine_tau),
        "koval_throughput_mode": str(cfg.features.koval_throughput_mode),
        "koval_k_ridge": float(cfg.features.koval_k_ridge),
        "cv_pruning_spec": cfg.model.cv_pruning_spec,
        "blend_weights": {
            "gru": cfg.model.blend_gru_weight,
            "tcn": cfg.model.blend_tcn_weight,
            "gbr": cfg.model.blend_gbr_weight,
        },
        "ensemble_seeds": list(cfg.model.ensemble_seeds),
        "n_seq_feats": int(X_seq.shape[2]),
        "n_static_feats": int(static_all.shape[1]),
        "gru_params": count_parameters(gru_oil_models[0]) if decoupled else count_parameters(gru_models[0]),
        "uptime_ml_mode": uptime_ml_mode,
        "uptime_naive_mode": uptime_naive_mode,
        "test_cutoff": cfg.splits.test_cutoff,
        "sklearn_version": sklearn.__version__,
        "device": str(device),
        "amp": bool(cfg.model.use_amp),
    }
    man_path = cfg.paths.models_dir / "manifest.json"
    atomic_write_json(manifest, man_path)
    sync_artifact(man_path, cfg.paths.models_dir, sync_dir)

    return {
        "scaler": scaler,
        "gru_models": gru_models,
        "tcn_models": tcn_models,
        "gru_oil_models": gru_oil_models,
        "gru_wc_models": gru_wc_models,
        "tcn_oil_models": tcn_oil_models,
        "tcn_wc_models": tcn_wc_models,
        "gbr_model": gbr_prod,
        "arps_model": arps,
        "crmp_koval_baseline": crmp_koval_baseline,
        "crmp_model_train": crmp_model_train,
        "koval_model_train": koval_model_train,
        "uptime_bundle": uptime_bundle,
        "val_oof_df": val_oof_df,
        "decoupled_targets": decoupled,
        "pruning_preset": pruning,
        "oil_pruning_preset": oil_pr,
        "wc_pruning_preset": wc_pr,
        "oil_monotonic_quantiles": oil_mono,
        "wc_monotonic_quantiles": wc_mono,
        "cv_pruning_spec": cfg.model.cv_pruning_spec,
    }


def _load_cached_artifacts(cfg: PipelineConfig, device) -> Dict[str, Any]:
    man_path = cfg.paths.models_dir / "manifest.json"
    manifest: Dict[str, Any] = {}
    if man_path.exists():
        with open(man_path, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
    decoupled = bool(manifest.get("decoupled_targets", cfg.model.decoupled_targets))
    pruning = str(manifest.get("pruning_preset", cfg.model.pruning_preset))
    oil_pr = str(manifest.get("oil_pruning_preset", cfg.model.oil_pruning_preset or pruning))
    wc_pr = str(manifest.get("wc_pruning_preset", cfg.model.wc_pruning_preset or pruning))
    oil_mono = bool(manifest.get("oil_monotonic_quantiles", cfg.model.resolved_oil_monotonic()))
    wc_mono = bool(manifest.get("wc_monotonic_quantiles", cfg.model.resolved_wc_monotonic()))
    cv_pr_spec = manifest.get("cv_pruning_spec", cfg.model.cv_pruning_spec)

    import joblib
    scaler = PreCutoffScaler.load(cfg.paths.models_dir / "scalers_h30.pkl")
    gru_models: List[Any] = []
    tcn_models: List[Any] = []
    gru_oil_models: List[Any] = []
    gru_wc_models: List[Any] = []
    tcn_oil_models: List[Any] = []
    tcn_wc_models: List[Any] = []

    if decoupled:
        for sd in cfg.model.ensemble_seeds:
            gru_oil_models.append(load_torch_checkpoint(cfg.paths.models_dir / f"gru_oil_h30_seed{sd}.pt", device)[0])
            gru_wc_models.append(load_torch_checkpoint(cfg.paths.models_dir / f"gru_wc_h30_seed{sd}.pt", device)[0])
            po = cfg.paths.models_dir / f"tcn_oil_h30_seed{sd}.pt"
            pw = cfg.paths.models_dir / f"tcn_wc_h30_seed{sd}.pt"
            if po.exists() and pw.exists() and cfg.model.blend_tcn_weight > 0.0:
                tcn_oil_models.append(load_torch_checkpoint(po, device)[0])
                tcn_wc_models.append(load_torch_checkpoint(pw, device)[0])
    else:
        gru_models = [
            load_torch_checkpoint(cfg.paths.models_dir / f"gru_h30_seed{sd}.pt", device)[0]
            for sd in cfg.model.ensemble_seeds
        ]
        for sd in cfg.model.ensemble_seeds:
            p = cfg.paths.models_dir / f"tcn_h30_seed{sd}.pt"
            if p.exists() and cfg.model.blend_tcn_weight > 0.0:
                tcn_models.append(load_torch_checkpoint(p, device)[0])

    gbr_model = PooledQuantileHistGBR.load(cfg.paths.models_dir / "gbr_h30.pkl")
    arps_path = cfg.paths.models_dir / "arps_baseline.pkl"
    arps_model = joblib.load(arps_path) if arps_path.exists() else None
    cb_path = cfg.paths.models_dir / "crmp_koval_baseline.pkl"
    crmp_koval_baseline = joblib.load(cb_path) if cb_path.exists() else None
    ct_path = cfg.paths.models_dir / "crmp_model_train.pkl"
    kt_path = cfg.paths.models_dir / "koval_model_train.pkl"
    crmp_model_train = joblib.load(ct_path) if ct_path.exists() else None
    koval_model_train = joblib.load(kt_path) if kt_path.exists() else None
    up_path = cfg.paths.models_dir / "uptime_model.pkl"
    uptime_bundle = None
    if up_path.exists():
        try:
            uptime_bundle = joblib.load(up_path)
        except Exception as exc:
            print(f"  [warn] Could not unpickle {up_path.name} ({exc}); will use cached Step 6C CSV if available.")
    val_oof_path = cfg.paths.models_dir / "val_oof_predictions.csv"
    val_oof_df = pd.read_csv(val_oof_path, parse_dates=["target_date", "lag_date"]) if val_oof_path.exists() else None
    cv_oof_path = cfg.paths.models_dir / "cv_oof_predictions.csv"
    cv_oof_df = pd.read_csv(cv_oof_path, parse_dates=["target_date", "lag_date"]) if cv_oof_path.exists() else None
    return {
        "scaler": scaler,
        "gru_models": gru_models,
        "tcn_models": tcn_models,
        "gru_oil_models": gru_oil_models,
        "gru_wc_models": gru_wc_models,
        "tcn_oil_models": tcn_oil_models,
        "tcn_wc_models": tcn_wc_models,
        "gbr_model": gbr_model,
        "arps_model": arps_model,
        "crmp_koval_baseline": crmp_koval_baseline,
        "crmp_model_train": crmp_model_train,
        "koval_model_train": koval_model_train,
        "uptime_bundle": uptime_bundle,
        "val_oof_df": val_oof_df,
        "cv_oof_df": cv_oof_df,
        "decoupled_targets": decoupled,
        "pruning_preset": pruning,
        "oil_pruning_preset": oil_pr,
        "wc_pruning_preset": wc_pr,
        "oil_monotonic_quantiles": oil_mono,
        "wc_monotonic_quantiles": wc_mono,
        "cv_pruning_spec": cv_pr_spec,
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Equinor Volve zero-leakage forecasting pipeline.")
    parser.add_argument(
        "--steps",
        nargs="+",
        default=["all"],
        choices=["all", *ALL_STEPS, *PHASE2_EXTRA_STEPS, *PHASE3A_EXTRA_STEPS],
        help="Pipeline stages to execute (default: all).",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Load cached checkpoints & scalers from models/ instead of retraining.",
    )
    parser.add_argument("--show", action="store_true", help="Show interactive matplotlib windows.")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA AMP (FP16 forward, FP32 pinball loss).")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="Compute device.")
    parser.add_argument("--data-path", default=None, help="Optional override path to Volve production data.xlsx.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast sanity run (1 fold, 1 seed, 3 epochs, isolated outputs_smoke/ & models_smoke/).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse matching atomic checkpoints during phase2_cv, phase2_train, and step7b.",
    )
    parser.add_argument("--sync-dir", default=None, help="Optional directory to mirror checkpoints atomically (e.g. Drive).")
    parser.add_argument("--output-dir", default=None, help="Optional override for outputs/ directory.")
    parser.add_argument("--models-dir", default=None, help="Optional override for models/ directory.")
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=None,
        help="Optional override list of horizons for step7b (e.g. --horizons 90).",
    )
    parser.add_argument(
        "--merge-existing",
        action="store_true",
        help="Merge targeted step7b --horizons output into existing step7b_horizons.csv.",
    )
    parser.add_argument(
        "--crmp-refine-tau",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable optional Stage-2 tau_j refinement pass in CRMPModel.",
    )
    parser.add_argument(
        "--koval-throughput-mode",
        default=None,
        choices=["produced_liquid", "allocated_injection"],
        help="Cumulative throughput mode for KovalFractionalFlowModel.",
    )
    parser.add_argument(
        "--koval-k-ridge",
        type=float,
        default=None,
        help="Log-K ridge regularization weight toward K=2.0 in KovalFractionalFlowModel.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    cfg = PipelineConfig()
    cfg.model.use_amp = bool(args.amp)
    cfg.model.device = str(args.device)
    _apply_cli_physics_overrides(cfg, args)
    if args.data_path:
        cfg.paths.raw_excel = Path(args.data_path)

    if args.smoke:
        cfg.splits.cv_val_starts = ("2015-03-01",)
        cfg.model.ensemble_seeds = (42,)
        cfg.model.horizon_seeds = (42,)
        cfg.model.max_epochs = 3
        cfg.model.horizon_max_epochs = 3
        cfg.model.early_stop_patience = 2
        cfg.model.horizon_early_stop_patience = 2
        cfg.model.lr_patience = 1
        cfg.model.horizon_lr_patience = 1
        cfg.model.horizons = (7, 30)
        cfg.model.n_perm_repeats = 2
        cfg.calibration.mc_n_sims = 200
        if not args.models_dir:
            cfg.paths.models_dir = cfg.paths.root / "models_smoke"
        if not args.output_dir:
            cfg.paths.tables_dir = cfg.paths.root / "outputs_smoke" / "tables"
            cfg.paths.figures_dir = cfg.paths.root / "outputs_smoke" / "figures"

    if args.models_dir:
        cfg.paths.models_dir = Path(args.models_dir)
    if args.output_dir:
        out_root = Path(args.output_dir)
        cfg.paths.tables_dir = out_root / "tables"
        cfg.paths.figures_dir = out_root / "figures"

    sync_dir = Path(args.sync_dir) if args.sync_dir else None
    cfg.paths.ensure_dirs()

    requested = list(ALL_STEPS) if "all" in args.steps else args.steps
    device = resolve_device(cfg.model.device)
    t_total = time.perf_counter()

    print(
        f"=== Equinor Volve Forecasting Pipeline | steps={requested} | device={device} "
        f"| smoke={args.smoke} | resume={args.resume} ==="
    )
    raw = load_raw_volve(cfg.paths.raw_excel)
    field_wi_df = build_field_water_injection(raw)
    inj_df = build_per_injector_daily(raw)
    prod_all = prepare_producer_daily(
        raw,
        excluded_producers=cfg.features.excluded_producers,
        min_on_stream_hrs=cfg.features.min_on_stream_hrs,
    )

    if "physics" in requested:
        cb_path = cfg.paths.models_dir / "crmp_koval_baseline.pkl"
        _, _, crmp_df, koval_df = _export_pre_cutoff_physics(
            prod_all, inj_df, cfg, save_model_path=cb_path, sync_dir=sync_dir
        )
        print(f"\n=== Pre-Cutoff CRMP Connectivity Parameters (< {cfg.splits.test_cutoff}) ===")
        print(crmp_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print(f"\n=== Pre-Cutoff Koval Fractional-Flow Parameters (< {cfg.splits.test_cutoff}) ===")
        print(koval_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    if "audit" in requested:
        audit_df = audit_gauge_health(
            raw,
            cutoff_date=cfg.splits.test_cutoff,
            excluded_producers=cfg.features.excluded_producers,
            min_on_stream_hrs=cfg.features.min_on_stream_hrs,
        )
        audit_df.to_csv(cfg.paths.tables_dir / "gauge_health_audit.csv", index=False)
        plot_field_history_and_gauges(
            prod_all,
            cfg.paths.figures_dir / "field_history_and_gauges.png",
            val_start=cfg.splits.val_start,
            test_cutoff=cfg.splits.test_cutoff,
            show=args.show,
        )
        print("\n=== Gauge Health Audit ===")
        print(
            audit_df[
                [
                    "well",
                    "active_days",
                    "valid_pdg",
                    "pdg_uptime_pct",
                    "pre_cutoff_shutin_pct",
                    "post_cutoff_shutin_pct",
                    "pdg_strategy",
                ]
            ].to_string(index=False)
        )

    # Pre-cutoff CV selection (strictly < 2015-06-01)
    saved_sel: Optional[Dict[str, Any]] = None
    if "phase3_cv" in requested and not args.skip_train:
        base_sel = _load_saved_selection(cfg)
        if base_sel is not None:
            _apply_selected_config(cfg, base_sel)
        elif args.smoke:
            cfg.features.target_mode = "median_log1p"
            cfg.model.model_family = "blend_all"
            cfg.model.blend_gru_weight = 0.5
            cfg.model.blend_tcn_weight = 0.25
            cfg.model.blend_gbr_weight = 0.25
        _apply_cli_physics_overrides(cfg, args)
        p3_res = run_phase3_cv(
            prod_all, field_wi_df, inj_df, cfg, smoke=args.smoke, resume=args.resume, sync_dir=sync_dir
        )
        saved_sel = p3_res["selected"]
        _apply_selected_config(cfg, saved_sel)
        _apply_cli_physics_overrides(cfg, args)
    elif "phase2_cv" in requested and not args.skip_train:
        base_sel = _load_saved_selection(cfg)
        if base_sel is not None:
            _apply_selected_config(cfg, base_sel)
        elif args.smoke:
            cfg.features.target_mode = "median_log1p"
            cfg.model.model_family = "blend_all"
            cfg.model.blend_gru_weight = 0.5
            cfg.model.blend_tcn_weight = 0.25
            cfg.model.blend_gbr_weight = 0.25
        _apply_cli_physics_overrides(cfg, args)
        p2_res = run_phase2_cv(prod_all, field_wi_df, cfg, smoke=args.smoke, resume=args.resume, sync_dir=sync_dir)
        saved_sel = p2_res["selected"]
        _apply_selected_config(cfg, saved_sel)
        _apply_cli_physics_overrides(cfg, args)
    elif "cv" in requested and not args.skip_train:
        saved_sel = run_pre_cutoff_cv(prod_all, field_wi_df, cfg)
        _apply_selected_config(cfg, saved_sel)
        _apply_cli_physics_overrides(cfg, args)
    else:
        saved_sel = _load_saved_selection(cfg)
        if saved_sel is not None:
            _apply_selected_config(cfg, saved_sel)
        saved_sel = _ensure_h90_routing_from_pre_cutoff_cv(cfg, saved_sel)
        _apply_cli_physics_overrides(cfg, args)
        if saved_sel is not None:
            h90_info = f" | h90={cfg.model.h90_config_label} ({cfg.model.h90_feature_set})" if cfg.model.h90_feature_set else ""
            print(
                f"\nLoaded CV-selected config: {saved_sel.get('model_label', cfg.model.model_family)} | "
                f"feat={saved_sel.get('feature_set', cfg.features.feature_set)} | "
                f"target={saved_sel.get('target_mode', cfg.features.target_mode)} | "
                f"decoupled={cfg.model.decoupled_targets} | "
                f"oil={cfg.model.resolved_oil_pruning()}/mono={cfg.model.resolved_oil_monotonic()} | "
                f"wc={cfg.model.resolved_wc_pruning()}/mono={cfg.model.resolved_wc_monotonic()}{h90_info}"
            )

    need_main = any(
        s in requested
        for s in ("train", "phase2_train", "phase3_train", "eval", "calibrate", "step6c", "portfolio_mc", "step7a", "step7b", "cqr_oof", "handoff")
    )
    if not need_main:
        print(f"\nDone in {time.perf_counter() - t_total:.1f}s.")
        return

    will_train = any(s in requested for s in ("train", "phase2_train", "phase3_train")) and not args.skip_train
    need_dataset = will_train or any(s in requested for s in ("eval", "step7a", "step7b", "cqr_oof"))
    # Allow cached post-processing (`step6c`, `portfolio_mc`, `handoff` with `--skip-train`) without loading sklearn pickles
    only_cached_post = args.skip_train and all(s in ("step6c", "portfolio_mc", "handoff") for s in requested)
    need_artifacts = any(
        s in requested for s in ("train", "phase2_train", "phase3_train", "eval", "calibrate", "step6c", "portfolio_mc", "step7a", "cqr_oof")
    )
    artifacts: Optional[Dict[str, Any]] = None
    if need_artifacts and not will_train and not only_cached_post:
        artifacts = _load_cached_artifacts(cfg, device)
        print(f"\nLoaded cached checkpoints & scalers from {cfg.paths.models_dir}")

    # For v3_crm_physics, fit CRMP+Koval strictly < val_start (matching PreCutoffScaler) for training/eval
    crmp_train: Optional[CRMPModel] = None
    koval_train: Optional[KovalFractionalFlowModel] = None
    if need_dataset and cfg.features.feature_set == "v3_crm_physics":
        if artifacts is not None and artifacts.get("crmp_model_train") is not None and artifacts.get("koval_model_train") is not None:
            crmp_train = artifacts["crmp_model_train"]
            koval_train = artifacts["koval_model_train"]
        else:
            crmp_train = CRMPModel(refine_tau=cfg.features.crmp_refine_tau).fit(
                prod_all, inj_df, fit_cutoff=cfg.splits.val_start
            )
            koval_train = KovalFractionalFlowModel(
                throughput_mode=cfg.features.koval_throughput_mode,
                k_ridge=cfg.features.koval_k_ridge,
            ).fit(prod_all, crmp_train, inj_df, fit_cutoff=cfg.splits.val_start)

    dataset = (
        _build_main_dataset(
            prod_all,
            field_wi_df,
            cfg,
            inj_df=inj_df,
            crmp_model=crmp_train,
            koval_model=koval_train,
        )
        if need_dataset
        else None
    )
    if dataset is not None:
        tr_mask, va_mask, te_mask, tr_gbr_mask = _split_masks(dataset, cfg)
    else:
        tr_mask = va_mask = te_mask = tr_gbr_mask = None

    if ("phase2_train" in requested or "phase3_train" in requested) and not args.skip_train:
        assert dataset is not None
        up_ml_mode = str(saved_sel.get("uptime_ml_model", "hurdle_cls_cond")) if saved_sel else "hurdle_cls_cond"
        up_nai_mode = str(saved_sel.get("uptime_naive_model", "naive_trailing_30d")) if saved_sel else "naive_trailing_30d"
        artifacts = _train_production_phase2(
            dataset, prod_all, field_wi_df, cfg, device,
            resume=args.resume, sync_dir=sync_dir,
            uptime_ml_mode=up_ml_mode, uptime_naive_mode=up_nai_mode,
            inj_df=inj_df, crmp_model_train=crmp_train, koval_model_train=koval_train,
        )
    elif "train" in requested and not args.skip_train:
        assert dataset is not None
        artifacts = _train_production(dataset, prod_all, cfg, device)

    if "cqr_oof" in requested:
        val_oof_ref = artifacts["val_oof_df"] if artifacts is not None else None
        run_pre_cutoff_cqr_and_dca_checks(prod_all, field_wi_df, cfg, val_oof_5seed_df=val_oof_ref)
        saved_sel = _load_saved_selection(cfg)
        if saved_sel is not None:
            _apply_selected_config(cfg, saved_sel)

    pred_df: Optional[pd.DataFrame] = None
    if "eval" in requested and artifacts is not None:
        scaler: PreCutoffScaler = artifacts["scaler"]
        decoupled = bool(artifacts.get("decoupled_targets", cfg.model.decoupled_targets))
        pruning = str(artifacts.get("pruning_preset", cfg.model.pruning_preset))
        oil_pr = str(artifacts.get("oil_pruning_preset", cfg.model.resolved_oil_pruning()))
        wc_pr = str(artifacts.get("wc_pruning_preset", cfg.model.resolved_wc_pruning()))
        arps_model: Optional[PeakAnchoredArpsBaseline] = artifacts["arps_model"]

        X_seq, static_all, _, regimes = scaler.transform(dataset)
        meta_te = dataset.meta.loc[te_mask].copy().reset_index(drop=True)
        reg_te = regimes.loc[te_mask].reset_index(drop=True)
        X_tab_te = dataset.X_tab.loc[te_mask]
        blend_w = (cfg.model.blend_gru_weight, cfg.model.blend_tcn_weight, cfg.model.blend_gbr_weight)

        inf_timings: Dict[str, float] = {}
        t0_inf = time.perf_counter()
        final_raw, gru_ens_raw, _, gbr_raw = predict_bundle_quantiles(
            artifacts,
            X_seq[te_mask],
            static_all[te_mask],
            X_tab_te,
            dataset.seq_feature_names,
            dataset.static_feature_names,
            len(scaler.well_names),
            blend_w,
            device,
            decoupled_targets=decoupled,
            pruning_preset=pruning,
            oil_pruning_preset=oil_pr,
            wc_pruning_preset=wc_pr,
            custom_pruning_spec=artifacts.get("cv_pruning_spec") or cfg.model.cv_pruning_spec,
        )
        inf_timings["Ensemble_Total"] = (time.perf_counter() - t0_inf) * 1000.0

        seed_oil_p50 = None
        if not decoupled and cfg.model.model_family == "gru":
            gru_seed_raw = np.stack(
                [predict_torch_model(m, X_seq[te_mask], static_all[te_mask], device)[0] for m in artifacts["gru_models"]],
                axis=0,
            )
            seed_oil_p50 = np.stack(
                [
                    invert_predictions(
                        gru_seed_raw[s],
                        meta_te,
                        target_mode=cfg.features.target_mode,
                        wc_target_mode=cfg.features.wc_target_mode,
                    )[0][:, 1]
                    for s in range(len(artifacts["gru_models"]))
                ],
                axis=0,
            )

        if not decoupled:
            for sd, m in zip(cfg.model.ensemble_seeds, artifacts["gru_models"]):
                _, gms = predict_torch_model(m, X_seq[te_mask], static_all[te_mask], device)
                inf_timings[f"QuantileGRU (seed {sd})"] = gms
            if artifacts.get("tcn_models"):
                for sd, m in zip(cfg.model.ensemble_seeds, artifacts["tcn_models"]):
                    _, tms = predict_torch_model(m, X_seq[te_mask], static_all[te_mask], device)
                    inf_timings[f"QuantileTCN (seed {sd})"] = tms
        _, gbr_ms = artifacts["gbr_model"].predict_timed(X_tab_te)
        inf_timings["PooledQuantileHistGBR (6 trees)"] = gbr_ms

        gru_oil_q, gru_wc_q = invert_predictions(
            gru_ens_raw, meta_te, target_mode=cfg.features.target_mode, wc_target_mode=cfg.features.wc_target_mode
        )
        gbr_oil_q, gbr_wc_q = invert_predictions(
            gbr_raw, meta_te, target_mode=cfg.features.target_mode, wc_target_mode=cfg.features.wc_target_mode
        )

        # Refresh Test Inf (ms) in operational_metrics.csv while preserving training metrics
        op_path = cfg.paths.tables_dir / "operational_metrics.csv"
        if op_path.exists():
            op_df = pd.read_csv(op_path)
            for idx_op, row_op in op_df.iterrows():
                mname = str(row_op["Model"])
                if mname in inf_timings:
                    op_df.loc[idx_op, "Test Inf (ms)"] = inf_timings[mname]
            op_df.to_csv(op_path, index=False)

        pred_df = _preds_to_df(
            meta_te,
            reg_te,
            final_raw,
            target_mode=cfg.features.target_mode,
            wc_target_mode=cfg.features.wc_target_mode,
        )
        pred_df["oil_gru_p50"] = gru_oil_q[:, 1]
        pred_df["wc_gru_p50"] = gru_wc_q[:, 1]
        pred_df["oil_gbr_p50"] = gbr_oil_q[:, 1]
        pred_df["wc_gbr_p50"] = gbr_wc_q[:, 1]
        if arps_model is not None:
            pred_df["oil_arps"] = arps_model.predict(meta_te)
        pred_df["oil_rolling_dca"] = RollingCausalDCABaseline(
            window_active_days=365,
            mode="hyperbolic",
            anchor_mode="win_end",
        ).predict_cached(
            prod_all,
            meta_te,
            cache_path=cfg.paths.models_dir / "rolling_dca_cache.pkl",
        )

        # Standalone CRMP + Koval Physics Baseline (fit strictly < test_cutoff)
        cb = artifacts.get("crmp_koval_baseline")
        if cb is not None and isinstance(cb, dict) and "crmp" in cb and "koval" in cb:
            crmp_eval, koval_eval = cb["crmp"], cb["koval"]
        else:
            crmp_eval, koval_eval, _, _ = _export_pre_cutoff_physics(
                prod_all, inj_df, cfg, save_model_path=cfg.paths.models_dir / "crmp_koval_baseline.pkl", sync_dir=sync_dir
            )
        if not (cfg.paths.tables_dir / "crmp_parameters.csv").exists() or not (cfg.paths.figures_dir / "crmp_connectivity.png").exists():
            c_df_e = crmp_eval.to_parameters_df()
            atomic_save_csv(c_df_e, cfg.paths.tables_dir / "crmp_parameters.csv")
            atomic_save_csv(koval_eval.to_parameters_df(), cfg.paths.tables_dir / "koval_parameters.csv")
            plot_crmp_connectivity(c_df_e, cfg.paths.figures_dir / "crmp_connectivity.png", show=False)

        phys_te_df = predict_crmp_koval_baseline(meta_te, prod_all, inj_df, crmp_eval, koval_eval)
        pred_df["oil_crmp_koval"] = phys_te_df["crm_q_oil_pred"].to_numpy(dtype=np.float64)
        pred_df["wc_koval"] = phys_te_df["koval_wc_pred"].to_numpy(dtype=np.float64)

        # Strict non-crossing assertion on raw outputs
        assert (pred_df["oil_P90_low"] <= pred_df["oil_P50_mid"] + 1e-6).all()
        assert (pred_df["oil_P50_mid"] <= pred_df["oil_P10_high"] + 1e-6).all()
        assert (pred_df["wc_P90_low"] <= pred_df["wc_P50_mid"] + 1e-6).all()
        assert (pred_df["wc_P50_mid"] <= pred_df["wc_P10_high"] + 1e-6).all()

        extra_oil = {
            "Oil Arps (%)": "oil_arps",
            "Oil Rolling DCA (%)": "oil_rolling_dca",
            "Oil CRMP+Koval (%)": "oil_crmp_koval",
            "Oil Q-HistGBR (%)": "oil_gbr_p50",
            "Oil Q-GRU (%)": "oil_gru_p50",
        }
        extra_wc = {
            "WC Koval (pts)": "wc_koval",
            "WC Q-HistGBR (pts)": "wc_gbr_p50",
            "WC Q-GRU (pts)": "wc_gru_p50",
        }
        sb5 = build_step5_scoreboard(
            pred_df,
            all_seed_oil_p50=seed_oil_p50,
            extra_oil_cols=extra_oil,
            extra_wc_cols=extra_wc,
        )
        pred_df.to_csv(cfg.paths.tables_dir / "step5_predictions.csv", index=False)
        sb5.to_csv(cfg.paths.tables_dir / "step5_scoreboard.csv", index=False)

        print(f"\n=== Step 5 Scoreboard — Blind Test >= {cfg.splits.test_cutoff} ({len(pred_df)} well-days) ===")
        print(sb5.to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    cal_df: Optional[pd.DataFrame] = None
    if "calibrate" in requested:
        if pred_df is None:
            pred_path = cfg.paths.tables_dir / "step5_predictions.csv"
            pred_df = pd.read_csv(pred_path, parse_dates=["target_date", "lag_date"])
        warmup_df = artifacts["val_oof_df"] if (artifacts is not None and cfg.calibration.causal_val_warmup) else None
        cal_df = apply_causal_cqr_aci(
            pred_df,
            horizon_days=cfg.features.horizon_days,
            alpha=cfg.calibration.alpha,
            min_hist=cfg.calibration.min_hist,
            max_hist=cfg.calibration.max_hist,
            use_aci=cfg.calibration.use_aci,
            aci_gamma=cfg.calibration.aci_gamma,
            warmup_df=warmup_df,
            asymmetric=cfg.calibration.asymmetric,
        )
        assert (cal_df["oil_P90_cal"] <= cal_df["oil_P50_mid"] + 1e-6).all()
        assert (cal_df["oil_P50_mid"] <= cal_df["oil_P10_cal"] + 1e-6).all()
        assert (cal_df["wc_P90_cal"] <= cal_df["wc_P50_mid"] + 1e-6).all()
        assert (cal_df["wc_P50_mid"] <= cal_df["wc_P10_cal"] + 1e-6).all()

        sb6 = build_step6_scoreboard(cal_df)
        cum_df = compute_cumulative_oil(cal_df, sm3_to_bbl=cfg.calibration.sm3_to_bbl)
        boot_df = compute_bootstrap_summary(cal_df, n_boot=50 if args.smoke else 500)
        cqr_cmp_df = compare_cqr_modes(
            pred_df,
            warmup_df,
            cfg,
            split_label=f"Blind Test (>= {cfg.splits.test_cutoff})",
        )

        cal_df.to_csv(cfg.paths.tables_dir / "step6_predictions.csv", index=False)
        sb6.to_csv(cfg.paths.tables_dir / "step6_scoreboard.csv", index=False)
        cum_df.to_csv(cfg.paths.tables_dir / "step6_cumulative.csv", index=False)
        boot_df.to_csv(cfg.paths.tables_dir / "bootstrap_cis.csv", index=False)
        cqr_cmp_df.to_csv(cfg.paths.tables_dir / "cqr_blind_comparison.csv", index=False)
        plot_step6_calibrated(cal_df, sb6, cfg.paths.figures_dir / "step6_cqr_calibrated.png", show=args.show)
        if {"15/9-F-12", "15/9-F-1 C"}.issubset(set(cal_df["well"].astype(str).unique())):
            plot_step6_highlight(
                cal_df,
                sb6,
                cfg.paths.figures_dir / "step6_cqr_highlight.png",
                show=args.show,
            )

        print(
            f"\n=== Step 6A — Causal CQR + ACI (gamma={cfg.calibration.aci_gamma}, min_hist={cfg.calibration.min_hist}, "
            f"max_hist={cfg.calibration.max_hist}, val_warmup={cfg.calibration.causal_val_warmup}, "
            f"asymmetric={cfg.calibration.asymmetric}) ==="
        )
        print(sb6.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
        print("\n=== Step 6A Diagnostic — Blind-Test Symmetric vs. Asymmetric Comparison (Post-Hoc Only) ===")
        print(cqr_cmp_df.to_string(index=False, float_format=lambda x: f"{x:.3f}" if x < 5 else f"{x:.1f}"))
        print("\n=== Step 6B — Active-Day 24h-Eq Cumulative Oil ===")
        print(cum_df.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
        print(f"\n=== Weekly Block-Bootstrap 95% CIs (n={50 if args.smoke else 500}) ===")
        print(boot_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

        # Workstream 2B — Step 6C: 2-Stage Calendar-Day Booked Oil & Error Decomposition
    def _run_step6c() -> None:
        cal_preds_path = cfg.paths.tables_dir / "step6c_calendar_predictions.csv"
        sel_mode = str((saved_sel or {}).get("uptime_model_selected", "naive_trailing_60d"))
        ml_mode = str((saved_sel or {}).get("uptime_ml_model", "hurdle_cls_cond"))
        naive_mode = str((saved_sel or {}).get("uptime_naive_model", "naive_trailing_60d"))
        stage2_label = str((saved_sel or {}).get("model_label", cfg.model.model_label or cfg.model.model_family))

        req_cols = {
            "well", "target_date", "regime", "uptime_frac", "is_active_target",
            "booked_oil_actual", "oil_24h_eff", "anchor_oil_ff",
            "hurdle_uptime_hat", "naive_uptime_hat", "stage2_oil_24h_hat",
        }
        merged_6c: Optional[pd.DataFrame] = None
        if artifacts is None and args.skip_train and cal_preds_path.exists():
            cand = pd.read_csv(cal_preds_path, parse_dates=["target_date"])
            if req_cols.issubset(cand.columns) and len(cand) > 0:
                merged_6c = cand.copy()
                if sel_mode == ml_mode:
                    merged_6c["selected_uptime_hat"] = merged_6c["hurdle_uptime_hat"]
                elif sel_mode == "naive_trailing_60d" and "trailing_uptime_60d" in merged_6c.columns:
                    merged_6c["selected_uptime_hat"] = merged_6c["trailing_uptime_60d"]
                elif sel_mode == "naive_trailing_30d" and "trailing_uptime_30d" in merged_6c.columns:
                    merged_6c["selected_uptime_hat"] = merged_6c["trailing_uptime_30d"]
                else:
                    merged_6c["selected_uptime_hat"] = merged_6c["naive_uptime_hat"]
                print(f"\n  [Step 6C] Reused cached calendar predictions ({len(merged_6c)} rows) from {cal_preds_path.name} (no model artifacts loaded)")

        if merged_6c is None:
            if artifacts is None:
                raise RuntimeError("Step 6C requires either cached step6c_calendar_predictions.csv or loaded model artifacts.")
            uptime_ds = build_calendar_uptime_dataset(
                prod_all,
                field_wi_df,
                horizon_days=cfg.features.horizon_days,
                seq_len=cfg.features.seq_len,
                min_on_stream_hrs=cfg.features.min_on_stream_hrs,
                min_well_samples=cfg.features.min_well_samples,
                excluded_producers=cfg.features.excluded_producers,
            )
            cal_s2_ds = build_calendar_stage2_dataset(
                prod_all,
                field_wi_df,
                horizon_days=cfg.features.horizon_days,
                feature_set=cfg.features.feature_set,
                seq_len=cfg.features.seq_len,
                lag_tolerance_days=cfg.features.lag_tolerance_days,
                min_well_samples=cfg.features.min_well_samples,
                min_on_stream_hrs=cfg.features.min_on_stream_hrs,
                excluded_producers=cfg.features.excluded_producers,
                inj_df=inj_df if cfg.features.feature_set == "v3_crm_physics" else None,
                crmp_model=artifacts.get("crmp_model_train") or crmp_train,
                koval_model=artifacts.get("koval_model_train") or koval_train,
                crmp_refine_tau=cfg.features.crmp_refine_tau,
                koval_throughput_mode=cfg.features.koval_throughput_mode,
                koval_k_ridge=cfg.features.koval_k_ridge,
            )
            tc_ts = pd.Timestamp(cfg.splits.test_cutoff)
            up_bundle = artifacts.get("uptime_bundle")
            if up_bundle is None:
                up_tr = (pd.to_datetime(uptime_ds.meta["target_date"]) < tc_ts).to_numpy()
                up_ml = Stage1UptimePredictor(mode=ml_mode, random_state=42).fit(
                    uptime_ds.X.loc[up_tr], uptime_ds.meta.loc[up_tr], cutoff_date=cfg.splits.test_cutoff
                )
                up_nai = Stage1UptimePredictor(mode=naive_mode, random_state=42).fit(
                    uptime_ds.X.loc[up_tr], uptime_ds.meta.loc[up_tr], cutoff_date=cfg.splits.test_cutoff
                )
                up_bundle = {"ml": up_ml, "naive": up_nai, "ml_mode": ml_mode, "naive_mode": naive_mode}
            else:
                ml_mode = str(up_bundle.get("ml_mode", ml_mode))
                naive_mode = str(up_bundle.get("naive_mode", naive_mode))

            up_te = (pd.to_datetime(uptime_ds.meta["target_date"]) >= tc_ts).to_numpy()
            up_meta_te = uptime_ds.meta.loc[up_te].copy().reset_index(drop=True)
            up_meta_te["hurdle_uptime_hat"] = up_bundle["ml"].predict(uptime_ds.X.loc[up_te], up_meta_te)
            up_meta_te["naive_uptime_hat"] = up_bundle["naive"].predict(uptime_ds.X.loc[up_te], up_meta_te)
            if sel_mode == ml_mode:
                up_meta_te["selected_uptime_hat"] = up_meta_te["hurdle_uptime_hat"]
            elif sel_mode == naive_mode:
                up_meta_te["selected_uptime_hat"] = up_meta_te["naive_uptime_hat"]
            elif sel_mode == "naive_trailing_60d" and "trailing_uptime_60d" in up_meta_te.columns:
                up_meta_te["selected_uptime_hat"] = up_meta_te["trailing_uptime_60d"]
            elif sel_mode == "naive_trailing_30d" and "trailing_uptime_30d" in up_meta_te.columns:
                up_meta_te["selected_uptime_hat"] = up_meta_te["trailing_uptime_30d"]
            else:
                up_meta_te["selected_uptime_hat"] = up_meta_te["naive_uptime_hat"]

            scaler_s2: PreCutoffScaler = artifacts["scaler"]
            xs_c, st_c, _, reg_c = scaler_s2.transform(cal_s2_ds)
            s2_te = (pd.to_datetime(cal_s2_ds.meta["target_date"]) >= tc_ts).to_numpy()
            s2_raw, _, _, _ = predict_bundle_quantiles(
                artifacts,
                xs_c[s2_te],
                st_c[s2_te],
                cal_s2_ds.X_tab.loc[s2_te],
                cal_s2_ds.seq_feature_names,
                cal_s2_ds.static_feature_names,
                len(scaler_s2.well_names),
                (cfg.model.blend_gru_weight, cfg.model.blend_tcn_weight, cfg.model.blend_gbr_weight),
                device,
                decoupled_targets=bool(artifacts.get("decoupled_targets", cfg.model.decoupled_targets)),
                pruning_preset=str(artifacts.get("pruning_preset", cfg.model.pruning_preset)),
                oil_pruning_preset=str(artifacts.get("oil_pruning_preset", cfg.model.resolved_oil_pruning())),
                wc_pruning_preset=str(artifacts.get("wc_pruning_preset", cfg.model.resolved_wc_pruning())),
                custom_pruning_spec=artifacts.get("cv_pruning_spec") or cfg.model.cv_pruning_spec,
            )
            s2_meta_te = cal_s2_ds.meta.loc[s2_te].copy().reset_index(drop=True)
            s2_oil_q, _ = invert_predictions(
                s2_raw,
                s2_meta_te,
                target_mode=cfg.features.target_mode,
                wc_target_mode=cfg.features.wc_target_mode,
            )
            s2_meta_te["stage2_oil_24h_hat"] = s2_oil_q[:, 1]
            s2_meta_te["regime"] = reg_c.loc[s2_te].to_numpy()

            merged_6c = up_meta_te.merge(
                s2_meta_te[["well", "target_date", "regime", "stage2_oil_24h_hat"]],
                on=["well", "target_date"],
                how="inner",
            )
            merged_6c["stage2_model_label"] = stage2_label

        booked_df = build_booked_calendar_oil_table(
            merged_6c,
            sm3_to_bbl=cfg.calibration.sm3_to_bbl,
            selected_uptime_label=sel_mode,
            ml_uptime_label=ml_mode,
        )
        booked_df.to_csv(cfg.paths.tables_dir / "step6c_booked_calendar_oil.csv", index=False)
        merged_6c.to_csv(cal_preds_path, index=False)
        plot_step6c_booked_calendar_oil(
            booked_df,
            cfg.paths.figures_dir / "step6c_booked_calendar_oil.png",
            show=args.show,
        )
        print(
            f"\n=== Step 6C — 2-Stage Calendar-Day Booked Oil "
            f"(Stage-2={stage2_label} | CV-Selected={sel_mode} vs ML Challenger={ml_mode}) ==="
        )
        print(
            booked_df[
                [
                    "Well", "Actual Booked (kSm3)", "Naive Err (%)",
                    "CV-Selected 2-Stage (kSm3)", "CV-Selected Err (%)",
                    "Shut-In / Uptime Err (kSm3)", "Rate Err (kSm3)",
                    "Shut-In Err Share (%)", "ML Hurdle Err (%)",
                ]
            ].to_string(index=False, float_format=lambda x: f"{x:.1f}")
        )

    def _refresh_portfolio_mc_oof_validation():
        oof_src: Optional[pd.DataFrame] = None
        p_cv = cfg.paths.models_dir / "cv_oof_predictions.csv"
        p_va = cfg.paths.models_dir / "val_oof_predictions.csv"
        if artifacts is not None and artifacts.get("cv_oof_df") is not None:
            oof_src = artifacts["cv_oof_df"].copy()
            oof_label = "cv_oof_predictions.csv"
        elif p_cv.exists():
            oof_src = pd.read_csv(p_cv, parse_dates=["target_date", "lag_date"])
            oof_label = "cv_oof_predictions.csv"
        elif artifacts is not None and artifacts.get("val_oof_df") is not None:
            oof_src = artifacts["val_oof_df"].copy()
            oof_label = "val_oof_predictions.csv"
        elif p_va.exists():
            oof_src = pd.read_csv(p_va, parse_dates=["target_date", "lag_date"])
            oof_label = "val_oof_predictions.csv"
        else:
            raise FileNotFoundError("No pre-cutoff OOF predictions found for portfolio_mc (run phase3_cv or train first).")

        tc_ts = pd.Timestamp(cfg.splits.test_cutoff)
        assert pd.to_datetime(oof_src["target_date"]).max() < tc_ts, "Post-cutoff leakage in portfolio_mc OOF source!"
        if "oil_P90_cal" not in oof_src.columns or "oil_P10_cal" not in oof_src.columns:
            oof_src = apply_causal_cqr_aci(
                oof_src,
                horizon_days=cfg.features.horizon_days,
                alpha=cfg.calibration.alpha,
                min_hist=cfg.calibration.min_hist,
                max_hist=cfg.calibration.max_hist,
                use_aci=cfg.calibration.use_aci,
                aci_gamma=cfg.calibration.aci_gamma,
                asymmetric=cfg.calibration.asymmetric,
            )

        mc_methods = ("gaussian_ar1", "gaussian_ar1_bias", "moving_block")
        oof_val_n_sims = 200 if args.smoke else 500
        oof_val_df = validate_portfolio_mc_calibration(
            oof_src,
            window_days=(30, 90),
            step_days=7,
            n_sims=oof_val_n_sims,
            seed=cfg.calibration.mc_seed,
            methods=mc_methods,
            block_days=cfg.calibration.mc_block_days,
            alpha=cfg.calibration.alpha,
        )
        oof_val_df.to_csv(cfg.paths.tables_dir / "step6_portfolio_mc_oof_validation.csv", index=False)
        return oof_src, oof_label, oof_val_df

    cached_oof_bundle = None
    if ("phase3_train" in requested or "calibrate" in requested) and artifacts is not None:
        _run_step6c()
    elif "step6c" in requested:
        _run_step6c()

    if "phase3_train" in requested and (
        (artifacts is not None and (artifacts.get("cv_oof_df") is not None or artifacts.get("val_oof_df") is not None))
        or (cfg.paths.models_dir / "cv_oof_predictions.csv").exists()
        or (cfg.paths.models_dir / "val_oof_predictions.csv").exists()
    ):
        cached_oof_bundle = _refresh_portfolio_mc_oof_validation()
        print(f"  [phase3_train] Refreshed step6_portfolio_mc_oof_validation.csv from {cached_oof_bundle[1]}")

    if "portfolio_mc" in requested:
        if cal_df is None:
            cal_path = cfg.paths.tables_dir / "step6_predictions.csv"
            cal_df = pd.read_csv(cal_path, parse_dates=["target_date", "lag_date"])
        if cached_oof_bundle is None:
            cached_oof_bundle = _refresh_portfolio_mc_oof_validation()
        oof_src, oof_label, oof_val_df = cached_oof_bundle
        mc_methods = ("gaussian_ar1", "gaussian_ar1_bias", "moving_block")
        oof_val_n_sims = 200 if args.smoke else 500

        # Strictly pre-cutoff method selection (zero blind-test peeking)
        cm_oof = fit_residual_correlation_model(
            oof_src,
            cutoff_date=cfg.splits.test_cutoff,
            block_days=cfg.calibration.mc_block_days,
            seed=cfg.calibration.mc_seed,
        )
        chosen_method = cfg.calibration.mc_method
        if len(oof_val_df) > 0:
            gb_sub = oof_val_df[oof_val_df["Method"] == "gaussian_ar1_bias"]
            gb_30 = gb_sub[gb_sub["Window (days)"] == 30]
            gb_90 = gb_sub[gb_sub["Window (days)"] == 90]
            gb_ok = (
                cm_oof.pooled_gamma >= 0.05
                and len(gb_30) > 0
                and len(gb_90) > 0
                and (70.0 <= float(gb_30["MC Cov 80 (%)"].iloc[0]) <= 90.0)
                and (70.0 <= float(gb_90["MC Cov 80 (%)"].iloc[0]) <= 96.0)
                and float(gb_90["MC Mean Width (kSm3)"].iloc[0]) < float(gb_90["Naive Mean Width (kSm3)"].iloc[0])
            )
            if gb_ok:
                chosen_method = "gaussian_ar1_bias"
            else:
                scores = {}
                for meth, g in oof_val_df.groupby("Method"):
                    scores[str(meth)] = (
                        float(np.mean(np.abs(g["MC Cov 80 (%)"] - 80.0))),
                        float(np.mean(g["MC Winkler (kSm3)"])),
                    )
                chosen_method = min(scores, key=lambda k: scores[k])

        blind_roll_df = evaluate_blind_rolling_portfolio_mc(
            cal_df,
            oof_src,
            window_days=(30, 90),
            step_days=7,
            n_sims=oof_val_n_sims,
            seed=cfg.calibration.mc_seed,
            methods=mc_methods,
            block_days=cfg.calibration.mc_block_days,
            alpha=cfg.calibration.alpha,
        )
        blind_roll_df.to_csv(cfg.paths.tables_dir / "step6_portfolio_mc_blind_rolling.csv", index=False)

        mc_df, sim_bundle = simulate_correlated_cumulative_oil(
            cal_df,
            oof_src,
            n_sims=cfg.calibration.mc_n_sims,
            seed=cfg.calibration.mc_seed,
            method=chosen_method,
            block_days=cfg.calibration.mc_block_days,
            sm3_to_bbl=cfg.calibration.sm3_to_bbl,
            corr_model=cm_oof,
        )
        mc_df.to_csv(cfg.paths.tables_dir / "step6_portfolio_mc.csv", index=False)
        plot_step6_portfolio_cumulative_mc(
            sim_bundle,
            oof_val_df,
            cfg.paths.figures_dir / "step6_portfolio_cumulative_mc.png",
            show=args.show,
            blind_val_df=blind_roll_df,
        )

        print(f"\n=== Workstream 2C — Pre-Cutoff OOF Portfolio MC Calibration ({oof_label}, pooled_gamma={cm_oof.pooled_gamma:.3f}) ===")
        if len(oof_val_df) > 0:
            print(oof_val_df.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
        print("\n=== Workstream 2C — Blind-Test Rolling 30d/90d Portfolio MC Calibration ===")
        if len(blind_roll_df) > 0:
            print(blind_roll_df.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
        print(f"\n=== Workstream 2C — Correlated Portfolio Cumulative Oil (method={chosen_method}, n_sims={cfg.calibration.mc_n_sims}) ===")
        print(
            mc_df[
                [
                    "Well", "Actual (kSm3)", "P50_daily_sum (kSm3)", "P90_mc (kSm3)", "P50_mc (kSm3)", "P10_mc (kSm3)",
                    "P50_Drift (%)", "Naive_Width (kSm3)", "MC_Width (kSm3)", "Width_Reduction (%)",
                    "Actual_In_MC_Band", "Phi_AR1", "Gamma_Bias",
                ]
            ].to_string(index=False, float_format=lambda x: f"{x:.2f}" if abs(x) < 2 else f"{x:.1f}")
        )

    if "step7a" in requested and artifacts is not None:
        blend_weights = (
            cfg.model.blend_gru_weight,
            cfg.model.blend_tcn_weight,
            cfg.model.blend_gbr_weight,
        )
        decoupled = bool(artifacts.get("decoupled_targets", cfg.model.decoupled_targets))
        pruning = str(artifacts.get("pruning_preset", cfg.model.pruning_preset))
        oil_pr = str(artifacts.get("oil_pruning_preset", cfg.model.resolved_oil_pruning()))
        wc_pr = str(artifacts.get("wc_pruning_preset", cfg.model.resolved_wc_pruning()))
        perm_blend_df = run_blend_permutation_importance(
            artifacts["gru_models"],
            artifacts["tcn_models"],
            artifacts["gbr_model"],
            blend_weights,
            dataset,
            artifacts["scaler"],
            te_mask,
            target_mode=cfg.features.target_mode,
            device=device,
            n_repeats=cfg.model.n_perm_repeats,
            seed=42,
            decoupled_targets=decoupled,
            pruning_preset=pruning,
            oil_pruning_preset=oil_pr,
            wc_pruning_preset=wc_pr,
            gru_oil_models=artifacts.get("gru_oil_models"),
            gru_wc_models=artifacts.get("gru_wc_models"),
            tcn_oil_models=artifacts.get("tcn_oil_models"),
            tcn_wc_models=artifacts.get("tcn_wc_models"),
            custom_pruning_spec=artifacts.get("cv_pruning_spec") or cfg.model.cv_pruning_spec,
            wc_target_mode=cfg.features.wc_target_mode,
        )
        perm_blend_df.drop(columns=["Short Label"]).to_csv(cfg.paths.tables_dir / "step7a_importance.csv", index=False)
        plot_step7a_importance(
            perm_blend_df,
            cfg.paths.figures_dir / "step7a_permutation_importance.png",
            show=args.show,
            model_label="Final 3-Way Blend P50",
        )
        perm_gru_df = run_permutation_importance(
            artifacts["gru_models"],
            dataset,
            artifacts["scaler"],
            te_mask,
            target_mode=cfg.features.target_mode,
            device=device,
            n_repeats=cfg.model.n_perm_repeats,
            seed=42,
            decoupled_targets=decoupled,
            pruning_preset=pruning,
            oil_pruning_preset=oil_pr,
            wc_pruning_preset=wc_pr,
            gru_oil_models=artifacts.get("gru_oil_models"),
            gru_wc_models=artifacts.get("gru_wc_models"),
            custom_pruning_spec=artifacts.get("cv_pruning_spec") or cfg.model.cv_pruning_spec,
            wc_target_mode=cfg.features.wc_target_mode,
        )
        perm_gru_df.drop(columns=["Short Label"]).to_csv(cfg.paths.tables_dir / "step7a_importance_gru.csv", index=False)
        print("\n=== Step 7A — Within-Well Grouped Permutation Importance (Final 3-Way Blend P50) ===")
        print(
            perm_blend_df[["Feature Group", "Delta Oil Err (%)", "Oil Std (%)", "Delta WC Err (pts)", "WC Std (pts)"]].to_string(
                index=False, float_format=lambda x: f"{x:+.2f}"
            )
        )
        print("\n=== Step 7A Companion — GRU Only ===")
        print(
            perm_gru_df[["Feature Group", "Delta Oil Err (%)", "Oil Std (%)", "Delta WC Err (pts)", "WC Std (pts)"]].to_string(
                index=False, float_format=lambda x: f"{x:+.2f}"
            )
        )

    if "step7b" in requested:
        if artifacts is not None:
            well_regime_ref = artifacts["scaler"].well_regime
        else:
            sc_tmp = PreCutoffScaler().fit(
                dataset,
                fit_mask=tr_mask,
                regime_mask=tr_gbr_mask,
                cutoff_date=cfg.splits.test_cutoff,
                shutin_threshold=cfg.features.regime_shutin_threshold,
            )
            well_regime_ref = sc_tmp.well_regime
        hor_df = run_horizon_benchmark(
            prod_all,
            field_wi_df,
            cfg,
            well_regime_ref,
            resume=args.resume,
            sync_dir=sync_dir,
            inj_df=inj_df,
            horizons_override=args.horizons,
        )
        hor_path = cfg.paths.tables_dir / "step7b_horizons.csv"
        if args.merge_existing and hor_path.exists():
            existing_hor = pd.read_csv(hor_path)
            hor_df = merge_step7b_horizons_df(existing_hor, hor_df, cfg)
            print(f"  [step7b] Merged horizons {args.horizons or list(cfg.model.horizons)} into {hor_path.name}")
        hor_df.to_csv(hor_path, index=False)
        plot_step7b_horizons(hor_df, cfg.paths.figures_dir / "step7b_horizon_decay.png", show=args.show)
        print("\n=== Step 7B — Multi-Horizon Forecast Decay (7d / 30d / 90d) ===")
        print(hor_df.to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    if "handoff" in requested:
        handoff_out = (
            cfg.paths.tables_dir.parent / "PHASE3A_HANDOFF.md"
            if (args.output_dir or args.smoke)
            else cfg.paths.root / "PHASE3A_HANDOFF.md"
        )
        generate_phase3a_handoff_report(cfg, handoff_out)
        print(f"\nGenerated handoff report -> {handoff_out}")

    print(f"\nPipeline completed in {time.perf_counter() - t_total:.1f}s.")


if __name__ == "__main__":
    main()
