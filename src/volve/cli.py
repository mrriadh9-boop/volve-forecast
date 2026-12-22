"""Single CLI entrypoint for the Equinor Volve oil & water cut forecasting pipeline."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from volve.calibration import apply_causal_cqr_aci, compute_cumulative_oil
from volve.config import PipelineConfig, resolve_device
from volve.data import (
    audit_gauge_health,
    build_field_water_injection,
    load_raw_volve,
    prepare_producer_daily,
)
from volve.evaluation import (
    _preds_to_df,
    build_step5_scoreboard,
    build_step6_scoreboard,
    compare_cqr_modes,
    compute_bootstrap_summary,
    run_blend_permutation_importance,
    run_horizon_benchmark,
    run_permutation_importance,
    run_pre_cutoff_cqr_and_dca_checks,
    run_pre_cutoff_cv,
)
from volve.features import (
    HorizonDataset,
    PreCutoffScaler,
    build_horizon_dataset,
    invert_predictions,
    make_targets,
)
from volve.models import (
    PeakAnchoredArpsBaseline,
    PooledQuantileHistGBR,
    QuantileMultiWellGRU,
    QuantileMultiWellTCN,
    RollingCausalDCABaseline,
    blend_quantile_predictions,
    count_parameters,
    load_torch_checkpoint,
    predict_torch_model,
    save_torch_checkpoint,
    train_torch_model,
)
from volve.plotting import (
    plot_field_history_and_gauges,
    plot_step5_raw_forecast,
    plot_step6_calibrated,
    plot_step7a_importance,
    plot_step7b_horizons,
)

ALL_STEPS = ("audit", "cv", "train", "eval", "calibrate", "step7a", "step7b")


def _apply_selected_config(cfg: PipelineConfig, selected: Dict[str, Any]) -> None:
    cfg.features.target_mode = str(selected.get("target_mode", cfg.features.target_mode))
    cfg.features.feature_set = str(selected.get("feature_set", cfg.features.feature_set))
    cfg.model.model_family = str(selected.get("model_family", cfg.model.model_family))
    cfg.model.blend_gru_weight = float(selected.get("blend_gru_weight", cfg.model.blend_gru_weight))
    cfg.model.blend_tcn_weight = float(selected.get("blend_tcn_weight", cfg.model.blend_tcn_weight))
    cfg.model.blend_gbr_weight = float(selected.get("blend_gbr_weight", cfg.model.blend_gbr_weight))
    cfg.calibration.aci_gamma = float(selected.get("aci_gamma", cfg.calibration.aci_gamma))
    cfg.calibration.min_hist = int(selected.get("min_hist", cfg.calibration.min_hist))
    cfg.calibration.max_hist = int(selected.get("max_hist", cfg.calibration.max_hist))
    cfg.calibration.causal_val_warmup = bool(selected.get("causal_val_warmup", cfg.calibration.causal_val_warmup))
    cfg.calibration.asymmetric = bool(selected.get("asymmetric", cfg.calibration.asymmetric))


def _load_saved_selection(cfg: PipelineConfig) -> Optional[Dict[str, Any]]:
    sel_path = cfg.paths.tables_dir / "selected_config.json"
    if sel_path.exists():
        with open(sel_path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return None


def _build_main_dataset(prod_all: pd.DataFrame, wi_df: pd.DataFrame, cfg: PipelineConfig) -> HorizonDataset:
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
    Y_all = make_targets(dataset.meta, target_mode=cfg.features.target_mode)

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
    val_oof_df = _preds_to_df(meta_va, reg_va, va_final_q, target_mode=cfg.features.target_mode)
    assert val_oof_df["target_date"].max() < pd.Timestamp(cfg.splits.test_cutoff)
    val_oof_df.to_csv(cfg.paths.models_dir / "val_oof_predictions.csv", index=False)

    op_df = pd.DataFrame(op_rows)
    op_df.to_csv(cfg.paths.tables_dir / "operational_metrics.csv", index=False)

    manifest = {
        "feature_set": cfg.features.feature_set,
        "target_mode": cfg.features.target_mode,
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


def _load_cached_artifacts(cfg: PipelineConfig, device) -> Dict[str, Any]:
    scaler = PreCutoffScaler.load(cfg.paths.models_dir / "scalers_h30.pkl")
    gru_models = [
        load_torch_checkpoint(cfg.paths.models_dir / f"gru_h30_seed{sd}.pt", device)[0]
        for sd in cfg.model.ensemble_seeds
    ]
    tcn_models = []
    for sd in cfg.model.ensemble_seeds:
        p = cfg.paths.models_dir / f"tcn_h30_seed{sd}.pt"
        if p.exists() and cfg.model.blend_tcn_weight > 0.0:
            tcn_models.append(load_torch_checkpoint(p, device)[0])
    gbr_model = PooledQuantileHistGBR.load(cfg.paths.models_dir / "gbr_h30.pkl")
    arps_path = cfg.paths.models_dir / "arps_baseline.pkl"
    arps_model = pd.read_pickle(arps_path) if arps_path.exists() else None
    val_oof_path = cfg.paths.models_dir / "val_oof_predictions.csv"
    val_oof_df = pd.read_csv(val_oof_path, parse_dates=["target_date", "lag_date"]) if val_oof_path.exists() else None
    return {
        "scaler": scaler,
        "gru_models": gru_models,
        "tcn_models": tcn_models,
        "gbr_model": gbr_model,
        "arps_model": arps_model,
        "val_oof_df": val_oof_df,
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Equinor Volve zero-leakage forecasting pipeline.")
    parser.add_argument(
        "--steps",
        nargs="+",
        default=["all"],
        choices=["all", *ALL_STEPS, "cqr_oof"],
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
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    cfg = PipelineConfig()
    cfg.model.use_amp = bool(args.amp)
    cfg.model.device = str(args.device)
    if args.data_path:
        cfg.paths.raw_excel = Path(args.data_path)
    cfg.paths.ensure_dirs()

    requested = list(ALL_STEPS) if "all" in args.steps else args.steps
    device = resolve_device(cfg.model.device)
    t_total = time.perf_counter()

    print(f"=== Equinor Volve Forecasting Pipeline | steps={requested} | device={device} ===")
    raw = load_raw_volve(cfg.paths.raw_excel)
    field_wi_df = build_field_water_injection(raw)
    prod_all = prepare_producer_daily(
        raw,
        excluded_producers=cfg.features.excluded_producers,
        min_on_stream_hrs=cfg.features.min_on_stream_hrs,
    )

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
    if "cv" in requested and not args.skip_train:
        selected = run_pre_cutoff_cv(prod_all, field_wi_df, cfg)
        _apply_selected_config(cfg, selected)
    else:
        saved_sel = _load_saved_selection(cfg)
        if saved_sel is not None:
            _apply_selected_config(cfg, saved_sel)
            print(f"\nLoaded CV-selected config: {saved_sel['model_label']} | feat={saved_sel['feature_set']} | target={saved_sel['target_mode']}")

    need_main = any(s in requested for s in ("train", "eval", "calibrate", "step7a", "step7b", "cqr_oof"))
    if not need_main:
        print(f"\nDone in {time.perf_counter() - t_total:.1f}s.")
        return

    dataset = _build_main_dataset(prod_all, field_wi_df, cfg)
    tr_mask, va_mask, te_mask, tr_gbr_mask = _split_masks(dataset, cfg)

    artifacts: Optional[Dict[str, Any]] = None
    if "train" in requested and not args.skip_train:
        artifacts = _train_production(dataset, prod_all, cfg, device)
    elif any(s in requested for s in ("eval", "calibrate", "step7a", "cqr_oof")):
        artifacts = _load_cached_artifacts(cfg, device)
        print("\nLoaded cached checkpoints & scalers from models/")

    if "cqr_oof" in requested:
        val_oof_ref = artifacts["val_oof_df"] if artifacts is not None else None
        run_pre_cutoff_cqr_and_dca_checks(prod_all, field_wi_df, cfg, val_oof_5seed_df=val_oof_ref)
        saved_sel = _load_saved_selection(cfg)
        if saved_sel is not None:
            _apply_selected_config(cfg, saved_sel)

    pred_df: Optional[pd.DataFrame] = None
    if "eval" in requested and artifacts is not None:
        scaler: PreCutoffScaler = artifacts["scaler"]
        gru_models = artifacts["gru_models"]
        tcn_models = artifacts["tcn_models"]
        gbr_model: PooledQuantileHistGBR = artifacts["gbr_model"]
        arps_model: Optional[PeakAnchoredArpsBaseline] = artifacts["arps_model"]

        X_seq, static_all, _, regimes = scaler.transform(dataset)
        meta_te = dataset.meta.loc[te_mask].copy().reset_index(drop=True)
        reg_te = regimes.loc[te_mask].reset_index(drop=True)

        gru_preds_list = []
        inf_timings: Dict[str, float] = {}
        for sd, m in zip(cfg.model.ensemble_seeds, gru_models):
            gp, gms = predict_torch_model(m, X_seq[te_mask], static_all[te_mask], device)
            gru_preds_list.append(gp)
            inf_timings[f"QuantileGRU (seed {sd})"] = gms
        gru_seed_raw = np.stack(gru_preds_list, axis=0)
        gru_ens_raw = np.sort(gru_seed_raw.mean(axis=0), axis=-1)
        gbr_raw, gbr_ms = gbr_model.predict_timed(dataset.X_tab.loc[te_mask])
        inf_timings["PooledQuantileHistGBR (6 trees)"] = gbr_ms

        # Compute seed-level oil P50 for variance reporting
        seed_oil_p50 = np.stack(
            [invert_predictions(gru_seed_raw[s], meta_te, target_mode=cfg.features.target_mode)[0][:, 1] for s in range(len(gru_models))],
            axis=0,
        )

        # Standalone model predictions for transparent comparison
        gru_oil_q, gru_wc_q = invert_predictions(gru_ens_raw, meta_te, target_mode=cfg.features.target_mode)
        gbr_oil_q, gbr_wc_q = invert_predictions(gbr_raw, meta_te, target_mode=cfg.features.target_mode)

        if cfg.model.blend_tcn_weight > 0.0 and tcn_models:
            tcn_preds_list = []
            for sd, m in zip(cfg.model.ensemble_seeds, tcn_models):
                tp, tms = predict_torch_model(m, X_seq[te_mask], static_all[te_mask], device)
                tcn_preds_list.append(tp)
                inf_timings[f"QuantileTCN (seed {sd})"] = tms
            tcn_raw = np.sort(np.mean(tcn_preds_list, axis=0), axis=-1)
            final_raw = blend_quantile_predictions(
                [gru_ens_raw, tcn_raw, gbr_raw],
                [cfg.model.blend_gru_weight, cfg.model.blend_tcn_weight, cfg.model.blend_gbr_weight],
            )
        elif cfg.model.blend_gbr_weight > 0.0:
            final_raw = blend_quantile_predictions(
                [gru_ens_raw, gbr_raw],
                [cfg.model.blend_gru_weight, cfg.model.blend_gbr_weight],
            )
        else:
            final_raw = gru_ens_raw

        # Refresh Test Inf (ms) in operational_metrics.csv while preserving training metrics
        op_path = cfg.paths.tables_dir / "operational_metrics.csv"
        if op_path.exists():
            op_df = pd.read_csv(op_path)
            for idx_op, row_op in op_df.iterrows():
                mname = str(row_op["Model"])
                if mname in inf_timings:
                    op_df.loc[idx_op, "Test Inf (ms)"] = inf_timings[mname]
            op_df.to_csv(op_path, index=False)

        pred_df = _preds_to_df(meta_te, reg_te, final_raw, target_mode=cfg.features.target_mode)
        pred_df["oil_gru_p50"] = gru_oil_q[:, 1]
        pred_df["wc_gru_p50"] = gru_wc_q[:, 1]
        pred_df["oil_gbr_p50"] = gbr_oil_q[:, 1]
        pred_df["wc_gbr_p50"] = gbr_wc_q[:, 1]
        if arps_model is not None:
            pred_df["oil_arps"] = arps_model.predict(meta_te)
        rolling_dca = RollingCausalDCABaseline(
            window_active_days=365,
            mode="hyperbolic",
            anchor_mode="win_end",
        ).fit(prod_all)
        pred_df["oil_rolling_dca"] = rolling_dca.predict(meta_te)

        # Strict non-crossing assertion on raw outputs
        assert (pred_df["oil_P90_low"] <= pred_df["oil_P50_mid"] + 1e-6).all()
        assert (pred_df["oil_P50_mid"] <= pred_df["oil_P10_high"] + 1e-6).all()
        assert (pred_df["wc_P90_low"] <= pred_df["wc_P50_mid"] + 1e-6).all()
        assert (pred_df["wc_P50_mid"] <= pred_df["wc_P10_high"] + 1e-6).all()

        extra_oil = {
            "Oil Arps (%)": "oil_arps",
            "Oil Rolling DCA (%)": "oil_rolling_dca",
            "Oil Q-HistGBR (%)": "oil_gbr_p50",
            "Oil Q-GRU (%)": "oil_gru_p50",
        }
        extra_wc = {"WC Q-HistGBR (pts)": "wc_gbr_p50", "WC Q-GRU (pts)": "wc_gru_p50"}
        sb5 = build_step5_scoreboard(
            pred_df,
            all_seed_oil_p50=seed_oil_p50 if cfg.model.model_family == "gru" else None,
            extra_oil_cols=extra_oil,
            extra_wc_cols=extra_wc,
        )
        pred_df.to_csv(cfg.paths.tables_dir / "step5_predictions.csv", index=False)
        sb5.to_csv(cfg.paths.tables_dir / "step5_scoreboard.csv", index=False)
        plot_step5_raw_forecast(pred_df, sb5, cfg.paths.figures_dir / "step5_raw_forecast.png", show=args.show)

        print(f"\n=== Step 5 Scoreboard — Blind Test >= {cfg.splits.test_cutoff} ({len(pred_df)} well-days) ===")
        print(sb5.to_string(index=False, float_format=lambda x: f"{x:.1f}"))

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
        # Strict non-crossing assertions on calibrated outputs
        assert (cal_df["oil_P90_cal"] <= cal_df["oil_P50_mid"] + 1e-6).all()
        assert (cal_df["oil_P50_mid"] <= cal_df["oil_P10_cal"] + 1e-6).all()
        assert (cal_df["wc_P90_cal"] <= cal_df["wc_P50_mid"] + 1e-6).all()
        assert (cal_df["wc_P50_mid"] <= cal_df["wc_P10_cal"] + 1e-6).all()

        sb6 = build_step6_scoreboard(cal_df)
        cum_df = compute_cumulative_oil(cal_df, sm3_to_bbl=cfg.calibration.sm3_to_bbl)
        boot_df = compute_bootstrap_summary(cal_df, n_boot=500)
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
        print("\n=== Weekly Block-Bootstrap 95% CIs (n=500) ===")
        print(boot_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    if "step7a" in requested and artifacts is not None:
        blend_weights = (
            cfg.model.blend_gru_weight,
            cfg.model.blend_tcn_weight,
            cfg.model.blend_gbr_weight,
        )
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
        )
        perm_gru_df.drop(columns=["Short Label"]).to_csv(cfg.paths.tables_dir / "step7a_importance_gru.csv", index=False)
        print("\n=== Step 7A — Within-Well Grouped Permutation Importance (Final 3-Way Blend P50) ===")
        print(
            perm_blend_df[["Feature Group", "Delta Oil Err (%)", "Oil Std (%)", "Delta WC Err (pts)", "WC Std (pts)"]].to_string(
                index=False, float_format=lambda x: f"{x:+.2f}"
            )
        )
        print("\n=== Step 7A Companion — 5-Seed GRU Only ===")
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
        hor_df = run_horizon_benchmark(prod_all, field_wi_df, cfg, well_regime_ref)
        hor_df.to_csv(cfg.paths.tables_dir / "step7b_horizons.csv", index=False)
        plot_step7b_horizons(hor_df, cfg.paths.figures_dir / "step7b_horizon_decay.png", show=args.show)
        print("\n=== Step 7B — Multi-Horizon Forecast Decay (7d / 30d / 90d) ===")
        print(hor_df.to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    print(f"\nPipeline completed in {time.perf_counter() - t_total:.1f}s.")


if __name__ == "__main__":
    main()
