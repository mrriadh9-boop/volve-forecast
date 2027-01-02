"""Pre-cutoff temporal cross-validation experiments, ablations, and promotion gates."""

from __future__ import annotations

import hashlib
import json
import pickle
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from volve.calibration import (
    apply_causal_cqr_aci,
    validate_calendar_mc_calibration,
    validate_portfolio_mc_calibration,
)
from volve.config import PipelineConfig, resolve_device
from volve.cv_folds import (
    _build_cv_folds,
    _eval_oof_bundle,
    _fit_per_fold_physics_models,
    _fold_well_columns,
    _make_fold_count_summary,
    _run_cv_model_family,
    _run_cv_neural_variant,
    build_pre_cutoff_calendar_oof_df,
    build_pre_cutoff_uptime_history_df,
)
from volve.features import HorizonDataset, build_horizon_dataset
from volve.importance import compute_pre_cutoff_cv_group_importance
from volve.io_utils import atomic_write_csv, atomic_write_json
from volve.metrics import (
    _hash_pruning_spec,
    _preds_to_df,
    atomic_save_csv,
    atomic_save_joblib,
    compare_cqr_modes,
    hydrate_artifact,
    sync_artifact,
    winkler_interval_score,
)
from volve.models import (
    PeakAnchoredArpsBaseline,
    RollingCausalDCABaseline,
    blend_quantile_predictions,
    fit_convex_blend_weights,
    stack_quantile_predictions,
)
from volve.physics import (
    CRMPModel,
    KovalFractionalFlowModel,
    predict_crmp_koval_baseline,
)
from volve.plotting import plot_crmp_connectivity
from volve.uptime import build_calendar_uptime_dataset, run_uptime_pre_cutoff_cv

_BLEND_CANDIDATES = ("Q-GRU", "Q-TCN", "Q-HistGBR", "Last-Median", "Rolling-DCA")


def _run_convex_blend_cv(
    prod_pre: pd.DataFrame,
    gru_cv: list[dict[str, Any]],
    tcn_cv: list[dict[str, Any]],
    gbr_cv: list[dict[str, Any]],
    cutoff_date: str,
) -> tuple[list[pd.DataFrame], dict[str, Any]]:
    """Score each stack on the next OOF fold, then refit on all pre-cutoff OOF rows."""
    names = _BLEND_CANDIDATES
    oil_cols = ["oil_P90_low", "oil_P50_mid", "oil_P10_high"]
    wc_cols = ["wc_P90_low", "wc_P50_mid", "wc_P10_high"]
    cutoff = pd.Timestamp(cutoff_date)
    dca = RollingCausalDCABaseline(mode="exponential").fit(prod_pre)
    scored = []
    history = []

    def fit_weights(before: str) -> tuple[np.ndarray, np.ndarray]:
        # Filter at the fold boundary even when custom validation windows overlap.
        meta = pd.concat([f for f, _, _ in history], ignore_index=True)
        keep = (pd.to_datetime(meta["target_date"]) < pd.Timestamp(before)).to_numpy()
        oil = [np.concatenate(parts)[keep] for parts in zip(*(o for _, o, _ in history), strict=True)]
        wc = [np.concatenate(parts)[keep] for parts in zip(*(w for _, _, w in history), strict=True)]
        args = {
            "wells": meta.loc[keep, "well"],
            "candidate_names": names,
            "oof_dates": meta.loc[keep, "target_date"],
            "cutoff_date": before,
        }
        oil_fit = fit_convex_blend_weights(oil, meta.loc[keep, "oil_actual"], target="oil", **args)
        wc_fit = fit_convex_blend_weights(wc, meta.loc[keep, "wc_actual"], target="wc", **args)
        return oil_fit["weights"], wc_fit["weights"]

    for rg, rt, rb in zip(gru_cv, tcn_cv, gbr_cv, strict=True):
        frame = rg["df"]
        dates = pd.to_datetime(frame["target_date"])
        if not (dates < cutoff).all():
            raise ValueError("Convex stacking CV requires OOF target dates strictly before the blind cutoff.")
        oil = [r["df"][oil_cols].to_numpy() for r in (rg, rt, rb)]
        wc = [r["df"][wc_cols].to_numpy() for r in (rg, rt, rb)]
        oil.extend((frame["anchor_oil"].to_numpy(), dca.predict(rg["meta_va"])))
        wc_anchor = frame["anchor_wc"].to_numpy()
        wc.extend((wc_anchor, wc_anchor))

        # Fold 1 has no historical OOF rows. The date filter yields an empty fit and the prior.
        if not history:
            history.append((frame.iloc[:0], [p[:0] for p in oil], [p[:0] for p in wc]))
        oil_weights, wc_weights = fit_weights(rg["val_start"])
        stack = stack_quantile_predictions(oil, wc, oil_weights, wc_weights, candidate_names=names)
        out = frame.copy()
        out[oil_cols], out[wc_cols] = stack[:, 0], stack[:, 1]
        scored.append(out)
        history.append((frame, oil, wc))

    oil_weights, wc_weights = fit_weights(cutoff_date)
    return scored, {
        "blend_candidates": list(names),
        "blend_oil_weights": oil_weights.tolist(),
        "blend_wc_weights": wc_weights.tolist(),
    }


def run_pre_cutoff_cv(
    prod_all: pd.DataFrame,
    field_wi_df: pd.DataFrame,
    cfg: PipelineConfig,
) -> dict[str, Any]:
    """Run 3-fold expanding pre-cutoff CV (< 2015-06-01) for Experiments 1-4.

    Zero blind-test access. Saves `cv_fold_summary.csv`, `cv_experiments.csv`, and
    `selected_config.json` under outputs/tables/.
    """
    device = resolve_device(cfg.model.device)
    cfg.paths.ensure_dirs()
    cv_seeds = cfg.model.horizon_seeds  # 3 seeds (42, 43, 44) for fast CV
    cutoff = pd.Timestamp(cfg.splits.test_cutoff)
    prod_pre = prod_all.loc[pd.to_datetime(prod_all["DATEPRD"]) < cutoff]
    field_wi_pre = field_wi_df.loc[pd.to_datetime(field_wi_df.index) < cutoff]

    # Build v1 and v2 datasets (strictly excluding 15/9-F-5)
    ds_v1 = build_horizon_dataset(
        prod_pre,
        field_wi_pre,
        horizon_days=cfg.features.horizon_days,
        feature_set="v1_baseline",
        seq_len=cfg.features.seq_len,
        lag_tolerance_days=cfg.features.lag_tolerance_days,
        min_well_samples=cfg.features.min_well_samples,
        min_on_stream_hrs=cfg.features.min_on_stream_hrs,
        excluded_producers=cfg.features.excluded_producers,
    )
    ds_v2 = build_horizon_dataset(
        prod_pre,
        field_wi_pre,
        horizon_days=cfg.features.horizon_days,
        feature_set="v2_physics",
        seq_len=cfg.features.seq_len,
        lag_tolerance_days=cfg.features.lag_tolerance_days,
        min_well_samples=cfg.features.min_well_samples,
        min_on_stream_hrs=cfg.features.min_on_stream_hrs,
        excluded_producers=cfg.features.excluded_producers,
    )

    folds_v1 = _build_cv_folds(ds_v1, cfg)
    folds_v2 = _build_cv_folds(ds_v2, cfg)

    # Save exact per-well fold counts
    fold_sum_df, fold_counts_str = _make_fold_count_summary(ds_v1, folds_v1)
    atomic_write_csv(fold_sum_df, cfg.paths.tables_dir / "cv_fold_summary.csv", index=False)
    fold_well_cols = _fold_well_columns(fold_sum_df)

    print("\n=== Pre-Cutoff CV Fold Sample Counts (Train / Val, strictly < 2015-06-01) ===", flush=True)
    print(fold_sum_df.pivot(index="well", columns="fold", values=["train_rows", "val_rows"]).to_string(), flush=True)

    exp_rows: list[dict[str, Any]] = []

    # ---- Experiment 1: Delta / Residual Target Learning ----
    print("\n[CV Exp 1] Target Formulation (v1_baseline Quantile GRU, 3 seeds)", flush=True)
    exp1_results: dict[str, list[dict[str, Any]]] = {}
    exp1_scores: dict[str, float] = {}
    for tm in ("median_log", "median_log1p", "last_log1p"):
        res = _run_cv_model_family(
            ds_v1,
            folds_v1,
            cfg,
            device,
            target_mode=tm,
            model_type="gru",
            seeds=cv_seeds,
            wc_residual_bound=cfg.features.wc_residual_bound,
        )
        exp1_results[tm] = res
        row = _eval_oof_bundle([r["df"] for r in res], "Exp1_Target", tm, fold_counts_str, fold_well_cols)
        exp_rows.append(row)
        # Composite score balancing All-5 oil MAE% and WC MAE (pts)
        exp1_scores[tm] = row["oil_all_pct"] + 2.0 * row["wc_all_pts"]
        print(
            f"  {tm:14s} | Oil All={row['oil_all_pct']:.2f}% | Cont={row['oil_cont_pct']:.2f}% "
            f"| F-1C={row['oil_f1c_pct']:.2f}% | WC={row['wc_all_pts']:.2f} pts",
            flush=True,
        )
    best_target = min(exp1_scores, key=exp1_scores.get)  # type: ignore[arg-type]
    print(f"  -> Selected target_mode: {best_target}", flush=True)

    # ---- Experiment 2: Causal Physics & Cyclic Features ----
    print(f"\n[CV Exp 2] Feature Set (target={best_target}, Quantile GRU, 3 seeds)", flush=True)
    exp2_res_v1 = exp1_results[best_target]
    row_v1 = _eval_oof_bundle(
        [r["df"] for r in exp2_res_v1], "Exp2_Features", "v1_baseline", fold_counts_str, fold_well_cols
    )
    exp_rows.append(row_v1)

    exp2_res_v2 = _run_cv_model_family(
        ds_v2,
        folds_v2,
        cfg,
        device,
        target_mode=best_target,
        model_type="gru",
        seeds=cv_seeds,
        wc_residual_bound=cfg.features.wc_residual_bound,
    )
    row_v2 = _eval_oof_bundle(
        [r["df"] for r in exp2_res_v2], "Exp2_Features", "v2_physics", fold_counts_str, fold_well_cols
    )
    exp_rows.append(row_v2)

    s_v1 = row_v1["oil_all_pct"] + 2.0 * row_v1["wc_all_pts"]
    s_v2 = row_v2["oil_all_pct"] + 2.0 * row_v2["wc_all_pts"]
    print(
        f"  v1_baseline    | Oil All={row_v1['oil_all_pct']:.2f}% | Cont={row_v1['oil_cont_pct']:.2f}% "
        f"| F-1C={row_v1['oil_f1c_pct']:.2f}% | F-15D={row_v1['oil_f15d_pct']:.2f}% | WC={row_v1['wc_all_pts']:.2f} pts",
        flush=True,
    )
    print(
        f"  v2_physics     | Oil All={row_v2['oil_all_pct']:.2f}% | Cont={row_v2['oil_cont_pct']:.2f}% "
        f"| F-1C={row_v2['oil_f1c_pct']:.2f}% | F-15D={row_v2['oil_f15d_pct']:.2f}% | WC={row_v2['wc_all_pts']:.2f} pts",
        flush=True,
    )
    if s_v2 + 0.1 < s_v1:
        best_feat_set = "v2_physics"
        best_ds, best_folds, gru_cv = ds_v2, folds_v2, exp2_res_v2
    else:
        best_feat_set = "v1_baseline"
        best_ds, best_folds, gru_cv = ds_v1, folds_v1, exp2_res_v1
    print(f"  -> Selected feature_set: {best_feat_set}", flush=True)

    # ---- Experiment 3: Model Diversity & Convex Blending ----
    print(f"\n[CV Exp 3] Model Diversity & Blending ({best_feat_set}, {best_target})", flush=True)
    gbr_cv = _run_cv_model_family(
        best_ds,
        best_folds,
        cfg,
        device,
        target_mode=best_target,
        model_type="gbr",
        seeds=cv_seeds,
        wc_residual_bound=cfg.features.wc_residual_bound,
    )
    tcn_cv = _run_cv_model_family(
        best_ds,
        best_folds,
        cfg,
        device,
        target_mode=best_target,
        model_type="tcn",
        seeds=cv_seeds,
        wc_residual_bound=cfg.features.wc_residual_bound,
    )

    candidates: dict[str, tuple[tuple[float, float, float], list[pd.DataFrame]]] = {
        "gru_only": ((1.0, 0.0, 0.0), [r["df"] for r in gru_cv]),
        "gbr_only": ((0.0, 0.0, 1.0), [r["df"] for r in gbr_cv]),
        "tcn_only": ((0.0, 1.0, 0.0), [r["df"] for r in tcn_cv]),
    }
    for w_gru, w_tcn, w_gbr, label in [
        (0.85, 0.0, 0.15, "blend_gru85_gbr15"),
        (0.70, 0.0, 0.30, "blend_gru70_gbr30"),
        (0.50, 0.0, 0.50, "blend_gru50_gbr50"),
        (0.50, 0.25, 0.25, "blend_gru50_tcn25_gbr25"),
        (0.60, 0.20, 0.20, "blend_gru60_tcn20_gbr20"),
    ]:
        dfs_b = []
        for rg, rt, rb in zip(gru_cv, tcn_cv, gbr_cv, strict=True):
            bq = blend_quantile_predictions(
                [rg["pred_q_raw"], rt["pred_q_raw"], rb["pred_q_raw"]],
                [w_gru, w_tcn, w_gbr],
            )
            dfs_b.append(
                _preds_to_df(
                    rg["meta_va"],
                    rg["reg_va"],
                    bq,
                    target_mode=best_target,
                    wc_residual_bound=cfg.features.wc_residual_bound,
                )
            )
        candidates[label] = ((w_gru, w_tcn, w_gbr), dfs_b)

    convex_folds, convex_export = _run_convex_blend_cv(prod_pre, gru_cv, tcn_cv, gbr_cv, cfg.splits.test_cutoff)
    exp3_scores: dict[str, float] = {}
    exp3_dfs = {label: dfs for label, (_, dfs) in candidates.items()}
    exp3_dfs["blend_convex_cv"] = convex_folds
    for label, dfs_c in exp3_dfs.items():
        row = _eval_oof_bundle(dfs_c, "Exp3_ModelBlend", label, fold_counts_str, fold_well_cols)
        exp_rows.append(row)
        exp3_scores[label] = row["oil_all_pct"] + 2.0 * row["wc_all_pts"]
        print(
            f"  {label:24s} | Oil All={row['oil_all_pct']:.2f}% | Cont={row['oil_cont_pct']:.2f}% "
            f"| F-1C={row['oil_f1c_pct']:.2f}% | WC={row['wc_all_pts']:.2f} pts"
        )
    best_model_label = min(exp3_scores, key=exp3_scores.get)  # type: ignore[arg-type]
    use_convex = best_model_label == "blend_convex_cv"
    if use_convex:
        # Keep a three-family projection for consumers of the legacy scalar fields.
        legacy_weights = np.asarray(convex_export["blend_oil_weights"][:3])
        if legacy_weights.sum() > 0.0:
            wg, wt, wb = legacy_weights / legacy_weights.sum()
        else:
            best_fixed_label = min(candidates, key=exp3_scores.__getitem__)
            wg, wt, wb = candidates[best_fixed_label][0]
        blend_export = convex_export
    else:
        wg, wt, wb = candidates[best_model_label][0]
        active_pairs = [
            (name, weight) for name, weight in zip(_BLEND_CANDIDATES[:3], (wg, wt, wb), strict=True) if weight > 0.0
        ]
        blend_export = {
            "blend_candidates": [name for name, _ in active_pairs],
            "blend_oil_weights": [weight for _, weight in active_pairs],
            "blend_wc_weights": [weight for _, weight in active_pairs],
        }
    best_oof_folds = exp3_dfs[best_model_label]
    print(f"  -> Selected model/blend: {best_model_label} (w_gru={wg}, w_tcn={wt}, w_gbr={wb})")

    if use_convex:
        model_family = "blend_all"
    elif wg == 1.0:
        model_family = "gru"
    elif wb == 1.0:
        model_family = "gbr"
    elif wt == 1.0:
        model_family = "tcn"
    elif wt == 0.0:
        model_family = "blend_gru_gbr"
    else:
        model_family = "blend_all"

    # ---- Experiment 4: CQR + ACI Calibration Tuning on OOF Pre-Cutoff Predictions ----
    print("\n[CV Exp 4] Causal CQR + ACI Grid Search on Pre-Cutoff OOF Predictions")
    oof_f12 = pd.concat([best_oof_folds[0], best_oof_folds[1]], ignore_index=True)
    oof_f3 = best_oof_folds[2].copy()
    oof_all = pd.concat(best_oof_folds, ignore_index=True)

    # Evaluate cold-start across Fold 3 OOF AND warmup strictly using Fold 1+2 OOF -> Fold 3 OOF
    best_cal_key = (0.02, 25, 90, False, False)
    best_cal_score = float("inf")
    cal_grid_rows = []
    for gamma in (0.01, 0.02, 0.03, 0.05):
        for use_warm in (False, True):
            # When warmed by Fold 1+2 OOF, every well already has >=78 resolved rows on day 1,
            # making min_hist in (15, 20, 25) inert; avoid duplicate rows in cv_experiments.csv.
            min_h_grid = (15,) if use_warm else (15, 20, 25)
            for min_h in min_h_grid:
                for max_h in (60, 90, 120):
                    for asym in (False, True):
                        cal_df = apply_causal_cqr_aci(
                            oof_f3,
                            horizon_days=cfg.features.horizon_days,
                            alpha=cfg.calibration.alpha,
                            min_hist=min_h,
                            max_hist=max_h,
                            use_aci=True,
                            aci_gamma=gamma,
                            warmup_df=oof_f12 if use_warm else None,
                            asymmetric=asym,
                        )
                        o_covs, w_covs, o_wks, w_wks = [], [], [], []
                        for _, g in cal_df.groupby("well"):
                            o_covs.append(
                                ((g["oil_actual"] >= g["oil_P90_cal"]) & (g["oil_actual"] <= g["oil_P10_cal"])).mean()
                                * 100.0
                            )
                            w_covs.append(
                                ((g["wc_actual"] >= g["wc_P90_cal"]) & (g["wc_actual"] <= g["wc_P10_cal"])).mean()
                                * 100.0
                            )
                            o_wks.append(
                                winkler_interval_score(
                                    np.log(g["oil_actual"].clip(lower=1.0)),
                                    np.log(g["oil_P90_cal"].clip(lower=1.0)),
                                    np.log(g["oil_P10_cal"].clip(lower=1.0)),
                                    alpha=cfg.calibration.alpha,
                                )
                            )
                            w_wks.append(
                                winkler_interval_score(
                                    g["wc_actual"], g["wc_P90_cal"], g["wc_P10_cal"], alpha=cfg.calibration.alpha
                                )
                            )
                        oc = float(np.mean(o_covs)) if o_covs else np.nan
                        wc = float(np.mean(w_covs)) if w_covs else np.nan
                        owk = float(np.mean(o_wks)) if o_wks else np.nan
                        wwk = float(np.mean(w_wks)) if w_wks else np.nan
                        # Balance 80% coverage accuracy + Winkler sharpness
                        obj = abs(oc - 80.0) + abs(wc - 80.0) + 2.5 * owk + 5.0 * wwk
                        v_name = f"g={gamma}_min={min_h}_max={max_h}_warm={use_warm}_asym={asym}"
                        cal_row = {
                            "experiment": "Exp4_CQR_ACI",
                            "variant": v_name,
                            "oof_rows": int(len(cal_df)),
                            "oil_naive_all_pct": np.nan,
                            "oil_all_pct": np.nan,
                            "oil_cont_pct": np.nan,
                            "oil_cyclic_pct": np.nan,
                            "oil_f1c_pct": np.nan,
                            "oil_f15d_pct": np.nan,
                            "wc_naive_all_pts": np.nan,
                            "wc_all_pts": np.nan,
                            "oil_cov_pct": oc,
                            "wc_cov_pct": wc,
                            "oil_winkler": owk,
                            "wc_winkler": wwk,
                            "cv_note": "warm=True: min_hist<=25 non-binding (all wells >=78 Fold1+2 rows)"
                            if use_warm
                            else "",
                            "fold_well_counts_tr_va": fold_counts_str,
                            **fold_well_cols,
                        }
                        cal_grid_rows.append((obj, (gamma, min_h, max_h, use_warm, asym), cal_row))
                        if obj < best_cal_score:
                            best_cal_score = obj
                            best_cal_key = (gamma, min_h, max_h, use_warm, asym)

    # Keep top 8 + default baseline row in cv_experiments.csv for readability
    cal_grid_rows.sort(key=lambda x: x[0])
    seen_vars = set()
    for _, _key, crow in cal_grid_rows[:8]:
        exp_rows.append(crow)
        seen_vars.add(crow["variant"])
    for _, key, crow in cal_grid_rows:
        if key == (0.02, 25, 90, False, False) and crow["variant"] not in seen_vars:
            exp_rows.append(crow)
    best_gamma, best_min_h, best_max_h, best_warm, best_asym = best_cal_key
    best_cal_row = cal_grid_rows[0][2]
    print(
        f"  -> Selected CQR+ACI: gamma={best_gamma}, min_hist={best_min_h}, max_hist={best_max_h}, "
        f"causal_val_warmup={best_warm}, asymmetric={best_asym} (F3 OOF Oil Cov={best_cal_row['oil_cov_pct']:.1f}%, "
        f"WC Cov={best_cal_row['wc_cov_pct']:.1f}%)"
    )

    # Also log 9-month cold-start coverage for best params (diagnostic)
    cal_9m = apply_causal_cqr_aci(
        oof_all,
        horizon_days=cfg.features.horizon_days,
        alpha=cfg.calibration.alpha,
        min_hist=best_min_h,
        max_hist=best_max_h,
        use_aci=True,
        aci_gamma=best_gamma,
        warmup_df=None,
        asymmetric=best_asym,
    )
    o9_vals = [
        ((g["oil_actual"] >= g["oil_P90_cal"]) & (g["oil_actual"] <= g["oil_P10_cal"])).mean() * 100.0
        for _, g in cal_9m.groupby("well")
    ]
    w9_vals = [
        ((g["wc_actual"] >= g["wc_P90_cal"]) & (g["wc_actual"] <= g["wc_P10_cal"])).mean() * 100.0
        for _, g in cal_9m.groupby("well")
    ]
    o9 = float(np.mean(o9_vals)) if o9_vals else np.nan
    w9 = float(np.mean(w9_vals)) if w9_vals else np.nan
    print(f"  [Diagnostic 9-mo cold OOF] Oil Cov={o9:.1f}%, WC Cov={w9:.1f}%")

    exp_df = pd.DataFrame(exp_rows)
    atomic_write_csv(exp_df, cfg.paths.tables_dir / "cv_experiments.csv", index=False)

    selected = {
        "target_mode": best_target,
        "feature_set": best_feat_set,
        "model_family": model_family,
        "model_label": best_model_label,
        "blend_gru_weight": float(wg),
        "blend_tcn_weight": float(wt),
        "blend_gbr_weight": float(wb),
        "stacking_mode": "cv_convex" if use_convex else "fixed",
        **blend_export,
        "aci_gamma": float(best_gamma),
        "min_hist": int(best_min_h),
        "max_hist": int(best_max_h),
        "causal_val_warmup": bool(best_warm),
        "asymmetric": bool(best_asym),
        "cv_selection_note": "Selected strictly on 3-fold expanding pre-cutoff CV (< 2015-06-01).",
    }
    atomic_write_json(selected, cfg.paths.tables_dir / "selected_config.json")
    return selected


def _clean_cv_experiments_csv(
    cv_path: Any,
    asym_f3_row: dict[str, Any] | None = None,
) -> None:
    """Clean dead/redundant metadata fields in cv_experiments.csv without altering Exp1-3 metrics."""
    if not cv_path.exists():
        return
    df = pd.read_csv(cv_path)
    # Remove inert min_hist=20,25 duplicates under warm=True (all wells already >=78 Fold 1+2 rows)
    is_exp4 = df["experiment"] == "Exp4_CQR_ACI"
    is_warm = df["variant"].astype(str).str.contains("warm=True", na=False)
    is_redundant_min = df["variant"].astype(str).str.contains("min=20|min=25", na=False)
    df = df.loc[~(is_exp4 & is_warm & is_redundant_min)].copy()

    # Add informative cv_note column documenting why oil_cyclic_pct is null in pre-cutoff CV
    notes = []
    for row in df.itertuples(index=False):
        if str(row.experiment) == "Exp4_CQR_ACI" and "warm=True" in str(row.variant):
            notes.append("warm=True: min_hist<=25 non-binding (all wells >=78 Fold1+2 rows; deduped)")
        elif pd.isna(getattr(row, "oil_cyclic_pct", np.nan)) and str(row.experiment).startswith(
            ("Exp1", "Exp2", "Exp3")
        ):
            notes.append("0 CV wells >= 15% pre-fold shut-in (F-1 C hits 20.7% at 2015-06-01; see oil_f1c_pct)")
        else:
            notes.append("")
    if "cv_note" in df.columns:
        df["cv_note"] = notes
    else:
        insert_pos = (
            list(df.columns).index("fold_well_counts_tr_va")
            if "fold_well_counts_tr_va" in df.columns
            else len(df.columns)
        )
        df.insert(insert_pos, "cv_note", notes)

    if asym_f3_row is not None:
        v_name = str(asym_f3_row["variant"])
        df = df[df["variant"].astype(str) != v_name].copy()
        df = pd.concat([df, pd.DataFrame([asym_f3_row])], ignore_index=True)

    atomic_write_csv(df, cv_path, index=False)


def run_pre_cutoff_cqr_and_dca_checks(
    prod_all: pd.DataFrame,
    field_wi_df: pd.DataFrame,
    cfg: PipelineConfig,
    val_oof_5seed_df: pd.DataFrame | None = None,
    inj_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run strictly pre-cutoff (< 2015-06-01) Rolling DCA selection & Sym vs. Asym CQR OOF gate."""
    device = resolve_device(cfg.model.device)
    cfg.paths.ensure_dirs()
    tc = pd.Timestamp(cfg.splits.test_cutoff)

    use_v3 = cfg.features.feature_set == "v3_crm_physics"
    base_fs = "v1_baseline" if use_v3 else cfg.features.feature_set
    ds = build_horizon_dataset(
        prod_all,
        field_wi_df,
        horizon_days=cfg.features.horizon_days,
        feature_set=base_fs,
        seq_len=cfg.features.seq_len,
        lag_tolerance_days=cfg.features.lag_tolerance_days,
        min_well_samples=cfg.features.min_well_samples,
        min_on_stream_hrs=cfg.features.min_on_stream_hrs,
        excluded_producers=cfg.features.excluded_producers,
    )
    folds = _build_cv_folds(ds, cfg)
    fold_ds_v3: list[HorizonDataset] | None = None
    if use_v3:
        if inj_df is None:
            raise ValueError("feature_set='v3_crm_physics' requires `inj_df` from build_per_injector_daily().")
        fold_phys = _fit_per_fold_physics_models(
            prod_all,
            inj_df,
            folds,
            refine_tau=bool(cfg.features.crmp_refine_tau),
            throughput_mode=str(cfg.features.koval_throughput_mode),
            k_ridge=float(cfg.features.koval_k_ridge),
        )
        fold_ds_v3 = [
            build_horizon_dataset(
                prod_all,
                field_wi_df,
                horizon_days=cfg.features.horizon_days,
                feature_set="v3_crm_physics",
                seq_len=cfg.features.seq_len,
                lag_tolerance_days=cfg.features.lag_tolerance_days,
                min_well_samples=cfg.features.min_well_samples,
                min_on_stream_hrs=cfg.features.min_on_stream_hrs,
                excluded_producers=cfg.features.excluded_producers,
                inj_df=inj_df,
                crmp_model=crmp_f,
                koval_model=koval_f,
            )
            for crmp_f, koval_f in fold_phys
        ]

    # ---- (a) Rolling Causal DCA vs Static Arps vs Naive strictly on pre-cutoff CV ----
    cv_mask = (ds.meta["target_date"] >= pd.Timestamp(cfg.splits.cv_val_starts[0])) & (ds.meta["target_date"] < tc)
    meta_cv = ds.meta.loc[cv_mask].copy().reset_index(drop=True)
    assert meta_cv["target_date"].max() < tc, "Pre-cutoff leakage in DCA CV!"

    def _macro_wape_cv(pred_vals: np.ndarray) -> tuple[float, float, float]:
        tmp = meta_cv[["well", "oil_actual"]].copy()
        tmp["pred"] = pred_vals
        errs = {
            w: mean_absolute_error(g["oil_actual"], g["pred"]) / max(float(g["oil_actual"].mean()), 1e-6) * 100.0
            for w, g in tmp.groupby("well")
        }
        all_vals = list(errs.values())
        cont_vals = [v for k, v in errs.items() if k != "15/9-F-1 C"]
        all_m = float(np.mean(all_vals)) if all_vals else np.nan
        cont_m = float(np.mean(cont_vals)) if cont_vals else np.nan
        f1c_m = float(errs.get("15/9-F-1 C", np.nan))
        return all_m, cont_m, f1c_m

    dca_rows = []
    n_all, n_cont, n_f1c = _macro_wape_cv(meta_cv["anchor_oil"].to_numpy(dtype=np.float64))
    dca_rows.append(
        {
            "Model": "Naive (anchor_oil)",
            "Mode": "naive",
            "Window (act d)": 0,
            "Anchor": "anchor_oil",
            "Oil All (%)": n_all,
            "Oil Cont (%)": n_cont,
            "F-1 C (%)": n_f1c,
        }
    )

    arps_cv = np.zeros(len(meta_cv), dtype=np.float64)
    for f in folds:
        fm = (
            (meta_cv["target_date"] >= pd.Timestamp(f["val_start"]))
            & (meta_cv["target_date"] < pd.Timestamp(f["val_end"]))
        ).to_numpy()
        arps_f = PeakAnchoredArpsBaseline().fit(prod_all, cutoff_date=f["val_start"])
        arps_cv[fm] = arps_f.predict(meta_cv.loc[fm])
    s_all, s_cont, s_f1c = _macro_wape_cv(arps_cv)
    dca_rows.append(
        {
            "Model": "Static Peak-Anchored Arps",
            "Mode": "static_exp",
            "Window (act d)": -1,
            "Anchor": "peak_t0",
            "Oil All (%)": s_all,
            "Oil Cont (%)": s_cont,
            "F-1 C (%)": s_f1c,
        }
    )

    for mode in ("exponential", "hyperbolic"):
        for win in (180, 270, 365):
            for am in ("win_end", "lag_date"):
                model_dca = RollingCausalDCABaseline(window_active_days=win, mode=mode, anchor_mode=am).fit(prod_all)
                preds_dca = model_dca.predict(meta_cv)
                a_m, c_m, f_m = _macro_wape_cv(preds_dca)
                dca_rows.append(
                    {
                        "Model": f"Rolling DCA ({mode[:3]}, {win}d, {am})",
                        "Mode": mode,
                        "Window (act d)": win,
                        "Anchor": am,
                        "Oil All (%)": a_m,
                        "Oil Cont (%)": c_m,
                        "F-1 C (%)": f_m,
                    }
                )
    dca_df = pd.DataFrame(dca_rows).sort_values("Oil All (%)").reset_index(drop=True)
    atomic_write_csv(dca_df, cfg.paths.tables_dir / "rolling_dca_cv.csv", index=False)

    # ---- (b) Symmetric vs. Asymmetric CQR strictly on pre-cutoff Fold 3 OOF ----
    cv_seeds = cfg.model.horizon_seeds
    if use_v3:
        gru_cv = _run_cv_neural_variant(
            ds,
            folds,
            cfg,
            device,
            target_mode=cfg.features.target_mode,
            model_type="gru",
            seeds=cv_seeds,
            fold_datasets=fold_ds_v3,
            wc_target_mode=cfg.features.wc_target_mode,
            wc_residual_bound=cfg.features.wc_residual_bound,
        )
        tcn_cv = _run_cv_neural_variant(
            ds,
            folds,
            cfg,
            device,
            target_mode=cfg.features.target_mode,
            model_type="tcn",
            seeds=cv_seeds,
            fold_datasets=fold_ds_v3,
            wc_target_mode=cfg.features.wc_target_mode,
            wc_residual_bound=cfg.features.wc_residual_bound,
        )
        gbr_cv = _run_cv_neural_variant(
            ds,
            folds,
            cfg,
            device,
            target_mode=cfg.features.target_mode,
            model_type="gbr",
            seeds=cv_seeds,
            fold_datasets=fold_ds_v3,
            wc_target_mode=cfg.features.wc_target_mode,
            wc_residual_bound=cfg.features.wc_residual_bound,
        )
    else:
        gru_cv = _run_cv_model_family(
            ds,
            folds,
            cfg,
            device,
            target_mode=cfg.features.target_mode,
            model_type="gru",
            seeds=cv_seeds,
            wc_target_mode=cfg.features.wc_target_mode,
            wc_residual_bound=cfg.features.wc_residual_bound,
        )
        tcn_cv = _run_cv_model_family(
            ds,
            folds,
            cfg,
            device,
            target_mode=cfg.features.target_mode,
            model_type="tcn",
            seeds=cv_seeds,
            wc_target_mode=cfg.features.wc_target_mode,
            wc_residual_bound=cfg.features.wc_residual_bound,
        )
        gbr_cv = _run_cv_model_family(
            ds,
            folds,
            cfg,
            device,
            target_mode=cfg.features.target_mode,
            model_type="gbr",
            seeds=cv_seeds,
            wc_target_mode=cfg.features.wc_target_mode,
            wc_residual_bound=cfg.features.wc_residual_bound,
        )

    oof_folds = []
    for rg, rt, rb in zip(gru_cv, tcn_cv, gbr_cv, strict=True):
        bq = blend_quantile_predictions(
            [rg["pred_q_raw"], rt["pred_q_raw"], rb["pred_q_raw"]],
            [cfg.model.blend_gru_weight, cfg.model.blend_tcn_weight, cfg.model.blend_gbr_weight],
        )
        oof_folds.append(
            _preds_to_df(
                rg["meta_va"],
                rg["reg_va"],
                bq,
                target_mode=cfg.features.target_mode,
                wc_target_mode=cfg.features.wc_target_mode,
                wc_residual_bound=cfg.features.wc_residual_bound,
            )
        )

    oof_f12 = pd.concat([oof_folds[0], oof_folds[1]], ignore_index=True)
    oof_f3 = oof_folds[2].copy()
    assert oof_f12["target_date"].max() < oof_f3["target_date"].min()
    assert oof_f3["target_date"].max() < tc, "Pre-cutoff leakage in CQR OOF check!"

    cqr_oof_warm = compare_cqr_modes(oof_f3, oof_f12, cfg, split_label="Fold 3 OOF (3-seed, warm=F1+2)")
    cqr_oof_cold = compare_cqr_modes(oof_f3, None, cfg, split_label="Fold 3 OOF (3-seed, cold)")
    parts = [cqr_oof_warm, cqr_oof_cold]
    if val_oof_5seed_df is not None and len(val_oof_5seed_df) > 0:
        assert pd.to_datetime(val_oof_5seed_df["target_date"]).max() < tc, "Pre-cutoff leakage in val_oof_5seed_df!"
        parts.append(compare_cqr_modes(val_oof_5seed_df, None, cfg, split_label="Fold 3 OOF (5-seed, cold)"))
    cqr_oof_df = pd.concat(parts, ignore_index=True)
    atomic_write_csv(cqr_oof_df, cfg.paths.tables_dir / "cqr_oof_comparison.csv", index=False)

    # ---- (c) Programmatic promotion gate on warmed Fold 3 OOF ----
    sym_r = cqr_oof_warm[cqr_oof_warm["Mode"] == "Symmetric"].iloc[0]
    asym_r = cqr_oof_warm[cqr_oof_warm["Mode"] == "Asymmetric"].iloc[0]
    promote_asym = bool(
        (asym_r["Oil Cov (%)"] >= sym_r["Oil Cov (%)"] - 0.5)
        and (asym_r["WC Cov (%)"] >= sym_r["WC Cov (%)"] - 0.5)
        and (asym_r["Oil Winkler (log)"] < sym_r["Oil Winkler (log)"])
        and (asym_r["Oil Width (Sm3/d)"] < sym_r["Oil Width (Sm3/d)"])
    )
    gate_note = (
        f"Promoted asymmetric={promote_asym} on pre-cutoff Fold 3 OOF (warm=F1+2): "
        f"Sym Oil Cov={sym_r['Oil Cov (%)']:.1f}%, W={sym_r['Oil Width (Sm3/d)']:.1f}, Wk={sym_r['Oil Winkler (log)']:.3f}, "
        f"WC Cov={sym_r['WC Cov (%)']:.1f}%, WC Wk={sym_r['WC Winkler']:.3f} vs "
        f"Asym Oil Cov={asym_r['Oil Cov (%)']:.1f}%, W={asym_r['Oil Width (Sm3/d)']:.1f}, Wk={asym_r['Oil Winkler (log)']:.3f}, "
        f"WC Cov={asym_r['WC Cov (%)']:.1f}%, WC Wk={asym_r['WC Winkler']:.3f}."
    )

    sel_path = cfg.paths.tables_dir / "selected_config.json"
    selected: dict[str, Any] = {}
    if sel_path.exists():
        with open(sel_path, encoding="utf-8") as fh:
            selected = json.load(fh)
    selected["asymmetric"] = promote_asym
    selected["cqr_asymmetric_oof_note"] = gate_note
    atomic_write_json(selected, sel_path)

    # ---- (e) Clean cv_experiments.csv metadata & append Fold 3 OOF Asymmetric row ----
    _, fold_counts_str = _make_fold_count_summary(ds, folds)
    fold_sum_df, _ = _make_fold_count_summary(ds, folds)
    fold_well_cols = _fold_well_columns(fold_sum_df)
    asym_cv_row = {
        "experiment": "Exp4_CQR_ACI",
        "variant": f"g={cfg.calibration.aci_gamma}_min={cfg.calibration.min_hist}_max={cfg.calibration.max_hist}_warm={cfg.calibration.causal_val_warmup}_asym=True",
        "oof_rows": int(len(oof_f3)),
        "oil_naive_all_pct": np.nan,
        "oil_all_pct": np.nan,
        "oil_cont_pct": np.nan,
        "oil_cyclic_pct": np.nan,
        "oil_f1c_pct": np.nan,
        "oil_f15d_pct": np.nan,
        "wc_naive_all_pts": np.nan,
        "wc_all_pts": np.nan,
        "oil_cov_pct": float(asym_r["Oil Cov (%)"]),
        "wc_cov_pct": float(asym_r["WC Cov (%)"]),
        "oil_winkler": float(asym_r["Oil Winkler (log)"]),
        "wc_winkler": float(asym_r["WC Winkler"]),
        "cv_note": "Ablation: two-sided alpha/2 failed Fold 3 OOF gate vs symmetric",
        "fold_well_counts_tr_va": fold_counts_str,
        **fold_well_cols,
    }
    _clean_cv_experiments_csv(cfg.paths.tables_dir / "cv_experiments.csv", asym_f3_row=asym_cv_row)

    print(f"\n=== Pre-Cutoff Rolling Causal DCA CV (2014-09..2015-06, N={len(meta_cv)}) ===", flush=True)
    print(dca_df.head(8).to_string(index=False, float_format=lambda x: f"{x:.2f}"), flush=True)
    print("\n=== Pre-Cutoff Fold 3 OOF: Symmetric vs. Asymmetric Causal CQR+ACI ===", flush=True)
    print(cqr_oof_df.to_string(index=False, float_format=lambda x: f"{x:.3f}" if x < 5 else f"{x:.1f}"), flush=True)
    print(f"  -> {gate_note}", flush=True)

    return {
        "rolling_dca_df": dca_df,
        "cqr_oof_df": cqr_oof_df,
        "promote_asymmetric": promote_asym,
        "gate_note": gate_note,
    }


def evaluate_h90_promotion_gate(h90_df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate pre-cutoff H=90 promotion gate strictly from `cv_ablation_h90.csv`.

    First filters candidates to those strictly beating `joint_v1_baseline_h90` on ALL 4
    metrics (Oil WAPE, WC MAE, Oil Winkler, WC Winkler). When bounded
    (`koval_residual_bounded`) candidates are evaluated alongside an unbounded incumbent
    (e.g. `joint_v3_crm_koval_resid_h90`), a bounded candidate promotes over the unbounded
    incumbent ONLY if it satisfies `wc_all_pts <= inc["wc_all_pts"]`, composite
    `_wk <= inc["_wk"]` (`oil_winkler + 5.0 * wc_winkler`), `wc_winkler <= inc["wc_winkler"] + 0.02`,
    `oil_all_pct <= inc["oil_all_pct"] + 0.25`, and `oil_winkler <= inc["oil_winkler"] + 0.05`
    (with `1e-12` floating-point tolerance).
    """
    if h90_df is None or len(h90_df) == 0 or "variant" not in h90_df.columns:
        return {"h90_promoted": False, "h90_promotion_note": "No cv_ablation_h90 results available."}

    base_sub = h90_df[h90_df["variant"].astype(str) == "joint_v1_baseline_h90"]
    cand_sub = h90_df[~h90_df["variant"].astype(str).isin(("joint_v1_baseline_h90", "crmp_koval_physics_h90"))]
    if len(base_sub) == 0 or len(cand_sub) == 0:
        return {
            "h90_promoted": False,
            "h90_promotion_note": "Missing joint_v1_baseline_h90 or physics candidate row in cv_ablation_h90.csv.",
        }

    base = base_sub.iloc[0]
    passing = cand_sub[
        (cand_sub["oil_all_pct"].astype(float) < float(base["oil_all_pct"]))
        & (cand_sub["wc_all_pts"].astype(float) < float(base["wc_all_pts"]))
        & (cand_sub["oil_winkler"].astype(float) < float(base["oil_winkler"]))
        & (cand_sub["wc_winkler"].astype(float) < float(base["wc_winkler"]))
    ].copy()

    if len(passing) == 0:
        diag = cand_sub.copy()
        diag["_comp"] = diag["oil_all_pct"].astype(float) + 2.0 * diag["wc_all_pts"].astype(float)
        diag["_wk"] = diag["oil_winkler"].astype(float) + 5.0 * diag["wc_winkler"].astype(float)
        cand = diag.sort_values(["_comp", "_wk"], ascending=[True, True]).iloc[0]
        v_name = str(cand["variant"])
        note = (
            f"Retained default config for H=90: no candidate beat joint_v1_baseline_h90 on all 4 "
            f"pre-cutoff metrics (best composite {v_name}: Oil {float(cand['oil_all_pct']):.2f}% vs {float(base['oil_all_pct']):.2f}%, "
            f"WC {float(cand['wc_all_pts']):.2f} vs {float(base['wc_all_pts']):.2f} pts, "
            f"OilWk {float(cand['oil_winkler']):.3f} vs {float(base['oil_winkler']):.3f}, "
            f"WCWk {float(cand['wc_winkler']):.3f} vs {float(base['wc_winkler']):.3f})."
        )
        return {"h90_promoted": False, "h90_promotion_note": note}

    passing["_comp"] = passing["oil_all_pct"].astype(float) + 2.0 * passing["wc_all_pts"].astype(float)
    passing["_wk"] = passing["oil_winkler"].astype(float) + 5.0 * passing["wc_winkler"].astype(float)

    def _is_bounded_row(row: pd.Series) -> bool:
        tm = str(row.get("wc_target_mode", "")) if not pd.isna(row.get("wc_target_mode", np.nan)) else ""
        if tm == "koval_residual_bounded":
            return True
        bval = row.get("wc_residual_bound", np.nan)
        try:
            return bval is not None and not pd.isna(bval) and float(bval) > 0.0
        except (TypeError, ValueError):
            return False

    bounded_mask = passing.apply(_is_bounded_row, axis=1)
    passing_bounded = passing.loc[bounded_mask]
    passing_unbounded = passing.loc[~bounded_mask]

    incumbent_note = ""
    if len(passing_bounded) > 0 and len(passing_unbounded) > 0:
        inc_exact = passing_unbounded[passing_unbounded["variant"].astype(str) == "joint_v3_crm_koval_resid_h90"]
        inc = (
            inc_exact.iloc[0]
            if len(inc_exact) > 0
            else passing_unbounded.sort_values(["_comp", "_wk"], ascending=[True, True]).iloc[0]
        )
        bnd_ok = passing_bounded[
            (passing_bounded["wc_all_pts"].astype(float) <= float(inc["wc_all_pts"]) + 1e-12)
            & (passing_bounded["_wk"].astype(float) <= float(inc["_wk"]) + 1e-12)
            & (passing_bounded["wc_winkler"].astype(float) <= float(inc["wc_winkler"]) + 0.02 + 1e-12)
            & (passing_bounded["oil_all_pct"].astype(float) <= float(inc["oil_all_pct"]) + 0.25 + 1e-12)
            & (passing_bounded["oil_winkler"].astype(float) <= float(inc["oil_winkler"]) + 0.05 + 1e-12)
        ]
        if len(bnd_ok) > 0:
            cand = bnd_ok.sort_values(["_comp", "_wk"], ascending=[True, True]).iloc[0]
            incumbent_note = f" and cleared bounded WC gate vs incumbent {inc['variant']}"
        else:
            cand = inc
            incumbent_note = (
                f" (retained unbounded incumbent {inc['variant']}; no bounded candidate cleared WC+Oil tolerance gate)"
            )
    else:
        cand = passing.sort_values(["_comp", "_wk"], ascending=[True, True]).iloc[0]

    v_name = str(cand["variant"])
    cfg_label = v_name[:-4] if v_name.endswith("_h90") else v_name

    def _bool_val(row: pd.Series, col: str, default: bool = False) -> bool:
        val = row.get(col, default)
        if pd.isna(val):
            return default
        if isinstance(val, str):
            return val.strip().lower() in ("true", "1", "yes")
        return bool(val)

    def _str_val(row: pd.Series, col: str, default: str) -> str:
        val = row.get(col, default)
        return default if pd.isna(val) else str(val)

    def _float_val(row: pd.Series, col: str, default: float = 0.0) -> float:
        val = row.get(col, default)
        return default if pd.isna(val) else float(val)

    def _opt_float_val(row: pd.Series, col: str) -> float | None:
        val = row.get(col, None)
        if val is None or pd.isna(val) or str(val).strip() == "":
            return None
        return float(val)

    def _opt_weights_val(row: pd.Series, col: str) -> list[float] | None:
        val = row.get(col, None)
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return None
        if isinstance(val, str):
            s = val.strip()
            if not s:
                return None
            parsed = json.loads(s)
            if isinstance(parsed, (list, tuple)) and len(parsed) == 3:
                return [float(x) for x in parsed]
            return None
        if isinstance(val, (list, tuple)) and len(val) == 3:
            return [float(x) for x in val]
        return None

    h90_fs = _str_val(cand, "feature_set", "v3_crm_physics")
    h90_dec = _bool_val(cand, "decoupled_targets", False)
    h90_opr = _str_val(cand, "oil_pruning_preset", "none")
    h90_wpr = _str_val(cand, "wc_pruning_preset", "none")
    h90_omono = _bool_val(cand, "oil_monotonic_quantiles", False)
    h90_wmono = _bool_val(cand, "wc_monotonic_quantiles", False)
    h90_wreg = _float_val(cand, "wc_physics_reg_weight", 0.0)
    h90_wctm = _str_val(cand, "wc_target_mode", "anchor_delta")
    h90_wc_bound = _opt_float_val(cand, "wc_residual_bound")
    if h90_wc_bound is None and h90_wctm == "koval_residual_bounded":
        h90_wc_bound = 0.15
    h90_wc_bw = _opt_weights_val(cand, "wc_blend_weights")

    h90_cfg: dict[str, Any] = {
        "config_label": cfg_label,
        "feature_set": h90_fs,
        "decoupled_targets": h90_dec,
        "oil_pruning_preset": h90_opr,
        "wc_pruning_preset": h90_wpr,
        "oil_monotonic_quantiles": h90_omono,
        "wc_monotonic_quantiles": h90_wmono,
        "wc_physics_reg_weight": h90_wreg,
        "wc_target_mode": h90_wctm,
        "wc_residual_bound": h90_wc_bound,
        "wc_blend_weights": h90_wc_bw,
        "source": "cv_ablation_h90.csv",
    }
    note = (
        f"Promoted {cfg_label} for H=90 strictly on pre-cutoff cv_ablation_h90.csv "
        f"(beat joint_v1_baseline_h90 on all 4 metrics{incumbent_note}): "
        f"Oil {float(cand['oil_all_pct']):.2f}% vs {float(base['oil_all_pct']):.2f}%, "
        f"WC {float(cand['wc_all_pts']):.2f} vs {float(base['wc_all_pts']):.2f} pts, "
        f"OilWk {float(cand['oil_winkler']):.3f} vs {float(base['oil_winkler']):.3f}, "
        f"WCWk {float(cand['wc_winkler']):.3f} vs {float(base['wc_winkler']):.3f}."
    )
    return {
        "h90_promoted": True,
        "h90_config": h90_cfg,
        "h90_config_label": cfg_label,
        "h90_feature_set": h90_fs,
        "h90_decoupled_targets": h90_dec,
        "h90_oil_pruning_preset": h90_opr,
        "h90_wc_pruning_preset": h90_wpr,
        "h90_oil_monotonic_quantiles": h90_omono,
        "h90_wc_monotonic_quantiles": h90_wmono,
        "h90_wc_physics_reg_weight": h90_wreg,
        "h90_wc_target_mode": h90_wctm,
        "h90_wc_residual_bound": h90_wc_bound,
        "h90_wc_blend_weights": h90_wc_bw,
        "h90_promotion_note": note,
    }


_H90_STALE_SELECTED_KEYS = (
    "h90_config",
    "h90_config_label",
    "h90_feature_set",
    "h90_decoupled_targets",
    "h90_oil_pruning_preset",
    "h90_wc_pruning_preset",
    "h90_oil_monotonic_quantiles",
    "h90_wc_monotonic_quantiles",
    "h90_wc_physics_reg_weight",
    "h90_wc_target_mode",
    "h90_wc_residual_bound",
    "h90_wc_blend_weights",
)


def _clear_stale_h90_selected_keys(selected: dict[str, Any], h90_gate: dict[str, Any]) -> None:
    """Remove stale H=90 routing keys from `selected` whenever `h90_promoted` is False."""
    if not h90_gate.get("h90_promoted"):
        for k in _H90_STALE_SELECTED_KEYS:
            selected.pop(k, None)


def run_ablation_cv(
    prod_all: pd.DataFrame,
    field_wi_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    cfg: PipelineConfig,
    smoke: bool = False,
    resume: bool = False,
    sync_dir: Path | None = None,
) -> dict[str, Any]:
    """Strictly pre-cutoff CRMP+Koval physics hybrid & asymmetric decoupled CV ablation.

    Every CRMP and Koval model is re-fit strictly `< fold_val_start` inside EACH CV fold so
    zero validation or blind-test data leaks into `f_ij`, `tau_j`, `J_j`, `K_val`, or `V_p`.
    """
    device = resolve_device(cfg.model.device)
    cfg.paths.ensure_dirs()
    tc = pd.Timestamp(cfg.splits.test_cutoff)

    cv_seeds = (42,) if smoke else cfg.model.horizon_seeds
    max_ep = 3 if smoke else cfg.model.horizon_max_epochs
    es_pat = 2 if smoke else cfg.model.horizon_early_stop_patience
    lr_pat = 1 if smoke else cfg.model.horizon_lr_patience
    target_mode = cfg.features.target_mode
    wg = float(cfg.model.blend_gru_weight)
    wt = float(cfg.model.blend_tcn_weight)
    wb = float(cfg.model.blend_gbr_weight)
    if wg + wt + wb <= 0:
        wg, wt, wb = 0.5, 0.25, 0.25

    # Export strictly pre-cutoff (< test_cutoff) CRMP + Koval diagnostics for inspection
    refine_tau = bool(cfg.features.crmp_refine_tau)
    throughput_mode = str(cfg.features.koval_throughput_mode)
    k_ridge = float(cfg.features.koval_k_ridge)
    crmp_pre = CRMPModel(refine_tau=refine_tau).fit(prod_all, inj_df, fit_cutoff=cfg.splits.test_cutoff)
    koval_pre = KovalFractionalFlowModel(
        throughput_mode=throughput_mode,
        k_ridge=k_ridge,
    ).fit(prod_all, crmp_pre, inj_df, fit_cutoff=cfg.splits.test_cutoff)
    crmp_df = crmp_pre.to_parameters_df()
    koval_df = koval_pre.to_parameters_df()
    atomic_save_csv(crmp_df, cfg.paths.tables_dir / "crmp_parameters.csv")
    atomic_save_csv(koval_df, cfg.paths.tables_dir / "koval_parameters.csv")
    plot_crmp_connectivity(crmp_df, cfg.paths.figures_dir / "crmp_connectivity.png", show=False)

    # Build H=30 baseline dataset & strictly fold-isolated v3_crm_physics datasets
    ds_v1 = build_horizon_dataset(
        prod_all,
        field_wi_df,
        horizon_days=cfg.features.horizon_days,
        feature_set="v1_baseline",
        seq_len=cfg.features.seq_len,
        lag_tolerance_days=cfg.features.lag_tolerance_days,
        min_well_samples=cfg.features.min_well_samples,
        min_on_stream_hrs=cfg.features.min_on_stream_hrs,
        excluded_producers=cfg.features.excluded_producers,
    )
    folds = _build_cv_folds(ds_v1, cfg)
    fold_sum_df, fold_counts_str = _make_fold_count_summary(ds_v1, folds)
    fold_well_cols = _fold_well_columns(fold_sum_df)

    # Derive cv_derived pruning spec strictly from pre-cutoff CV (< test_cutoff)
    pre_m_v1 = (pd.to_datetime(ds_v1.meta["target_date"]) < tc).to_numpy()
    ds_v1_pre = HorizonDataset(
        X_seq_raw=ds_v1.X_seq_raw[pre_m_v1],
        static_raw=ds_v1.static_raw[pre_m_v1],
        X_tab=ds_v1.X_tab.loc[pre_m_v1].reset_index(drop=True),
        meta=ds_v1.meta.loc[pre_m_v1].reset_index(drop=True),
        seq_feature_names=ds_v1.seq_feature_names,
        binary_seq_indices=ds_v1.binary_seq_indices,
        static_feature_names=ds_v1.static_feature_names,
        scale_static_indices=ds_v1.scale_static_indices,
        horizon_days=ds_v1.horizon_days,
        feature_set=ds_v1.feature_set,
        well_names=ds_v1.well_names,
    )
    folds_pre = _build_cv_folds(ds_v1_pre, cfg)
    print(f"\n=== Pre-Cutoff CV Feature-Group Importance (< {cfg.splits.test_cutoff}) ===", flush=True)
    cv_imp_res = compute_pre_cutoff_cv_group_importance(
        ds_v1_pre,
        folds_pre,
        cfg,
        n_repeats=2 if smoke else cfg.model.n_perm_repeats,
        seed=42,
    )
    cv_imp_df = cv_imp_res["importance_df"]
    cv_pruning_spec = cv_imp_res["pruning_spec"]
    prspec_hash = _hash_pruning_spec(cv_pruning_spec)
    atomic_save_csv(cv_imp_df, cfg.paths.tables_dir / "pre_cutoff_cv_importance.csv")
    print(
        f"  cv_derived oil drop groups: {cv_pruning_spec['oil']['drop_groups']} | "
        f"wc drop groups: {cv_pruning_spec['wc']['drop_groups']} | hash={prspec_hash}",
        flush=True,
    )

    print(
        f"\n=== Fitting Per-Fold CRMP + Koval Strictly < fold_val_start "
        f"(refine_tau={refine_tau}, throughput_mode={throughput_mode}, k_ridge={k_ridge}) ===",
        flush=True,
    )
    fold_phys_models = _fit_per_fold_physics_models(
        prod_all,
        inj_df,
        folds,
        refine_tau=refine_tau,
        throughput_mode=throughput_mode,
        k_ridge=k_ridge,
    )
    fold_ds_v3: list[HorizonDataset] = []
    for f, (crmp_f, koval_f) in zip(folds, fold_phys_models, strict=True):
        ds_f = build_horizon_dataset(
            prod_all,
            field_wi_df,
            horizon_days=cfg.features.horizon_days,
            feature_set="v3_crm_physics",
            seq_len=cfg.features.seq_len,
            lag_tolerance_days=cfg.features.lag_tolerance_days,
            min_well_samples=cfg.features.min_well_samples,
            min_on_stream_hrs=cfg.features.min_on_stream_hrs,
            excluded_producers=cfg.features.excluded_producers,
            inj_df=inj_df,
            crmp_model=crmp_f,
            koval_model=koval_f,
        )
        assert len(ds_f.meta) == len(ds_v1.meta), "Row mismatch between v1 and v3_crm_physics datasets!"
        assert (ds_f.meta["target_date"].to_numpy() == ds_v1.meta["target_date"].to_numpy()).all()
        fold_ds_v3.append(ds_f)
        print(
            f"  Fold {f['fold']} (< {f['val_start']}): built v3_crm_physics ({len(ds_f.seq_feature_names)} seq, {len(ds_f.static_feature_names)} static, {len(ds_f.X_tab.columns)} tab)",
            flush=True,
        )

    # Evaluate standalone CRMP + Koval physics baseline across identical pre-cutoff CV folds
    def _eval_standalone_physics(
        ds_ref: HorizonDataset,
        folds_ref: list[dict[str, Any]],
        phys_models_ref: list[tuple[CRMPModel, KovalFractionalFlowModel]],
    ) -> list[pd.DataFrame]:
        out_dfs = []
        for f, (crmp_f, koval_f) in zip(folds_ref, phys_models_ref, strict=True):
            meta_va = ds_ref.meta.loc[f["val_m"]].copy().reset_index(drop=True)
            reg_ser = ds_ref.meta.loc[f["outer_tr"]].groupby("well")["shut_in_30d_lag"].mean()
            reg_map = {
                w: ("Cyclic" if float(r) >= cfg.features.regime_shutin_threshold else "Continuous")
                for w, r in reg_ser.items()
            }
            phys_va = predict_crmp_koval_baseline(meta_va, prod_all, inj_df, crmp_f, koval_f)
            df_p = meta_va[
                [
                    "well",
                    "target_date",
                    "lag_date",
                    "oil_actual",
                    "wc_actual",
                    "anchor_oil",
                    "anchor_wc",
                    "last_oil",
                    "last_wc",
                ]
            ].copy()
            df_p.insert(1, "regime", meta_va["well"].map(reg_map).fillna("Continuous").to_numpy())
            o_p = phys_va["crm_q_oil_pred"].to_numpy(dtype=np.float64)
            w_p = phys_va["koval_wc_pred"].to_numpy(dtype=np.float64)
            for lbl in ("P90_low", "P50_mid", "P10_high"):
                df_p[f"oil_{lbl}"] = o_p
                df_p[f"wc_{lbl}"] = w_p
            out_dfs.append(df_p)
        return out_dfs

    ckpt_dir = cfg.paths.models_dir / "cv_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _run_or_load_p3(
        name: str,
        feat_set: str,
        ds_base: HorizonDataset,
        folds_ref: list[dict[str, Any]],
        fold_ds_ref: list[HorizonDataset] | None,
        decoupled: bool,
        oil_pr: str,
        wc_pr: str,
        oil_mono: bool,
        wc_mono: bool,
        wc_phys_reg: float,
        horizon_tag: str = "H30",
        wc_target_mode: str = "anchor_delta",
        wc_residual_bound: float | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        sig = (
            f"p3={horizon_tag}|v={name}|tm={target_mode}|wctm={wc_target_mode}|wcb={wc_residual_bound}|"
            f"fs={feat_set}|dec={decoupled}|"
            f"opr={oil_pr}|wpr={wc_pr}|omono={oil_mono}|wmono={wc_mono}|wreg={wc_phys_reg}|"
            f"rtau={refine_tau}|ktm={throughput_mode}|kridge={k_ridge}|prspec={prspec_hash}|"
            f"folds={cfg.splits.cv_val_starts}|seeds={cv_seeds}|ep={max_ep}|smoke={smoke}"
        )
        sig_hash = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]
        ckpt_path = ckpt_dir / f"{horizon_tag}_{name}.pkl"
        if resume:
            hydrate_artifact(ckpt_path, cfg.paths.models_dir, sync_dir)
            if ckpt_path.exists():
                try:
                    payload = joblib.load(ckpt_path)
                    if payload.get("sig_hash") == sig_hash:
                        print(f"  [resume] Loaded ablation CV '{horizon_tag}/{name}' from {ckpt_path.name}", flush=True)
                        return payload["gru"], payload["tcn"], payload["gbr"]
                except (OSError, ValueError, KeyError, EOFError, pickle.UnpicklingError) as exc:
                    warnings.warn(
                        f"Failed to load ablation CV checkpoint {ckpt_path}: {type(exc).__name__}: {exc}. Recomputing.",
                        UserWarning,
                        stacklevel=2,
                    )

        print(
            f"  [Ablation CV {horizon_tag}] Running '{name}' (fs={feat_set}, dec={decoupled}, wctm={wc_target_mode}, "
            f"wcb={wc_residual_bound}, oil={oil_pr}/mono={oil_mono}, wc={wc_pr}/mono={wc_mono}, physreg={wc_phys_reg}, "
            f"folds={len(folds_ref)}, seeds={list(cv_seeds)}, ep={max_ep})",
            flush=True,
        )
        gru_cv = _run_cv_neural_variant(
            ds_base,
            folds_ref,
            cfg,
            device,
            target_mode,
            "gru",
            cv_seeds,
            decoupled_targets=decoupled,
            pruning_preset="none",
            monotonic_quantiles=False,
            oil_pruning_preset=oil_pr,
            wc_pruning_preset=wc_pr,
            oil_monotonic_quantiles=oil_mono,
            wc_monotonic_quantiles=wc_mono,
            wc_physics_reg_weight=wc_phys_reg,
            fold_datasets=fold_ds_ref,
            max_epochs=max_ep,
            early_stop_patience=es_pat,
            lr_patience=lr_pat,
            wc_target_mode=wc_target_mode,
            wc_residual_bound=wc_residual_bound,
            custom_pruning_spec=cv_pruning_spec,
        )
        tcn_cv = _run_cv_neural_variant(
            ds_base,
            folds_ref,
            cfg,
            device,
            target_mode,
            "tcn",
            cv_seeds,
            decoupled_targets=decoupled,
            pruning_preset="none",
            monotonic_quantiles=False,
            oil_pruning_preset=oil_pr,
            wc_pruning_preset=wc_pr,
            oil_monotonic_quantiles=oil_mono,
            wc_monotonic_quantiles=wc_mono,
            wc_physics_reg_weight=wc_phys_reg,
            fold_datasets=fold_ds_ref,
            max_epochs=max_ep,
            early_stop_patience=es_pat,
            lr_patience=lr_pat,
            wc_target_mode=wc_target_mode,
            wc_residual_bound=wc_residual_bound,
            custom_pruning_spec=cv_pruning_spec,
        )
        gbr_cv = _run_cv_neural_variant(
            ds_base,
            folds_ref,
            cfg,
            device,
            target_mode,
            "gbr",
            cv_seeds,
            decoupled_targets=decoupled,
            pruning_preset="none",
            monotonic_quantiles=False,
            oil_pruning_preset=oil_pr,
            wc_pruning_preset=wc_pr,
            oil_monotonic_quantiles=False,
            wc_monotonic_quantiles=False,
            wc_physics_reg_weight=0.0,
            fold_datasets=fold_ds_ref,
            wc_target_mode=wc_target_mode,
            wc_residual_bound=wc_residual_bound,
            custom_pruning_spec=cv_pruning_spec,
        )
        atomic_save_joblib({"sig_hash": sig_hash, "gru": gru_cv, "tcn": tcn_cv, "gbr": gbr_cv}, ckpt_path)
        sync_artifact(ckpt_path, cfg.paths.models_dir, sync_dir)
        return gru_cv, tcn_cv, gbr_cv

    # Pre-cutoff H=30 CV ablation grid:
    # (name, feat_set, decoupled, oil_pr, wc_pr, oil_mono, wc_mono, wc_phys_reg, wc_target_mode)
    variant_specs = [
        ("joint_v1_baseline", "v1_baseline", False, "none", "none", False, False, 0.0, "anchor_delta"),
        ("joint_v3_crm_physics", "v3_crm_physics", False, "none", "none", False, False, 0.0, "anchor_delta"),
        ("asym_decoupled_v1", "v1_baseline", True, "cv_derived", "none", True, False, 0.0, "anchor_delta"),
        ("asym_decoupled_v3_crm", "v3_crm_physics", True, "cv_derived", "none", True, False, 0.0, "anchor_delta"),
        (
            "asym_decoupled_v3_crm_physreg",
            "v3_crm_physics",
            True,
            "cv_derived",
            "none",
            True,
            False,
            2.0,
            "anchor_delta",
        ),
        (
            "asym_decoupled_v3_crm_koval_resid",
            "v3_crm_physics",
            True,
            "cv_derived",
            "none",
            True,
            False,
            0.0,
            "koval_residual",
        ),
    ]

    ablation_rows: list[dict[str, Any]] = []
    blend_oof_by_variant: dict[str, list[pd.DataFrame]] = {}
    blend_rows: dict[str, dict[str, Any]] = {}
    spec_by_name: dict[str, tuple[str, bool, str, str, bool, bool, float, str]] = {}

    # Standalone physics reference row (non-promotable)
    phys_dfs_h30 = _eval_standalone_physics(ds_v1, folds, fold_phys_models)
    phys_row_h30 = _eval_oof_bundle(
        phys_dfs_h30, "Physics_Baseline", "crmp_koval_physics", fold_counts_str, fold_well_cols
    )
    phys_row_h30.update(
        {
            "horizon_days": int(cfg.features.horizon_days),
            "feature_set": "v3_crm_physics",
            "decoupled_targets": False,
            "oil_pruning_preset": "none",
            "wc_pruning_preset": "none",
            "oil_monotonic_quantiles": False,
            "wc_monotonic_quantiles": False,
            "wc_physics_reg_weight": 0.0,
            "wc_target_mode": "anchor_delta",
        }
    )
    ablation_rows.append(phys_row_h30)
    print(
        f"    [Standalone Physics H={cfg.features.horizon_days}d] CRMP+Koval Oil={phys_row_h30['oil_all_pct']:.2f}% "
        f"(Naive={phys_row_h30['oil_naive_all_pct']:.2f}%) | WC={phys_row_h30['wc_all_pts']:.2f} pts (Naive={phys_row_h30['wc_naive_all_pts']:.2f})",
        flush=True,
    )

    print(f"\n=== Pre-Cutoff H={cfg.features.horizon_days}d Ablation CV (< {cfg.splits.test_cutoff}) ===", flush=True)
    for vname, fs, dec, opr, wpr, omono, wmono, wreg, wctm in variant_specs:
        fds = fold_ds_v3 if fs == "v3_crm_physics" else None
        gru_cv, tcn_cv, gbr_cv = _run_or_load_p3(
            vname,
            fs,
            ds_v1,
            folds,
            fds,
            dec,
            opr,
            wpr,
            omono,
            wmono,
            wreg,
            horizon_tag=f"H{cfg.features.horizon_days}",
            wc_target_mode=wctm,
        )
        blend_dfs = []
        for rg, rt, rb in zip(gru_cv, tcn_cv, gbr_cv, strict=True):
            bq = blend_quantile_predictions(
                [rg["pred_q_raw"], rt["pred_q_raw"], rb["pred_q_raw"]],
                [wg, wt, wb],
            )
            blend_dfs.append(
                _preds_to_df(rg["meta_va"], rg["reg_va"], bq, target_mode=target_mode, wc_target_mode=wctm)
            )

        meta_cols = {
            "horizon_days": int(cfg.features.horizon_days),
            "feature_set": fs,
            "decoupled_targets": dec,
            "oil_pruning_preset": opr,
            "wc_pruning_preset": wpr,
            "oil_monotonic_quantiles": omono,
            "wc_monotonic_quantiles": wmono,
            "wc_physics_reg_weight": wreg,
            "wc_target_mode": wctm,
        }
        row_b = _eval_oof_bundle(blend_dfs, "Ablation_Blend", vname, fold_counts_str, fold_well_cols)
        row_b.update(meta_cols)
        ablation_rows.append(row_b)

        row_g = _eval_oof_bundle(
            [r["df"] for r in gru_cv], "Ablation_GRU", f"{vname}_gru", fold_counts_str, fold_well_cols
        )
        row_g.update(meta_cols)
        ablation_rows.append(row_g)

        blend_oof_by_variant[vname] = blend_dfs
        blend_rows[vname] = row_b
        spec_by_name[vname] = (fs, dec, opr, wpr, omono, wmono, wreg, wctm)
        print(
            f"    -> {vname:34s} | Blend Oil={row_b['oil_all_pct']:.2f}% | WC={row_b['wc_all_pts']:.2f} pts "
            f"| OilWk={row_b['oil_winkler']:.3f} | WCWk={row_b['wc_winkler']:.3f} "
            f"|| GRU Oil={row_g['oil_all_pct']:.2f}% | WC={row_g['wc_all_pts']:.2f} pts",
            flush=True,
        )

    # Strict pre-cutoff promotion gate vs joint_v1_baseline
    base_row = blend_rows["joint_v1_baseline"]

    def _comp_score(r: dict[str, Any]) -> float:
        return float(r["oil_all_pct"] + 2.0 * r["wc_all_pts"])

    def _wk_score(r: dict[str, Any]) -> float:
        return float(r["oil_winkler"] + 5.0 * r["wc_winkler"])

    s_base = _comp_score(base_row)
    w_base = _wk_score(base_row)
    eligible = []
    for vname, r in blend_rows.items():
        if vname == "joint_v1_baseline":
            continue
        improves = (r["oil_all_pct"] < base_row["oil_all_pct"] - 0.05) or (_comp_score(r) < s_base - 0.05)
        no_regress = (
            (r["oil_all_pct"] <= base_row["oil_all_pct"] + 0.15)
            and (r["wc_all_pts"] <= base_row["wc_all_pts"] + 0.05)
            and (_wk_score(r) <= w_base + 0.02)
        )
        if improves and no_regress:
            eligible.append((vname, _comp_score(r), _wk_score(r)))

    if eligible:
        eligible.sort(key=lambda x: (round(x[1], 2), x[2]))
        winner_name = eligible[0][0]
        promo_reason = "Promoted over joint_v1_baseline on pre-cutoff ablation CV."
    else:
        winner_name = "joint_v1_baseline"
        promo_reason = (
            "Retained joint_v1_baseline (no ablation candidate cleared promotion gate without Winkler degradation)."
        )

    win_fs, win_dec, win_opr, win_wpr, win_omono, win_wmono, win_wreg, win_wctm = spec_by_name[winner_name]
    win_row = blend_rows[winner_name]
    promo_note = (
        f"{promo_reason} Winner={winner_name} (fs={win_fs}, dec={win_dec}, wctm={win_wctm}, "
        f"oil={win_opr}/mono={win_omono}, wc={win_wpr}/mono={win_wmono}, wreg={win_wreg}): "
        f"Oil={win_row['oil_all_pct']:.2f}% (vs {base_row['oil_all_pct']:.2f}%), "
        f"WC={win_row['wc_all_pts']:.2f} pts (vs {base_row['wc_all_pts']:.2f}), "
        f"OilWk={win_row['oil_winkler']:.3f} (vs {base_row['oil_winkler']:.3f}), "
        f"WCWk={win_row['wc_winkler']:.3f} (vs {base_row['wc_winkler']:.3f})."
    )
    print(f"\n  -> CV Gate: {promo_note}", flush=True)

    # Dedicated H=90 pre-cutoff CV check: top v3_crm_physics candidate vs joint_v1_baseline + CRMP+Koval
    print(f"\n=== Dedicated H=90 Pre-Cutoff CV Check (< {cfg.splits.test_cutoff}) ===", flush=True)
    v3_candidates = [n for n, sp in spec_by_name.items() if sp[0] == "v3_crm_physics"]
    top_v3_name = min(v3_candidates, key=lambda n: _comp_score(blend_rows[n]))

    ds_v1_h90 = build_horizon_dataset(
        prod_all,
        field_wi_df,
        horizon_days=90,
        feature_set="v1_baseline",
        seq_len=cfg.features.seq_len,
        lag_tolerance_days=cfg.features.lag_tolerance_days,
        min_well_samples=cfg.features.min_well_samples,
        min_on_stream_hrs=cfg.features.min_on_stream_hrs,
        excluded_producers=cfg.features.excluded_producers,
    )
    folds_h90 = _build_cv_folds(ds_v1_h90, cfg)
    fsum_h90, fstr_h90 = _make_fold_count_summary(ds_v1_h90, folds_h90)
    fcols_h90 = _fold_well_columns(fsum_h90)
    fold_phys_h90 = _fit_per_fold_physics_models(
        prod_all,
        inj_df,
        folds_h90,
        refine_tau=refine_tau,
        throughput_mode=throughput_mode,
        k_ridge=k_ridge,
    )
    fold_ds_v3_h90: list[HorizonDataset] = []
    for _f, (crmp_f, koval_f) in zip(folds_h90, fold_phys_h90, strict=True):
        ds_f90 = build_horizon_dataset(
            prod_all,
            field_wi_df,
            horizon_days=90,
            feature_set="v3_crm_physics",
            seq_len=cfg.features.seq_len,
            lag_tolerance_days=cfg.features.lag_tolerance_days,
            min_well_samples=cfg.features.min_well_samples,
            min_on_stream_hrs=cfg.features.min_on_stream_hrs,
            excluded_producers=cfg.features.excluded_producers,
            inj_df=inj_df,
            crmp_model=crmp_f,
            koval_model=koval_f,
        )
        fold_ds_v3_h90.append(ds_f90)

    h90_rows: list[dict[str, Any]] = []
    phys_dfs_h90 = _eval_standalone_physics(ds_v1_h90, folds_h90, fold_phys_h90)
    pr90 = _eval_oof_bundle(phys_dfs_h90, "H90_Check", "crmp_koval_physics_h90", fstr_h90, fcols_h90)
    pr90.update({"horizon_days": 90, "feature_set": "v3_crm_physics"})
    h90_rows.append(pr90)
    ablation_rows.append(pr90)

    # 6-candidate H=90 pre-cutoff CV matrix (bounded WC physics-residual + target-specific blend weights)
    h90_base_matrix = [
        (
            "joint_v1_baseline_h90",
            ("v1_baseline", False, "none", "none", False, False, 0.0, "anchor_delta", None, None),
            None,
        ),
        (
            "joint_v3_crm_koval_resid_h90",
            ("v3_crm_physics", False, "none", "none", False, False, 0.0, "koval_residual", None, None),
            fold_ds_v3_h90,
        ),
        (
            "joint_v3_bounded_d10_h90",
            ("v3_crm_physics", False, "none", "none", False, False, 0.0, "koval_residual_bounded", 0.10, None),
            fold_ds_v3_h90,
        ),
        (
            "joint_v3_bounded_d15_h90",
            ("v3_crm_physics", False, "none", "none", False, False, 0.0, "koval_residual_bounded", 0.15, None),
            fold_ds_v3_h90,
        ),
        (
            "joint_v3_bounded_d20_h90",
            ("v3_crm_physics", False, "none", "none", False, False, 0.0, "koval_residual_bounded", 0.20, None),
            fold_ds_v3_h90,
        ),
    ]

    def _eval_h90_entry(cname: str, csp: tuple[Any, ...], fds90: list[HorizonDataset] | None) -> dict[str, Any]:
        fs90, dec90, opr90, wpr90, omono90, wmono90, wreg90, wctm90, wcb90, wcbw90 = csp
        g90, t90, b90 = _run_or_load_p3(
            cname,
            fs90,
            ds_v1_h90,
            folds_h90,
            fds90,
            dec90,
            opr90,
            wpr90,
            omono90,
            wmono90,
            wreg90,
            horizon_tag="H90",
            wc_target_mode=wctm90,
            wc_residual_bound=wcb90,
        )
        dfs90 = [
            _preds_to_df(
                rg["meta_va"],
                rg["reg_va"],
                blend_quantile_predictions(
                    [rg["pred_q_raw"], rt["pred_q_raw"], rb["pred_q_raw"]],
                    [wg, wt, wb],
                    wc_weights=wcbw90,
                ),
                target_mode=target_mode,
                wc_target_mode=wctm90,
                wc_residual_bound=wcb90,
            )
            for rg, rt, rb in zip(g90, t90, b90, strict=True)
        ]
        r90 = _eval_oof_bundle(dfs90, "H90_Check", cname, fstr_h90, fcols_h90)
        r90.update(
            {
                "horizon_days": 90,
                "feature_set": fs90,
                "decoupled_targets": dec90,
                "oil_pruning_preset": opr90,
                "wc_pruning_preset": wpr90,
                "oil_monotonic_quantiles": omono90,
                "wc_monotonic_quantiles": wmono90,
                "wc_physics_reg_weight": wreg90,
                "wc_target_mode": wctm90,
                "wc_residual_bound": float(wcb90) if wcb90 is not None else np.nan,
                "wc_blend_weights": json.dumps(list(wcbw90)) if wcbw90 is not None else "",
            }
        )
        h90_rows.append(r90)
        ablation_rows.append(r90)
        print(
            f"    [H=90] {cname:34s} | Oil={r90['oil_all_pct']:.2f}% (Naive={r90['oil_naive_all_pct']:.2f}%) "
            f"| WC={r90['wc_all_pts']:.2f} pts (Naive={r90['wc_naive_all_pts']:.2f}) "
            f"| OilWk={r90['oil_winkler']:.3f} | WCWk={r90['wc_winkler']:.3f}",
            flush=True,
        )
        return r90

    bounded_evals: list[tuple[float, dict[str, Any]]] = []
    for cname, csp, fds90 in h90_base_matrix:
        r90 = _eval_h90_entry(cname, csp, fds90)
        if csp[7] == "koval_residual_bounded" and csp[8] is not None:
            bounded_evals.append((float(csp[8]), r90))

    # Candidate 6: best bound from candidates 3-5 by pre-cutoff (WC Winkler, WC MAE) with GBR-50 WC blend weights
    if bounded_evals:
        best_bound_val = min(
            bounded_evals,
            key=lambda item: (float(item[1]["wc_winkler"]), float(item[1]["wc_all_pts"])),
        )[0]
        _eval_h90_entry(
            "decoupled_v3_bounded_gbr50_h90",
            (
                "v3_crm_physics",
                True,
                "cv_derived",
                "none",
                True,
                True,
                0.0,
                "koval_residual_bounded",
                best_bound_val,
                (0.25, 0.25, 0.50),
            ),
            fold_ds_v3_h90,
        )

    h90_df = pd.DataFrame(h90_rows)
    atomic_save_csv(h90_df, cfg.paths.tables_dir / "cv_ablation_h90.csv")
    h90_gate = evaluate_h90_promotion_gate(h90_df)
    print(f"  -> H=90 CV Gate: {h90_gate['h90_promotion_note']}", flush=True)

    # Save full CV ablation table
    cv_ablation_df = pd.DataFrame(ablation_rows)
    atomic_save_csv(cv_ablation_df, cfg.paths.tables_dir / "cv_ablation_h30.csv")

    # Re-check CQR+ACI on winning H=30 variant & persist full OOF predictions for Portfolio MC
    win_folds = blend_oof_by_variant[winner_name]
    if len(win_folds) >= 3:
        oof_f12: pd.DataFrame | None = pd.concat(win_folds[:-1], ignore_index=True)
        oof_f3 = win_folds[-1].copy()
    else:
        oof_f12 = None
        oof_f3 = win_folds[-1].copy()
    oof_all = pd.concat(win_folds, ignore_index=True).sort_values(["well", "target_date"]).reset_index(drop=True)
    assert oof_all["target_date"].max() < tc, "Pre-cutoff leakage in CV OOF bundle!"

    best_cal = (
        cfg.calibration.aci_gamma,
        cfg.calibration.min_hist,
        cfg.calibration.max_hist,
        oof_f12 is not None,
        False,
    )
    best_cal_obj = float("inf")
    gammas = (0.01, 0.02) if smoke else (0.01, 0.02, 0.03, 0.05)
    max_hs = (90,) if smoke else (60, 90, 120)
    warms = (False,) if oof_f12 is None else (False, True)
    for gamma in gammas:
        for use_warm in warms:
            min_hs = (15,) if use_warm else ((15,) if smoke else (15, 20, 25))
            for min_h in min_hs:
                for max_h in max_hs:
                    for asym in (False, True):
                        cal_f3 = apply_causal_cqr_aci(
                            oof_f3,
                            horizon_days=cfg.features.horizon_days,
                            alpha=cfg.calibration.alpha,
                            min_hist=min_h,
                            max_hist=max_h,
                            use_aci=True,
                            aci_gamma=gamma,
                            warmup_df=oof_f12 if use_warm else None,
                            asymmetric=asym,
                        )
                        o_covs_f3 = [
                            ((g["oil_actual"] >= g["oil_P90_cal"]) & (g["oil_actual"] <= g["oil_P10_cal"])).mean()
                            * 100.0
                            for _, g in cal_f3.groupby("well")
                        ]
                        w_covs_f3 = [
                            ((g["wc_actual"] >= g["wc_P90_cal"]) & (g["wc_actual"] <= g["wc_P10_cal"])).mean() * 100.0
                            for _, g in cal_f3.groupby("well")
                        ]
                        o_wks_f3 = [
                            winkler_interval_score(
                                np.log(g["oil_actual"].clip(lower=1.0)),
                                np.log(g["oil_P90_cal"].clip(lower=1.0)),
                                np.log(g["oil_P10_cal"].clip(lower=1.0)),
                                alpha=cfg.calibration.alpha,
                            )
                            for _, g in cal_f3.groupby("well")
                        ]
                        w_wks_f3 = [
                            winkler_interval_score(
                                g["wc_actual"], g["wc_P90_cal"], g["wc_P10_cal"], alpha=cfg.calibration.alpha
                            )
                            for _, g in cal_f3.groupby("well")
                        ]
                        oc = float(np.mean(o_covs_f3)) if o_covs_f3 else np.nan
                        wc = float(np.mean(w_covs_f3)) if w_covs_f3 else np.nan
                        owk = float(np.mean(o_wks_f3)) if o_wks_f3 else np.nan
                        wwk = float(np.mean(w_wks_f3)) if w_wks_f3 else np.nan
                        obj = abs(oc - 80.0) + abs(wc - 80.0) + 2.5 * owk + 5.0 * wwk
                        if obj < best_cal_obj:
                            best_cal_obj = obj
                            best_cal = (gamma, min_h, max_h, use_warm, asym)

    best_gamma, best_min_h, best_max_h, best_warm, best_asym = best_cal
    cv_oof_cal = apply_causal_cqr_aci(
        oof_all,
        horizon_days=cfg.features.horizon_days,
        alpha=cfg.calibration.alpha,
        min_hist=best_min_h,
        max_hist=best_max_h,
        use_aci=True,
        aci_gamma=best_gamma,
        warmup_df=None,
        asymmetric=best_asym,
    )
    model_label_str = f"blend_gru{int(wg * 100)}_tcn{int(wt * 100)}_gbr{int(wb * 100)}_{winner_name}"
    cv_oof_cal["model_label"] = model_label_str
    cv_oof_path = cfg.paths.models_dir / "cv_oof_predictions.csv"
    atomic_save_csv(cv_oof_cal, cv_oof_path)
    sync_artifact(cv_oof_path, cfg.paths.models_dir, sync_dir)

    oof_val_df = validate_portfolio_mc_calibration(
        cv_oof_cal,
        window_days=(30, 90),
        step_days=7,
        n_sims=200 if smoke else 500,
        seed=cfg.calibration.mc_seed,
        methods=("gaussian_ar1", "gaussian_ar1_bias", "moving_block"),
        block_days=cfg.calibration.mc_block_days,
        alpha=cfg.calibration.alpha,
    )
    atomic_save_csv(oof_val_df, cfg.paths.tables_dir / "portfolio_mc_oof_validation.csv")

    # Stage-1 Uptime CV
    uptime_ds = build_calendar_uptime_dataset(
        prod_all,
        field_wi_df,
        horizon_days=cfg.features.horizon_days,
        seq_len=cfg.features.seq_len,
        min_on_stream_hrs=cfg.features.min_on_stream_hrs,
        min_well_samples=cfg.features.min_well_samples,
        excluded_producers=cfg.features.excluded_producers,
    )
    uptime_cv_df, up_sel, up_best_ml, up_best_naive = run_uptime_pre_cutoff_cv(uptime_ds, cfg)
    atomic_save_csv(uptime_cv_df, cfg.paths.tables_dir / "uptime_cv.csv")

    # Pre-cutoff coupled calendar-day MC validation & method selection (< test_cutoff)
    up_hist_pre = build_pre_cutoff_uptime_history_df(
        uptime_ds.meta,
        cutoff_date=cfg.splits.test_cutoff,
        selected_uptime_mode=up_sel,
    )
    cal_oof_df = build_pre_cutoff_calendar_oof_df(
        uptime_ds.meta,
        cv_oof_cal,
        cutoff_date=cfg.splits.test_cutoff,
        selected_uptime_mode=up_sel,
    )
    cal_mc_val_df, cal_mc_sel = validate_calendar_mc_calibration(
        cal_oof_df,
        oof_rate_df=cv_oof_cal,
        uptime_history_df=up_hist_pre,
        window_days=(30, 90),
        step_days=7,
        n_sims=100 if smoke else 300,
        seed=cfg.calibration.mc_seed,
        uptime_methods=("markov_turnaround", "moving_block_uptime"),
        rate_method="gaussian_ar1_bias",
        block_days=cfg.calibration.mc_block_days,
        alpha=cfg.calibration.alpha,
        causal_only=True,
    )
    atomic_save_csv(cal_mc_val_df, cfg.paths.tables_dir / "calendar_portfolio_mc_oof_validation.csv")

    sel_path = cfg.paths.tables_dir / "selected_config.json"
    selected: dict[str, Any] = {}
    if sel_path.exists():
        with open(sel_path, encoding="utf-8") as fh:
            selected = json.load(fh)
    _clear_stale_h90_selected_keys(selected, h90_gate)
    selected.update(
        {
            "target_mode": target_mode,
            "wc_target_mode": str(win_wctm),
            "feature_set": win_fs,
            "model_family": cfg.model.model_family,
            "model_label": model_label_str,
            "blend_gru_weight": float(wg),
            "blend_tcn_weight": float(wt),
            "blend_gbr_weight": float(wb),
            "decoupled_targets": bool(win_dec),
            "pruning_preset": str(win_opr) if win_opr == win_wpr else "asymmetric",
            "oil_pruning_preset": str(win_opr),
            "wc_pruning_preset": str(win_wpr),
            "monotonic_quantiles": bool(win_omono and win_wmono),
            "oil_monotonic_quantiles": bool(win_omono),
            "wc_monotonic_quantiles": bool(win_wmono),
            "wc_physics_reg_weight": float(win_wreg),
            "wc_physics_drop_tol": float(cfg.model.wc_physics_drop_tol),
            "crmp_refine_tau": bool(refine_tau),
            "koval_throughput_mode": str(throughput_mode),
            "koval_k_ridge": float(k_ridge),
            "cv_pruning_spec": cv_pruning_spec,
            "aci_gamma": float(best_gamma),
            "min_hist": int(best_min_h),
            "max_hist": int(best_max_h),
            "causal_val_warmup": bool(best_warm),
            "asymmetric": bool(best_asym),
            "calendar_mc_method": str(cal_mc_sel),
            "uptime_model_selected": up_sel,
            "uptime_ml_model": up_best_ml,
            "uptime_naive_model": up_best_naive,
            "cv_promotion_note": promo_note,
            "top_physics_h90_candidate": top_v3_name,
            **h90_gate,
            "cv_selection_note": "Selected strictly on expanding pre-cutoff CV (< 2015-06-01).",
        }
    )
    atomic_write_json(selected, sel_path)
    return {
        "selected": selected,
        "cv_ablation_df": cv_ablation_df,
        "cv_h90_df": h90_df,
        "pre_cutoff_cv_importance_df": cv_imp_df,
        "cv_pruning_spec": cv_pruning_spec,
        "crmp_params_df": crmp_df,
        "koval_params_df": koval_df,
        "uptime_cv_df": uptime_cv_df,
        "cv_oof_df": cv_oof_cal,
        "calendar_mc_oof_validation_df": cal_mc_val_df,
    }
