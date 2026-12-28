"""Pre-cutoff temporal CV fold construction, per-fold model trainers, and OOF builders."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error

from volve.config import PipelineConfig, seed_everything
from volve.features import (
    HorizonDataset,
    PreCutoffScaler,
    build_target_feature_slices,
    make_targets,
    slice_features_for_target,
)
from volve.metrics import _preds_to_df, mean_well_metrics
from volve.models import (
    PooledQuantileHistGBR,
    QuantileMultiWellGRU,
    QuantileMultiWellTCN,
    SingleTargetQuantileGRU,
    SingleTargetQuantileTCN,
    predict_torch_model,
    train_torch_model,
)
from volve.physics import CRMPModel, KovalFractionalFlowModel


def _build_cv_folds(dataset: HorizonDataset, cfg: PipelineConfig) -> List[Dict[str, Any]]:
    meta = dataset.meta
    td = meta["target_date"]
    folds = []
    for fi, vs_str in enumerate(cfg.splits.cv_val_starts, start=1):
        vs = pd.Timestamp(vs_str)
        ve = vs + pd.DateOffset(months=cfg.splits.val_window_months)
        # Inner early-stopping split inside pre-val training history
        es_days = 45 if fi == 1 else 60
        es_start = vs - pd.Timedelta(days=es_days)

        outer_tr = (td < vs).to_numpy()
        inner_tr = (td < es_start).to_numpy()
        inner_es = ((td >= es_start) & (td < vs)).to_numpy()
        val_m = ((td >= vs) & (td < ve)).to_numpy()

        assert meta.loc[outer_tr, "target_date"].max() < vs
        assert meta.loc[val_m, "target_date"].max() < pd.Timestamp(cfg.splits.test_cutoff)

        folds.append(
            {
                "fold": fi,
                "val_start": vs_str,
                "val_end": ve.strftime("%Y-%m-%d"),
                "es_start": es_start.strftime("%Y-%m-%d"),
                "outer_tr": outer_tr,
                "inner_tr": inner_tr,
                "inner_es": inner_es,
                "val_m": val_m,
            }
        )
    return folds


def _make_fold_count_summary(dataset: HorizonDataset, folds: List[Dict[str, Any]]) -> Tuple[pd.DataFrame, str]:
    rows = []
    compact_parts = []
    wells = sorted(dataset.meta["well"].unique().tolist())
    for f in folds:
        tr_cnt = dataset.meta.loc[f["outer_tr"], "well"].value_counts().to_dict()
        va_cnt = dataset.meta.loc[f["val_m"], "well"].value_counts().to_dict()
        part_wells = []
        for w in wells:
            tc = int(tr_cnt.get(w, 0))
            vc = int(va_cnt.get(w, 0))
            rows.append(
                {
                    "fold": f["fold"],
                    "val_start": f["val_start"],
                    "val_end": f["val_end"],
                    "well": w,
                    "train_rows": tc,
                    "val_rows": vc,
                }
            )
            short_w = w.replace("15/9-", "")
            part_wells.append(f"{short_w}:{tc}/{vc}")
        compact_parts.append(f"F{f['fold']}[{','.join(part_wells)}]")
    return pd.DataFrame(rows), " | ".join(compact_parts)


def _eval_oof_bundle(
    oof_dfs: List[pd.DataFrame],
    experiment: str,
    variant: str,
    fold_counts_str: str,
    fold_well_cols: Dict[str, int],
) -> Dict[str, Any]:
    full = pd.concat(oof_dfs, ignore_index=True)
    m_all = mean_well_metrics(full, "All")
    m_con = mean_well_metrics(full, "Continuous")
    m_cyc = mean_well_metrics(full, "Cyclic")
    f1c = full[full["well"] == "15/9-F-1 C"]
    f15d = full[full["well"] == "15/9-F-15 D"]
    f1c_err = (
        mean_absolute_error(f1c["oil_actual"], f1c["oil_P50_mid"]) / max(float(f1c["oil_actual"].mean()), 1e-6) * 100.0
        if len(f1c) > 0
        else np.nan
    )
    f15d_err = (
        mean_absolute_error(f15d["oil_actual"], f15d["oil_P50_mid"]) / max(float(f15d["oil_actual"].mean()), 1e-6) * 100.0
        if len(f15d) > 0
        else np.nan
    )
    row: Dict[str, Any] = {
        "experiment": experiment,
        "variant": variant,
        "oof_rows": int(len(full)),
        "oil_naive_all_pct": m_all["oil_naive_pct"],
        "oil_all_pct": m_all["oil_p50_pct"],
        "oil_cont_pct": m_con["oil_p50_pct"],
        "oil_cyclic_pct": m_cyc["oil_p50_pct"],
        "oil_f1c_pct": float(f1c_err),
        "oil_f15d_pct": float(f15d_err),
        "wc_naive_all_pts": m_all["wc_naive_pts"],
        "wc_all_pts": m_all["wc_p50_pts"],
        "oil_cov_pct": m_all["oil_cov_raw"],
        "wc_cov_pct": m_all["wc_cov_raw"],
        "oil_winkler": m_all["oil_winkler_raw"],
        "wc_winkler": m_all["wc_winkler_raw"],
        "cv_note": (
            "0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct)"
            if np.isnan(m_cyc["oil_p50_pct"])
            else ""
        ),
        "fold_well_counts_tr_va": fold_counts_str,
    }
    row.update(fold_well_cols)
    return row


def _run_cv_model_family(
    dataset: HorizonDataset,
    folds: List[Dict[str, Any]],
    cfg: PipelineConfig,
    device: torch.device,
    target_mode: str,
    model_type: str,
    seeds: Sequence[int] = (42, 43, 44),
    wc_target_mode: str = "anchor_delta",
    wc_residual_bound: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Train & return per-fold OOF raw quantile predictions (N_val, 2, 3) for a model family."""
    Y_all = make_targets(
        dataset.meta,
        target_mode=target_mode,
        wc_target_mode=wc_target_mode,
        wc_residual_bound=wc_residual_bound,
    )
    results = []
    for f in folds:
        scaler = PreCutoffScaler().fit(
            dataset,
            fit_mask=f["inner_tr"] if model_type != "gbr" else f["outer_tr"],
            regime_mask=f["outer_tr"],
            cutoff_date=f["val_start"],
            shutin_threshold=cfg.features.regime_shutin_threshold,
        )
        X_seq, static_all, w_all, regimes = scaler.transform(dataset)
        meta_va = dataset.meta.loc[f["val_m"]].reset_index(drop=True)
        reg_va = regimes.loc[f["val_m"]].reset_index(drop=True)

        if model_type == "gbr":
            gbr = PooledQuantileHistGBR(quantiles=cfg.model.quantiles, random_state=42)
            gbr.fit(dataset.X_tab.loc[f["outer_tr"]], Y_all[f["outer_tr"]], sample_weight=w_all[f["outer_tr"]])
            pred_q = gbr.predict(dataset.X_tab.loc[f["val_m"]])
        elif model_type in {"gru", "tcn"}:
            seed_preds = []
            for sd in seeds:
                seed_everything(sd, deterministic=(model_type != "tcn"))
                if model_type == "gru":
                    m: nn.Module = QuantileMultiWellGRU(
                        X_seq.shape[2],
                        static_all.shape[1],
                        hidden=cfg.model.hidden_size,
                        num_layers=cfg.model.num_layers,
                        n_q=len(cfg.model.quantiles),
                        gru_dropout=cfg.model.gru_dropout,
                        head_dropout=cfg.model.head_dropout,
                    )
                else:
                    m = QuantileMultiWellTCN(
                        X_seq.shape[2],
                        static_all.shape[1],
                        hidden=48,
                        dilations=(1, 2, 4),
                        n_q=len(cfg.model.quantiles),
                        dropout=0.2,
                        head_dropout=0.15,
                    )
                m, _ = train_torch_model(
                    m,
                    X_seq[f["inner_tr"]],
                    static_all[f["inner_tr"]],
                    Y_all[f["inner_tr"]],
                    w_all[f["inner_tr"]],
                    X_seq[f["inner_es"]],
                    static_all[f["inner_es"]],
                    Y_all[f["inner_es"]],
                    cfg.model,
                    device=device,
                    is_quantile=True,
                    seed=sd,
                    max_epochs=45,
                    early_stop_patience=10,
                    lr_patience=4,
                )
                p_va, _ = predict_torch_model(m, X_seq[f["val_m"]], static_all[f["val_m"]], device)
                seed_preds.append(p_va)
            pred_q = np.sort(np.mean(seed_preds, axis=0), axis=-1)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        results.append(
            {
                "fold": f["fold"],
                "val_start": f["val_start"],
                "val_end": f["val_end"],
                "meta_va": meta_va,
                "reg_va": reg_va,
                "pred_q_raw": pred_q,
                "df": _preds_to_df(
                    meta_va,
                    reg_va,
                    pred_q,
                    target_mode=target_mode,
                    wc_target_mode=wc_target_mode,
                    wc_residual_bound=wc_residual_bound,
                ),
            }
        )
    return results


def _fold_well_columns(fold_summary_df: pd.DataFrame) -> Dict[str, int]:
    """Flatten key well train/val counts (all wells) for explicit CSV inspection."""
    cols: Dict[str, int] = {}
    for row in fold_summary_df.itertuples(index=False):
        tag = row.well.replace("15/9-", "").replace(" ", "")
        cols[f"F{row.fold}_{tag}_tr"] = int(row.train_rows)
        cols[f"F{row.fold}_{tag}_va"] = int(row.val_rows)
    return cols


def _run_cv_neural_variant(
    dataset: HorizonDataset,
    folds: List[Dict[str, Any]],
    cfg: PipelineConfig,
    device: torch.device,
    target_mode: str,
    model_type: str,
    seeds: Sequence[int] = (42, 43, 44),
    decoupled_targets: bool = False,
    pruning_preset: str = "none",
    monotonic_quantiles: bool = False,
    oil_pruning_preset: Optional[str] = None,
    wc_pruning_preset: Optional[str] = None,
    oil_monotonic_quantiles: Optional[bool] = None,
    wc_monotonic_quantiles: Optional[bool] = None,
    wc_physics_reg_weight: float = 0.0,
    fold_datasets: Optional[List[HorizonDataset]] = None,
    max_epochs: int = 45,
    early_stop_patience: int = 10,
    lr_patience: int = 4,
    wc_target_mode: str = "anchor_delta",
    wc_residual_bound: Optional[float] = None,
    custom_pruning_spec: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Run CV for joint, decoupled, or asymmetric physics-regularized GRU, TCN, or GBR families."""
    oil_pr = oil_pruning_preset or pruning_preset
    wc_pr = wc_pruning_preset or pruning_preset
    oil_mono = monotonic_quantiles if oil_monotonic_quantiles is None else bool(oil_monotonic_quantiles)
    wc_mono = monotonic_quantiles if wc_monotonic_quantiles is None else bool(wc_monotonic_quantiles)
    mono_map = {"oil": oil_mono, "wc": wc_mono}

    results = []
    for f in folds:
        ds_f = fold_datasets[int(f["fold"]) - 1] if fold_datasets is not None else dataset
        Y_all = make_targets(
            ds_f.meta,
            target_mode=target_mode,
            wc_target_mode=wc_target_mode,
            wc_residual_bound=wc_residual_bound,
        )
        scaler = PreCutoffScaler().fit(
            ds_f,
            fit_mask=f["inner_tr"] if model_type != "gbr" else f["outer_tr"],
            regime_mask=f["outer_tr"],
            cutoff_date=f["val_start"],
            shutin_threshold=cfg.features.regime_shutin_threshold,
        )
        X_seq, static_all, w_all, regimes = scaler.transform(ds_f)
        meta_va = ds_f.meta.loc[f["val_m"]].reset_index(drop=True)
        reg_va = regimes.loc[f["val_m"]].reset_index(drop=True)
        slices = build_target_feature_slices(
            ds_f.seq_feature_names,
            ds_f.static_feature_names,
            n_wells_oh=len(scaler.well_names),
            tab_cols=list(ds_f.X_tab.columns),
            pruning_preset=pruning_preset if decoupled_targets else "none",
            oil_pruning_preset=oil_pr if decoupled_targets else "none",
            wc_pruning_preset=wc_pr if decoupled_targets else "none",
            custom_pruning_spec=custom_pruning_spec if decoupled_targets else None,
        )

        if model_type == "gbr":
            gbr = PooledQuantileHistGBR(quantiles=cfg.model.quantiles, random_state=42)
            gbr.fit(
                ds_f.X_tab.loc[f["outer_tr"]],
                Y_all[f["outer_tr"]],
                sample_weight=w_all[f["outer_tr"]],
                oil_feature_cols=slices["oil"].tab_cols if decoupled_targets else None,
                wc_feature_cols=slices["wc"].tab_cols if decoupled_targets else None,
            )
            pred_q = gbr.predict(ds_f.X_tab.loc[f["val_m"]])
        elif model_type in {"gru", "tcn"} and not decoupled_targets:
            seed_preds = []
            for sd in seeds:
                seed_everything(sd, deterministic=(model_type != "tcn"))
                if model_type == "gru":
                    m: nn.Module = QuantileMultiWellGRU(
                        X_seq.shape[2],
                        static_all.shape[1],
                        hidden=cfg.model.hidden_size,
                        num_layers=cfg.model.num_layers,
                        n_q=len(cfg.model.quantiles),
                        gru_dropout=cfg.model.gru_dropout,
                        head_dropout=cfg.model.head_dropout,
                        wc_residual_bound=wc_residual_bound,
                    )
                else:
                    m = QuantileMultiWellTCN(
                        X_seq.shape[2],
                        static_all.shape[1],
                        hidden=48,
                        dilations=(1, 2, 4),
                        n_q=len(cfg.model.quantiles),
                        dropout=0.2,
                        head_dropout=0.15,
                        wc_residual_bound=wc_residual_bound,
                    )
                m, _ = train_torch_model(
                    m,
                    X_seq[f["inner_tr"]],
                    static_all[f["inner_tr"]],
                    Y_all[f["inner_tr"]],
                    w_all[f["inner_tr"]],
                    X_seq[f["inner_es"]],
                    static_all[f["inner_es"]],
                    Y_all[f["inner_es"]],
                    cfg.model,
                    device=device,
                    is_quantile=True,
                    seed=sd,
                    max_epochs=max_epochs,
                    early_stop_patience=early_stop_patience,
                    lr_patience=lr_patience,
                    wc_physics_reg_weight=wc_physics_reg_weight,
                    wc_physics_drop_tol=cfg.model.wc_physics_drop_tol,
                    target_kind="joint",
                )
                p_va, _ = predict_torch_model(m, X_seq[f["val_m"]], static_all[f["val_m"]], device)
                seed_preds.append(p_va)
            pred_q = np.sort(np.mean(seed_preds, axis=0), axis=-1)
        elif model_type in {"gru", "tcn"} and decoupled_targets:
            target_preds = []
            for t_name, t_col in (("oil", 0), ("wc", 1)):
                t_mono = mono_map[t_name]
                xs_t, st_t, _ = slice_features_for_target(X_seq, static_all, ds_f.X_tab, slices[t_name])
                seed_preds = []
                for sd in seeds:
                    sd_eff = sd + (1000 if t_name == "wc" else 0)
                    t_bound = wc_residual_bound if t_name == "wc" else None
                    seed_everything(sd_eff, deterministic=(model_type != "tcn"))
                    if model_type == "gru":
                        m = SingleTargetQuantileGRU(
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
                        m = SingleTargetQuantileTCN(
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
                    m, _ = train_torch_model(
                        m,
                        xs_t[f["inner_tr"]],
                        st_t[f["inner_tr"]],
                        Y_all[f["inner_tr"], t_col],
                        w_all[f["inner_tr"]],
                        xs_t[f["inner_es"]],
                        st_t[f["inner_es"]],
                        Y_all[f["inner_es"], t_col],
                        cfg.model,
                        device=device,
                        is_quantile=True,
                        seed=sd_eff,
                        max_epochs=max_epochs,
                        early_stop_patience=early_stop_patience,
                        lr_patience=lr_patience,
                        wc_physics_reg_weight=wc_physics_reg_weight if t_name == "wc" else 0.0,
                        wc_physics_drop_tol=cfg.model.wc_physics_drop_tol,
                        target_kind=t_name,
                    )
                    p_va, _ = predict_torch_model(m, xs_t[f["val_m"]], st_t[f["val_m"]], device)
                    seed_preds.append(p_va)
                p_mean = np.mean(seed_preds, axis=0)
                if not t_mono:
                    p_mean = np.sort(p_mean, axis=-1)
                target_preds.append(p_mean)
            pred_q = np.stack(target_preds, axis=1).astype(np.float32)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        results.append(
            {
                "fold": f["fold"],
                "val_start": f["val_start"],
                "val_end": f["val_end"],
                "meta_va": meta_va,
                "reg_va": reg_va,
                "pred_q_raw": pred_q,
                "df": _preds_to_df(
                    meta_va,
                    reg_va,
                    pred_q,
                    target_mode=target_mode,
                    wc_target_mode=wc_target_mode,
                    wc_residual_bound=wc_residual_bound,
                ),
            }
        )
    return results


def _fit_per_fold_physics_models(
    prod_all: pd.DataFrame,
    inj_df: pd.DataFrame,
    folds: List[Dict[str, Any]],
    refine_tau: bool = False,
    throughput_mode: str = "produced_liquid",
    k_ridge: float = 0.0,
) -> List[Tuple[CRMPModel, KovalFractionalFlowModel]]:
    """Strictly re-fit CRMP + Koval models inside each CV fold on `< fold_val_start`."""
    fold_models: List[Tuple[CRMPModel, KovalFractionalFlowModel]] = []
    for f in folds:
        vs = str(f["val_start"])
        crmp_f = CRMPModel(refine_tau=refine_tau).fit(prod_all, inj_df, fit_cutoff=vs)
        koval_f = KovalFractionalFlowModel(
            throughput_mode=throughput_mode,
            k_ridge=k_ridge,
        ).fit(prod_all, crmp_f, inj_df, fit_cutoff=vs)
        assert pd.Timestamp(crmp_f.fit_cutoff) <= pd.Timestamp(vs)
        assert pd.Timestamp(koval_f.fit_cutoff) <= pd.Timestamp(vs)
        fold_models.append((crmp_f, koval_f))
    return fold_models


def build_pre_cutoff_uptime_history_df(
    uptime_meta: pd.DataFrame,
    cutoff_date: str,
    selected_uptime_mode: str = "naive_trailing_60d",
) -> pd.DataFrame:
    """Build full strictly pre-cutoff (< cutoff_date) calendar uptime history (2008..cutoff)."""
    cutoff_ts = pd.Timestamp(cutoff_date)
    um = uptime_meta.copy()
    um["target_date"] = pd.to_datetime(um["target_date"])
    um = um.loc[um["target_date"] < cutoff_ts].copy()
    if len(um) == 0:
        return pd.DataFrame()
    u_col = "trailing_uptime_30d" if selected_uptime_mode == "naive_trailing_30d" else "trailing_uptime_60d"
    if u_col in um.columns:
        um["selected_uptime_hat"] = np.clip(um[u_col].to_numpy(dtype=np.float64), 0.0, 1.0)
    else:
        um["selected_uptime_hat"] = np.clip(um["uptime_frac"].to_numpy(dtype=np.float64), 0.0, 1.0)
    um = um.sort_values(["well", "target_date"]).reset_index(drop=True)
    assert um["target_date"].max() < cutoff_ts, "Post-cutoff leakage in build_pre_cutoff_uptime_history_df!"
    return um


def build_pre_cutoff_calendar_oof_df(
    uptime_meta: pd.DataFrame,
    oof_rate_df: pd.DataFrame,
    cutoff_date: str,
    selected_uptime_mode: str = "naive_trailing_60d",
) -> pd.DataFrame:
    """Build strictly pre-cutoff (< cutoff_date) calendar-day OOF frame for coupled calendar MC."""
    cutoff_ts = pd.Timestamp(cutoff_date)
    um = uptime_meta.copy()
    um["target_date"] = pd.to_datetime(um["target_date"])
    um = um.loc[um["target_date"] < cutoff_ts].copy()

    rt = oof_rate_df.copy()
    rt["target_date"] = pd.to_datetime(rt["target_date"])
    rt = rt.loc[rt["target_date"] < cutoff_ts].copy()
    if len(um) == 0:
        return pd.DataFrame()

    # Keep only calendar rows within pre-cutoff OOF date span when available
    if len(rt) > 0:
        rt_min = rt["target_date"].min()
        um_sub = um.loc[um["target_date"] >= rt_min].copy()
        if len(um_sub) >= 40:
            um = um_sub

    u_col = "trailing_uptime_30d" if selected_uptime_mode == "naive_trailing_30d" else "trailing_uptime_60d"
    if u_col in um.columns:
        um["selected_uptime_hat"] = np.clip(um[u_col].to_numpy(dtype=np.float64), 0.0, 1.0)
    else:
        um["selected_uptime_hat"] = np.clip(um["uptime_frac"].to_numpy(dtype=np.float64), 0.0, 1.0)

    keep_rt = ["well", "target_date"]
    rename_rt: Dict[str, str] = {}
    for src, dst in (
        ("oil_P50_mid", "stage2_oil_24h_hat"),
        ("oil_P90_cal", "stage2_oil_P90_cal"),
        ("oil_P10_cal", "stage2_oil_P10_cal"),
        ("oil_P90_low", "stage2_oil_P90_low"),
        ("oil_P10_high", "stage2_oil_P10_high"),
        ("regime", "regime"),
    ):
        if src in rt.columns:
            keep_rt.append(src)
            if src != dst:
                rename_rt[src] = dst

    merged = um.merge(rt[keep_rt].rename(columns=rename_rt), on=["well", "target_date"], how="left")
    merged = merged.sort_values(["well", "target_date"]).reset_index(drop=True)
    # Causal forward-fill on shut-in days, falling back to causal anchor_oil_ff
    for col in ("stage2_oil_24h_hat", "stage2_oil_P90_cal", "stage2_oil_P10_cal", "stage2_oil_P90_low", "stage2_oil_P10_high"):
        if col in merged.columns:
            merged[col] = merged.groupby("well")[col].ffill()
    if "stage2_oil_24h_hat" not in merged.columns:
        merged["stage2_oil_24h_hat"] = np.clip(merged["anchor_oil_ff"].to_numpy(dtype=np.float64), 1.0, None)
    else:
        merged["stage2_oil_24h_hat"] = merged["stage2_oil_24h_hat"].fillna(merged["anchor_oil_ff"]).clip(lower=1.0)
    if "regime" not in merged.columns:
        merged["regime"] = "Continuous"
    else:
        merged["regime"] = merged["regime"].fillna("Continuous")
    assert merged["target_date"].max() < cutoff_ts, "Post-cutoff leakage in build_pre_cutoff_calendar_oof_df!"
    return merged
