"""Multi-horizon benchmark, multi-origin backtest, and summary report generation."""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch.nn as nn
from sklearn.metrics import mean_absolute_error

from volve.config import PipelineConfig, resolve_device, resolve_horizon_config
from volve.features import (
    PreCutoffScaler,
    build_horizon_dataset,
    build_target_feature_slices,
    invert_predictions,
    make_targets,
    slice_features_for_target,
)
from volve.metrics import (
    _hash_pruning_spec,
    atomic_save_csv,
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
    new_h = set(pd.to_numeric(new_df["Horizon (days)"], errors="coerce").dropna().astype(int).tolist())
    kept = existing_df[
        ~pd.to_numeric(existing_df["Horizon (days)"], errors="coerce").isin(new_h)
    ].copy()
    if len(kept) > 0:
        if "Config" not in kept.columns:
            kept.insert(
                list(kept.columns).index("Scope") + 1 if "Scope" in kept.columns else len(kept.columns),
                "Config",
                [resolve_horizon_config(cfg, int(h))["config_label"] for h in kept["Horizon (days)"]],
            )
        else:
            kept["Config"] = [
                resolve_horizon_config(cfg, int(h))["config_label"] if pd.isna(c) else str(c)
                for h, c in zip(kept["Horizon (days)"], kept["Config"])
            ]
        if "Feature_Set" not in kept.columns:
            kept.insert(
                list(kept.columns).index("Config") + 1,
                "Feature_Set",
                [resolve_horizon_config(cfg, int(h))["feature_set"] for h in kept["Horizon (days)"]],
            )
        else:
            kept["Feature_Set"] = [
                resolve_horizon_config(cfg, int(h))["feature_set"] if pd.isna(f) else str(f)
                for h, f in zip(kept["Horizon (days)"], kept["Feature_Set"])
            ]

    merged = pd.concat([kept, new_df.copy()], ignore_index=True)
    scope_order = {"Continuous": 0, "All 5 wells": 1}
    merged["_h_sort"] = pd.to_numeric(merged["Horizon (days)"], errors="coerce").fillna(9999).astype(int)
    merged["_s_sort"] = merged["Scope"].astype(str).map(scope_order).fillna(99).astype(int)
    merged = merged.sort_values(["_h_sort", "_s_sort"]).drop(columns=["_h_sort", "_s_sort"]).reset_index(drop=True)
    return merged

def run_horizon_benchmark(
    prod_all: pd.DataFrame,
    field_wi_df: pd.DataFrame,
    cfg: PipelineConfig,
    well_regime_ref: Dict[str, str],
    resume: bool = False,
    sync_dir: Optional[Path] = None,
    inj_df: Optional[pd.DataFrame] = None,
    horizons_override: Optional[Sequence[int]] = None,
) -> pd.DataFrame:
    """Multi-horizon forecast decay benchmark with pre-cutoff horizon routing."""
    device = resolve_device(cfg.model.device)
    horizons_to_run = (
        tuple(int(h) for h in horizons_override)
        if horizons_override is not None
        else tuple(int(h) for h in cfg.model.horizons)
    )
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

    rows: List[Dict[str, Any]] = []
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
        mono_map = {"oil": oil_mono, "wc": wc_mono}

        sig_base_h = (
            f"tm={cfg.features.target_mode}|wctm={wc_tm}|fs={h_fs}|dec={decoupled}|"
            f"opr={oil_pr}|wpr={wc_pr}|omono={oil_mono}|wmono={wc_mono}|wreg={wc_reg}|"
            f"rtau={refine_tau_h}|ktm={throughput_mode_h}|kridge={k_ridge_h}|prspec={prspec_hash_h}|"
            f"seeds={cfg.model.horizon_seeds}|ep={cfg.model.horizon_max_epochs}|"
            f"w=({cfg.model.blend_gru_weight},{cfg.model.blend_tcn_weight},{cfg.model.blend_gbr_weight})"
        )
        sig_h = hashlib.sha256(f"{sig_base_h}|H={H}".encode("utf-8")).hexdigest()[:12]
        ckpt_path = cfg.paths.models_dir / f"horizon_ckpt_H{H}_{sig_h}.csv"
        print(
            f"  [Horizons] H={H}d -> config={h_label} | fs={h_fs} | decoupled={decoupled} | "
            f"oil={oil_pr}/mono={oil_mono} | wc={wc_pr}/mono={wc_mono}",
            flush=True,
        )
        if resume:
            hydrate_artifact(ckpt_path, cfg.paths.models_dir, sync_dir)
            if ckpt_path.exists():
                cached_df = pd.read_csv(ckpt_path)
                if "Config" not in cached_df.columns:
                    cached_df.insert(
                        list(cached_df.columns).index("Scope") + 1 if "Scope" in cached_df.columns else len(cached_df.columns),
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

        scaler_h = PreCutoffScaler().fit(
            ds_h,
            fit_mask=tr_m,
            regime_mask=tr_g,
            cutoff_date=cfg.splits.test_cutoff,
            shutin_threshold=cfg.features.regime_shutin_threshold,
        )
        xs_h, st_h, wt_h, _ = scaler_h.transform(ds_h)
        Y_h = make_targets(ds_h.meta, target_mode=cfg.features.target_mode, wc_target_mode=wc_tm)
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

        # GRU ensemble (joint or asymmetric decoupled)
        if decoupled:
            tgt_preds = []
            for t_name, t_col in (("oil", 0), ("wc", 1)):
                t_mono = mono_map[t_name]
                xs_t, st_t, _ = slice_features_for_target(xs_h, st_h, ds_h.X_tab, slices_h[t_name])
                s_preds = []
                for sd in cfg.model.horizon_seeds:
                    mh: nn.Module = SingleTargetQuantileGRU(
                        xs_t.shape[2],
                        st_t.shape[1],
                        hidden=cfg.model.hidden_size,
                        num_layers=cfg.model.num_layers,
                        n_q=len(cfg.model.quantiles),
                        gru_dropout=cfg.model.gru_dropout,
                        head_dropout=cfg.model.head_dropout,
                        monotonic_quantiles=t_mono,
                    )
                    mh, _ = train_torch_model(
                        mh,
                        xs_t[tr_m], st_t[tr_m], Y_h[tr_m, t_col], wt_h[tr_m],
                        xs_t[va_m], st_t[va_m], Y_h[va_m, t_col],
                        cfg.model, device=device, is_quantile=True,
                        seed=sd + (1000 if t_name == "wc" else 0),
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
                mh = QuantileMultiWellGRU(
                    xs_h.shape[2],
                    st_h.shape[1],
                    hidden=cfg.model.hidden_size,
                    num_layers=cfg.model.num_layers,
                    n_q=len(cfg.model.quantiles),
                    gru_dropout=cfg.model.gru_dropout,
                    head_dropout=cfg.model.head_dropout,
                )
                mh, _ = train_torch_model(
                    mh,
                    xs_h[tr_m], st_h[tr_m], Y_h[tr_m], wt_h[tr_m],
                    xs_h[va_m], st_h[va_m], Y_h[va_m],
                    cfg.model, device=device, is_quantile=True, seed=sd,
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

        oil_gbr, wc_gbr = invert_predictions(gbr_pred_q, m_te_h, target_mode=cfg.features.target_mode, wc_target_mode=wc_tm)
        oil_gru, wc_gru = invert_predictions(gru_pred_q, m_te_h, target_mode=cfg.features.target_mode, wc_target_mode=wc_tm)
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
                    xs_t, st_t, _ = slice_features_for_target(xs_h, st_h, ds_h.X_tab, slices_h[t_name])
                    ts_preds = []
                    for sd in cfg.model.horizon_seeds:
                        mt: nn.Module = SingleTargetQuantileTCN(
                            xs_t.shape[2], st_t.shape[1], hidden=48, dilations=(1, 2, 4),
                            n_q=len(cfg.model.quantiles), dropout=0.2, head_dropout=0.15,
                            monotonic_quantiles=t_mono,
                        )
                        mt, _ = train_torch_model(
                            mt,
                            xs_t[tr_m], st_t[tr_m], Y_h[tr_m, t_col], wt_h[tr_m],
                            xs_t[va_m], st_t[va_m], Y_h[va_m, t_col],
                            cfg.model, device=device, is_quantile=True,
                            seed=sd + (1000 if t_name == "wc" else 0),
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
                    mt = QuantileMultiWellTCN(
                        xs_h.shape[2], st_h.shape[1], hidden=48, dilations=(1, 2, 4),
                        n_q=len(cfg.model.quantiles), dropout=0.2, head_dropout=0.15,
                    )
                    mt, _ = train_torch_model(
                        mt,
                        xs_h[tr_m], st_h[tr_m], Y_h[tr_m], wt_h[tr_m],
                        xs_h[va_m], st_h[va_m], Y_h[va_m],
                        cfg.model, device=device, is_quantile=True, seed=sd,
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
            bl_q = blend_quantile_predictions([gru_pred_q, tcn_pred_q, gbr_pred_q], [blend_wg, blend_wt, blend_wb])
            oil_bl, wc_bl = invert_predictions(bl_q, m_te_h, target_mode=cfg.features.target_mode, wc_target_mode=wc_tm)
            m_te_h["oil_blend"] = oil_bl[:, 1]
            m_te_h["wc_blend"] = wc_bl[:, 1]
            has_blend = True
        elif 0.0 < blend_wg < 1.0:
            bl_q = blend_quantile_predictions([gru_pred_q, gbr_pred_q], [blend_wg, 1.0 - blend_wg])
            oil_bl, wc_bl = invert_predictions(bl_q, m_te_h, target_mode=cfg.features.target_mode, wc_target_mode=wc_tm)
            m_te_h["oil_blend"] = oil_bl[:, 1]
            m_te_h["wc_blend"] = wc_bl[:, 1]
            has_blend = True
        else:
            has_blend = False

        h_rows = []
        for scope_name, sub_df in [
            ("Continuous", m_te_h[m_te_h["regime"] == "Continuous"]),
            ("All 5 wells", m_te_h),
        ]:
            o_nai, o_gbr, o_gru, o_bl, o_ph = [], [], [], [], []
            w_nai, w_gbr, w_gru, w_bl, w_ph = [], [], [], [], []
            for _, gw in sub_df.groupby("well"):
                ao = max(float(gw["oil_actual"].mean()), 1e-6)
                o_nai.append(mean_absolute_error(gw["oil_actual"], gw["anchor_oil"]) / ao * 100.0)
                o_gbr.append(mean_absolute_error(gw["oil_actual"], gw["oil_gbr"]) / ao * 100.0)
                o_gru.append(mean_absolute_error(gw["oil_actual"], gw["oil_gru"]) / ao * 100.0)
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
            row: Dict[str, Any] = {
                "Horizon (days)": H,
                "Scope": scope_name,
                "Config": h_label,
                "Feature_Set": h_fs,
                "Test Rows": int(len(sub_df)),
                "Oil Naive (%)": on_m,
                "Oil Q-HistGBR (%)": og_m,
                "Oil Q-GRU (%)": or_m,
                "GRU vs Naive (%)": (1.0 - or_m / on_m) * 100.0 if on_m > 1e-12 else np.nan,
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

        if resume or sync_dir is not None:
            atomic_save_csv(pd.DataFrame(h_rows), ckpt_path)
            sync_artifact(ckpt_path, cfg.paths.models_dir, sync_dir)
        rows.extend(h_rows)
        print(f"Completed Horizon H={H}d ({int(te_m.sum())} blind test rows, {len(ds_h.well_names)} wells)", flush=True)

    return pd.DataFrame(rows)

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
    lines: List[str] = [
        f"# Summary Report — volve-forecast {ver_label}",
        "",
        f"**Test Cutoff:** `{cfg.splits.test_cutoff}` | **Tables Dir:** `{tables_display}`",
        "",
    ]
    sel_path = tables / "selected_config.json"
    if sel_path.exists():
        with open(sel_path, "r", encoding="utf-8") as fh:
            sel = json.load(fh)
        lines.extend([
            "## 1. Selected Configuration (Strictly Pre-Cutoff CV)",
            "",
            "```json",
            json.dumps(sel, indent=2),
            "```",
            "",
        ])

    sec_num = 2

    def _append_csv(title: str, fname: str, max_rows: int = 30) -> None:
        nonlocal sec_num
        p = tables / fname
        if not p.exists():
            return
        df = pd.read_csv(p).head(max_rows)
        lines.extend([f"## {sec_num}. {title}", "", f"Source: `{fname}`", "", "```text", df.to_string(index=False), "```", ""])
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

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
