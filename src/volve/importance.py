"""Grouped permutation importance for blends, GRU ensembles, and pre-cutoff CV pruning."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error

from volve.config import PipelineConfig, get_feature_groups
from volve.features import (
    HorizonDataset,
    PreCutoffScaler,
    build_target_feature_slices,
    invert_predictions,
    make_targets,
    slice_features_for_target,
)
from volve.metrics import predict_bundle_quantiles
from volve.models import (
    PooledQuantileHistGBR,
    blend_quantile_predictions,
    predict_torch_model,
)


def run_blend_permutation_importance(
    gru_models: Sequence[nn.Module],
    tcn_models: Sequence[nn.Module],
    gbr_model: PooledQuantileHistGBR,
    blend_weights: tuple[float, float, float],
    dataset: HorizonDataset,
    scaler: PreCutoffScaler,
    te_mask: np.ndarray,
    target_mode: str,
    device: torch.device,
    n_repeats: int = 5,
    seed: int = 42,
    decoupled_targets: bool = False,
    pruning_preset: str = "none",
    oil_pruning_preset: str | None = None,
    wc_pruning_preset: str | None = None,
    gru_oil_models: Sequence[nn.Module] | None = None,
    gru_wc_models: Sequence[nn.Module] | None = None,
    tcn_oil_models: Sequence[nn.Module] | None = None,
    tcn_wc_models: Sequence[nn.Module] | None = None,
    custom_pruning_spec: dict[str, Any] | None = None,
    wc_target_mode: str = "anchor_delta",
    wc_residual_bound: float | None = None,
) -> pd.DataFrame:
    """Within-well grouped permutation importance on the full CV-selected blend."""
    wg, wt, wb = blend_weights
    X_seq_all, static_all, _, _ = scaler.transform(dataset)
    meta_te = dataset.meta.loc[te_mask].copy().reset_index(drop=True)
    X_seq_te = X_seq_all[te_mask].copy()
    static_te = static_all[te_mask].copy()
    X_tab_te = dataset.X_tab.loc[te_mask].copy().reset_index(drop=True)
    wells_te = meta_te["well"].to_numpy()
    well_indices = {w: np.where(wells_te == w)[0] for w in meta_te["well"].unique()}

    feature_groups = get_feature_groups(
        dataset.seq_feature_names,
        dataset.static_feature_names,
        n_wells_oh=len(scaler.well_names),
        tab_names=list(X_tab_te.columns),
    )

    bundle = {
        "gru_models": gru_models,
        "tcn_models": tcn_models,
        "gru_oil_models": gru_oil_models or [],
        "gru_wc_models": gru_wc_models or [],
        "tcn_oil_models": tcn_oil_models or [],
        "tcn_wc_models": tcn_wc_models or [],
        "gbr_model": gbr_model,
    }

    def _eval_blend(xs: np.ndarray, st: np.ndarray, xt: pd.DataFrame) -> tuple[float, float]:
        if decoupled_targets:
            blended, _, _, _ = predict_bundle_quantiles(
                bundle,
                xs,
                st,
                xt,
                dataset.seq_feature_names,
                dataset.static_feature_names,
                len(scaler.well_names),
                blend_weights,
                device,
                decoupled_targets=True,
                pruning_preset=pruning_preset,
                oil_pruning_preset=oil_pruning_preset,
                wc_pruning_preset=wc_pruning_preset,
                custom_pruning_spec=custom_pruning_spec,
            )
        else:
            preds_list: list[np.ndarray] = []
            weights_use: list[float] = []
            if wg > 0.0 and gru_models:
                gru_ens = np.sort(
                    np.mean([predict_torch_model(m, xs, st, device)[0] for m in gru_models], axis=0), axis=-1
                )
                preds_list.append(gru_ens)
                weights_use.append(wg)
            if wt > 0.0 and tcn_models:
                tcn_ens = np.sort(
                    np.mean([predict_torch_model(m, xs, st, device)[0] for m in tcn_models], axis=0), axis=-1
                )
                preds_list.append(tcn_ens)
                weights_use.append(wt)
            if wb > 0.0 and gbr_model is not None:
                preds_list.append(gbr_model.predict(xt))
                weights_use.append(wb)
            blended = blend_quantile_predictions(preds_list, weights_use)
        oil_q, wc_q = invert_predictions(
            blended,
            meta_te,
            target_mode=target_mode,
            wc_target_mode=wc_target_mode,
            wc_residual_bound=wc_residual_bound,
        )
        p_oil = oil_q[:, 1]
        p_wc = wc_q[:, 1]
        o_errs, w_errs = [], []
        for _, idx_w in well_indices.items():
            yo = meta_te["oil_actual"].to_numpy()[idx_w]
            yw = meta_te["wc_actual"].to_numpy()[idx_w]
            o_errs.append(mean_absolute_error(yo, p_oil[idx_w]) / max(float(yo.mean()), 1e-6) * 100.0)
            w_errs.append(mean_absolute_error(yw, p_wc[idx_w]) * 100.0)
        return (
            float(np.mean(o_errs)) if o_errs else np.nan,
            float(np.mean(w_errs)) if w_errs else np.nan,
        )

    base_oil, base_wc = _eval_blend(X_seq_te, static_te, X_tab_te)
    rng = np.random.default_rng(seed)
    rows = []
    for gname, info in feature_groups.items():
        seq_cols: list[int] = info["seq"]  # type: ignore[assignment]
        stat_cols: list[int] = info["stat"]  # type: ignore[assignment]
        tab_cols: list[str] = info["tab"]  # type: ignore[assignment]
        d_oil, d_wc = [], []
        for _ in range(n_repeats):
            xs_p = X_seq_te.copy()
            st_p = static_te.copy()
            xt_p = X_tab_te.copy()
            for _, idx_w in well_indices.items():
                perm_idx = rng.permutation(idx_w)
                for c in seq_cols:
                    xs_p[idx_w, :, c] = X_seq_te[perm_idx, :, c]
                for c in stat_cols:
                    st_p[idx_w, c] = static_te[perm_idx, c]
                for col_name in tab_cols:
                    xt_p.iloc[idx_w, xt_p.columns.get_loc(col_name)] = X_tab_te[col_name].to_numpy()[perm_idx]
            oe, we = _eval_blend(xs_p, st_p, xt_p)
            d_oil.append(oe - base_oil)
            d_wc.append(we - base_wc)

        rows.append(
            {
                "Feature Group": gname,
                "Short Label": str(info["label"]),
                "Delta Oil Err (%)": float(np.mean(d_oil)) if d_oil else np.nan,
                "Oil Std (%)": float(np.std(d_oil)) if d_oil else np.nan,
                "Delta WC Err (pts)": float(np.mean(d_wc)) if d_wc else np.nan,
                "WC Std (pts)": float(np.std(d_wc)) if d_wc else np.nan,
                "Baseline Oil Err (%)": base_oil,
                "Baseline WC Err (pts)": base_wc,
            }
        )

    return pd.DataFrame(rows).sort_values("Delta Oil Err (%)", ascending=False).reset_index(drop=True)


def run_permutation_importance(
    models: Sequence[nn.Module],
    dataset: HorizonDataset,
    scaler: PreCutoffScaler,
    te_mask: np.ndarray,
    target_mode: str,
    device: torch.device,
    n_repeats: int = 5,
    seed: int = 42,
    decoupled_targets: bool = False,
    pruning_preset: str = "none",
    oil_pruning_preset: str | None = None,
    wc_pruning_preset: str | None = None,
    gru_oil_models: Sequence[nn.Module] | None = None,
    gru_wc_models: Sequence[nn.Module] | None = None,
    custom_pruning_spec: dict[str, Any] | None = None,
    wc_target_mode: str = "anchor_delta",
    wc_residual_bound: float | None = None,
) -> pd.DataFrame:
    """Within-well grouped permutation importance on the P50 ensemble."""
    X_seq_all, static_all, _, _ = scaler.transform(dataset)
    meta_te = dataset.meta.loc[te_mask].copy().reset_index(drop=True)
    X_seq_te = X_seq_all[te_mask].copy()
    static_te = static_all[te_mask].copy()
    X_tab_te = dataset.X_tab.loc[te_mask].copy().reset_index(drop=True)
    wells_te = meta_te["well"].to_numpy()
    well_indices = {w: np.where(wells_te == w)[0] for w in meta_te["well"].unique()}

    feature_groups = get_feature_groups(
        dataset.seq_feature_names,
        dataset.static_feature_names,
        n_wells_oh=len(scaler.well_names),
    )

    def _eval_ensemble(xs: np.ndarray, st: np.ndarray) -> tuple[float, float]:
        if decoupled_targets and gru_oil_models and gru_wc_models:
            slices = build_target_feature_slices(
                dataset.seq_feature_names,
                dataset.static_feature_names,
                len(scaler.well_names),
                list(X_tab_te.columns),
                pruning_preset=pruning_preset,
                oil_pruning_preset=oil_pruning_preset,
                wc_pruning_preset=wc_pruning_preset,
                custom_pruning_spec=custom_pruning_spec,
            )
            xs_o, st_o, _ = slice_features_for_target(xs, st, X_tab_te, slices["oil"])
            xs_w, st_w, _ = slice_features_for_target(xs, st, X_tab_te, slices["wc"])
            eo = np.sort(
                np.mean([predict_torch_model(m, xs_o, st_o, device)[0] for m in gru_oil_models], axis=0), axis=-1
            )
            ew = np.sort(
                np.mean([predict_torch_model(m, xs_w, st_w, device)[0] for m in gru_wc_models], axis=0), axis=-1
            )
            ens = np.stack([eo, ew], axis=1)
        else:
            raw_preds = [predict_torch_model(m, xs, st, device)[0] for m in models]
            ens = np.sort(np.mean(raw_preds, axis=0), axis=-1)
        oil_q, wc_q = invert_predictions(
            ens,
            meta_te,
            target_mode=target_mode,
            wc_target_mode=wc_target_mode,
            wc_residual_bound=wc_residual_bound,
        )
        p_oil = oil_q[:, 1]
        p_wc = wc_q[:, 1]
        o_errs, w_errs = [], []
        for _w, idx_w in well_indices.items():
            yo = meta_te["oil_actual"].to_numpy()[idx_w]
            yw = meta_te["wc_actual"].to_numpy()[idx_w]
            o_errs.append(mean_absolute_error(yo, p_oil[idx_w]) / max(float(yo.mean()), 1e-6) * 100.0)
            w_errs.append(mean_absolute_error(yw, p_wc[idx_w]) * 100.0)
        return (
            float(np.mean(o_errs)) if o_errs else np.nan,
            float(np.mean(w_errs)) if w_errs else np.nan,
        )

    base_oil, base_wc = _eval_ensemble(X_seq_te, static_te)
    rng = np.random.default_rng(seed)
    rows = []
    for gname, info in feature_groups.items():
        seq_cols: list[int] = info["seq"]  # type: ignore[assignment]
        stat_cols: list[int] = info["stat"]  # type: ignore[assignment]
        d_oil, d_wc = [], []
        for _ in range(n_repeats):
            xs_p = X_seq_te.copy()
            st_p = static_te.copy()
            for _, idx_w in well_indices.items():
                perm_idx = rng.permutation(idx_w)
                for c in seq_cols:
                    xs_p[idx_w, :, c] = X_seq_te[perm_idx, :, c]
                for c in stat_cols:
                    st_p[idx_w, c] = static_te[perm_idx, c]
            oe, we = _eval_ensemble(xs_p, st_p)
            d_oil.append(oe - base_oil)
            d_wc.append(we - base_wc)

        rows.append(
            {
                "Feature Group": gname,
                "Short Label": str(info["label"]),
                "Delta Oil Err (%)": float(np.mean(d_oil)) if d_oil else np.nan,
                "Oil Std (%)": float(np.std(d_oil)) if d_oil else np.nan,
                "Delta WC Err (pts)": float(np.mean(d_wc)) if d_wc else np.nan,
                "WC Std (pts)": float(np.std(d_wc)) if d_wc else np.nan,
                "Baseline Oil Err (%)": base_oil,
                "Baseline WC Err (pts)": base_wc,
            }
        )

    return pd.DataFrame(rows).sort_values("Delta Oil Err (%)", ascending=False).reset_index(drop=True)


def compute_pre_cutoff_cv_group_importance(
    dataset: HorizonDataset,
    folds: list[dict[str, Any]],
    cfg: PipelineConfig,
    n_repeats: int = 3,
    seed: int = 42,
    drop_tol_oil_pct: float = 0.0,
    drop_tol_wc_pts: float = 0.0,
) -> dict[str, Any]:
    """Compute strictly pre-cutoff CV grouped permutation importance & deterministic pruning spec.

    Uses `PooledQuantileHistGBR` per CV fold (fast, deterministic, CPU-safe) and asserts
    `target_date < test_cutoff` on every single row used for training or importance evaluation.
    No blind-test rows are ever accessed.
    """
    tc = pd.Timestamp(cfg.splits.test_cutoff)
    td_all = pd.to_datetime(dataset.meta["target_date"])
    assert (td_all < tc).all(), (
        f"LEAKAGE VIOLATION in compute_pre_cutoff_cv_group_importance: "
        f"found row(s) with target_date >= test_cutoff ({cfg.splits.test_cutoff})."
    )

    tab_cols = list(dataset.X_tab.columns)
    feature_groups = get_feature_groups(
        seq_names=dataset.seq_feature_names,
        static_names=dataset.static_feature_names,
        n_wells_oh=0,
        tab_names=tab_cols,
    )
    tab_groups = {
        gname: list(info["tab"])  # type: ignore[arg-type]
        for gname, info in feature_groups.items()
        if info["tab"]
    }

    target_mode = cfg.features.target_mode
    wc_target_mode = getattr(cfg.features, "wc_target_mode", "anchor_delta")
    Y_all = make_targets(
        dataset.meta,
        target_mode=target_mode,
        wc_target_mode=wc_target_mode,
        wc_residual_bound=cfg.features.wc_residual_bound,
    )
    rng = np.random.default_rng(seed)

    deltas_by_group: dict[str, dict[str, list[float]]] = {g: {"oil": [], "wc": []} for g in tab_groups}

    for f in folds:
        outer_tr = np.asarray(f["outer_tr"], dtype=bool)
        val_m = np.asarray(f["val_m"], dtype=bool)
        assert (td_all.loc[outer_tr] < tc).all(), "outer_tr leaked >= test_cutoff!"
        assert (td_all.loc[val_m] < tc).all(), "val_m leaked >= test_cutoff!"
        if int(outer_tr.sum()) < 20 or int(val_m.sum()) < 5:
            continue

        scaler = PreCutoffScaler().fit(
            dataset,
            fit_mask=outer_tr,
            regime_mask=outer_tr,
            cutoff_date=f["val_start"],
            shutin_threshold=cfg.features.regime_shutin_threshold,
        )
        _, _, w_all, _ = scaler.transform(dataset)
        gbr = PooledQuantileHistGBR(quantiles=cfg.model.quantiles, random_state=seed + int(f["fold"]))
        gbr.fit(dataset.X_tab.loc[outer_tr], Y_all[outer_tr], sample_weight=w_all[outer_tr])

        meta_va = dataset.meta.loc[val_m].copy().reset_index(drop=True)
        X_va = dataset.X_tab.loc[val_m].copy().reset_index(drop=True)
        wells_va = meta_va["well"].to_numpy()
        well_idx = {w: np.where(wells_va == w)[0] for w in meta_va["well"].unique()}

        def _eval_tab(
            xt: pd.DataFrame,
            *,
            gbr: PooledQuantileHistGBR = gbr,
            meta_va: pd.DataFrame = meta_va,
            well_idx: dict[str, np.ndarray] = well_idx,
        ) -> tuple[float, float]:
            pq = gbr.predict(xt)
            oq, wq = invert_predictions(
                pq,
                meta_va,
                target_mode=target_mode,
                wc_target_mode=wc_target_mode,
                wc_residual_bound=cfg.features.wc_residual_bound,
            )
            po = oq[:, 1]
            pw = wq[:, 1]
            o_e, w_e = [], []
            for idx_w in well_idx.values():
                yo = meta_va["oil_actual"].to_numpy(dtype=np.float64)[idx_w]
                yw = meta_va["wc_actual"].to_numpy(dtype=np.float64)[idx_w]
                denom = max(float(np.mean(yo)), 1e-6)
                o_e.append(mean_absolute_error(yo, po[idx_w]) / denom * 100.0)
                w_e.append(mean_absolute_error(yw, pw[idx_w]) * 100.0)
            return (
                float(np.mean(o_e)) if o_e else np.nan,
                float(np.mean(w_e)) if w_e else np.nan,
            )

        base_oil, base_wc = _eval_tab(X_va)
        for gname, gcols in tab_groups.items():
            for _ in range(max(1, int(n_repeats))):
                xp = X_va.copy()
                for idx_w in well_idx.values():
                    pidx = rng.permutation(idx_w)
                    for c in gcols:
                        if c in xp.columns:
                            vals = xp[c].to_numpy(copy=True)
                            vals[idx_w] = vals[pidx]
                            xp[c] = vals
                o_p, w_p = _eval_tab(xp)
                deltas_by_group[gname]["oil"].append(o_p - base_oil)
                deltas_by_group[gname]["wc"].append(w_p - base_wc)

    rows = []
    drop_oil_groups: list[str] = []
    drop_wc_groups: list[str] = []
    for gname in sorted(tab_groups):
        o_arr = deltas_by_group[gname]["oil"]
        w_arr = deltas_by_group[gname]["wc"]
        o_mean = float(np.mean(o_arr)) if o_arr else 0.0
        w_mean = float(np.mean(w_arr)) if w_arr else 0.0
        o_std = float(np.std(o_arr)) if o_arr else 0.0
        w_std = float(np.std(w_arr)) if w_arr else 0.0
        if o_mean < drop_tol_oil_pct:
            drop_oil_groups.append(gname)
        if w_mean < drop_tol_wc_pts:
            drop_wc_groups.append(gname)
        rows.append(
            {
                "Feature Group": gname,
                "Delta Oil Err (%)": o_mean,
                "Delta Oil Err Std (%)": o_std,
                "Delta WC Err (pts)": w_mean,
                "Delta WC Err Std (pts)": w_std,
                "N Eval": int(len(o_arr)),
                "Drop Oil": bool(o_mean < drop_tol_oil_pct),
                "Drop WC": bool(w_mean < drop_tol_wc_pts),
            }
        )

    imp_df = pd.DataFrame(rows).sort_values("Delta Oil Err (%)", ascending=False).reset_index(drop=True)

    def _guard_non_empty_seq(drop_groups: list[str], metric_col: str) -> list[str]:
        all_seq = set(dataset.seq_feature_names)
        kept = list(drop_groups)
        while kept:
            dropped = {dataset.seq_feature_names[i] for g in kept for i in feature_groups[g]["seq"]}  # type: ignore[union-attr]
            if len(all_seq - dropped) >= 1:
                break
            worst_g = max(kept, key=lambda g: float(imp_df.loc[imp_df["Feature Group"] == g, metric_col].iloc[0]))
            kept.remove(worst_g)
        return kept

    drop_oil_groups = _guard_non_empty_seq(drop_oil_groups, "Delta Oil Err (%)")
    drop_wc_groups = _guard_non_empty_seq(drop_wc_groups, "Delta WC Err (pts)")

    pruning_spec = {
        "provenance": "pre_cutoff_cv",
        "test_cutoff": str(cfg.splits.test_cutoff),
        "oil": {
            "drop_groups": sorted(drop_oil_groups),
            "drop_seq": sorted(
                {dataset.seq_feature_names[i] for g in drop_oil_groups for i in feature_groups[g]["seq"]}
            ),  # type: ignore[union-attr]
            "drop_static": sorted(
                {dataset.static_feature_names[i] for g in drop_oil_groups for i in feature_groups[g]["stat"]}
            ),  # type: ignore[union-attr]
            "drop_tab": sorted({c for g in drop_oil_groups for c in feature_groups[g]["tab"]}),  # type: ignore[union-attr]
        },
        "wc": {
            "drop_groups": sorted(drop_wc_groups),
            "drop_seq": sorted(
                {dataset.seq_feature_names[i] for g in drop_wc_groups for i in feature_groups[g]["seq"]}
            ),  # type: ignore[union-attr]
            "drop_static": sorted(
                {dataset.static_feature_names[i] for g in drop_wc_groups for i in feature_groups[g]["stat"]}
            ),  # type: ignore[union-attr]
            "drop_tab": sorted({c for g in drop_wc_groups for c in feature_groups[g]["tab"]}),  # type: ignore[union-attr]
        },
    }
    return {
        "importance_df": imp_df,
        "pruning_spec": pruning_spec,
        "test_cutoff": str(cfg.splits.test_cutoff),
        "max_target_date": str(td_all.max().strftime("%Y-%m-%d")),
    }
