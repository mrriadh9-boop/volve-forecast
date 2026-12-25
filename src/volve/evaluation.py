"""Pre-cutoff temporal CV, scoreboards, bootstrap CIs, Step 7A importance, and Step 7B horizons."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error

from volve.calibration import apply_causal_cqr_aci, validate_portfolio_mc_calibration
from volve.config import PipelineConfig, get_feature_groups, resolve_device, resolve_horizon_config
from volve.features import (
    HorizonDataset,
    PreCutoffScaler,
    build_horizon_dataset,
    build_target_feature_slices,
    invert_predictions,
    make_targets,
    slice_features_for_target,
)
from volve.models import (
    MultiWellGRU,
    PeakAnchoredArpsBaseline,
    PooledQuantileHistGBR,
    QuantileMultiWellGRU,
    QuantileMultiWellTCN,
    RollingCausalDCABaseline,
    SingleTargetQuantileGRU,
    SingleTargetQuantileTCN,
    blend_quantile_predictions,
    predict_torch_model,
    save_torch_checkpoint,
    train_torch_model,
)
from volve.physics import (
    CRMPModel,
    KovalFractionalFlowModel,
    predict_crmp_koval_baseline,
)
from volve.plotting import plot_crmp_connectivity
from volve.uptime import build_calendar_uptime_dataset, run_uptime_pre_cutoff_cv


def atomic_write_json(obj: Any, path: Path | str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)
    os.replace(tmp, p)


def atomic_save_csv(df: pd.DataFrame, path: Path | str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    df.to_csv(tmp, index=False)
    os.replace(tmp, p)


def atomic_save_joblib(obj: Any, path: Path | str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    joblib.dump(obj, tmp)
    os.replace(tmp, p)


def atomic_save_torch_checkpoint(
    model: nn.Module,
    path: Path | str,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + f".tmp.{os.getpid()}")
    save_torch_checkpoint(model, tmp, metadata=metadata)
    os.replace(tmp, p)


def sync_artifact(local_path: Path, base_dir: Path, sync_dir: Optional[Path]) -> None:
    """Mirror a local artifact atomically to `sync_dir` preserving relative path."""
    if sync_dir is None or not local_path.exists():
        return
    try:
        rel = local_path.resolve().relative_to(base_dir.resolve())
    except ValueError:
        rel = Path(local_path.name)
    dst = Path(sync_dir) / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".tmp.{os.getpid()}")
    shutil.copy2(local_path, tmp)
    os.replace(tmp, dst)


def hydrate_artifact(local_path: Path, base_dir: Path, sync_dir: Optional[Path]) -> bool:
    """Restore a missing local checkpoint from `sync_dir` if available."""
    if local_path.exists() or sync_dir is None:
        return False
    try:
        rel = local_path.resolve().relative_to(base_dir.resolve())
    except ValueError:
        rel = Path(local_path.name)
    src = Path(sync_dir) / rel
    if not src.exists():
        return False
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = local_path.with_suffix(local_path.suffix + f".tmp.{os.getpid()}")
    shutil.copy2(src, tmp)
    os.replace(tmp, local_path)
    return True


def _hash_pruning_spec(spec: Optional[Dict[str, Any]]) -> str:
    """Deterministic short SHA-256 hash of a custom pruning spec for checkpoint signatures."""
    if not spec:
        return "none"
    payload = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def predict_bundle_quantiles(
    artifacts: Dict[str, Any],
    X_seq: np.ndarray,
    static_all: np.ndarray,
    X_tab: pd.DataFrame,
    seq_names: List[str],
    static_names: List[str],
    n_wells_oh: int,
    blend_weights: Tuple[float, float, float],
    device: torch.device,
    decoupled_targets: bool = False,
    pruning_preset: str = "none",
    oil_pruning_preset: Optional[str] = None,
    wc_pruning_preset: Optional[str] = None,
    custom_pruning_spec: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
    """Unified inference for joint (v0.2.0), decoupled (v0.3.0), and asymmetric physics (v0.4.0-dev) bundles.

    Returns `(final_raw, gru_ens_raw, tcn_ens_raw_or_None, gbr_raw)`, each `(N, 2, Q)`.
    """
    wg, wt, wb = blend_weights
    if decoupled_targets:
        slices = build_target_feature_slices(
            seq_names,
            static_names,
            n_wells_oh=n_wells_oh,
            tab_cols=list(X_tab.columns),
            pruning_preset=pruning_preset,
            oil_pruning_preset=oil_pruning_preset,
            wc_pruning_preset=wc_pruning_preset,
            custom_pruning_spec=custom_pruning_spec,
        )
        xs_o, st_o, _ = slice_features_for_target(X_seq, static_all, X_tab, slices["oil"])
        xs_w, st_w, _ = slice_features_for_target(X_seq, static_all, X_tab, slices["wc"])

        gru_o_list = [predict_torch_model(m, xs_o, st_o, device)[0] for m in artifacts["gru_oil_models"]]
        gru_w_list = [predict_torch_model(m, xs_w, st_w, device)[0] for m in artifacts["gru_wc_models"]]
        gru_o = np.sort(np.mean(gru_o_list, axis=0), axis=-1)
        gru_w = np.sort(np.mean(gru_w_list, axis=0), axis=-1)
        gru_ens = np.stack([gru_o, gru_w], axis=1)

        tcn_ens: Optional[np.ndarray] = None
        if wt > 0.0 and artifacts.get("tcn_oil_models") and artifacts.get("tcn_wc_models"):
            tcn_o_list = [predict_torch_model(m, xs_o, st_o, device)[0] for m in artifacts["tcn_oil_models"]]
            tcn_w_list = [predict_torch_model(m, xs_w, st_w, device)[0] for m in artifacts["tcn_wc_models"]]
            tcn_o = np.sort(np.mean(tcn_o_list, axis=0), axis=-1)
            tcn_w = np.sort(np.mean(tcn_w_list, axis=0), axis=-1)
            tcn_ens = np.stack([tcn_o, tcn_w], axis=1)
    else:
        gru_ens = np.sort(
            np.mean([predict_torch_model(m, X_seq, static_all, device)[0] for m in artifacts["gru_models"]], axis=0),
            axis=-1,
        )
        tcn_ens = None
        if wt > 0.0 and artifacts.get("tcn_models"):
            tcn_ens = np.sort(
                np.mean([predict_torch_model(m, X_seq, static_all, device)[0] for m in artifacts["tcn_models"]], axis=0),
                axis=-1,
            )

    gbr_raw = artifacts["gbr_model"].predict(X_tab)

    if wt > 0.0 and tcn_ens is not None:
        final_raw = blend_quantile_predictions([gru_ens, tcn_ens, gbr_raw], [wg, wt, wb])
    elif wb > 0.0:
        final_raw = blend_quantile_predictions([gru_ens, gbr_raw], [wg, wb])
    else:
        final_raw = gru_ens
    return final_raw, gru_ens, tcn_ens, gbr_raw


def winkler_interval_score(
    y: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    alpha: float = 0.20,
) -> float:
    """Mean Winkler interval score (lower is sharper + better covered)."""
    y_a = np.asarray(y, dtype=np.float64)
    lo_a = np.asarray(lo, dtype=np.float64)
    hi_a = np.asarray(hi, dtype=np.float64)
    width = hi_a - lo_a
    below = np.maximum(lo_a - y_a, 0.0)
    above = np.maximum(y_a - hi_a, 0.0)
    return float(np.mean(width + (2.0 / alpha) * (below + above)))


def mean_well_metrics(df: pd.DataFrame, scope: str = "All") -> Dict[str, float]:
    """Compute equal-well mean metrics over the requested regime scope."""
    sub = df if scope == "All" else df[df["regime"] == scope]
    if len(sub) == 0:
        return {
            "oil_naive_pct": np.nan,
            "oil_p50_pct": np.nan,
            "oil_cov_raw": np.nan,
            "wc_naive_pts": np.nan,
            "wc_p50_pts": np.nan,
            "wc_cov_raw": np.nan,
            "oil_winkler_raw": np.nan,
            "wc_winkler_raw": np.nan,
        }
    o_nai, o_p50, o_cov, o_wk = [], [], [], []
    w_nai, w_p50, w_cov, w_wk = [], [], [], []
    for _, g in sub.groupby("well"):
        ao = max(float(g["oil_actual"].mean()), 1e-6)
        o_nai.append(mean_absolute_error(g["oil_actual"], g["anchor_oil"]) / ao * 100.0)
        o_p50.append(mean_absolute_error(g["oil_actual"], g["oil_P50_mid"]) / ao * 100.0)
        o_cov.append(((g["oil_actual"] >= g["oil_P90_low"]) & (g["oil_actual"] <= g["oil_P10_high"])).mean() * 100.0)
        o_wk.append(
            winkler_interval_score(
                np.log(g["oil_actual"].clip(lower=1.0)),
                np.log(g["oil_P90_low"].clip(lower=1.0)),
                np.log(g["oil_P10_high"].clip(lower=1.0)),
            )
        )
        w_nai.append(mean_absolute_error(g["wc_actual"], g["anchor_wc"]) * 100.0)
        w_p50.append(mean_absolute_error(g["wc_actual"], g["wc_P50_mid"]) * 100.0)
        w_cov.append(((g["wc_actual"] >= g["wc_P90_low"]) & (g["wc_actual"] <= g["wc_P10_high"])).mean() * 100.0)
        w_wk.append(winkler_interval_score(g["wc_actual"], g["wc_P90_low"], g["wc_P10_high"]))
    return {
        "oil_naive_pct": float(np.mean(o_nai)),
        "oil_p50_pct": float(np.mean(o_p50)),
        "oil_cov_raw": float(np.mean(o_cov)),
        "oil_winkler_raw": float(np.mean(o_wk)),
        "wc_naive_pts": float(np.mean(w_nai)),
        "wc_p50_pts": float(np.mean(w_p50)),
        "wc_cov_raw": float(np.mean(w_cov)),
        "wc_winkler_raw": float(np.mean(w_wk)),
    }


def _add_summary_rows(df: pd.DataFrame) -> pd.DataFrame:
    num_cols = list(df.columns[2:])
    summary = []
    for label, reg in [
        ("MEAN (Continuous)", "Continuous"),
        ("MEAN (Cyclic)", "Cyclic"),
        (f"MEAN (All {len(df)} wells)", "All"),
    ]:
        sub = df if reg == "All" else df[df["Regime"] == reg]
        if len(sub) == 0:
            continue
        row = {"Well": label, "Regime": reg}
        for c in num_cols:
            row[c] = float(sub[c].mean())
        summary.append(row)
    return pd.concat([df, pd.DataFrame(summary)], ignore_index=True)


def build_step5_scoreboard(
    out_df: pd.DataFrame,
    all_seed_oil_p50: Optional[np.ndarray] = None,
    extra_oil_cols: Optional[Dict[str, str]] = None,
    extra_wc_cols: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Build per-well + regime summary scoreboard for raw quantile forecasts."""
    order = out_df.groupby("well")["oil_actual"].mean().sort_values(ascending=False).index.tolist()
    rows = []
    for name in order:
        m_w = (out_df["well"] == name).to_numpy()
        te = out_df.loc[m_w]
        avg_oil = float(te["oil_actual"].mean())
        row: Dict[str, Any] = {
            "Well": name,
            "Regime": te["regime"].iloc[0],
            "Oil Naive (%)": mean_absolute_error(te["oil_actual"], te["anchor_oil"]) / avg_oil * 100.0,
        }
        if extra_oil_cols:
            for label, col in extra_oil_cols.items():
                if col in te.columns:
                    row[label] = mean_absolute_error(te["oil_actual"], te[col]) / avg_oil * 100.0
        row["Oil P50 Ens (%)"] = mean_absolute_error(te["oil_actual"], te["oil_P50_mid"]) / avg_oil * 100.0
        if all_seed_oil_p50 is not None:
            seed_errs = [
                mean_absolute_error(te["oil_actual"], all_seed_oil_p50[s, m_w]) / avg_oil * 100.0
                for s in range(all_seed_oil_p50.shape[0])
            ]
            row["Seed Std (%)"] = float(np.std(seed_errs))
        row["Oil Band Cov (%)"] = (
            (te["oil_actual"] >= te["oil_P90_low"]) & (te["oil_actual"] <= te["oil_P10_high"])
        ).mean() * 100.0
        row["WC Naive (pts)"] = mean_absolute_error(te["wc_actual"], te["anchor_wc"]) * 100.0
        if extra_wc_cols:
            for label, col in extra_wc_cols.items():
                if col in te.columns:
                    row[label] = mean_absolute_error(te["wc_actual"], te[col]) * 100.0
        row["WC P50 Ens (pts)"] = mean_absolute_error(te["wc_actual"], te["wc_P50_mid"]) * 100.0
        row["WC Band Cov (%)"] = (
            (te["wc_actual"] >= te["wc_P90_low"]) & (te["wc_actual"] <= te["wc_P10_high"])
        ).mean() * 100.0
        rows.append(row)
    return _add_summary_rows(pd.DataFrame(rows))


def build_step6_scoreboard(cal_df: pd.DataFrame) -> pd.DataFrame:
    """Build per-well + regime summary scoreboard for CQR+ACI calibrated intervals."""
    order = cal_df.groupby("well")["oil_actual"].mean().sort_values(ascending=False).index.tolist()
    rows = []
    for w in order:
        g = cal_df[cal_df["well"] == w]
        avg_o = float(g["oil_actual"].mean())
        rows.append(
            {
                "Well": w,
                "Regime": g["regime"].iloc[0],
                "Oil Naive (%)": mean_absolute_error(g["oil_actual"], g["anchor_oil"]) / avg_o * 100.0,
                "Oil P50 (%)": mean_absolute_error(g["oil_actual"], g["oil_P50_mid"]) / avg_o * 100.0,
                "Oil Cov Raw (%)": ((g["oil_actual"] >= g["oil_P90_low"]) & (g["oil_actual"] <= g["oil_P10_high"])).mean() * 100.0,
                "Oil Cov CQR (%)": ((g["oil_actual"] >= g["oil_P90_cal"]) & (g["oil_actual"] <= g["oil_P10_cal"])).mean() * 100.0,
                "Oil Width Raw (Sm3/d)": (g["oil_P10_high"] - g["oil_P90_low"]).mean(),
                "Oil Width CQR (Sm3/d)": (g["oil_P10_cal"] - g["oil_P90_cal"]).mean(),
                "WC Cov Raw (%)": ((g["wc_actual"] >= g["wc_P90_low"]) & (g["wc_actual"] <= g["wc_P10_high"])).mean() * 100.0,
                "WC Cov CQR (%)": ((g["wc_actual"] >= g["wc_P90_cal"]) & (g["wc_actual"] <= g["wc_P10_cal"])).mean() * 100.0,
                "WC Width Raw (pts)": (g["wc_P10_high"] - g["wc_P90_low"]).mean() * 100.0,
                "WC Width CQR (pts)": (g["wc_P10_cal"] - g["wc_P90_cal"]).mean() * 100.0,
            }
        )
    return _add_summary_rows(pd.DataFrame(rows))


def block_bootstrap_ci(
    df: pd.DataFrame,
    metric_fn: Callable[[pd.DataFrame], float],
    block_days: int = 7,
    n_boot: int = 500,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute point estimate and weekly block-bootstrap 95% CI."""
    point = float(metric_fn(df))
    d_min = df["target_date"].min()
    block_ids = ((df["target_date"] - d_min).dt.days // block_days).to_numpy()
    uniq_blocks = np.unique(block_ids)
    block_indices = [np.where(block_ids == b)[0] for b in uniq_blocks]
    n_blocks = len(block_indices)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        chosen = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([block_indices[c] for c in chosen])
        boots.append(float(metric_fn(df.iloc[idx])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def compute_bootstrap_summary(cal_df: pd.DataFrame, n_boot: int = 500) -> pd.DataFrame:
    """Compute 95% weekly block-bootstrap CIs on key blind-test metrics."""
    def _oil_err(g: pd.DataFrame) -> float:
        return mean_well_metrics(g, "All")["oil_p50_pct"]

    def _oil_cont(g: pd.DataFrame) -> float:
        return mean_well_metrics(g, "Continuous")["oil_p50_pct"]

    def _oil_skill_vs_naive(g: pd.DataFrame) -> float:
        m = mean_well_metrics(g, "All")
        return m["oil_naive_pct"] - m["oil_p50_pct"]

    def _wc_err(g: pd.DataFrame) -> float:
        return mean_well_metrics(g, "All")["wc_p50_pts"]

    def _cum_err(g: pd.DataFrame) -> float:
        act = g["oil_actual"].sum()
        p50 = g["oil_P50_mid"].sum()
        return float((p50 - act) / max(act, 1e-6) * 100.0)

    def _oil_cov(g: pd.DataFrame) -> float:
        return float(
            np.mean(
                [
                    ((sub["oil_actual"] >= sub["oil_P90_cal"]) & (sub["oil_actual"] <= sub["oil_P10_cal"])).mean() * 100.0
                    for _, sub in g.groupby("well")
                ]
            )
        )

    def _wc_cov(g: pd.DataFrame) -> float:
        return float(
            np.mean(
                [
                    ((sub["wc_actual"] >= sub["wc_P90_cal"]) & (sub["wc_actual"] <= sub["wc_P10_cal"])).mean() * 100.0
                    for _, sub in g.groupby("well")
                ]
            )
        )

    metrics = [
        ("Oil Mean Error — All 5 (%)", _oil_err),
        ("Oil Mean Error — Continuous (%)", _oil_cont),
        ("Oil Naive - P50 Margin (% pts)", _oil_skill_vs_naive),
        ("WC Mean Error — All 5 (pts)", _wc_err),
        ("Field Cum Oil Error (%)", _cum_err),
        ("CQR+ACI Oil Coverage (%)", _oil_cov),
        ("CQR+ACI WC Coverage (%)", _wc_cov),
    ]
    rows = []
    for label, fn in metrics:
        pt, lo, hi = block_bootstrap_ci(cal_df, fn, block_days=7, n_boot=n_boot, seed=42)
        rows.append({"Metric": label, "Estimate": pt, "CI_95_Low": lo, "CI_95_High": hi})
    return pd.DataFrame(rows)


def _preds_to_df(
    meta_sub: pd.DataFrame,
    regimes_sub: pd.Series,
    pred_q_raw: np.ndarray,
    target_mode: str,
    wc_target_mode: str = "anchor_delta",
) -> pd.DataFrame:
    arr = np.sort(np.asarray(pred_q_raw, dtype=np.float64), axis=-1)
    oil_q, wc_q = invert_predictions(arr, meta_sub, target_mode=target_mode, wc_target_mode=wc_target_mode)
    out = meta_sub[
        ["well", "target_date", "lag_date", "oil_actual", "wc_actual", "anchor_oil", "anchor_wc", "last_oil", "last_wc"]
    ].copy().reset_index(drop=True)
    out.insert(1, "regime", regimes_sub.to_numpy())
    for q_idx, label in enumerate(["P90_low", "P50_mid", "P10_high"]):
        out[f"oil_{label}"] = oil_q[:, q_idx]
        out[f"wc_{label}"] = wc_q[:, q_idx]
    return out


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
        mean_absolute_error(f1c["oil_actual"], f1c["oil_P50_mid"]) / f1c["oil_actual"].mean() * 100.0
        if len(f1c) > 0
        else np.nan
    )
    f15d_err = (
        mean_absolute_error(f15d["oil_actual"], f15d["oil_P50_mid"]) / f15d["oil_actual"].mean() * 100.0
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
) -> List[Dict[str, Any]]:
    """Train & return per-fold OOF raw quantile predictions (N_val, 2, 3) for a model family."""
    Y_all = make_targets(dataset.meta, target_mode=target_mode, wc_target_mode=wc_target_mode)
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
                "df": _preds_to_df(meta_va, reg_va, pred_q, target_mode=target_mode, wc_target_mode=wc_target_mode),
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


def run_pre_cutoff_cv(
    prod_all: pd.DataFrame,
    field_wi_df: pd.DataFrame,
    cfg: PipelineConfig,
) -> Dict[str, Any]:
    """Run 3-fold expanding pre-cutoff CV (< 2015-06-01) for Experiments 1-4.

    Zero blind-test access. Saves `cv_fold_summary.csv`, `cv_experiments.csv`, and
    `selected_config.json` under outputs/tables/.
    """
    device = resolve_device(cfg.model.device)
    cfg.paths.ensure_dirs()
    cv_seeds = cfg.model.horizon_seeds  # 3 seeds (42, 43, 44) for fast CV

    # Build v1 and v2 datasets (strictly excluding 15/9-F-5)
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
    ds_v2 = build_horizon_dataset(
        prod_all,
        field_wi_df,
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

    # Save exact per-well fold counts (Guardrail 2)
    fold_sum_df, fold_counts_str = _make_fold_count_summary(ds_v1, folds_v1)
    fold_sum_df.to_csv(cfg.paths.tables_dir / "cv_fold_summary.csv", index=False)
    fold_well_cols = _fold_well_columns(fold_sum_df)

    print("\n=== Pre-Cutoff CV Fold Sample Counts (Train / Val, strictly < 2015-06-01) ===", flush=True)
    print(fold_sum_df.pivot(index="well", columns="fold", values=["train_rows", "val_rows"]).to_string(), flush=True)

    exp_rows: List[Dict[str, Any]] = []

    # ---- Experiment 1: Delta / Residual Target Learning ----
    print("\n[CV Exp 1] Target Formulation (v1_baseline Quantile GRU, 3 seeds)", flush=True)
    exp1_results: Dict[str, List[Dict[str, Any]]] = {}
    exp1_scores: Dict[str, float] = {}
    for tm in ("median_log", "median_log1p", "last_log1p"):
        res = _run_cv_model_family(ds_v1, folds_v1, cfg, device, target_mode=tm, model_type="gru", seeds=cv_seeds)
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
    row_v1 = _eval_oof_bundle([r["df"] for r in exp2_res_v1], "Exp2_Features", "v1_baseline", fold_counts_str, fold_well_cols)
    exp_rows.append(row_v1)

    exp2_res_v2 = _run_cv_model_family(ds_v2, folds_v2, cfg, device, target_mode=best_target, model_type="gru", seeds=cv_seeds)
    row_v2 = _eval_oof_bundle([r["df"] for r in exp2_res_v2], "Exp2_Features", "v2_physics", fold_counts_str, fold_well_cols)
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
    gbr_cv = _run_cv_model_family(best_ds, best_folds, cfg, device, target_mode=best_target, model_type="gbr", seeds=cv_seeds)
    tcn_cv = _run_cv_model_family(best_ds, best_folds, cfg, device, target_mode=best_target, model_type="tcn", seeds=cv_seeds)

    candidates: Dict[str, Tuple[Tuple[float, float, float], List[pd.DataFrame]]] = {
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
        for rg, rt, rb in zip(gru_cv, tcn_cv, gbr_cv):
            bq = blend_quantile_predictions(
                [rg["pred_q_raw"], rt["pred_q_raw"], rb["pred_q_raw"]],
                [w_gru, w_tcn, w_gbr],
            )
            dfs_b.append(_preds_to_df(rg["meta_va"], rg["reg_va"], bq, target_mode=best_target))
        candidates[label] = ((w_gru, w_tcn, w_gbr), dfs_b)

    exp3_scores: Dict[str, float] = {}
    exp3_dfs: Dict[str, List[pd.DataFrame]] = {}
    for label, ((wg, wt, wb), dfs_c) in candidates.items():
        row = _eval_oof_bundle(dfs_c, "Exp3_ModelBlend", label, fold_counts_str, fold_well_cols)
        exp_rows.append(row)
        exp3_scores[label] = row["oil_all_pct"] + 2.0 * row["wc_all_pts"]
        exp3_dfs[label] = dfs_c
        print(
            f"  {label:24s} | Oil All={row['oil_all_pct']:.2f}% | Cont={row['oil_cont_pct']:.2f}% "
            f"| F-1C={row['oil_f1c_pct']:.2f}% | WC={row['wc_all_pts']:.2f} pts"
        )
    best_model_label = min(exp3_scores, key=exp3_scores.get)  # type: ignore[arg-type]
    wg, wt, wb = candidates[best_model_label][0]
    best_oof_folds = exp3_dfs[best_model_label]
    print(f"  -> Selected model/blend: {best_model_label} (w_gru={wg}, w_tcn={wt}, w_gbr={wb})")

    if wg == 1.0:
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
                            o_covs.append(((g["oil_actual"] >= g["oil_P90_cal"]) & (g["oil_actual"] <= g["oil_P10_cal"])).mean() * 100.0)
                            w_covs.append(((g["wc_actual"] >= g["wc_P90_cal"]) & (g["wc_actual"] <= g["wc_P10_cal"])).mean() * 100.0)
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
                        oc, wc = float(np.mean(o_covs)), float(np.mean(w_covs))
                        owk, wwk = float(np.mean(o_wks)), float(np.mean(w_wks))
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
                            "cv_note": "warm=True: min_hist<=25 non-binding (all wells >=78 Fold1+2 rows)" if use_warm else "",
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
    for _, key, crow in cal_grid_rows[:8]:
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
    o9 = np.mean([((g["oil_actual"] >= g["oil_P90_cal"]) & (g["oil_actual"] <= g["oil_P10_cal"])).mean() * 100.0 for _, g in cal_9m.groupby("well")])
    w9 = np.mean([((g["wc_actual"] >= g["wc_P90_cal"]) & (g["wc_actual"] <= g["wc_P10_cal"])).mean() * 100.0 for _, g in cal_9m.groupby("well")])
    print(f"  [Diagnostic 9-mo cold OOF] Oil Cov={o9:.1f}%, WC Cov={w9:.1f}%")

    exp_df = pd.DataFrame(exp_rows)
    exp_df.to_csv(cfg.paths.tables_dir / "cv_experiments.csv", index=False)

    selected = {
        "target_mode": best_target,
        "feature_set": best_feat_set,
        "model_family": model_family,
        "model_label": best_model_label,
        "blend_gru_weight": float(wg),
        "blend_tcn_weight": float(wt),
        "blend_gbr_weight": float(wb),
        "aci_gamma": float(best_gamma),
        "min_hist": int(best_min_h),
        "max_hist": int(best_max_h),
        "causal_val_warmup": bool(best_warm),
        "asymmetric": bool(best_asym),
        "cv_selection_note": "Selected strictly on 3-fold expanding pre-cutoff CV (< 2015-06-01).",
    }
    with open(cfg.paths.tables_dir / "selected_config.json", "w", encoding="utf-8") as fh:
        json.dump(selected, fh, indent=2)
    return selected


def summarize_cqr_dataframe(
    cal_df: pd.DataFrame,
    split_label: str,
    mode_label: str,
    alpha: float = 0.20,
) -> Dict[str, Any]:
    """Summarize equal-well CQR+ACI coverage, width, Winkler score, and 15/9-F-11 tail behavior."""
    o_covs, o_widths, o_wks = [], [], []
    w_covs, w_widths, w_wks = [], [], []
    f11_cov = f11_width = f11_max_p10 = np.nan
    for w, g in cal_df.groupby("well"):
        co = float(((g["oil_actual"] >= g["oil_P90_cal"]) & (g["oil_actual"] <= g["oil_P10_cal"])).mean() * 100.0)
        wo = float((g["oil_P10_cal"] - g["oil_P90_cal"]).mean())
        wko = winkler_interval_score(
            np.log(g["oil_actual"].clip(lower=1.0)),
            np.log(g["oil_P90_cal"].clip(lower=1.0)),
            np.log(g["oil_P10_cal"].clip(lower=1.0)),
            alpha=alpha,
        )
        o_covs.append(co)
        o_widths.append(wo)
        o_wks.append(wko)
        w_covs.append(float(((g["wc_actual"] >= g["wc_P90_cal"]) & (g["wc_actual"] <= g["wc_P10_cal"])).mean() * 100.0))
        w_widths.append(float((g["wc_P10_cal"] - g["wc_P90_cal"]).mean() * 100.0))
        w_wks.append(winkler_interval_score(g["wc_actual"], g["wc_P90_cal"], g["wc_P10_cal"], alpha=alpha))
        if w == "15/9-F-11":
            f11_cov = co
            f11_width = wo
            f11_max_p10 = float(g["oil_P10_cal"].max())
    return {
        "Split": split_label,
        "Mode": mode_label,
        "Rows": int(len(cal_df)),
        "Oil Cov (%)": float(np.mean(o_covs)),
        "Oil Width (Sm3/d)": float(np.mean(o_widths)),
        "Oil Winkler (log)": float(np.mean(o_wks)),
        "F-11 Oil Cov (%)": float(f11_cov),
        "F-11 Oil Width (Sm3/d)": float(f11_width),
        "F-11 Max P10 (Sm3/d)": float(f11_max_p10),
        "WC Cov (%)": float(np.mean(w_covs)),
        "WC Width (pts)": float(np.mean(w_widths)),
        "WC Winkler": float(np.mean(w_wks)),
    }


def compare_cqr_modes(
    pred_df: pd.DataFrame,
    warmup_df: Optional[pd.DataFrame],
    cfg: PipelineConfig,
    split_label: str,
) -> pd.DataFrame:
    """Compare symmetric vs. asymmetric two-sided causal CQR+ACI on identical predictions."""
    rows = []
    for asym, label in ((False, "Symmetric"), (True, "Asymmetric")):
        cal_df = apply_causal_cqr_aci(
            pred_df,
            horizon_days=cfg.features.horizon_days,
            alpha=cfg.calibration.alpha,
            min_hist=cfg.calibration.min_hist,
            max_hist=cfg.calibration.max_hist,
            use_aci=cfg.calibration.use_aci,
            aci_gamma=cfg.calibration.aci_gamma,
            warmup_df=warmup_df,
            asymmetric=asym,
        )
        rows.append(summarize_cqr_dataframe(cal_df, split_label, label, alpha=cfg.calibration.alpha))
    return pd.DataFrame(rows)


def _clean_cv_experiments_csv(
    cv_path: Any,
    asym_f3_row: Optional[Dict[str, Any]] = None,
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
        elif pd.isna(getattr(row, "oil_cyclic_pct", np.nan)) and str(row.experiment).startswith(("Exp1", "Exp2", "Exp3")):
            notes.append("0 CV wells >= 15% pre-fold shut-in (F-1 C hits 20.7% at 2015-06-01; see oil_f1c_pct)")
        else:
            notes.append("")
    if "cv_note" in df.columns:
        df["cv_note"] = notes
    else:
        insert_pos = list(df.columns).index("fold_well_counts_tr_va") if "fold_well_counts_tr_va" in df.columns else len(df.columns)
        df.insert(insert_pos, "cv_note", notes)

    if asym_f3_row is not None:
        v_name = str(asym_f3_row["variant"])
        df = df[df["variant"].astype(str) != v_name].copy()
        df = pd.concat([df, pd.DataFrame([asym_f3_row])], ignore_index=True)

    df.to_csv(cv_path, index=False)


def run_pre_cutoff_cqr_and_dca_checks(
    prod_all: pd.DataFrame,
    field_wi_df: pd.DataFrame,
    cfg: PipelineConfig,
    val_oof_5seed_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Run strictly pre-cutoff (< 2015-06-01) Rolling DCA selection & Sym vs. Asym CQR OOF gate."""
    device = resolve_device(cfg.model.device)
    cfg.paths.ensure_dirs()
    tc = pd.Timestamp(cfg.splits.test_cutoff)

    ds = build_horizon_dataset(
        prod_all,
        field_wi_df,
        horizon_days=cfg.features.horizon_days,
        feature_set=cfg.features.feature_set,
        seq_len=cfg.features.seq_len,
        lag_tolerance_days=cfg.features.lag_tolerance_days,
        min_well_samples=cfg.features.min_well_samples,
        min_on_stream_hrs=cfg.features.min_on_stream_hrs,
        excluded_producers=cfg.features.excluded_producers,
    )
    folds = _build_cv_folds(ds, cfg)

    # ---- (a) Rolling Causal DCA vs Static Arps vs Naive strictly on pre-cutoff CV ----
    cv_mask = (
        (ds.meta["target_date"] >= pd.Timestamp(cfg.splits.cv_val_starts[0]))
        & (ds.meta["target_date"] < tc)
    )
    meta_cv = ds.meta.loc[cv_mask].copy().reset_index(drop=True)
    assert meta_cv["target_date"].max() < tc, "Pre-cutoff leakage in DCA CV!"

    def _macro_wape_cv(pred_vals: np.ndarray) -> Tuple[float, float, float]:
        tmp = meta_cv[["well", "oil_actual"]].copy()
        tmp["pred"] = pred_vals
        errs = {
            w: mean_absolute_error(g["oil_actual"], g["pred"]) / max(float(g["oil_actual"].mean()), 1e-6) * 100.0
            for w, g in tmp.groupby("well")
        }
        all_m = float(np.mean(list(errs.values())))
        cont_m = float(np.mean([v for k, v in errs.items() if k != "15/9-F-1 C"]))
        f1c_m = float(errs.get("15/9-F-1 C", np.nan))
        return all_m, cont_m, f1c_m

    dca_rows = []
    n_all, n_cont, n_f1c = _macro_wape_cv(meta_cv["anchor_oil"].to_numpy(dtype=np.float64))
    dca_rows.append({"Model": "Naive (anchor_oil)", "Mode": "naive", "Window (act d)": 0, "Anchor": "anchor_oil", "Oil All (%)": n_all, "Oil Cont (%)": n_cont, "F-1 C (%)": n_f1c})

    arps_cv = np.zeros(len(meta_cv), dtype=np.float64)
    for f in folds:
        fm = ((meta_cv["target_date"] >= pd.Timestamp(f["val_start"])) & (meta_cv["target_date"] < pd.Timestamp(f["val_end"]))).to_numpy()
        arps_f = PeakAnchoredArpsBaseline().fit(prod_all, cutoff_date=f["val_start"])
        arps_cv[fm] = arps_f.predict(meta_cv.loc[fm])
    s_all, s_cont, s_f1c = _macro_wape_cv(arps_cv)
    dca_rows.append({"Model": "Static Peak-Anchored Arps", "Mode": "static_exp", "Window (act d)": -1, "Anchor": "peak_t0", "Oil All (%)": s_all, "Oil Cont (%)": s_cont, "F-1 C (%)": s_f1c})

    for mode in ("exponential", "hyperbolic"):
        for win in (180, 270, 365):
            for am in ("win_end", "lag_date"):
                model_dca = RollingCausalDCABaseline(window_active_days=win, mode=mode, anchor_mode=am).fit(prod_all)
                preds_dca = model_dca.predict(meta_cv)
                a_m, c_m, f_m = _macro_wape_cv(preds_dca)
                dca_rows.append({
                    "Model": f"Rolling DCA ({mode[:3]}, {win}d, {am})",
                    "Mode": mode,
                    "Window (act d)": win,
                    "Anchor": am,
                    "Oil All (%)": a_m,
                    "Oil Cont (%)": c_m,
                    "F-1 C (%)": f_m,
                })
    dca_df = pd.DataFrame(dca_rows).sort_values("Oil All (%)").reset_index(drop=True)
    dca_df.to_csv(cfg.paths.tables_dir / "rolling_dca_cv.csv", index=False)

    # ---- (b) Symmetric vs. Asymmetric CQR strictly on pre-cutoff Fold 3 OOF ----
    cv_seeds = cfg.model.horizon_seeds
    gru_cv = _run_cv_model_family(
        ds, folds, cfg, device, target_mode=cfg.features.target_mode, model_type="gru",
        seeds=cv_seeds, wc_target_mode=cfg.features.wc_target_mode,
    )
    tcn_cv = _run_cv_model_family(
        ds, folds, cfg, device, target_mode=cfg.features.target_mode, model_type="tcn",
        seeds=cv_seeds, wc_target_mode=cfg.features.wc_target_mode,
    )
    gbr_cv = _run_cv_model_family(
        ds, folds, cfg, device, target_mode=cfg.features.target_mode, model_type="gbr",
        seeds=cv_seeds, wc_target_mode=cfg.features.wc_target_mode,
    )

    oof_folds = []
    for rg, rt, rb in zip(gru_cv, tcn_cv, gbr_cv):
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
    cqr_oof_df.to_csv(cfg.paths.tables_dir / "cqr_oof_comparison.csv", index=False)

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
    selected: Dict[str, Any] = {}
    if sel_path.exists():
        with open(sel_path, "r", encoding="utf-8") as fh:
            selected = json.load(fh)
    selected["asymmetric"] = promote_asym
    selected["cqr_asymmetric_oof_note"] = gate_note
    with open(sel_path, "w", encoding="utf-8") as fh:
        json.dump(selected, fh, indent=2)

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
        "cv_note": "Phase 1 ablation: two-sided alpha/2 failed Fold 3 OOF gate vs symmetric",
        "fold_well_counts_tr_va": fold_counts_str,
        **fold_well_cols,
    }
    _clean_cv_experiments_csv(cfg.paths.tables_dir / "cv_experiments.csv", asym_f3_row=asym_cv_row)

    print("\n=== Pre-Cutoff Rolling Causal DCA CV (2014-09..2015-06, N=%d) ===" % len(meta_cv), flush=True)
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


def run_blend_permutation_importance(
    gru_models: Sequence[nn.Module],
    tcn_models: Sequence[nn.Module],
    gbr_model: PooledQuantileHistGBR,
    blend_weights: Tuple[float, float, float],
    dataset: HorizonDataset,
    scaler: PreCutoffScaler,
    te_mask: np.ndarray,
    target_mode: str,
    device: torch.device,
    n_repeats: int = 5,
    seed: int = 42,
    decoupled_targets: bool = False,
    pruning_preset: str = "none",
    oil_pruning_preset: Optional[str] = None,
    wc_pruning_preset: Optional[str] = None,
    gru_oil_models: Optional[Sequence[nn.Module]] = None,
    gru_wc_models: Optional[Sequence[nn.Module]] = None,
    tcn_oil_models: Optional[Sequence[nn.Module]] = None,
    tcn_wc_models: Optional[Sequence[nn.Module]] = None,
    custom_pruning_spec: Optional[Dict[str, Any]] = None,
    wc_target_mode: str = "anchor_delta",
) -> pd.DataFrame:
    """Step 7A (Blend): Within-well grouped permutation importance on the full CV-selected blend."""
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

    def _eval_blend(xs: np.ndarray, st: np.ndarray, xt: pd.DataFrame) -> Tuple[float, float]:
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
            preds_list: List[np.ndarray] = []
            weights_use: List[float] = []
            if wg > 0.0 and gru_models:
                gru_ens = np.sort(np.mean([predict_torch_model(m, xs, st, device)[0] for m in gru_models], axis=0), axis=-1)
                preds_list.append(gru_ens)
                weights_use.append(wg)
            if wt > 0.0 and tcn_models:
                tcn_ens = np.sort(np.mean([predict_torch_model(m, xs, st, device)[0] for m in tcn_models], axis=0), axis=-1)
                preds_list.append(tcn_ens)
                weights_use.append(wt)
            if wb > 0.0 and gbr_model is not None:
                preds_list.append(gbr_model.predict(xt))
                weights_use.append(wb)
            blended = blend_quantile_predictions(preds_list, weights_use)
        oil_q, wc_q = invert_predictions(
            blended, meta_te, target_mode=target_mode, wc_target_mode=wc_target_mode
        )
        p_oil = oil_q[:, 1]
        p_wc = wc_q[:, 1]
        o_errs, w_errs = [], []
        for _, idx_w in well_indices.items():
            yo = meta_te["oil_actual"].to_numpy()[idx_w]
            yw = meta_te["wc_actual"].to_numpy()[idx_w]
            o_errs.append(mean_absolute_error(yo, p_oil[idx_w]) / yo.mean() * 100.0)
            w_errs.append(mean_absolute_error(yw, p_wc[idx_w]) * 100.0)
        return float(np.mean(o_errs)), float(np.mean(w_errs))

    base_oil, base_wc = _eval_blend(X_seq_te, static_te, X_tab_te)
    rng = np.random.default_rng(seed)
    rows = []
    for gname, info in feature_groups.items():
        seq_cols: List[int] = info["seq"]  # type: ignore[assignment]
        stat_cols: List[int] = info["stat"]  # type: ignore[assignment]
        tab_cols: List[str] = info["tab"]  # type: ignore[assignment]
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
                "Delta Oil Err (%)": float(np.mean(d_oil)),
                "Oil Std (%)": float(np.std(d_oil)),
                "Delta WC Err (pts)": float(np.mean(d_wc)),
                "WC Std (pts)": float(np.std(d_wc)),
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
    oil_pruning_preset: Optional[str] = None,
    wc_pruning_preset: Optional[str] = None,
    gru_oil_models: Optional[Sequence[nn.Module]] = None,
    gru_wc_models: Optional[Sequence[nn.Module]] = None,
    custom_pruning_spec: Optional[Dict[str, Any]] = None,
    wc_target_mode: str = "anchor_delta",
) -> pd.DataFrame:
    """Step 7A: Within-well grouped permutation importance on the flagship P50 ensemble."""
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

    def _eval_ensemble(xs: np.ndarray, st: np.ndarray) -> Tuple[float, float]:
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
            eo = np.sort(np.mean([predict_torch_model(m, xs_o, st_o, device)[0] for m in gru_oil_models], axis=0), axis=-1)
            ew = np.sort(np.mean([predict_torch_model(m, xs_w, st_w, device)[0] for m in gru_wc_models], axis=0), axis=-1)
            ens = np.stack([eo, ew], axis=1)
        else:
            raw_preds = [predict_torch_model(m, xs, st, device)[0] for m in models]
            ens = np.sort(np.mean(raw_preds, axis=0), axis=-1)
        oil_q, wc_q = invert_predictions(
            ens, meta_te, target_mode=target_mode, wc_target_mode=wc_target_mode
        )
        p_oil = oil_q[:, 1]
        p_wc = wc_q[:, 1]
        o_errs, w_errs = [], []
        for w, idx_w in well_indices.items():
            yo = meta_te["oil_actual"].to_numpy()[idx_w]
            yw = meta_te["wc_actual"].to_numpy()[idx_w]
            o_errs.append(mean_absolute_error(yo, p_oil[idx_w]) / yo.mean() * 100.0)
            w_errs.append(mean_absolute_error(yw, p_wc[idx_w]) * 100.0)
        return float(np.mean(o_errs)), float(np.mean(w_errs))

    base_oil, base_wc = _eval_ensemble(X_seq_te, static_te)
    rng = np.random.default_rng(seed)
    rows = []
    for gname, info in feature_groups.items():
        seq_cols: List[int] = info["seq"]  # type: ignore[assignment]
        stat_cols: List[int] = info["stat"]  # type: ignore[assignment]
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
                "Delta Oil Err (%)": float(np.mean(d_oil)),
                "Oil Std (%)": float(np.std(d_oil)),
                "Delta WC Err (pts)": float(np.mean(d_wc)),
                "WC Std (pts)": float(np.std(d_wc)),
                "Baseline Oil Err (%)": base_oil,
                "Baseline WC Err (pts)": base_wc,
            }
        )

    return pd.DataFrame(rows).sort_values("Delta Oil Err (%)", ascending=False).reset_index(drop=True)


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
        Y_all = make_targets(ds_f.meta, target_mode=target_mode, wc_target_mode=wc_target_mode)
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
                        seed=sd + (1000 if t_name == "wc" else 0),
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
                "df": _preds_to_df(meta_va, reg_va, pred_q, target_mode=target_mode, wc_target_mode=wc_target_mode),
            }
        )
    return results


def run_phase2_cv(
    prod_all: pd.DataFrame,
    field_wi_df: pd.DataFrame,
    cfg: PipelineConfig,
    smoke: bool = False,
    resume: bool = False,
    sync_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Workstream 2A + 2B strictly pre-cutoff CV (< 2015-06-01) with atomic `--resume` checkpointing."""
    device = resolve_device(cfg.model.device)
    cfg.paths.ensure_dirs()
    tc = pd.Timestamp(cfg.splits.test_cutoff)

    cv_seeds = (42,) if smoke else cfg.model.horizon_seeds
    max_ep = 3 if smoke else cfg.model.horizon_max_epochs
    es_pat = 2 if smoke else cfg.model.horizon_early_stop_patience
    lr_pat = 1 if smoke else cfg.model.horizon_lr_patience
    target_mode = cfg.features.target_mode
    feat_set = cfg.features.feature_set
    wg = float(cfg.model.blend_gru_weight)
    wt = float(cfg.model.blend_tcn_weight)
    wb = float(cfg.model.blend_gbr_weight)
    if wg + wt + wb <= 0:
        wg, wt, wb = 0.5, 0.25, 0.25

    ds = build_horizon_dataset(
        prod_all,
        field_wi_df,
        horizon_days=cfg.features.horizon_days,
        feature_set=feat_set,
        seq_len=cfg.features.seq_len,
        lag_tolerance_days=cfg.features.lag_tolerance_days,
        min_well_samples=cfg.features.min_well_samples,
        min_on_stream_hrs=cfg.features.min_on_stream_hrs,
        excluded_producers=cfg.features.excluded_producers,
    )
    folds = _build_cv_folds(ds, cfg)
    fold_sum_df, fold_counts_str = _make_fold_count_summary(ds, folds)
    fold_well_cols = _fold_well_columns(fold_sum_df)

    ckpt_dir = cfg.paths.models_dir / "phase2_cv_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _run_or_load_variant(
        name: str,
        decoupled: bool,
        pruning: str,
        monotonic: bool,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        sig = (
            f"v={name}|tm={target_mode}|fs={feat_set}|dec={decoupled}|pr={pruning}|"
            f"mono={monotonic}|folds={cfg.splits.cv_val_starts}|seeds={cv_seeds}|ep={max_ep}|smoke={smoke}"
        )
        sig_hash = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:16]
        ckpt_path = ckpt_dir / f"{name}.pkl"
        if resume:
            hydrate_artifact(ckpt_path, cfg.paths.models_dir, sync_dir)
            if ckpt_path.exists():
                try:
                    payload = joblib.load(ckpt_path)
                    if payload.get("sig_hash") == sig_hash:
                        print(f"  [resume] Loaded Phase 2 CV variant '{name}' from {ckpt_path.name}", flush=True)
                        return payload["gru"], payload["tcn"], payload["gbr"]
                except (OSError, ValueError, KeyError, EOFError, pickle.UnpicklingError) as exc:
                    warnings.warn(
                        f"Failed to load Phase 2 CV checkpoint {ckpt_path}: {type(exc).__name__}: {exc}. Recomputing.",
                        UserWarning,
                        stacklevel=2,
                    )

        print(
            f"  [Phase2 CV] Running '{name}' (decoupled={decoupled}, pruning={pruning}, "
            f"monotonic={monotonic}, folds={len(folds)}, seeds={list(cv_seeds)}, ep={max_ep})",
            flush=True,
        )
        gru_cv = _run_cv_neural_variant(
            ds, folds, cfg, device, target_mode, "gru", cv_seeds,
            decoupled_targets=decoupled, pruning_preset=pruning, monotonic_quantiles=monotonic,
            max_epochs=max_ep, early_stop_patience=es_pat, lr_patience=lr_pat,
        )
        tcn_cv = _run_cv_neural_variant(
            ds, folds, cfg, device, target_mode, "tcn", cv_seeds,
            decoupled_targets=decoupled, pruning_preset=pruning, monotonic_quantiles=monotonic,
            max_epochs=max_ep, early_stop_patience=es_pat, lr_patience=lr_pat,
        )
        gbr_cv = _run_cv_neural_variant(
            ds, folds, cfg, device, target_mode, "gbr", cv_seeds,
            decoupled_targets=decoupled, pruning_preset=pruning, monotonic_quantiles=False,
        )
        atomic_save_joblib({"sig_hash": sig_hash, "gru": gru_cv, "tcn": tcn_cv, "gbr": gbr_cv}, ckpt_path)
        sync_artifact(ckpt_path, cfg.paths.models_dir, sync_dir)
        return gru_cv, tcn_cv, gbr_cv

    print("\n=== Phase 2A — Pre-Cutoff Ablation CV (Decoupled + Pruning + Monotonic Quantiles) ===", flush=True)
    if smoke:
        variant_specs = [
            ("joint_v1", False, "none", False),
            ("decoupled_prune_light", True, "prune_light", False),
            ("decoupled_prune_light_monotonic", True, "prune_light", True),
        ]
    else:
        variant_specs = [
            ("joint_v1", False, "none", False),
            ("decoupled_full", True, "none", False),
            ("decoupled_prune_light", True, "prune_light", False),
            ("decoupled_prune_moderate", True, "prune_moderate", False),
            ("decoupled_prune_aggressive", True, "prune_aggressive", False),
            ("decoupled_full_monotonic", True, "none", True),
        ]

    ablation_rows: List[Dict[str, Any]] = []
    blend_oof_by_variant: Dict[str, List[pd.DataFrame]] = {}
    spec_by_name: Dict[str, Tuple[bool, str, bool]] = {}

    def _eval_and_record(name: str, decoupled: bool, pruning: str, monotonic: bool) -> Dict[str, Any]:
        gru_cv, tcn_cv, gbr_cv = _run_or_load_variant(name, decoupled, pruning, monotonic)
        blend_dfs = []
        for rg, rt, rb in zip(gru_cv, tcn_cv, gbr_cv):
            bq = blend_quantile_predictions(
                [rg["pred_q_raw"], rt["pred_q_raw"], rb["pred_q_raw"]],
                [wg, wt, wb],
            )
            blend_dfs.append(_preds_to_df(rg["meta_va"], rg["reg_va"], bq, target_mode=target_mode))

        row_b = _eval_oof_bundle(blend_dfs, "Phase2A_Blend", name, fold_counts_str, fold_well_cols)
        row_b["decoupled_targets"] = decoupled
        row_b["pruning_preset"] = pruning
        row_b["monotonic_quantiles"] = monotonic
        ablation_rows.append(row_b)

        row_g = _eval_oof_bundle([r["df"] for r in gru_cv], "Phase2A_GRU", f"{name}_gru", fold_counts_str, fold_well_cols)
        row_g["decoupled_targets"] = decoupled
        row_g["pruning_preset"] = pruning
        row_g["monotonic_quantiles"] = monotonic
        ablation_rows.append(row_g)

        blend_oof_by_variant[name] = blend_dfs
        spec_by_name[name] = (decoupled, pruning, monotonic)
        print(
            f"    -> {name:32s} | Blend Oil={row_b['oil_all_pct']:.2f}% | WC={row_b['wc_all_pts']:.2f} pts "
            f"| OilWk={row_b['oil_winkler']:.3f} | WCWk={row_b['wc_winkler']:.3f} "
            f"|| GRU Oil={row_g['oil_all_pct']:.2f}% | WC={row_g['wc_all_pts']:.2f} pts",
            flush=True,
        )
        return row_b

    blend_rows: Dict[str, Dict[str, Any]] = {}
    for vname, dec, pr, mono in variant_specs:
        blend_rows[vname] = _eval_and_record(vname, dec, pr, mono)

    # Full mode: also test monotonic_quantiles=True on best pruned preset (if different from 'none')
    if not smoke:
        pruned_names = ["decoupled_prune_light", "decoupled_prune_moderate", "decoupled_prune_aggressive"]
        best_pruned = min(
            pruned_names,
            key=lambda n: blend_rows[n]["oil_all_pct"] + 2.0 * blend_rows[n]["wc_all_pts"],
        )
        mono_name = f"{best_pruned}_monotonic"
        pr_preset = spec_by_name[best_pruned][1]
        blend_rows[mono_name] = _eval_and_record(mono_name, True, pr_preset, True)

    # Strict pre-cutoff promotion gate vs joint_v1
    base_row = blend_rows["joint_v1"]

    def _comp_score(r: Dict[str, Any]) -> float:
        return float(r["oil_all_pct"] + 2.0 * r["wc_all_pts"])

    def _wk_score(r: Dict[str, Any]) -> float:
        return float(r["oil_winkler"] + 5.0 * r["wc_winkler"])

    s_base = _comp_score(base_row)
    w_base = _wk_score(base_row)
    eligible = []
    for vname, r in blend_rows.items():
        if vname == "joint_v1":
            continue
        p50_win = (
            (_comp_score(r) < s_base - 0.05)
            and (r["oil_all_pct"] <= base_row["oil_all_pct"] + 0.15)
            and (r["wc_all_pts"] <= base_row["wc_all_pts"] + 0.05)
        )
        wk_win = (
            (r["oil_all_pct"] <= base_row["oil_all_pct"] + 0.05)
            and (r["wc_all_pts"] <= base_row["wc_all_pts"] + 0.02)
            and (_wk_score(r) < w_base - 0.02)
        )
        if p50_win or wk_win:
            eligible.append((vname, _comp_score(r), _wk_score(r)))

    if eligible:
        eligible.sort(key=lambda x: (round(x[1], 2), x[2]))
        winner_name = eligible[0][0]
        promo_reason = "Promoted over joint_v1 on pre-cutoff CV."
    else:
        winner_name = "joint_v1"
        promo_reason = "Retained joint_v1 baseline (no decoupled/pruned/monotonic candidate cleared promotion gate)."

    win_dec, win_pr, win_mono = spec_by_name[winner_name]
    win_row = blend_rows[winner_name]
    promo_note = (
        f"{promo_reason} Winner={winner_name} (decoupled={win_dec}, pruning={win_pr}, monotonic={win_mono}): "
        f"Oil={win_row['oil_all_pct']:.2f}% (vs {base_row['oil_all_pct']:.2f}%), "
        f"WC={win_row['wc_all_pts']:.2f} pts (vs {base_row['wc_all_pts']:.2f}), "
        f"OilWk={win_row['oil_winkler']:.3f} (vs {base_row['oil_winkler']:.3f}), "
        f"WCWk={win_row['wc_winkler']:.3f} (vs {base_row['wc_winkler']:.3f})."
    )
    print(f"\n  -> Phase 2A Gate: {promo_note}", flush=True)

    # Re-check CQR+ACI on winning variant & persist full 3-fold OOF predictions for Portfolio MC (2C)
    win_folds = blend_oof_by_variant[winner_name]
    if len(win_folds) >= 3:
        oof_f12: Optional[pd.DataFrame] = pd.concat(win_folds[:-1], ignore_index=True)
        oof_f3 = win_folds[-1].copy()
    else:
        oof_f12 = None
        oof_f3 = win_folds[-1].copy()
    oof_all = pd.concat(win_folds, ignore_index=True).sort_values(["well", "target_date"]).reset_index(drop=True)
    assert oof_all["target_date"].max() < tc, "Pre-cutoff leakage in Phase 2 OOF bundle!"

    best_cal = (cfg.calibration.aci_gamma, cfg.calibration.min_hist, cfg.calibration.max_hist, oof_f12 is not None, False)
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
                        oc = float(np.mean([((g["oil_actual"] >= g["oil_P90_cal"]) & (g["oil_actual"] <= g["oil_P10_cal"])).mean() * 100.0 for _, g in cal_f3.groupby("well")]))
                        wc = float(np.mean([((g["wc_actual"] >= g["wc_P90_cal"]) & (g["wc_actual"] <= g["wc_P10_cal"])).mean() * 100.0 for _, g in cal_f3.groupby("well")]))
                        owk = float(np.mean([winkler_interval_score(np.log(g["oil_actual"].clip(lower=1.0)), np.log(g["oil_P90_cal"].clip(lower=1.0)), np.log(g["oil_P10_cal"].clip(lower=1.0)), alpha=cfg.calibration.alpha) for _, g in cal_f3.groupby("well")]))
                        wwk = float(np.mean([winkler_interval_score(g["wc_actual"], g["wc_P90_cal"], g["wc_P10_cal"], alpha=cfg.calibration.alpha) for _, g in cal_f3.groupby("well")]))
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
    assert cv_oof_cal["target_date"].max() < tc
    model_label_str = f"blend_gru{int(wg*100)}_tcn{int(wt*100)}_gbr{int(wb*100)}_{winner_name}"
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
    atomic_save_csv(oof_val_df, cfg.paths.tables_dir / "step6_portfolio_mc_oof_validation.csv")

    # Save Phase 2A CV table
    p2_cv_df = pd.DataFrame(ablation_rows)
    p2_cv_path = cfg.paths.tables_dir / "phase2_cv_experiments.csv"
    atomic_save_csv(p2_cv_df, p2_cv_path)

    # Workstream 2B — Stage-1 Calendar-Day Uptime Pre-Cutoff CV
    print("\n=== Phase 2B — Calendar-Day Stage-1 Uptime Pre-Cutoff CV ===", flush=True)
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
    print(uptime_cv_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"), flush=True)
    print(f"  -> Stage-1 Uptime selected={up_sel} (best_ml={up_best_ml}, best_naive={up_best_naive})", flush=True)

    # Update selected_config.json atomically
    sel_path = cfg.paths.tables_dir / "selected_config.json"
    selected: Dict[str, Any] = {}
    if sel_path.exists():
        with open(sel_path, "r", encoding="utf-8") as fh:
            selected = json.load(fh)
    selected.update(
        {
            "target_mode": target_mode,
            "feature_set": feat_set,
            "model_family": cfg.model.model_family,
            "model_label": model_label_str,
            "blend_gru_weight": float(wg),
            "blend_tcn_weight": float(wt),
            "blend_gbr_weight": float(wb),
            "decoupled_targets": bool(win_dec),
            "pruning_preset": str(win_pr),
            "monotonic_quantiles": bool(win_mono),
            "aci_gamma": float(best_gamma),
            "min_hist": int(best_min_h),
            "max_hist": int(best_max_h),
            "causal_val_warmup": bool(best_warm),
            "asymmetric": bool(best_asym),
            "uptime_model_selected": up_sel,
            "uptime_ml_model": up_best_ml,
            "uptime_naive_model": up_best_naive,
            "phase2_promotion_note": promo_note,
            "cv_selection_note": "Selected strictly on expanding pre-cutoff CV (< 2015-06-01).",
        }
    )
    atomic_write_json(selected, sel_path)
    return {
        "selected": selected,
        "phase2_cv_df": p2_cv_df,
        "uptime_cv_df": uptime_cv_df,
        "cv_oof_df": cv_oof_cal,
    }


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


def evaluate_h90_promotion_gate(h90_df: pd.DataFrame) -> Dict[str, Any]:
    """Evaluate pre-cutoff H=90 promotion gate strictly from `phase3_cv_h90.csv`.

    Promotes the top `v3_crm_physics` H=90 candidate into `h90_config` ONLY when it
    strictly beats `joint_v1_baseline_h90` on ALL 4 metrics: Oil WAPE, WC MAE,
    Oil Winkler, and WC Winkler.
    """
    if h90_df is None or len(h90_df) == 0 or "variant" not in h90_df.columns:
        return {"h90_promoted": False, "h90_promotion_note": "No phase3_cv_h90 results available."}

    base_sub = h90_df[h90_df["variant"].astype(str) == "joint_v1_baseline_h90"]
    cand_sub = h90_df[
        ~h90_df["variant"].astype(str).isin(("joint_v1_baseline_h90", "crmp_koval_physics_h90"))
    ]
    if len(base_sub) == 0 or len(cand_sub) == 0:
        return {
            "h90_promoted": False,
            "h90_promotion_note": "Missing joint_v1_baseline_h90 or physics candidate row in phase3_cv_h90.csv.",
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

    h90_fs = _str_val(cand, "feature_set", "v3_crm_physics")
    h90_dec = _bool_val(cand, "decoupled_targets", False)
    h90_opr = _str_val(cand, "oil_pruning_preset", "none")
    h90_wpr = _str_val(cand, "wc_pruning_preset", "none")
    h90_omono = _bool_val(cand, "oil_monotonic_quantiles", False)
    h90_wmono = _bool_val(cand, "wc_monotonic_quantiles", False)
    h90_wreg = _float_val(cand, "wc_physics_reg_weight", 0.0)
    h90_wctm = _str_val(cand, "wc_target_mode", "anchor_delta")

    h90_cfg = {
        "config_label": cfg_label,
        "feature_set": h90_fs,
        "decoupled_targets": h90_dec,
        "oil_pruning_preset": h90_opr,
        "wc_pruning_preset": h90_wpr,
        "oil_monotonic_quantiles": h90_omono,
        "wc_monotonic_quantiles": h90_wmono,
        "wc_physics_reg_weight": h90_wreg,
        "wc_target_mode": h90_wctm,
        "source": "phase3_cv_h90.csv",
    }
    note = (
        f"Promoted {cfg_label} for H=90 strictly on pre-cutoff phase3_cv_h90.csv (beat joint_v1_baseline_h90 on all 4 metrics): "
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
)


def _clear_stale_h90_selected_keys(selected: Dict[str, Any], h90_gate: Dict[str, Any]) -> None:
    """Remove stale H=90 routing keys from `selected` whenever `h90_promoted` is False."""
    if not h90_gate.get("h90_promoted"):
        for k in _H90_STALE_SELECTED_KEYS:
            selected.pop(k, None)


def merge_step7b_horizons_df(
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


def run_phase3_cv(
    prod_all: pd.DataFrame,
    field_wi_df: pd.DataFrame,
    inj_df: pd.DataFrame,
    cfg: PipelineConfig,
    smoke: bool = False,
    resume: bool = False,
    sync_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Workstream 3A-3: Strictly pre-cutoff CRMP+Koval physics hybrid & asymmetric decoupled CV ablation.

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

    # Derive zero-snooping cv_derived pruning spec strictly from pre-cutoff CV (< test_cutoff)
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
    print(f"\n=== Phase 3A — Pre-Cutoff CV Feature-Group Importance (< {cfg.splits.test_cutoff}) ===", flush=True)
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
        f"\n=== Phase 3A — Fitting Per-Fold CRMP + Koval Strictly < fold_val_start "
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
    fold_ds_v3: List[HorizonDataset] = []
    for f, (crmp_f, koval_f) in zip(folds, fold_phys_models):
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
        print(f"  Fold {f['fold']} (< {f['val_start']}): built v3_crm_physics ({len(ds_f.seq_feature_names)} seq, {len(ds_f.static_feature_names)} static, {len(ds_f.X_tab.columns)} tab)", flush=True)

    # Evaluate standalone CRMP + Koval physics baseline across identical pre-cutoff CV folds
    def _eval_standalone_physics(
        ds_ref: HorizonDataset,
        folds_ref: List[Dict[str, Any]],
        phys_models_ref: List[Tuple[CRMPModel, KovalFractionalFlowModel]],
    ) -> List[pd.DataFrame]:
        out_dfs = []
        for f, (crmp_f, koval_f) in zip(folds_ref, phys_models_ref):
            meta_va = ds_ref.meta.loc[f["val_m"]].copy().reset_index(drop=True)
            reg_ser = ds_ref.meta.loc[f["outer_tr"]].groupby("well")["shut_in_30d_lag"].mean()
            reg_map = {w: ("Cyclic" if float(r) >= cfg.features.regime_shutin_threshold else "Continuous") for w, r in reg_ser.items()}
            phys_va = predict_crmp_koval_baseline(meta_va, prod_all, inj_df, crmp_f, koval_f)
            df_p = meta_va[["well", "target_date", "lag_date", "oil_actual", "wc_actual", "anchor_oil", "anchor_wc", "last_oil", "last_wc"]].copy()
            df_p.insert(1, "regime", meta_va["well"].map(reg_map).fillna("Continuous").to_numpy())
            o_p = phys_va["crm_q_oil_pred"].to_numpy(dtype=np.float64)
            w_p = phys_va["koval_wc_pred"].to_numpy(dtype=np.float64)
            for lbl in ("P90_low", "P50_mid", "P10_high"):
                df_p[f"oil_{lbl}"] = o_p
                df_p[f"wc_{lbl}"] = w_p
            out_dfs.append(df_p)
        return out_dfs

    ckpt_dir = cfg.paths.models_dir / "phase3_cv_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _run_or_load_p3(
        name: str,
        feat_set: str,
        ds_base: HorizonDataset,
        folds_ref: List[Dict[str, Any]],
        fold_ds_ref: Optional[List[HorizonDataset]],
        decoupled: bool,
        oil_pr: str,
        wc_pr: str,
        oil_mono: bool,
        wc_mono: bool,
        wc_phys_reg: float,
        horizon_tag: str = "H30",
        wc_target_mode: str = "anchor_delta",
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        sig = (
            f"p3={horizon_tag}|v={name}|tm={target_mode}|wctm={wc_target_mode}|fs={feat_set}|dec={decoupled}|"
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
                        print(f"  [resume] Loaded Phase 3A CV '{horizon_tag}/{name}' from {ckpt_path.name}", flush=True)
                        return payload["gru"], payload["tcn"], payload["gbr"]
                except (OSError, ValueError, KeyError, EOFError, pickle.UnpicklingError) as exc:
                    warnings.warn(
                        f"Failed to load Phase 3A CV checkpoint {ckpt_path}: {type(exc).__name__}: {exc}. Recomputing.",
                        UserWarning,
                        stacklevel=2,
                    )

        print(
            f"  [Phase3A CV {horizon_tag}] Running '{name}' (fs={feat_set}, dec={decoupled}, wctm={wc_target_mode}, "
            f"oil={oil_pr}/mono={oil_mono}, wc={wc_pr}/mono={wc_mono}, physreg={wc_phys_reg}, "
            f"folds={len(folds_ref)}, seeds={list(cv_seeds)}, ep={max_ep})",
            flush=True,
        )
        gru_cv = _run_cv_neural_variant(
            ds_base, folds_ref, cfg, device, target_mode, "gru", cv_seeds,
            decoupled_targets=decoupled, pruning_preset="none", monotonic_quantiles=False,
            oil_pruning_preset=oil_pr, wc_pruning_preset=wc_pr,
            oil_monotonic_quantiles=oil_mono, wc_monotonic_quantiles=wc_mono,
            wc_physics_reg_weight=wc_phys_reg, fold_datasets=fold_ds_ref,
            max_epochs=max_ep, early_stop_patience=es_pat, lr_patience=lr_pat,
            wc_target_mode=wc_target_mode,
            custom_pruning_spec=cv_pruning_spec,
        )
        tcn_cv = _run_cv_neural_variant(
            ds_base, folds_ref, cfg, device, target_mode, "tcn", cv_seeds,
            decoupled_targets=decoupled, pruning_preset="none", monotonic_quantiles=False,
            oil_pruning_preset=oil_pr, wc_pruning_preset=wc_pr,
            oil_monotonic_quantiles=oil_mono, wc_monotonic_quantiles=wc_mono,
            wc_physics_reg_weight=wc_phys_reg, fold_datasets=fold_ds_ref,
            max_epochs=max_ep, early_stop_patience=es_pat, lr_patience=lr_pat,
            wc_target_mode=wc_target_mode,
            custom_pruning_spec=cv_pruning_spec,
        )
        gbr_cv = _run_cv_neural_variant(
            ds_base, folds_ref, cfg, device, target_mode, "gbr", cv_seeds,
            decoupled_targets=decoupled, pruning_preset="none", monotonic_quantiles=False,
            oil_pruning_preset=oil_pr, wc_pruning_preset=wc_pr,
            oil_monotonic_quantiles=False, wc_monotonic_quantiles=False,
            wc_physics_reg_weight=0.0, fold_datasets=fold_ds_ref,
            wc_target_mode=wc_target_mode,
            custom_pruning_spec=cv_pruning_spec,
        )
        atomic_save_joblib({"sig_hash": sig_hash, "gru": gru_cv, "tcn": tcn_cv, "gbr": gbr_cv}, ckpt_path)
        sync_artifact(ckpt_path, cfg.paths.models_dir, sync_dir)
        return gru_cv, tcn_cv, gbr_cv

    # Sprint v0.6.0-B zero-snooping H=30 CV grid:
    # (name, feat_set, decoupled, oil_pr, wc_pr, oil_mono, wc_mono, wc_phys_reg, wc_target_mode)
    variant_specs = [
        ("joint_v1_baseline", "v1_baseline", False, "none", "none", False, False, 0.0, "anchor_delta"),
        ("joint_v3_crm_physics", "v3_crm_physics", False, "none", "none", False, False, 0.0, "anchor_delta"),
        ("asym_decoupled_v1", "v1_baseline", True, "cv_derived", "none", True, False, 0.0, "anchor_delta"),
        ("asym_decoupled_v3_crm", "v3_crm_physics", True, "cv_derived", "none", True, False, 0.0, "anchor_delta"),
        ("asym_decoupled_v3_crm_physreg", "v3_crm_physics", True, "cv_derived", "none", True, False, 2.0, "anchor_delta"),
        ("asym_decoupled_v3_crm_koval_resid", "v3_crm_physics", True, "cv_derived", "none", True, False, 0.0, "koval_residual"),
    ]

    ablation_rows: List[Dict[str, Any]] = []
    blend_oof_by_variant: Dict[str, List[pd.DataFrame]] = {}
    blend_rows: Dict[str, Dict[str, Any]] = {}
    spec_by_name: Dict[str, Tuple[str, bool, str, str, bool, bool, float, str]] = {}

    # Standalone physics reference row (non-promotable)
    phys_dfs_h30 = _eval_standalone_physics(ds_v1, folds, fold_phys_models)
    phys_row_h30 = _eval_oof_bundle(phys_dfs_h30, "Phase3A_PhysicsBaseline", "crmp_koval_physics", fold_counts_str, fold_well_cols)
    phys_row_h30.update({
        "horizon_days": int(cfg.features.horizon_days),
        "feature_set": "v3_crm_physics",
        "decoupled_targets": False,
        "oil_pruning_preset": "none",
        "wc_pruning_preset": "none",
        "oil_monotonic_quantiles": False,
        "wc_monotonic_quantiles": False,
        "wc_physics_reg_weight": 0.0,
        "wc_target_mode": "anchor_delta",
    })
    ablation_rows.append(phys_row_h30)
    print(
        f"    [Standalone Physics H={cfg.features.horizon_days}d] CRMP+Koval Oil={phys_row_h30['oil_all_pct']:.2f}% "
        f"(Naive={phys_row_h30['oil_naive_all_pct']:.2f}%) | WC={phys_row_h30['wc_all_pts']:.2f} pts (Naive={phys_row_h30['wc_naive_all_pts']:.2f})",
        flush=True,
    )

    print(f"\n=== Phase 3A — Pre-Cutoff H={cfg.features.horizon_days}d Ablation CV (< {cfg.splits.test_cutoff}) ===", flush=True)
    for vname, fs, dec, opr, wpr, omono, wmono, wreg, wctm in variant_specs:
        fds = fold_ds_v3 if fs == "v3_crm_physics" else None
        gru_cv, tcn_cv, gbr_cv = _run_or_load_p3(
            vname, fs, ds_v1, folds, fds, dec, opr, wpr, omono, wmono, wreg,
            horizon_tag=f"H{cfg.features.horizon_days}", wc_target_mode=wctm,
        )
        blend_dfs = []
        for rg, rt, rb in zip(gru_cv, tcn_cv, gbr_cv):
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
        row_b = _eval_oof_bundle(blend_dfs, "Phase3A_Blend", vname, fold_counts_str, fold_well_cols)
        row_b.update(meta_cols)
        ablation_rows.append(row_b)

        row_g = _eval_oof_bundle([r["df"] for r in gru_cv], "Phase3A_GRU", f"{vname}_gru", fold_counts_str, fold_well_cols)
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

    def _comp_score(r: Dict[str, Any]) -> float:
        return float(r["oil_all_pct"] + 2.0 * r["wc_all_pts"])

    def _wk_score(r: Dict[str, Any]) -> float:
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
        promo_reason = "Promoted over joint_v1_baseline on pre-cutoff Phase 3A CV."
    else:
        winner_name = "joint_v1_baseline"
        promo_reason = "Retained joint_v1_baseline (no Phase 3A candidate cleared promotion gate without Winkler degradation)."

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
    print(f"\n  -> Phase 3A Gate: {promo_note}", flush=True)

    # Dedicated H=90 pre-cutoff CV check: top v3_crm_physics candidate vs joint_v1_baseline + CRMP+Koval
    print(f"\n=== Phase 3A — Dedicated H=90 Pre-Cutoff CV Check (< {cfg.splits.test_cutoff}) ===", flush=True)
    v3_candidates = [n for n, sp in spec_by_name.items() if sp[0] == "v3_crm_physics"]
    top_v3_name = min(v3_candidates, key=lambda n: _comp_score(blend_rows[n]))
    top_v3_spec = spec_by_name[top_v3_name]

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
    fold_ds_v3_h90: List[HorizonDataset] = []
    for f, (crmp_f, koval_f) in zip(folds_h90, fold_phys_h90):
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

    h90_rows: List[Dict[str, Any]] = []
    phys_dfs_h90 = _eval_standalone_physics(ds_v1_h90, folds_h90, fold_phys_h90)
    pr90 = _eval_oof_bundle(phys_dfs_h90, "Phase3A_H90_Check", "crmp_koval_physics_h90", fstr_h90, fcols_h90)
    pr90.update({"horizon_days": 90, "feature_set": "v3_crm_physics"})
    h90_rows.append(pr90)
    ablation_rows.append(pr90)

    h90_candidates = [
        ("joint_v1_baseline_h90", ("v1_baseline", False, "none", "none", False, False, 0.0, "anchor_delta"), None),
        (f"{top_v3_name}_h90", top_v3_spec, fold_ds_v3_h90),
        (
            "joint_v3_crm_koval_resid_h90",
            ("v3_crm_physics", False, "none", "none", False, False, 0.0, "koval_residual"),
            fold_ds_v3_h90,
        ),
        (
            "decoupled_v3_crm_koval_resid_h90",
            ("v3_crm_physics", True, "cv_derived", "none", True, False, 0.0, "koval_residual"),
            fold_ds_v3_h90,
        ),
    ]
    seen_h90_names = set()
    seen_h90_specs = set()
    for cname, csp, fds90 in h90_candidates:
        if cname in seen_h90_names or csp in seen_h90_specs:
            continue
        seen_h90_names.add(cname)
        seen_h90_specs.add(csp)
        fs90, dec90, opr90, wpr90, omono90, wmono90, wreg90, wctm90 = csp
        g90, t90, b90 = _run_or_load_p3(
            cname, fs90, ds_v1_h90, folds_h90, fds90, dec90, opr90, wpr90, omono90, wmono90, wreg90,
            horizon_tag="H90", wc_target_mode=wctm90,
        )
        dfs90 = [
            _preds_to_df(
                rg["meta_va"],
                rg["reg_va"],
                blend_quantile_predictions([rg["pred_q_raw"], rt["pred_q_raw"], rb["pred_q_raw"]], [wg, wt, wb]),
                target_mode=target_mode,
                wc_target_mode=wctm90,
            )
            for rg, rt, rb in zip(g90, t90, b90)
        ]
        r90 = _eval_oof_bundle(dfs90, "Phase3A_H90_Check", cname, fstr_h90, fcols_h90)
        r90.update({
            "horizon_days": 90,
            "feature_set": fs90,
            "decoupled_targets": dec90,
            "oil_pruning_preset": opr90,
            "wc_pruning_preset": wpr90,
            "oil_monotonic_quantiles": omono90,
            "wc_monotonic_quantiles": wmono90,
            "wc_physics_reg_weight": wreg90,
            "wc_target_mode": wctm90,
        })
        h90_rows.append(r90)
        ablation_rows.append(r90)
        print(
            f"    [H=90] {cname:34s} | Oil={r90['oil_all_pct']:.2f}% (Naive={r90['oil_naive_all_pct']:.2f}%) "
            f"| WC={r90['wc_all_pts']:.2f} pts (Naive={r90['wc_naive_all_pts']:.2f}) | OilWk={r90['oil_winkler']:.3f}",
            flush=True,
        )

    h90_df = pd.DataFrame(h90_rows)
    atomic_save_csv(h90_df, cfg.paths.tables_dir / "phase3_cv_h90.csv")
    h90_gate = evaluate_h90_promotion_gate(h90_df)
    print(f"  -> Phase 3A H=90 Gate: {h90_gate['h90_promotion_note']}", flush=True)

    # Save full Phase 3A ablation table
    p3_cv_df = pd.DataFrame(ablation_rows)
    atomic_save_csv(p3_cv_df, cfg.paths.tables_dir / "phase3_cv_experiments.csv")

    # Re-check CQR+ACI on winning H=30 variant & persist full OOF predictions for Portfolio MC
    win_folds = blend_oof_by_variant[winner_name]
    if len(win_folds) >= 3:
        oof_f12: Optional[pd.DataFrame] = pd.concat(win_folds[:-1], ignore_index=True)
        oof_f3 = win_folds[-1].copy()
    else:
        oof_f12 = None
        oof_f3 = win_folds[-1].copy()
    oof_all = pd.concat(win_folds, ignore_index=True).sort_values(["well", "target_date"]).reset_index(drop=True)
    assert oof_all["target_date"].max() < tc, "Pre-cutoff leakage in Phase 3A OOF bundle!"

    best_cal = (cfg.calibration.aci_gamma, cfg.calibration.min_hist, cfg.calibration.max_hist, oof_f12 is not None, False)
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
                        oc = float(np.mean([((g["oil_actual"] >= g["oil_P90_cal"]) & (g["oil_actual"] <= g["oil_P10_cal"])).mean() * 100.0 for _, g in cal_f3.groupby("well")]))
                        wc = float(np.mean([((g["wc_actual"] >= g["wc_P90_cal"]) & (g["wc_actual"] <= g["wc_P10_cal"])).mean() * 100.0 for _, g in cal_f3.groupby("well")]))
                        owk = float(np.mean([winkler_interval_score(np.log(g["oil_actual"].clip(lower=1.0)), np.log(g["oil_P90_cal"].clip(lower=1.0)), np.log(g["oil_P10_cal"].clip(lower=1.0)), alpha=cfg.calibration.alpha) for _, g in cal_f3.groupby("well")]))
                        wwk = float(np.mean([winkler_interval_score(g["wc_actual"], g["wc_P90_cal"], g["wc_P10_cal"], alpha=cfg.calibration.alpha) for _, g in cal_f3.groupby("well")]))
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
    model_label_str = f"blend_gru{int(wg*100)}_tcn{int(wt*100)}_gbr{int(wb*100)}_{winner_name}"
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
    atomic_save_csv(oof_val_df, cfg.paths.tables_dir / "step6_portfolio_mc_oof_validation.csv")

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

    sel_path = cfg.paths.tables_dir / "selected_config.json"
    selected: Dict[str, Any] = {}
    if sel_path.exists():
        with open(sel_path, "r", encoding="utf-8") as fh:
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
            "uptime_model_selected": up_sel,
            "uptime_ml_model": up_best_ml,
            "uptime_naive_model": up_best_naive,
            "phase3a_promotion_note": promo_note,
            "phase3a_top_v3_h90_candidate": top_v3_name,
            **h90_gate,
            "cv_selection_note": "Selected strictly on expanding pre-cutoff CV (< 2015-06-01).",
        }
    )
    atomic_write_json(selected, sel_path)
    return {
        "selected": selected,
        "phase3_cv_df": p3_cv_df,
        "phase3_h90_df": h90_df,
        "pre_cutoff_cv_importance_df": cv_imp_df,
        "cv_pruning_spec": cv_pruning_spec,
        "crmp_params_df": crmp_df,
        "koval_params_df": koval_df,
        "uptime_cv_df": uptime_cv_df,
        "cv_oof_df": cv_oof_cal,
    }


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
    """Step 7B: Multi-horizon forecast decay benchmark with pre-cutoff horizon routing."""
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
        ckpt_path = cfg.paths.models_dir / f"step7b_ckpt_H{H}_{sig_h}.csv"
        print(
            f"  [Step 7B] H={H}d -> config={h_label} | fs={h_fs} | decoupled={decoupled} | "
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
                print(f"  [resume] Loaded Step 7B horizon H={H}d from {ckpt_path.name}", flush=True)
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
                ao = float(gw["oil_actual"].mean())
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
                "GRU vs Naive (%)": (1.0 - or_m / on_m) * 100.0,
                "WC Naive (pts)": float(np.mean(w_nai)),
                "WC Q-HistGBR (pts)": float(np.mean(w_gbr)),
                "WC Q-GRU (pts)": float(np.mean(w_gru)),
            }
            if has_phys:
                row["Oil CRMP+Koval (%)"] = float(np.mean(o_ph))
                row["WC Koval (pts)"] = float(np.mean(w_ph))
            if has_blend:
                ob_m = float(np.mean(o_bl))
                row["Oil Blend (%)"] = ob_m
                row["Blend vs Naive (%)"] = (1.0 - ob_m / on_m) * 100.0
                row["WC Blend (pts)"] = float(np.mean(w_bl))
            h_rows.append(row)

        if resume or sync_dir is not None:
            atomic_save_csv(pd.DataFrame(h_rows), ckpt_path)
            sync_artifact(ckpt_path, cfg.paths.models_dir, sync_dir)
        rows.extend(h_rows)
        print(f"Completed Horizon H={H}d ({int(te_m.sum())} blind test rows, {len(ds_h.well_names)} wells)", flush=True)

    return pd.DataFrame(rows)


def generate_phase2_handoff_report(cfg: PipelineConfig, out_path: Path) -> Path:
    """Auto-generate concise PHASE2_HANDOFF.md summarizing Phase 2 Colab L4 results."""
    tables = cfg.paths.tables_dir
    lines: List[str] = [
        "# Phase 2 Handoff Report — `volve-forecast` v0.3.0",
        "",
        f"**Test Cutoff:** `{cfg.splits.test_cutoff}` | **Tables Dir:** `{tables}`",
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

    def _append_csv(title: str, fname: str, max_rows: int = 30) -> None:
        p = tables / fname
        if not p.exists():
            return
        df = pd.read_csv(p).head(max_rows)
        lines.extend([f"## {title}", "", f"Source: `{fname}`", "", "```text", df.to_string(index=False), "```", ""])

    _append_csv("2. Workstream 2A — Decoupled / Pruning / Monotonic CV", "phase2_cv_experiments.csv")
    _append_csv("3. Workstream 2B — Stage-1 Calendar-Day Uptime CV", "uptime_cv.csv")
    _append_csv("4. Step 5 — Blind-Test Raw P50 Scoreboard", "step5_scoreboard.csv")
    _append_csv("5. Step 6A — Causal CQR + ACI Scoreboard", "step6_scoreboard.csv")
    _append_csv("6. Step 6B — Active-Day Cumulative Oil", "step6_cumulative.csv")
    _append_csv("7. Step 6C — 2-Stage Calendar-Day Booked Oil & Error Decomposition", "step6c_booked_calendar_oil.csv")
    _append_csv("8. Workstream 2C — Pre-Cutoff Rolling OOF MC Calibration", "step6_portfolio_mc_oof_validation.csv")
    _append_csv("9. Workstream 2C — Correlated Portfolio Cumulative MC (Blind Test)", "step6_portfolio_mc.csv")
    _append_csv("10. Step 7A — Blend Permutation Importance", "step7a_importance.csv")
    _append_csv("11. Step 7B — Multi-Horizon Forecast Decay", "step7b_horizons.csv")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def compute_pre_cutoff_cv_group_importance(
    dataset: HorizonDataset,
    folds: List[Dict[str, Any]],
    cfg: PipelineConfig,
    n_repeats: int = 3,
    seed: int = 42,
    drop_tol_oil_pct: float = 0.0,
    drop_tol_wc_pts: float = 0.0,
) -> Dict[str, Any]:
    """Compute strictly pre-cutoff CV grouped permutation importance & deterministic pruning spec.

    Uses `PooledQuantileHistGBR` per CV fold (fast, deterministic, CPU-safe) and asserts
    `target_date < test_cutoff` on every single row used for training or importance evaluation.
    Zero blind-test provenance (retires W2-H1).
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
    Y_all = make_targets(dataset.meta, target_mode=target_mode, wc_target_mode=wc_target_mode)
    rng = np.random.default_rng(seed)

    deltas_by_group: Dict[str, Dict[str, List[float]]] = {
        g: {"oil": [], "wc": []} for g in tab_groups
    }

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

        def _eval_tab(xt: pd.DataFrame) -> Tuple[float, float]:
            pq = gbr.predict(xt)
            oq, wq = invert_predictions(pq, meta_va, target_mode=target_mode, wc_target_mode=wc_target_mode)
            po = oq[:, 1]
            pw = wq[:, 1]
            o_e, w_e = [], []
            for idx_w in well_idx.values():
                yo = meta_va["oil_actual"].to_numpy(dtype=np.float64)[idx_w]
                yw = meta_va["wc_actual"].to_numpy(dtype=np.float64)[idx_w]
                denom = max(float(np.mean(yo)), 1e-6)
                o_e.append(mean_absolute_error(yo, po[idx_w]) / denom * 100.0)
                w_e.append(mean_absolute_error(yw, pw[idx_w]) * 100.0)
            return float(np.mean(o_e)), float(np.mean(w_e))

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
    drop_oil_groups: List[str] = []
    drop_wc_groups: List[str] = []
    for gname in sorted(tab_groups.keys()):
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
    def _guard_non_empty_seq(drop_groups: List[str], metric_col: str) -> List[str]:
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
            "drop_seq": sorted({dataset.seq_feature_names[i] for g in drop_oil_groups for i in feature_groups[g]["seq"]}),  # type: ignore[union-attr]
            "drop_static": sorted({dataset.static_feature_names[i] for g in drop_oil_groups for i in feature_groups[g]["stat"]}),  # type: ignore[union-attr]
            "drop_tab": sorted({c for g in drop_oil_groups for c in feature_groups[g]["tab"]}),  # type: ignore[union-attr]
        },
        "wc": {
            "drop_groups": sorted(drop_wc_groups),
            "drop_seq": sorted({dataset.seq_feature_names[i] for g in drop_wc_groups for i in feature_groups[g]["seq"]}),  # type: ignore[union-attr]
            "drop_static": sorted({dataset.static_feature_names[i] for g in drop_wc_groups for i in feature_groups[g]["stat"]}),  # type: ignore[union-attr]
            "drop_tab": sorted({c for g in drop_wc_groups for c in feature_groups[g]["tab"]}),  # type: ignore[union-attr]
        },
    }
    return {
        "importance_df": imp_df,
        "pruning_spec": pruning_spec,
        "test_cutoff": str(cfg.splits.test_cutoff),
        "max_target_date": str(td_all.max().strftime("%Y-%m-%d")),
    }


def generate_phase3a_handoff_report(cfg: PipelineConfig, out_path: Path) -> Path:
    """Auto-generate concise PHASE3A_HANDOFF.md summarizing Phase 3A Colab L4 results."""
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
    except Exception:
        pass

    tables = cfg.paths.tables_dir
    try:
        tables_display = tables.resolve().relative_to(cfg.paths.root.resolve()).as_posix()
    except ValueError:
        tables_display = str(tables)
    lines: List[str] = [
        f"# Phase 3A Handoff Report — `volve-forecast` {ver_label}",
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

    _append_csv("Workstream 3A-1 — CRMP Connectivity Parameters (< 2015-06-01)", "crmp_parameters.csv")
    _append_csv("Workstream 3A-2 — Koval Fractional-Flow Parameters (< 2015-06-01)", "koval_parameters.csv")
    _append_csv("Pre-Cutoff CV Feature-Group Importance (< 2015-06-01)", "pre_cutoff_cv_importance.csv")
    _append_csv("Workstream 3A-3 — Phase 3A Pre-Cutoff CV Ablation", "phase3_cv_experiments.csv")
    _append_csv("Workstream 3A-3 — Dedicated H=90 Pre-Cutoff CV Check", "phase3_cv_h90.csv")
    _append_csv("Stage-1 Calendar-Day Uptime CV", "uptime_cv.csv")
    _append_csv("Step 5 — Blind-Test Raw P50 Scoreboard (incl. CRMP+Koval)", "step5_scoreboard.csv")
    _append_csv("Step 6A — Causal CQR + ACI Scoreboard", "step6_scoreboard.csv")
    _append_csv("Step 6B — Active-Day Cumulative Oil", "step6_cumulative.csv")
    _append_csv("Step 6C — 2-Stage Calendar-Day Booked Oil & Error Decomposition", "step6c_booked_calendar_oil.csv")
    _append_csv("Pre-Cutoff Rolling OOF MC Calibration", "step6_portfolio_mc_oof_validation.csv")
    _append_csv("Blind-Test Rolling OOF MC Calibration", "step6_portfolio_mc_blind_rolling.csv")
    _append_csv("Correlated Portfolio Cumulative MC (Blind Test)", "step6_portfolio_mc.csv")
    _append_csv("Step 7A — Blend Permutation Importance", "step7a_importance.csv")
    _append_csv("Step 7B — Multi-Horizon Forecast Decay (incl. CRMP+Koval)", "step7b_horizons.csv")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
