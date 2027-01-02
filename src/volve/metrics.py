"""Evaluation metrics, scoreboards, bootstrap CIs, atomic artifact I/O, and bundle inference."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error

from volve.calibration import apply_causal_cqr_aci
from volve.config import PipelineConfig
from volve.features import (
    build_target_feature_slices,
    invert_predictions,
    slice_features_for_target,
)
from volve.io_utils import atomic_write_csv
from volve.io_utils import atomic_write_json as atomic_write_json
from volve.models import (
    blend_quantile_predictions,
    predict_torch_model,
    save_torch_checkpoint,
)


def atomic_save_csv(df: pd.DataFrame, path: Path | str) -> None:
    atomic_write_csv(df, path, index=False)


def atomic_save_joblib(obj: Any, path: Path | str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=p.parent,
            prefix=f".{p.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
        joblib.dump(obj, tmp_path)
        os.replace(tmp_path, p)
    except BaseException:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        raise


def atomic_save_torch_checkpoint(
    model: nn.Module,
    path: Path | str,
    metadata: dict[str, Any] | None = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=p.parent,
            prefix=f".{p.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
        save_torch_checkpoint(model, tmp_path, metadata=metadata)
        os.replace(tmp_path, p)
    except BaseException:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        raise


def sync_artifact(local_path: Path, base_dir: Path, sync_dir: Path | None) -> None:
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


def hydrate_artifact(local_path: Path, base_dir: Path, sync_dir: Path | None) -> bool:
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


def _hash_pruning_spec(spec: dict[str, Any] | None) -> str:
    """Deterministic short SHA-256 hash of a custom pruning spec for checkpoint signatures."""
    if not spec:
        return "none"
    payload = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def predict_bundle_quantiles(
    artifacts: dict[str, Any],
    X_seq: np.ndarray,
    static_all: np.ndarray,
    X_tab: pd.DataFrame,
    seq_names: list[str],
    static_names: list[str],
    n_wells_oh: int,
    blend_weights: tuple[float, float, float],
    device: torch.device,
    decoupled_targets: bool = False,
    pruning_preset: str = "none",
    oil_pruning_preset: str | None = None,
    wc_pruning_preset: str | None = None,
    custom_pruning_spec: dict[str, Any] | None = None,
    wc_blend_weights: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Unified inference for joint, decoupled, and physics-assisted model bundles.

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

        tcn_ens: np.ndarray | None = None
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
                np.mean(
                    [predict_torch_model(m, X_seq, static_all, device)[0] for m in artifacts["tcn_models"]], axis=0
                ),
                axis=-1,
            )

    gbr_raw = artifacts["gbr_model"].predict(X_tab)

    if wt > 0.0 and tcn_ens is not None:
        final_raw = blend_quantile_predictions([gru_ens, tcn_ens, gbr_raw], [wg, wt, wb], wc_weights=wc_blend_weights)
    elif wb > 0.0:
        wc_wb = (wc_blend_weights[0], wc_blend_weights[2]) if wc_blend_weights is not None else None
        final_raw = blend_quantile_predictions([gru_ens, gbr_raw], [wg, wb], wc_weights=wc_wb)
    else:
        final_raw = gru_ens
    return final_raw, gru_ens, tcn_ens, gbr_raw


def compute_well_mase(
    actual: Any,
    pred: Any,
    in_sample_series: Any,
    seasonal_lag: int = 1,
) -> float:
    """Compute scale-free Mean Absolute Scaled Error (MASE) against an in-sample seasonal naive baseline."""
    y_a = np.asarray(actual, dtype=np.float64).reshape(-1)
    p_a = np.asarray(pred, dtype=np.float64).reshape(-1)
    if y_a.size == 0 or y_a.size != p_a.size:
        return float("nan")
    valid = np.isfinite(y_a) & np.isfinite(p_a)
    if not valid.any():
        return float("nan")

    ins = np.asarray(in_sample_series, dtype=np.float64).reshape(-1)
    ins = ins[np.isfinite(ins)]
    lag = max(1, int(seasonal_lag))
    if ins.size <= lag:
        return float("nan")
    denom = float(np.mean(np.abs(ins[lag:] - ins[:-lag])))
    if not np.isfinite(denom) or denom <= 1e-12:
        return float("nan")
    return float(np.mean(np.abs(y_a[valid] - p_a[valid])) / denom)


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
    if y_a.size == 0:
        return float("nan")
    width = hi_a - lo_a
    below = np.maximum(lo_a - y_a, 0.0)
    above = np.maximum(y_a - hi_a, 0.0)
    return float(np.mean(width + (2.0 / alpha) * (below + above)))


def mean_well_metrics(df: pd.DataFrame, scope: str = "All") -> dict[str, float]:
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
        "oil_naive_pct": float(np.mean(o_nai)) if o_nai else np.nan,
        "oil_p50_pct": float(np.mean(o_p50)) if o_p50 else np.nan,
        "oil_cov_raw": float(np.mean(o_cov)) if o_cov else np.nan,
        "oil_winkler_raw": float(np.mean(o_wk)) if o_wk else np.nan,
        "wc_naive_pts": float(np.mean(w_nai)) if w_nai else np.nan,
        "wc_p50_pts": float(np.mean(w_p50)) if w_p50 else np.nan,
        "wc_cov_raw": float(np.mean(w_cov)) if w_cov else np.nan,
        "wc_winkler_raw": float(np.mean(w_wk)) if w_wk else np.nan,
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
        row: dict[str, Any] = {"Well": label, "Regime": reg}
        for c in num_cols:
            vals = sub[c].to_numpy(dtype=np.float64)
            row[c] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
        summary.append(row)
    return pd.concat([df, pd.DataFrame(summary)], ignore_index=True)


def build_test_scoreboard(
    out_df: pd.DataFrame,
    all_seed_oil_p50: np.ndarray | None = None,
    extra_oil_cols: dict[str, str] | None = None,
    extra_wc_cols: dict[str, str] | None = None,
    in_sample_oil_by_well: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Build per-well + regime summary scoreboard for raw quantile forecasts."""
    order = out_df.groupby("well")["oil_actual"].mean().sort_values(ascending=False).index.tolist()
    rows = []
    for name in order:
        m_w = (out_df["well"] == name).to_numpy()
        te = out_df.loc[m_w]
        avg_oil = max(float(te["oil_actual"].mean()), 1e-6)
        row: dict[str, Any] = {
            "Well": name,
            "Regime": te["regime"].iloc[0],
            "Oil Naive (%)": mean_absolute_error(te["oil_actual"], te["anchor_oil"]) / avg_oil * 100.0,
        }
        if extra_oil_cols:
            for label, col in extra_oil_cols.items():
                if col in te.columns:
                    row[label] = mean_absolute_error(te["oil_actual"], te[col]) / avg_oil * 100.0
        row["Oil P50 Ens (%)"] = mean_absolute_error(te["oil_actual"], te["oil_P50_mid"]) / avg_oil * 100.0
        if in_sample_oil_by_well is not None:
            row["Oil MASE"] = compute_well_mase(
                te["oil_actual"],
                te["oil_P50_mid"],
                in_sample_oil_by_well.get(str(name), np.array([], dtype=np.float64)),
                seasonal_lag=1,
            )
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


def build_calibration_scoreboard(cal_df: pd.DataFrame) -> pd.DataFrame:
    """Build per-well + regime summary scoreboard for CQR+ACI calibrated intervals."""
    order = cal_df.groupby("well")["oil_actual"].mean().sort_values(ascending=False).index.tolist()
    rows = []
    for w in order:
        g = cal_df[cal_df["well"] == w]
        avg_o = max(float(g["oil_actual"].mean()), 1e-6)
        rows.append(
            {
                "Well": w,
                "Regime": g["regime"].iloc[0],
                "Oil Naive (%)": mean_absolute_error(g["oil_actual"], g["anchor_oil"]) / avg_o * 100.0,
                "Oil P50 (%)": mean_absolute_error(g["oil_actual"], g["oil_P50_mid"]) / avg_o * 100.0,
                "Oil Cov Raw (%)": (
                    (g["oil_actual"] >= g["oil_P90_low"]) & (g["oil_actual"] <= g["oil_P10_high"])
                ).mean()
                * 100.0,
                "Oil Cov CQR (%)": (
                    (g["oil_actual"] >= g["oil_P90_cal"]) & (g["oil_actual"] <= g["oil_P10_cal"])
                ).mean()
                * 100.0,
                "Oil Width Raw (Sm3/d)": (g["oil_P10_high"] - g["oil_P90_low"]).mean(),
                "Oil Width CQR (Sm3/d)": (g["oil_P10_cal"] - g["oil_P90_cal"]).mean(),
                "WC Cov Raw (%)": ((g["wc_actual"] >= g["wc_P90_low"]) & (g["wc_actual"] <= g["wc_P10_high"])).mean()
                * 100.0,
                "WC Cov CQR (%)": ((g["wc_actual"] >= g["wc_P90_cal"]) & (g["wc_actual"] <= g["wc_P10_cal"])).mean()
                * 100.0,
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
) -> tuple[float, float, float]:
    """Compute point estimate and weekly block-bootstrap 95% CI."""
    point = float(metric_fn(df))
    if len(df) == 0:
        return point, np.nan, np.nan
    d_min = df["target_date"].min()
    block_ids = ((df["target_date"] - d_min).dt.days // block_days).to_numpy()
    uniq_blocks = np.unique(block_ids)
    block_indices = [np.where(block_ids == b)[0] for b in uniq_blocks]
    n_blocks = len(block_indices)
    if n_blocks == 0:
        return point, np.nan, np.nan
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
        vals = [
            ((sub["oil_actual"] >= sub["oil_P90_cal"]) & (sub["oil_actual"] <= sub["oil_P10_cal"])).mean() * 100.0
            for _, sub in g.groupby("well")
        ]
        return float(np.mean(vals)) if vals else np.nan

    def _wc_cov(g: pd.DataFrame) -> float:
        vals = [
            ((sub["wc_actual"] >= sub["wc_P90_cal"]) & (sub["wc_actual"] <= sub["wc_P10_cal"])).mean() * 100.0
            for _, sub in g.groupby("well")
        ]
        return float(np.mean(vals)) if vals else np.nan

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
    wc_residual_bound: float | None = None,
) -> pd.DataFrame:
    arr = np.sort(np.asarray(pred_q_raw, dtype=np.float64), axis=-1)
    oil_q, wc_q = invert_predictions(
        arr,
        meta_sub,
        target_mode=target_mode,
        wc_target_mode=wc_target_mode,
        wc_residual_bound=wc_residual_bound,
    )
    out = (
        meta_sub[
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
        ]
        .copy()
        .reset_index(drop=True)
    )
    out.insert(1, "regime", regimes_sub.to_numpy())
    for q_idx, label in enumerate(["P90_low", "P50_mid", "P10_high"]):
        out[f"oil_{label}"] = oil_q[:, q_idx]
        out[f"wc_{label}"] = wc_q[:, q_idx]
    return out


def summarize_cqr_dataframe(
    cal_df: pd.DataFrame,
    split_label: str,
    mode_label: str,
    alpha: float = 0.20,
) -> dict[str, Any]:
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
        "Oil Cov (%)": float(np.mean(o_covs)) if o_covs else np.nan,
        "Oil Width (Sm3/d)": float(np.mean(o_widths)) if o_widths else np.nan,
        "Oil Winkler (log)": float(np.mean(o_wks)) if o_wks else np.nan,
        "F-11 Oil Cov (%)": float(f11_cov),
        "F-11 Oil Width (Sm3/d)": float(f11_width),
        "F-11 Max P10 (Sm3/d)": float(f11_max_p10),
        "WC Cov (%)": float(np.mean(w_covs)) if w_covs else np.nan,
        "WC Width (pts)": float(np.mean(w_widths)) if w_widths else np.nan,
        "WC Winkler": float(np.mean(w_wks)) if w_wks else np.nan,
    }


def compare_cqr_modes(
    pred_df: pd.DataFrame,
    warmup_df: pd.DataFrame | None,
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
