"""Optional ``[foundation]`` wrapper for zero-shot ``amazon/chronos-3-mini`` forecasting.

This module intentionally has **no top-level ``chronos`` import** so CI and Windows
environments without foundation model dependencies remain clean.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from volve.metrics import winkler_interval_score

__all__ = [
    "DEFAULT_CHRONOS3_MODEL_ID",
    "load_chronos3_pipeline",
    "build_causal_chronos_context",
    "predict_chronos3_rolling",
    "score_foundation_challenger",
]

DEFAULT_CHRONOS3_MODEL_ID = "amazon/chronos-3-mini"

_FORBIDDEN_FUTURE_HINTS = (
    "future",
    "oracle",
    "target_future",
    "y_future",
    "true_future",
    "post_tcut",
)


def load_chronos3_pipeline(
    model_id: str = DEFAULT_CHRONOS3_MODEL_ID,
    device: str = "auto",
) -> Any:
    """Lazily load ``Chronos3Pipeline`` via ``chronos-forecasting>=3.0``.

    Raises an actionable ``ImportError`` pointing to ``pip install -e ".[foundation]"``
    when the optional extra is not installed.
    """
    try:
        from chronos import Chronos3Pipeline
    except ImportError as exc:
        raise ImportError(
            "The optional 'chronos-forecasting>=3.0' dependency is not installed. "
            "Install it with: pip install -e \".[foundation]\""
        ) from exc

    return Chronos3Pipeline.from_pretrained(model_id, device_map=device)


def build_causal_chronos_context(
    panel_df: pd.DataFrame,
    origin_date: str | pd.Timestamp,
    well_col: str = "well",
    date_col: str = "date",
    target_col: str = "oil_rate_sm3d",
    past_covariate_cols: Sequence[str] = (),
    max_context_steps: int = 512,
) -> pd.DataFrame:
    """Build a strictly causal long-format context DataFrame for ``Chronos3Pipeline.predict_df``.

    Filters strictly to ``date <= origin_date``, drops forbidden future/oracle columns,
    and asserts zero timestamps exceed ``origin_date``.
    """
    if max_context_steps <= 0:
        raise ValueError(f"max_context_steps must be positive, got {max_context_steps}.")
    origin_ts = pd.Timestamp(origin_date)

    df = panel_df.copy()
    if date_col not in df.columns or well_col not in df.columns or target_col not in df.columns:
        raise KeyError(
            f"panel_df must contain ({well_col!r}, {date_col!r}, {target_col!r})."
        )
    df[date_col] = pd.to_datetime(df[date_col])
    ctx = df.loc[df[date_col] <= origin_ts].copy()
    if ctx.empty:
        raise ValueError(f"No rows found with {date_col} <= {origin_ts.date()}.")

    # Hard causality assertion.
    if bool((ctx[date_col] > origin_ts).any()):
        raise AssertionError(
            f"Causality violation: context contains timestamps > origin_date ({origin_ts})."
        )

    keep_cols: List[str] = [well_col, date_col, target_col]
    for c in past_covariate_cols:
        lc = str(c).lower()
        if any(hint in lc for hint in _FORBIDDEN_FUTURE_HINTS):
            continue
        if c in ctx.columns and c not in keep_cols:
            keep_cols.append(c)

    ctx = ctx[keep_cols].sort_values([well_col, date_col]).reset_index(drop=True)
    # Trim each well to the most recent max_context_steps observations.
    ctx = (
        ctx.groupby(well_col, group_keys=False)
        .tail(int(max_context_steps))
        .reset_index(drop=True)
    )
    return ctx


def _extract_quantile_column(pred_df: pd.DataFrame, q: float, fallback_col: str = "predictions") -> np.ndarray:
    """Resolve quantile column emitted by ``Chronos3Pipeline.predict_df`` (e.g. ``'0.1'`` or ``0.1``)."""
    candidates = (str(q), f"{q:.1f}", f"{q:.2f}", q)
    for cand in candidates:
        if cand in pred_df.columns:
            return pd.to_numeric(pred_df[cand], errors="coerce").to_numpy(dtype=np.float64)
    if fallback_col in pred_df.columns:
        return pd.to_numeric(pred_df[fallback_col], errors="coerce").to_numpy(dtype=np.float64)
    raise KeyError(
        f"Quantile column for q={q} not found in Chronos output columns: {list(pred_df.columns)}"
    )


def predict_chronos3_rolling(
    panel_df: pd.DataFrame,
    origins: Sequence[str | pd.Timestamp],
    horizon_steps: int,
    well_col: str = "well",
    date_col: str = "date",
    oil_col: str = "oil_rate_sm3d",
    wc_col: str = "wc_frac",
    past_covariate_cols: Sequence[str] = (),
    pipeline: Optional[Any] = None,
    model_id: str = DEFAULT_CHRONOS3_MODEL_ID,
    device: str = "auto",
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    max_context_steps: int = 512,
    keep_final_step_only: bool = True,
) -> pd.DataFrame:
    """Run strictly zero-future-leakage rolling forecasts with ``Chronos3Pipeline.predict_df``.

    Always invokes ``predict_df`` with **no ``future_df``**. Accepts an injected
    ``pipeline`` for deterministic CI unit testing without network downloads.

    Emits ``horizon_step`` (``1..horizon_steps`` per ``(origin_date, well)``). When
    ``keep_final_step_only=True`` (default), retains strictly the exact
    ``horizon_steps``-ahead forecast so overlapping rolling origins never mix
    intermediate horizons on the same ``(well, date)``.
    """
    if horizon_steps <= 0:
        raise ValueError(f"horizon_steps must be positive, got {horizon_steps}.")
    q_list = sorted(float(q) for q in quantiles)
    if len(q_list) != 3:
        raise ValueError(f"Expected 3 quantile levels (e.g. (0.1, 0.5, 0.9)), got {q_list}.")

    pipe = pipeline if pipeline is not None else load_chronos3_pipeline(model_id=model_id, device=device)
    q_lo, q_mid, q_hi = q_list[0], q_list[1], q_list[2]
    all_rows: List[pd.DataFrame] = []

    for orig in origins:
        orig_ts = pd.Timestamp(orig)
        ctx_oil = build_causal_chronos_context(
            panel_df,
            origin_date=orig_ts,
            well_col=well_col,
            date_col=date_col,
            target_col=oil_col,
            past_covariate_cols=past_covariate_cols,
            max_context_steps=max_context_steps,
        )
        ctx_wc = build_causal_chronos_context(
            panel_df,
            origin_date=orig_ts,
            well_col=well_col,
            date_col=date_col,
            target_col=wc_col,
            past_covariate_cols=past_covariate_cols,
            max_context_steps=max_context_steps,
        )

        # Strictly NO future_df passed to Chronos3Pipeline.predict_df.
        raw_oil = pipe.predict_df(
            ctx_oil,
            prediction_length=int(horizon_steps),
            quantile_levels=list(q_list),
            id_column=well_col,
            timestamp_column=date_col,
            target=oil_col,
        )
        raw_wc = pipe.predict_df(
            ctx_wc,
            prediction_length=int(horizon_steps),
            quantile_levels=list(q_list),
            id_column=well_col,
            timestamp_column=date_col,
            target=wc_col,
        )

        o90 = np.maximum(_extract_quantile_column(raw_oil, q_lo), 0.0)
        o50 = np.maximum(_extract_quantile_column(raw_oil, q_mid), o90)
        o10 = np.maximum(_extract_quantile_column(raw_oil, q_hi), o50)

        w90 = np.clip(_extract_quantile_column(raw_wc, q_lo), 0.0, 1.0)
        w50 = np.clip(_extract_quantile_column(raw_wc, q_mid), w90, 1.0)
        w10 = np.clip(_extract_quantile_column(raw_wc, q_hi), w50, 1.0)

        oil_part = pd.DataFrame(
            {
                "origin_date": orig_ts,
                "well": raw_oil[well_col].to_numpy(),
                "date": pd.to_datetime(raw_oil[date_col]).to_numpy(),
                "oil_P90": o90,
                "oil_P50": o50,
                "oil_P10": o10,
            }
        )
        wc_part = pd.DataFrame(
            {
                "well": raw_wc[well_col].to_numpy(),
                "date": pd.to_datetime(raw_wc[date_col]).to_numpy(),
                "wc_P90": w90,
                "wc_P50": w50,
                "wc_P10": w10,
            }
        )
        merged = oil_part.merge(wc_part, on=["well", "date"], how="inner")
        merged = merged.sort_values(["well", "date"]).reset_index(drop=True)
        merged["horizon_step"] = merged.groupby("well").cumcount() + 1
        if keep_final_step_only:
            merged = merged.loc[merged["horizon_step"] == int(horizon_steps)].reset_index(drop=True)
        all_rows.append(merged)

    if not all_rows:
        return pd.DataFrame(
            columns=[
                "origin_date",
                "well",
                "date",
                "horizon_step",
                "oil_P90",
                "oil_P50",
                "oil_P10",
                "wc_P90",
                "wc_P50",
                "wc_P10",
            ]
        )
    out = pd.concat(all_rows, ignore_index=True).sort_values(["origin_date", "well", "date"]).reset_index(drop=True)
    if keep_final_step_only:
        dups = int(out.duplicated(subset=["well", "date"]).sum())
        if dups > 0:
            raise AssertionError(
                f"Duplicate (well, date) rows detected with keep_final_step_only=True ({dups} duplicates)."
            )
    return out


def score_foundation_challenger(
    pred_df: pd.DataFrame,
    obs_df: pd.DataFrame,
    model_name: str = "chronos-3-mini",
    horizon_days: int = 30,
    oil_col: str = "oil_rate_sm3d",
    wc_col: str = "wc_frac",
) -> Dict[str, Any]:
    """Score a foundation challenger rolling forecast against observed producer rates and water cut.

    Computes equal-well macro ``oil_wape_pct`` and ``wc_mae_pts`` (matching Volve and Egg
    scoreboards) alongside ``oil_wape_vol_weighted_pct``.
    """
    p = pred_df.copy()
    o = obs_df.copy()
    p["date"] = pd.to_datetime(p["date"])
    o["date"] = pd.to_datetime(o["date"])
    merged = o[["well", "date", oil_col, wc_col]].merge(p, on=["well", "date"], how="inner")
    if merged.empty:
        raise ValueError(f"Zero overlapping rows between {model_name!r} predictions and observations.")

    y_o = merged[oil_col].to_numpy(dtype=np.float64)
    p_o = merged["oil_P50"].to_numpy(dtype=np.float64)
    o90 = merged["oil_P90"].to_numpy(dtype=np.float64)
    o10 = merged["oil_P10"].to_numpy(dtype=np.float64)

    y_w = merged[wc_col].to_numpy(dtype=np.float64)
    p_w = merged["wc_P50"].to_numpy(dtype=np.float64)
    w90 = merged["wc_P90"].to_numpy(dtype=np.float64)
    w10 = merged["wc_P10"].to_numpy(dtype=np.float64)

    # Equal-well macro metrics matching Volve and Egg scoreboards
    per_well_wape: List[float] = []
    per_well_wc_mae: List[float] = []
    for _well, gw in merged.groupby("well", sort=True):
        yw_o = gw[oil_col].to_numpy(dtype=np.float64)
        pw_o = gw["oil_P50"].to_numpy(dtype=np.float64)
        yw_w = gw[wc_col].to_numpy(dtype=np.float64)
        pw_w = gw["wc_P50"].to_numpy(dtype=np.float64)
        per_well_wape.append(
            100.0 * float(np.sum(np.abs(pw_o - yw_o)) / max(float(np.sum(np.abs(yw_o))), 1e-9))
        )
        per_well_wc_mae.append(100.0 * float(np.mean(np.abs(pw_w - yw_w))))

    oil_wape_macro = float(np.mean(per_well_wape))
    oil_wape_vol = 100.0 * float(np.sum(np.abs(p_o - y_o)) / max(float(np.sum(np.abs(y_o))), 1e-9))
    wc_mae_macro_pts = float(np.mean(per_well_wc_mae))
    oil_cov = 100.0 * float(np.mean((y_o >= o90) & (y_o <= o10)))
    wc_cov = 100.0 * float(np.mean((y_w >= w90) & (y_w <= w10)))

    return {
        "model": str(model_name),
        "horizon_days": int(horizon_days),
        "n_rows": int(len(merged)),
        "oil_wape_pct": oil_wape_macro,
        "oil_wape_vol_weighted_pct": oil_wape_vol,
        "wc_mae_pts": wc_mae_macro_pts,
        "oil_cov_80_pct": oil_cov,
        "oil_winkler_80": winkler_interval_score(y_o, o90, o10, alpha=0.20),
        "wc_cov_80_pct": wc_cov,
        "wc_winkler_80": winkler_interval_score(y_w, w90, w10, alpha=0.20),
    }
