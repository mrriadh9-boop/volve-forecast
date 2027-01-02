"""Optional ``[foundation]`` wrapper for zero-shot ``amazon/chronos-3-mini`` forecasting.

This module intentionally has **no top-level ``chronos`` import** so CI and Windows
environments without foundation model dependencies remain clean.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from volve.metrics import winkler_interval_score

__all__ = [
    "DEFAULT_CHRONOS3_MODEL_ID",
    "load_chronos3_pipeline",
    "build_causal_chronos_context",
    "prepare_volve_chronos_panels",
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


def _as_dt64_ns(values: Any) -> pd.Series | pd.DatetimeIndex:
    """Normalize datetime sequences to ``datetime64[ns]`` safely on Pandas 2.2.x and 3.0.x."""
    if isinstance(values, pd.DatetimeIndex):
        return values.astype("datetime64[ns]")
    return pd.to_datetime(values).astype("datetime64[ns]")


def _infer_freq_str(index: pd.DatetimeIndex) -> str | None:
    """Infer frequency string without Pandas4Warning across pandas 2.2+, 3.x, and 4.x."""
    try:
        with pd.option_context("future.infer_freq_returns_offset", True):
            res = pd.infer_freq(index)
    except (KeyError, ValueError, AttributeError):
        res = pd.infer_freq(index)
    if res is None:
        return None
    return str(res.freqstr) if hasattr(res, "freqstr") else str(res)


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
            "Optional dependency 'chronos-forecasting>=3.0' is not installed. "
            "Run: pip install 'volve-forecast[foundation]' "
            "(or pip install -e '.[foundation]' from a source checkout)."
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
    freq: str | None = None,
    min_context_steps: int = 3,
    require_exact_origin: bool = True,
) -> pd.DataFrame:
    """Build a strictly causal long-format context DataFrame for ``Chronos3Pipeline.predict_df``.

    Filters strictly to ``date <= origin_date``, drops forbidden future/oracle columns,
    optionally reindexes each well onto regular frequency ``freq`` using past-only ``.ffill()``
    (zero ``.bfill()``), excludes wells ending before ``origin_date`` (when
    ``require_exact_origin=True``) or shorter than ``min_context_steps``, and asserts zero
    timestamps exceed ``origin_date``.
    """
    if max_context_steps <= 0:
        raise ValueError(f"max_context_steps must be positive, got {max_context_steps}.")
    if min_context_steps < 1:
        raise ValueError(f"min_context_steps must be >= 1, got {min_context_steps}.")
    origin_ts = pd.Timestamp(origin_date)

    df = panel_df.copy()
    if date_col not in df.columns or well_col not in df.columns or target_col not in df.columns:
        raise KeyError(f"panel_df must contain ({well_col!r}, {date_col!r}, {target_col!r}).")
    df[date_col] = _as_dt64_ns(df[date_col])
    ctx = df.loc[df[date_col] <= origin_ts].copy()
    if ctx.empty:
        raise ValueError(f"No rows found with {date_col} <= {origin_ts.date()}.")

    # Hard causality assertion.
    if bool((ctx[date_col] > origin_ts).any()):
        raise AssertionError(f"Causality violation: context contains timestamps > origin_date ({origin_ts}).")

    keep_cols: list[str] = [well_col, date_col, target_col]
    cov_cols: list[str] = []
    for c in past_covariate_cols:
        lc = str(c).lower()
        if any(hint in lc for hint in _FORBIDDEN_FUTURE_HINTS):
            continue
        if c in ctx.columns and c not in keep_cols:
            keep_cols.append(c)
            cov_cols.append(c)

    ctx = ctx[keep_cols].sort_values([well_col, date_col]).drop_duplicates(subset=[well_col, date_col], keep="last")

    per_well_parts: list[pd.DataFrame] = []
    for well_id, grp in ctx.groupby(well_col, sort=True):
        gw = grp.sort_values(date_col).copy()
        well_max_d = pd.Timestamp(gw[date_col].max())
        if require_exact_origin and well_max_d < origin_ts:
            # Prevents duplicate/shifted forecasts on early-terminating wells (e.g. Volve 15/9-F-1 C).
            continue
        if freq is not None:
            well_min_d = pd.Timestamp(gw[date_col].min())
            reg_idx = pd.date_range(well_min_d, origin_ts, freq=freq).astype("datetime64[ns]")
            gw = gw.set_index(date_col).reindex(reg_idx)
            gw.index.name = date_col
            gw[well_col] = well_id
            # Strictly past-only forward fill (zero bfill).
            gw[target_col] = pd.to_numeric(gw[target_col], errors="coerce").ffill()
            for cc in cov_cols:
                gw[cc] = pd.to_numeric(gw[cc], errors="coerce").ffill().fillna(0.0)
            gw = gw.dropna(subset=[target_col]).reset_index()
            gw[date_col] = _as_dt64_ns(gw[date_col])
            gw = gw[keep_cols]
        gw = gw.tail(int(max_context_steps)).reset_index(drop=True)
        if len(gw) < int(min_context_steps):
            continue
        if freq is not None:
            inferred = _infer_freq_str(pd.DatetimeIndex(gw[date_col]))
            if inferred is None:
                raise ValueError(
                    f"Regular frequency {freq!r} could not be inferred for well {well_id!r} "
                    f"at origin {origin_ts.date()}."
                )
        per_well_parts.append(gw)

    if not per_well_parts:
        empty = pd.DataFrame(columns=keep_cols)
        empty[date_col] = _as_dt64_ns(empty[date_col])
        return empty
    out = pd.concat(per_well_parts, ignore_index=True).sort_values([well_col, date_col]).reset_index(drop=True)
    out[date_col] = _as_dt64_ns(out[date_col])
    if bool((out[date_col] > origin_ts).any()):
        raise AssertionError(f"Causality violation after reindexing: max date > origin_date ({origin_ts}).")
    return out


def prepare_volve_chronos_panels(
    raw_df: pd.DataFrame,
    cutoff_date: str = "2015-06-01",
    excluded_producers: Sequence[str] = ("15/9-F-5",),
    min_on_stream_hrs: float = 6.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build regular daily causal context panel and unfiltered active blind scoring panel for Volve.

    Reuses ``volve.data.prepare_producer_daily`` and ``volve.data.build_field_water_injection``
    so ``15/9-F-5`` is excluded from modeled producers while preserved in ``field_wi_30d``.
    Applies strictly causal past-only ``.ffill()`` (zero ``.bfill()``) on shut-in/gap days while
    retaining ``is_active`` and ``on_stream_hrs`` indicators.
    """
    from volve.data import build_field_water_injection, prepare_producer_daily

    cutoff_ts = pd.Timestamp(cutoff_date)
    prod = prepare_producer_daily(
        raw_df,
        excluded_producers=tuple(excluded_producers),
        min_on_stream_hrs=float(min_on_stream_hrs),
    ).copy()
    prod["DATEPRD"] = _as_dt64_ns(prod["DATEPRD"])
    field_wi = build_field_water_injection(raw_df).copy()
    field_wi.index = _as_dt64_ns(field_wi.index)

    # Strictly unfiltered active-day blind panel for apples-to-apples scoring parity.
    blind_mask = (
        (prod["DATEPRD"] >= cutoff_ts)
        & (prod["is_active"] == 1.0)
        & np.isfinite(prod["oil_24h"])
        & (prod["oil_24h"] > 0.0)
        & np.isfinite(prod["water_cut"])
    )
    active_blind_df = pd.DataFrame(
        {
            "well": prod.loc[blind_mask, "NPD_WELL_BORE_NAME"].astype(str).to_numpy(),
            "date": prod.loc[blind_mask, "DATEPRD"].to_numpy(),
            "oil_rate_sm3d": prod.loc[blind_mask, "oil_24h"].to_numpy(dtype=np.float64),
            "wc_frac": np.clip(prod.loc[blind_mask, "water_cut"].to_numpy(dtype=np.float64), 0.0, 1.0),
        }
    )
    active_blind_df["date"] = _as_dt64_ns(active_blind_df["date"])
    active_blind_df = active_blind_df.sort_values(["well", "date"]).reset_index(drop=True)

    ctx_parts: list[pd.DataFrame] = []
    for well_name in sorted(prod["NPD_WELL_BORE_NAME"].astype(str).unique()):
        gw = prod.loc[prod["NPD_WELL_BORE_NAME"].astype(str) == well_name].sort_values("DATEPRD").copy()
        valid_act = gw.loc[
            (gw["is_active"] == 1.0) & np.isfinite(gw["oil_24h"]) & (gw["oil_24h"] > 0.0) & np.isfinite(gw["water_cut"])
        ]
        if valid_act.empty:
            continue
        first_act = pd.Timestamp(valid_act["DATEPRD"].min())
        last_d = pd.Timestamp(gw["DATEPRD"].max())
        reg_idx = pd.date_range(first_act, last_d, freq="D").astype("datetime64[ns]")

        g_idx = gw.drop_duplicates("DATEPRD", keep="last").set_index("DATEPRD").reindex(reg_idx)
        on_hrs = pd.to_numeric(g_idx["ON_STREAM_HRS"], errors="coerce").fillna(0.0).clip(0.0, 24.0)
        is_act = pd.to_numeric(g_idx["is_active"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
        oil_s = pd.to_numeric(g_idx["oil_24h"], errors="coerce").where(is_act == 1.0).ffill().clip(lower=0.0)
        wat_s = pd.to_numeric(g_idx["wat_24h"], errors="coerce").where(is_act == 1.0).ffill().clip(lower=0.0)
        wc_s = pd.to_numeric(g_idx["water_cut"], errors="coerce").where(is_act == 1.0).ffill().clip(0.0, 1.0)
        liq_s = (oil_s + wat_s).clip(lower=0.0)
        wi_s = field_wi["field_wi_30d"].reindex(reg_idx).ffill().fillna(0.0).clip(lower=0.0)

        part = pd.DataFrame(
            {
                "well": str(well_name),
                "date": reg_idx,
                "oil_rate_sm3d": oil_s.to_numpy(dtype=np.float64),
                "wc_frac": wc_s.to_numpy(dtype=np.float64),
                "liq_rate_sm3d": liq_s.to_numpy(dtype=np.float64),
                "on_stream_hrs": on_hrs.to_numpy(dtype=np.float64),
                "is_active": is_act.to_numpy(dtype=np.float64),
                "field_wi_30d": wi_s.to_numpy(dtype=np.float64),
            }
        )
        part["date"] = _as_dt64_ns(part["date"])
        if len(part) >= 3:
            assert _infer_freq_str(pd.DatetimeIndex(part["date"])) == "D"
        assert (
            not part[["oil_rate_sm3d", "wc_frac", "liq_rate_sm3d", "on_stream_hrs", "is_active", "field_wi_30d"]]
            .isna()
            .any()
            .any()
        )
        ctx_parts.append(part)

    if ctx_parts:
        context_panel_df = pd.concat(ctx_parts, ignore_index=True).sort_values(["well", "date"]).reset_index(drop=True)
        context_panel_df["date"] = _as_dt64_ns(context_panel_df["date"])
    else:
        context_panel_df = pd.DataFrame(
            columns=[
                "well",
                "date",
                "oil_rate_sm3d",
                "wc_frac",
                "liq_rate_sm3d",
                "on_stream_hrs",
                "is_active",
                "field_wi_30d",
            ]
        )
        context_panel_df["date"] = _as_dt64_ns(context_panel_df["date"])
    return context_panel_df, active_blind_df


def _extract_quantile_column(pred_df: pd.DataFrame, q: float, fallback_col: str = "predictions") -> np.ndarray:
    """Resolve quantile column emitted by ``Chronos3Pipeline.predict_df`` (e.g. ``'0.1'`` or ``0.1``)."""
    candidates = (str(q), f"{q:.1f}", f"{q:.2f}", q)
    for cand in candidates:
        if cand in pred_df.columns:
            return pd.to_numeric(pred_df[cand], errors="coerce").to_numpy(dtype=np.float64)
    if fallback_col in pred_df.columns:
        return pd.to_numeric(pred_df[fallback_col], errors="coerce").to_numpy(dtype=np.float64)
    raise KeyError(f"Quantile column for q={q} not found in Chronos output columns: {list(pred_df.columns)}")


def predict_chronos3_rolling(
    panel_df: pd.DataFrame,
    origins: Sequence[str | pd.Timestamp],
    horizon_steps: int,
    well_col: str = "well",
    date_col: str = "date",
    oil_col: str = "oil_rate_sm3d",
    wc_col: str = "wc_frac",
    past_covariate_cols: Sequence[str] = (),
    pipeline: Any | None = None,
    model_id: str = DEFAULT_CHRONOS3_MODEL_ID,
    device: str = "auto",
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    max_context_steps: int = 512,
    keep_final_step_only: bool = True,
    freq: str | None = None,
    min_context_steps: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """Run strictly zero-future-leakage rolling forecasts with ``Chronos3Pipeline.predict_df``.

    Always invokes ``predict_df`` with **no ``future_df``**. Accepts an injected
    ``pipeline`` for deterministic CI unit testing without network downloads.

    Emits ``horizon_step`` (``1..horizon_steps`` per ``(origin_date, well)``). When
    ``keep_final_step_only=True`` (default), retains strictly the exact
    ``horizon_steps``-ahead forecast so overlapping rolling origins never mix
    intermediate horizons on the same ``(well, date)``.

    When ``freq`` is provided (e.g. ``"10D"`` for Egg or ``"D"`` for Volve), builds
    regular causal past-only contexts, skips early-terminating wells whose latest
    timestamp is ``< origin_date``, and asserts emitted final-step timestamps match
    ``origin_date + horizon_steps * freq``.
    """
    if horizon_steps <= 0:
        raise ValueError(f"horizon_steps must be positive, got {horizon_steps}.")
    q_list = sorted(float(q) for q in quantiles)
    if len(q_list) != 3:
        raise ValueError(f"Expected 3 quantile levels (e.g. (0.1, 0.5, 0.9)), got {q_list}.")

    from volve.config import seed_everything

    step_offset = pd.tseries.frequencies.to_offset(freq) if freq is not None else None
    pipe = pipeline if pipeline is not None else load_chronos3_pipeline(model_id=model_id, device=device)
    q_lo, q_mid, q_hi = q_list[0], q_list[1], q_list[2]
    all_rows: list[pd.DataFrame] = []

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
            freq=freq,
            min_context_steps=min_context_steps,
            require_exact_origin=True,
        )
        ctx_wc = build_causal_chronos_context(
            panel_df,
            origin_date=orig_ts,
            well_col=well_col,
            date_col=date_col,
            target_col=wc_col,
            past_covariate_cols=past_covariate_cols,
            max_context_steps=max_context_steps,
            freq=freq,
            min_context_steps=min_context_steps,
            require_exact_origin=True,
        )
        if ctx_oil.empty or ctx_wc.empty:
            continue

        # Strictly NO future_df passed to Chronos3Pipeline.predict_df.
        seed_everything(int(seed), deterministic=True)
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

        raw_o90 = _extract_quantile_column(raw_oil, q_lo)
        raw_o50 = _extract_quantile_column(raw_oil, q_mid)
        raw_o10 = _extract_quantile_column(raw_oil, q_hi)

        raw_w90 = _extract_quantile_column(raw_wc, q_lo)
        raw_w50 = _extract_quantile_column(raw_wc, q_mid)
        raw_w10 = _extract_quantile_column(raw_wc, q_hi)

        for label, arr in (
            (f"{oil_col} q={q_lo}", raw_o90),
            (f"{oil_col} q={q_mid}", raw_o50),
            (f"{oil_col} q={q_hi}", raw_o10),
            (f"{wc_col} q={q_lo}", raw_w90),
            (f"{wc_col} q={q_mid}", raw_w50),
            (f"{wc_col} q={q_hi}", raw_w10),
        ):
            if not np.isfinite(arr).all():
                raise ValueError(
                    f"Non-finite (NaN/Inf) Chronos forecast detected at origin {orig_ts.date()} "
                    f"for target/quantile {label!r}."
                )

        o90 = np.maximum(raw_o90, 0.0)
        o50 = np.maximum(raw_o50, o90)
        o10 = np.maximum(raw_o10, o50)

        w90 = np.clip(raw_w90, 0.0, 1.0)
        w50 = np.clip(raw_w50, w90, 1.0)
        w10 = np.clip(raw_w10, w50, 1.0)

        oil_part = pd.DataFrame(
            {
                "origin_date": orig_ts,
                "well": raw_oil[well_col].to_numpy(),
                "date": _as_dt64_ns(raw_oil[date_col]).to_numpy(),
                "oil_P90": o90,
                "oil_P50": o50,
                "oil_P10": o10,
            }
        )
        wc_part = pd.DataFrame(
            {
                "well": raw_wc[well_col].to_numpy(),
                "date": _as_dt64_ns(raw_wc[date_col]).to_numpy(),
                "wc_P90": w90,
                "wc_P50": w50,
                "wc_P10": w10,
            }
        )
        oil_part["date"] = _as_dt64_ns(oil_part["date"])
        wc_part["date"] = _as_dt64_ns(wc_part["date"])
        merged = oil_part.merge(wc_part, on=["well", "date"], how="inner")
        if len(merged) != len(oil_part):
            raise ValueError(
                f"Oil/WC timestamp alignment mismatch at origin {orig_ts.date()}: "
                f"oil rows={len(oil_part)}, merged rows={len(merged)}."
            )
        merged = merged.sort_values(["well", "date"]).reset_index(drop=True)
        merged["horizon_step"] = merged.groupby("well").cumcount() + 1
        if step_offset is not None:
            final_check = merged.loc[merged["horizon_step"] == int(horizon_steps)]
            expected_ts = orig_ts + int(horizon_steps) * step_offset
            bad_delta = (final_check["date"] - expected_ts).dt.total_seconds().abs() > 1.0
            if bool(bad_delta.any()):
                got_dates = sorted(str(d.date()) for d in final_check.loc[bad_delta, "date"].unique()[:5])
                raise ValueError(
                    f"Chronos output timestamp mismatch for freq={freq!r} at origin {orig_ts.date()} "
                    f"(H={horizon_steps} steps): expected {expected_ts.date()}, got {got_dates}."
                )
        if keep_final_step_only:
            merged = merged.loc[merged["horizon_step"] == int(horizon_steps)].reset_index(drop=True)
        all_rows.append(merged)

    if not all_rows:
        empty = pd.DataFrame(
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
        empty["date"] = _as_dt64_ns(empty["date"])
        empty["origin_date"] = _as_dt64_ns(empty["origin_date"])
        return empty
    out = pd.concat(all_rows, ignore_index=True).sort_values(["origin_date", "well", "date"]).reset_index(drop=True)
    out["date"] = _as_dt64_ns(out["date"])
    out["origin_date"] = _as_dt64_ns(out["origin_date"])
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
    strict_coverage: bool = False,
    matched_keys_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Score a foundation challenger rolling forecast against observed producer rates and water cut.

    Computes equal-well macro ``oil_wape_pct``, ``wc_mae_pts``, ``oil_cov_80_macro_pct``,
    and ``wc_cov_80_macro_pct`` (matching Volve and Egg scoreboards) alongside pooled
    ``oil_wape_vol_weighted_pct``, ``oil_cov_80_pct``, and ``wc_cov_80_pct``.

    Notes on Winkler score units:
    - ``oil_winkler_80`` is computed in linear ``Sm3/d`` units.
    - ``wc_winkler_80`` is computed in water-cut fraction units (``[0, 1]``).
    """
    p = pred_df.copy()
    o = obs_df.copy()
    p["date"] = _as_dt64_ns(p["date"])
    o["date"] = _as_dt64_ns(o["date"])
    if p.duplicated(subset=["well", "date"]).any():
        n_dup = int(p.duplicated(subset=["well", "date"]).sum())
        raise ValueError(f"{model_name!r} predictions contain {n_dup} duplicate (well, date) rows.")

    o_valid = o[["well", "date", oil_col, wc_col]].copy()
    o_valid[oil_col] = pd.to_numeric(o_valid[oil_col], errors="coerce")
    o_valid[wc_col] = pd.to_numeric(o_valid[wc_col], errors="coerce")
    obs_finite = np.isfinite(o_valid[oil_col].to_numpy(dtype=np.float64)) & np.isfinite(
        o_valid[wc_col].to_numpy(dtype=np.float64)
    )
    o_valid = o_valid.loc[obs_finite].copy()

    keys: pd.DataFrame | None = None
    if matched_keys_df is not None:
        if not {"well", "date"}.issubset(matched_keys_df.columns):
            raise ValueError("matched_keys_df must contain 'well' and 'date' columns.")
        keys = matched_keys_df[["well", "date"]].copy()
        keys["date"] = _as_dt64_ns(keys["date"])
        keys = keys.drop_duplicates(subset=["well", "date"]).reset_index(drop=True)
        o_valid = o_valid.merge(keys, on=["well", "date"], how="inner")

    merged = o_valid.merge(p, on=["well", "date"], how="inner")
    if merged.empty:
        raise ValueError(f"Zero overlapping rows between {model_name!r} predictions and observations.")
    expected_n = len(keys) if keys is not None else len(p)
    if strict_coverage and len(merged) != expected_n:
        target_label = "matched key" if keys is not None else "predicted"
        raise ValueError(
            f"Strict coverage violation for {model_name!r}: matched {len(merged)} of {expected_n} {target_label} rows."
        )

    for col in ("oil_P90", "oil_P50", "oil_P10", "wc_P90", "wc_P50", "wc_P10"):
        vals = pd.to_numeric(merged[col], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all():
            raise ValueError(f"{model_name!r} contains non-finite values in column {col!r}.")

    y_o = merged[oil_col].to_numpy(dtype=np.float64)
    p_o = merged["oil_P50"].to_numpy(dtype=np.float64)
    o90 = merged["oil_P90"].to_numpy(dtype=np.float64)
    o10 = merged["oil_P10"].to_numpy(dtype=np.float64)

    y_w = merged[wc_col].to_numpy(dtype=np.float64)
    w90 = merged["wc_P90"].to_numpy(dtype=np.float64)
    w10 = merged["wc_P10"].to_numpy(dtype=np.float64)

    # Equal-well macro metrics matching Volve and Egg scoreboards
    per_well_wape: list[float] = []
    per_well_wc_mae: list[float] = []
    per_well_oil_cov: list[float] = []
    per_well_wc_cov: list[float] = []
    for _well, gw in merged.groupby("well", sort=True):
        yw_o = gw[oil_col].to_numpy(dtype=np.float64)
        pw_o = gw["oil_P50"].to_numpy(dtype=np.float64)
        ow90 = gw["oil_P90"].to_numpy(dtype=np.float64)
        ow10 = gw["oil_P10"].to_numpy(dtype=np.float64)
        yw_w = gw[wc_col].to_numpy(dtype=np.float64)
        pw_w = gw["wc_P50"].to_numpy(dtype=np.float64)
        ww90 = gw["wc_P90"].to_numpy(dtype=np.float64)
        ww10 = gw["wc_P10"].to_numpy(dtype=np.float64)
        per_well_wape.append(100.0 * float(np.sum(np.abs(pw_o - yw_o)) / max(float(np.sum(np.abs(yw_o))), 1e-9)))
        per_well_wc_mae.append(100.0 * float(np.mean(np.abs(pw_w - yw_w))))
        per_well_oil_cov.append(100.0 * float(np.mean((yw_o >= ow90) & (yw_o <= ow10))))
        per_well_wc_cov.append(100.0 * float(np.mean((yw_w >= ww90) & (yw_w <= ww10))))

    oil_wape_macro = float(np.mean(per_well_wape))
    oil_wape_vol = 100.0 * float(np.sum(np.abs(p_o - y_o)) / max(float(np.sum(np.abs(y_o))), 1e-9))
    wc_mae_macro_pts = float(np.mean(per_well_wc_mae))
    oil_cov = 100.0 * float(np.mean((y_o >= o90) & (y_o <= o10)))
    wc_cov = 100.0 * float(np.mean((y_w >= w90) & (y_w <= w10)))
    oil_cov_macro = float(np.mean(per_well_oil_cov))
    wc_cov_macro = float(np.mean(per_well_wc_cov))

    # Winkler scores: oil_winkler_80 in linear Sm3/d units; wc_winkler_80 in fraction [0, 1] units.
    return {
        "model": str(model_name),
        "horizon_days": int(horizon_days),
        "n_rows": int(len(merged)),
        "oil_wape_pct": oil_wape_macro,
        "oil_wape_vol_weighted_pct": oil_wape_vol,
        "wc_mae_pts": wc_mae_macro_pts,
        "oil_cov_80_pct": oil_cov,
        "oil_cov_80_macro_pct": oil_cov_macro,
        "oil_winkler_80": winkler_interval_score(y_o, o90, o10, alpha=0.20),
        "wc_cov_80_pct": wc_cov,
        "wc_cov_80_macro_pct": wc_cov_macro,
        "wc_winkler_80": winkler_interval_score(y_w, w90, w10, alpha=0.20),
    }
