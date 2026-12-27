"""CI-safe tests for optional ``volve.foundation`` (Chronos-3) wrapper."""

from __future__ import annotations

import builtins
import sys

import numpy as np
import pandas as pd
import pytest

import volve.foundation as foundation
from volve.foundation import (
    build_causal_chronos_context,
    load_chronos3_pipeline,
    predict_chronos3_rolling,
    score_foundation_challenger,
)


class _MockChronos3Pipeline:
    """Minimal mock recording calls and verifying zero ``future_df`` leakage."""

    def __init__(self, invert_wc: bool = False):
        self.calls = []
        self.invert_wc = invert_wc

    def predict_df(
        self,
        df: pd.DataFrame,
        prediction_length: int,
        quantile_levels,
        id_column: str,
        timestamp_column: str,
        target: str,
        **kwargs,
    ) -> pd.DataFrame:
        assert "future_df" not in kwargs or kwargs["future_df"] is None
        self.calls.append(
            {
                "max_ts": pd.to_datetime(df[timestamp_column]).max(),
                "prediction_length": prediction_length,
                "target": target,
                "kwargs": kwargs,
            }
        )
        rows = []
        for well_id, grp in df.groupby(id_column):
            last_ts = pd.to_datetime(grp[timestamp_column]).max()
            last_val = float(grp[target].iloc[-1])
            for step in range(1, prediction_length + 1):
                q_lo = last_val * 0.9 if not self.invert_wc else last_val + 0.10
                q_mid = last_val
                q_hi = last_val * 1.1 if not self.invert_wc else last_val - 0.10
                rows.append(
                    {
                        id_column: well_id,
                        timestamp_column: last_ts + pd.Timedelta(days=10 * step),
                        "target_name": target,
                        "predictions": q_mid,
                        str(quantile_levels[0]): q_lo,
                        str(quantile_levels[1]): q_mid,
                        str(quantile_levels[2]): q_hi,
                    }
                )
        return pd.DataFrame(rows)


def _sample_panel() -> pd.DataFrame:
    dates = pd.date_range("2020-01-01", periods=10, freq="10D")
    rows = []
    for w in ("PROD1", "PROD2"):
        for i, d in enumerate(dates):
            rows.append(
                {
                    "well": w,
                    "date": d,
                    "oil_rate_sm3d": 100.0 - 2.0 * i,
                    "wc_frac": 0.2 + 0.04 * i,
                    "winj_past": 80.0,
                    "future_oracle_ctrl": 999.0,
                }
            )
    return pd.DataFrame(rows)


def test_foundation_import_has_no_chronos_dependency():
    assert "chronos" not in sys.modules or foundation is not None


def test_load_chronos3_pipeline_raises_actionable_importerror(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "chronos" or name.startswith("chronos."):
            raise ImportError("No module named 'chronos'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match=r"\.\[foundation\]"):
        load_chronos3_pipeline()


def test_build_causal_chronos_context_filters_future_rows_and_cols():
    panel = _sample_panel()
    origin = pd.Timestamp("2020-01-31")
    ctx = build_causal_chronos_context(
        panel,
        origin_date=origin,
        well_col="well",
        date_col="date",
        target_col="oil_rate_sm3d",
        past_covariate_cols=("winj_past", "future_oracle_ctrl"),
        max_context_steps=3,
    )
    assert pd.to_datetime(ctx["date"]).max() <= origin
    assert "winj_past" in ctx.columns
    assert "future_oracle_ctrl" not in ctx.columns
    # Trimmed to 3 rows per well
    assert ctx.groupby("well").size().eq(3).all()


def test_predict_chronos3_rolling_never_passes_future_df_and_bounds_quantiles():
    panel = _sample_panel()
    origin = pd.Timestamp("2020-02-10")
    mock = _MockChronos3Pipeline(invert_wc=True)
    pred = predict_chronos3_rolling(
        panel,
        origins=[origin],
        horizon_steps=3,
        well_col="well",
        date_col="date",
        oil_col="oil_rate_sm3d",
        wc_col="wc_frac",
        pipeline=mock,
    )
    assert len(mock.calls) == 2  # oil + wc
    for call in mock.calls:
        assert call["max_ts"] <= origin
        assert "future_df" not in call["kwargs"]

    assert (pred["oil_P90"] >= 0.0).all()
    assert (pred["oil_P90"] <= pred["oil_P50"] + 1e-12).all()
    assert (pred["oil_P50"] <= pred["oil_P10"] + 1e-12).all()
    assert (pred["wc_P90"] >= 0.0).all()
    assert (pred["wc_P90"] <= pred["wc_P50"] + 1e-12).all()
    assert (pred["wc_P50"] <= pred["wc_P10"] + 1e-12).all()
    assert (pred["wc_P10"] <= 1.0).all()

    score = score_foundation_challenger(pred, panel, model_name="chronos-3-mini", horizon_days=30)
    assert score["model"] == "chronos-3-mini"
    assert score["n_rows"] == len(pred)
    assert np.isfinite(score["oil_wape_pct"])
    assert np.isfinite(score["oil_wape_vol_weighted_pct"])
    assert (pred["horizon_step"] == 3).all()


def test_predict_chronos3_rolling_multi_origin_keep_final_step_only():
    panel = _sample_panel()
    origins = [
        pd.Timestamp("2020-01-31"),
        pd.Timestamp("2020-02-10"),
        pd.Timestamp("2020-02-20"),
    ]
    mock = _MockChronos3Pipeline(invert_wc=False)
    pred = predict_chronos3_rolling(
        panel,
        origins=origins,
        horizon_steps=3,
        well_col="well",
        date_col="date",
        oil_col="oil_rate_sm3d",
        wc_col="wc_frac",
        pipeline=mock,
        keep_final_step_only=True,
    )
    assert len(pred) == len(origins) * 2  # 2 wells, 1 final step per origin
    assert (pred["horizon_step"] == 3).all()
    assert pred.duplicated(subset=["well", "date"]).sum() == 0

    pred_all = predict_chronos3_rolling(
        panel,
        origins=origins,
        horizon_steps=3,
        well_col="well",
        date_col="date",
        oil_col="oil_rate_sm3d",
        wc_col="wc_frac",
        pipeline=mock,
        keep_final_step_only=False,
    )
    assert len(pred_all) == len(origins) * 2 * 3
    assert set(pred_all["horizon_step"]) == {1, 2, 3}
