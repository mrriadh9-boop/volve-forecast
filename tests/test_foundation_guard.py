"""CI-safe tests for optional ``volve.foundation`` (Chronos-3) wrapper."""

from __future__ import annotations

import builtins
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volve.foundation import (
    _infer_freq_str,
    build_causal_chronos_context,
    load_chronos3_pipeline,
    predict_chronos3_rolling,
    prepare_volve_chronos_panels,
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
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, volve.foundation; assert 'chronos' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"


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


def test_predict_chronos3_freq_10d_and_shifted_timestamp_guard():
    panel = _sample_panel()
    origin = pd.Timestamp("2020-02-10")
    mock = _MockChronos3Pipeline(invert_wc=False)
    pred = predict_chronos3_rolling(
        panel,
        origins=[origin],
        horizon_steps=3,
        pipeline=mock,
        freq="10D",
        keep_final_step_only=True,
    )
    assert (pd.to_datetime(pred["date"]) == pd.Timestamp("2020-03-11")).all()

    class _ShiftedMock(_MockChronos3Pipeline):
        def predict_df(self, df, prediction_length, quantile_levels, id_column, timestamp_column, target, **kwargs):
            out = super().predict_df(
                df, prediction_length, quantile_levels, id_column, timestamp_column, target, **kwargs
            )
            out[timestamp_column] = pd.to_datetime(out[timestamp_column]) + pd.Timedelta(days=1)
            return out

    with pytest.raises(ValueError, match="timestamp mismatch"):
        predict_chronos3_rolling(
            panel,
            origins=[origin],
            horizon_steps=3,
            pipeline=_ShiftedMock(),
            freq="10D",
            keep_final_step_only=True,
        )


def test_predict_chronos3_skips_early_terminating_well():
    # Mirrors Volve 15/9-F-1 C ending earlier than other producers.
    dates_long = pd.date_range("2020-01-01", periods=10, freq="D")
    dates_short = pd.date_range("2020-01-01", periods=5, freq="D")
    rows = []
    for d in dates_long:
        rows.append({"well": "F-11", "date": d, "oil_rate_sm3d": 100.0, "wc_frac": 0.2})
    for d in dates_short:
        rows.append({"well": "F-1C", "date": d, "oil_rate_sm3d": 50.0, "wc_frac": 0.3})
    panel = pd.DataFrame(rows)

    class _DailyMock(_MockChronos3Pipeline):
        def predict_df(self, df, prediction_length, quantile_levels, id_column, timestamp_column, target, **kwargs):
            rows_m = []
            for well_id, grp in df.groupby(id_column):
                last_ts = pd.to_datetime(grp[timestamp_column]).max()
                last_val = float(grp[target].iloc[-1])
                for step in range(1, prediction_length + 1):
                    rows_m.append(
                        {
                            id_column: well_id,
                            timestamp_column: last_ts + pd.Timedelta(days=step),
                            "predictions": last_val,
                            str(quantile_levels[0]): last_val * 0.9,
                            str(quantile_levels[1]): last_val,
                            str(quantile_levels[2]): last_val * 1.1,
                        }
                    )
            return pd.DataFrame(rows_m)

    origins = [pd.Timestamp("2020-01-06"), pd.Timestamp("2020-01-07"), pd.Timestamp("2020-01-08")]
    pred = predict_chronos3_rolling(
        panel, origins=origins, horizon_steps=2, pipeline=_DailyMock(), freq="D", keep_final_step_only=True
    )
    assert set(pred["well"].unique()) == {"F-11"}
    assert len(pred) == 3
    assert pred.duplicated(subset=["well", "date"]).sum() == 0


def test_prepare_volve_chronos_panels_past_only_and_f5_rule():
    dates = pd.date_range("2015-05-20", periods=25, freq="D")
    rows = []
    for i, d in enumerate(dates):
        # Producer with a shut-in gap on May 25 and June 03.
        if d not in (pd.Timestamp("2015-05-25"), pd.Timestamp("2015-06-03")):
            on_hrs = 0.0 if d == pd.Timestamp("2015-05-26") else 24.0
            oil = 0.0 if on_hrs == 0.0 else 100.0 + i
            wat = 0.0 if on_hrs == 0.0 else 20.0 + 0.5 * i
            rows.append(
                {
                    "DATEPRD": d,
                    "NPD_WELL_BORE_NAME": "15/9-F-11",
                    "FLOW_KIND": "production",
                    "ON_STREAM_HRS": on_hrs,
                    "BORE_OIL_VOL": oil,
                    "BORE_WAT_VOL": wat,
                    "BORE_WI_VOL": 0.0,
                    "AVG_DOWNHOLE_PRESSURE": 200.0,
                }
            )
        # 15/9-F-5 injector (must stay in field WI, excluded from producers)
        rows.append(
            {
                "DATEPRD": d,
                "NPD_WELL_BORE_NAME": "15/9-F-5",
                "FLOW_KIND": "injection",
                "ON_STREAM_HRS": 24.0,
                "BORE_OIL_VOL": 0.0,
                "BORE_WAT_VOL": 0.0,
                "BORE_WI_VOL": 500.0,
                "AVG_DOWNHOLE_PRESSURE": np.nan,
            }
        )
    raw = pd.DataFrame(rows)
    ctx, blind = prepare_volve_chronos_panels(raw, cutoff_date="2015-06-01")
    assert set(ctx["well"].unique()) == {"15/9-F-11"}
    assert "15/9-F-5" not in set(ctx["well"].unique())
    assert (ctx["field_wi_30d"] > 0.0).all()
    assert _infer_freq_str(pd.DatetimeIndex(ctx["date"])) == "D"
    # Shut-in gap on 2015-05-25 inherits strictly from 2015-05-24 (104.0), never 2015-05-27 (107.0).
    gap_row = ctx.loc[ctx["date"] == pd.Timestamp("2015-05-25")].iloc[0]
    assert np.isclose(gap_row["oil_rate_sm3d"], 104.0)
    assert gap_row["is_active"] == 0.0
    assert (pd.to_datetime(blind["date"]) >= pd.Timestamp("2015-06-01")).all()
    assert pd.Timestamp("2015-06-03") not in set(pd.to_datetime(blind["date"]))


def test_score_foundation_strict_coverage_and_datetime_us_compat():
    panel = _sample_panel()
    panel_us = panel.copy()
    panel_us["date"] = pd.to_datetime(panel_us["date"]).astype("datetime64[us]")
    pred = predict_chronos3_rolling(
        panel_us,
        origins=[pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-10")],
        horizon_steps=3,
        pipeline=_MockChronos3Pipeline(),
        freq="10D",
    )
    score = score_foundation_challenger(pred, panel_us, strict_coverage=True)
    assert score["n_rows"] == len(pred)

    # Dropping one of the two target dates triggers strict_coverage error.
    panel_short = panel_us.loc[panel_us["date"] != pd.Timestamp("2020-03-11")].copy()
    with pytest.raises(ValueError, match="Strict coverage violation"):
        score_foundation_challenger(pred, panel_short, strict_coverage=True)


def test_v090_notebooks_valid_json_and_static_hygiene():
    repo_root = Path(__file__).resolve().parents[1]
    nb_opm = repo_root / "notebooks" / "egg_opm_benchmark.ipynb"
    nb_ml = repo_root / "notebooks" / "egg_ml_and_foundation.ipynb"

    opm_text = nb_opm.read_text(encoding="utf-8")
    ml_text = nb_ml.read_text(encoding="utf-8")
    opm_json = json.loads(opm_text)
    ml_json = json.loads(ml_text)
    assert opm_json["nbformat"] == 4 and ml_json["nbformat"] == 4

    assert "mpirun" not in opm_text
    for required in (
        "align_summary_to_schedule_days",
        "MDARCY.INC",
        "ThreadPoolExecutor",
        "opm_quarterly_open_loop_posterior.csv",
        "opm_rolling_90d_exact_posterior.csv",
    ):
        assert required in opm_text, f"Missing {required!r} in egg_opm_benchmark.ipynb"

    for forbidden in ("BLIND_CUTOFF_DATE", "load_volve_data"):
        assert forbidden not in ml_text, f"Forbidden stale symbol {forbidden!r} in egg_ml_and_foundation.ipynb"
    for required in (
        "SplitConfig",
        "load_raw_volve",
        "prepare_volve_chronos_panels",
        "VOLVE_ORIGIN_STRIDE",
        "egg_mode2_h90_exact_parity.csv",
        "strict_coverage=True",
    ):
        assert required in ml_text, f"Missing {required!r} in egg_ml_and_foundation.ipynb"


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf")])
def test_predict_chronos3_rejects_nonfinite_quantiles(bad_val):
    class _BadQuantileMock(_MockChronos3Pipeline):
        def predict_df(self, df, prediction_length, quantile_levels, id_column, timestamp_column, target, **kwargs):
            out = super().predict_df(
                df, prediction_length, quantile_levels, id_column, timestamp_column, target, **kwargs
            )
            out.loc[out.index[0], str(quantile_levels[1])] = bad_val
            return out

    panel = _sample_panel()
    with pytest.raises(ValueError, match="Non-finite"):
        predict_chronos3_rolling(
            panel,
            origins=[pd.Timestamp("2020-02-10")],
            horizon_steps=3,
            pipeline=_BadQuantileMock(),
            freq="10D",
        )


def test_score_foundation_matched_keys_and_macro_coverage():
    dates = pd.date_range("2020-01-01", periods=5, freq="D")
    pred_rows = []
    obs_rows = []
    # PROD1: 4 matched rows inside band (100% cov) + 1 unmatched row outside band
    for i, d in enumerate(dates):
        in_band = i < 4
        pred_rows.append(
            {
                "well": "PROD1",
                "date": d,
                "oil_P90": 90.0,
                "oil_P50": 100.0,
                "oil_P10": 110.0,
                "wc_P90": 0.30,
                "wc_P50": 0.40,
                "wc_P10": 0.50,
            }
        )
        obs_rows.append(
            {
                "well": "PROD1",
                "date": d,
                "oil_rate_sm3d": 100.0 if in_band else 250.0,
                "wc_frac": 0.40 if in_band else 0.90,
            }
        )
    # PROD2: 1 matched row outside band (0% cov)
    pred_rows.append(
        {
            "well": "PROD2",
            "date": dates[0],
            "oil_P90": 90.0,
            "oil_P50": 100.0,
            "oil_P10": 110.0,
            "wc_P90": 0.30,
            "wc_P50": 0.40,
            "wc_P10": 0.50,
        }
    )
    obs_rows.append(
        {
            "well": "PROD2",
            "date": dates[0],
            "oil_rate_sm3d": 200.0,
            "wc_frac": 0.85,
        }
    )
    pred = pd.DataFrame(pred_rows)
    obs = pd.DataFrame(obs_rows)
    matched_keys = pd.DataFrame(
        [{"well": "PROD1", "date": d} for d in dates[:4]] + [{"well": "PROD2", "date": dates[0]}]
    )

    score = score_foundation_challenger(
        pred,
        obs,
        model_name="chronos-3-mini",
        horizon_days=30,
        strict_coverage=True,
        matched_keys_df=matched_keys,
    )
    assert score["n_rows"] == 5
    assert score["oil_cov_80_macro_pct"] == pytest.approx(50.0)
    assert score["oil_cov_80_pct"] == pytest.approx(80.0)
    assert score["wc_cov_80_macro_pct"] == pytest.approx(50.0)
    assert score["wc_cov_80_pct"] == pytest.approx(80.0)
    assert np.isfinite(score["oil_winkler_80"])
    assert np.isfinite(score["wc_winkler_80"])


def test_egg_notebooks_branch_main_and_valid_json():
    repo_root = Path(__file__).resolve().parents[1]
    for nb_name in (
        "egg_opm_benchmark.ipynb",
        "egg_ml_and_foundation.ipynb",
        "egg_counterfactual_opt.ipynb",
    ):
        nb_path = repo_root / "notebooks" / nb_name
        nb_text = nb_path.read_text(encoding="utf-8")
        nb_json = json.loads(nb_text)
        assert nb_json["nbformat"] == 4, f"Unexpected nbformat in {nb_name}"
        source_text = "\n".join(
            "".join(cell.get("source", [])) if isinstance(cell.get("source"), list) else str(cell.get("source", ""))
            for cell in nb_json["cells"]
        )
        assert 'GIT_BRANCH = "main"' in source_text, f'Missing GIT_BRANCH = "main" in {nb_name}'
        for stale_branch in ("feat/v090-egg-benchmark", "feat/v100-counterfactual-opt"):
            assert stale_branch not in nb_text, f"Stale branch {stale_branch!r} found in {nb_name}"


def test_predict_chronos3_rolling_seed_reproducibility():
    class _StochasticMock(_MockChronos3Pipeline):
        def predict_df(self, df, prediction_length, quantile_levels, id_column, timestamp_column, target, **kwargs):
            out = super().predict_df(
                df, prediction_length, quantile_levels, id_column, timestamp_column, target, **kwargs
            )
            jitter = np.random.uniform(0.0, 0.05, size=len(out))
            for q in quantile_levels:
                out[str(q)] = out[str(q)] + jitter
            return out

    panel = _sample_panel()
    origin = pd.Timestamp("2020-02-10")
    p1 = predict_chronos3_rolling(panel, origins=[origin], horizon_steps=3, pipeline=_StochasticMock(), seed=123)
    p2 = predict_chronos3_rolling(panel, origins=[origin], horizon_steps=3, pipeline=_StochasticMock(), seed=123)
    p3 = predict_chronos3_rolling(panel, origins=[origin], horizon_steps=3, pipeline=_StochasticMock(), seed=456)
    pd.testing.assert_frame_equal(p1, p2)
    assert not np.allclose(p1["oil_P50"].to_numpy(), p3["oil_P50"].to_numpy())


# ---------------------------------------------------------------------------
# Additional Causal Context & Scoring Edge Cases
# ---------------------------------------------------------------------------


def test_build_causal_chronos_context_validation_and_edge_cases():
    panel = _sample_panel()
    origin = pd.Timestamp("2020-02-20")

    with pytest.raises(ValueError, match="max_context_steps must be positive"):
        build_causal_chronos_context(panel, origin_date=origin, max_context_steps=0)
    with pytest.raises(ValueError, match="min_context_steps must be >= 1"):
        build_causal_chronos_context(panel, origin_date=origin, min_context_steps=0)
    with pytest.raises(KeyError, match="panel_df must contain"):
        build_causal_chronos_context(panel.drop(columns=["oil_rate_sm3d"]), origin_date=origin)
    with pytest.raises(ValueError, match="No rows found"):
        build_causal_chronos_context(panel, origin_date="2019-12-31")

    # All forbidden future hints are stripped case-insensitively
    p_hints = panel.copy()
    hint_cols = ("ORACLE_col", "y_future_x", "true_future", "target_future", "post_tcut_val")
    for col in hint_cols:
        p_hints[col] = 123.0
    ctx_hints = build_causal_chronos_context(
        p_hints,
        origin_date=origin,
        past_covariate_cols=("winj_past", *hint_cols),
    )
    assert "winj_past" in ctx_hints.columns
    for col in hint_cols:
        assert col not in ctx_hints.columns

    # Duplicate (well, date) rows keep last
    p_dup = pd.concat(
        [
            panel,
            pd.DataFrame(
                [
                    {
                        "well": "PROD1",
                        "date": pd.Timestamp("2020-01-01"),
                        "oil_rate_sm3d": 777.0,
                        "wc_frac": 0.1,
                        "winj_past": 80.0,
                        "future_oracle_ctrl": 999.0,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    ctx_dup = build_causal_chronos_context(p_dup, origin_date=origin, max_context_steps=20)
    first_p1 = ctx_dup.loc[(ctx_dup["well"] == "PROD1") & (ctx_dup["date"] == pd.Timestamp("2020-01-01"))]
    assert len(first_p1) == 1
    assert first_p1["oil_rate_sm3d"].iloc[0] == pytest.approx(777.0)

    # freq="10D" reindexing forward-fills internal gaps (never bfill) and fills leading covariate NaN with 0.0
    p_gap = pd.DataFrame(
        {
            "well": ["P1", "P1", "P1"],
            "date": pd.to_datetime(["2020-01-01", "2020-01-21", "2020-01-31"]),
            "oil_rate_sm3d": [100.0, 200.0, 300.0],
            "winj_past": [np.nan, 50.0, 60.0],
        }
    )
    ctx_gap = build_causal_chronos_context(
        p_gap,
        origin_date="2020-01-31",
        past_covariate_cols=("winj_past",),
        freq="10D",
        min_context_steps=3,
    )
    assert list(pd.to_datetime(ctx_gap["date"])) == list(pd.date_range("2020-01-01", periods=4, freq="10D"))
    assert list(ctx_gap["oil_rate_sm3d"]) == pytest.approx([100.0, 100.0, 200.0, 300.0])
    assert list(ctx_gap["winj_past"]) == pytest.approx([0.0, 0.0, 50.0, 60.0])

    # require_exact_origin=False keeps early-terminating well; True drops it (empty when all dropped)
    p_early = panel.loc[panel["date"] <= pd.Timestamp("2020-01-21")].copy()
    ctx_drop = build_causal_chronos_context(p_early, origin_date="2020-02-10", require_exact_origin=True)
    assert ctx_drop.empty
    assert str(ctx_drop["date"].dtype) == "datetime64[ns]"
    ctx_keep = build_causal_chronos_context(p_early, origin_date="2020-02-10", require_exact_origin=False)
    assert not ctx_keep.empty
    assert pd.to_datetime(ctx_keep["date"]).max() == pd.Timestamp("2020-01-21")

    # Wells shorter than min_context_steps are excluded
    ctx_short = build_causal_chronos_context(p_early, origin_date="2020-01-21", min_context_steps=10)
    assert ctx_short.empty


def test_score_foundation_challenger_error_and_numerical_edge_cases():
    d0 = pd.Timestamp("2020-01-01")
    d1 = pd.Timestamp("2020-01-02")
    obs = pd.DataFrame(
        [
            {"well": "A", "date": d0, "oil_rate_sm3d": 100.0, "wc_frac": 0.2},
            {"well": "B", "date": d0, "oil_rate_sm3d": 300.0, "wc_frac": 0.5},
        ]
    )
    pred = pd.DataFrame(
        [
            {
                "well": "A",
                "date": d0,
                "oil_P90": 90.0,
                "oil_P50": 110.0,  # err=10 -> well A WAPE = 10%
                "oil_P10": 120.0,  # covers 100
                "wc_P90": 0.15,
                "wc_P50": 0.24,  # err=0.04 -> 4 pts
                "wc_P10": 0.25,  # covers 0.2
            },
            {
                "well": "B",
                "date": d0,
                "oil_P90": 200.0,
                "oil_P50": 240.0,  # err=60 -> well B WAPE = 20%
                "oil_P10": 250.0,  # misses 300 by +50 -> winkler = 50 + 10*50 = 550
                "wc_P90": 0.20,
                "wc_P50": 0.34,  # err=0.16 -> 16 pts
                "wc_P10": 0.40,  # misses 0.5 by +0.1 -> winkler = 0.2 + 10*0.1 = 1.2
            },
        ]
    )

    # Exact hand-computed metrics
    score = score_foundation_challenger(pred, obs, model_name="m", horizon_days=10)
    assert score["n_rows"] == 2
    assert score["oil_wape_pct"] == pytest.approx(15.0)  # macro mean(10%, 20%)
    assert score["oil_wape_vol_weighted_pct"] == pytest.approx(17.5)  # (10+60)/(100+300)
    assert score["wc_mae_pts"] == pytest.approx(10.0)  # mean(4, 16) pts
    assert score["oil_cov_80_pct"] == pytest.approx(50.0)
    assert score["oil_cov_80_macro_pct"] == pytest.approx(50.0)
    assert score["wc_cov_80_pct"] == pytest.approx(50.0)
    assert score["wc_cov_80_macro_pct"] == pytest.approx(50.0)
    # oil winkler: mean(30, 550) = 290; wc winkler: mean(0.10, 1.20) = 0.65
    assert score["oil_winkler_80"] == pytest.approx(290.0)
    assert score["wc_winkler_80"] == pytest.approx(0.65)

    # Duplicate (well, date) in pred_df rejected
    with pytest.raises(ValueError, match="duplicate"):
        score_foundation_challenger(pd.concat([pred, pred.iloc[:1]], ignore_index=True), obs)

    # matched_keys_df missing required column rejected
    with pytest.raises(ValueError, match="matched_keys_df"):
        score_foundation_challenger(pred, obs, matched_keys_df=pd.DataFrame({"well": ["A"]}))

    # Zero overlapping rows rejected
    obs_no_overlap = obs.copy()
    obs_no_overlap["date"] = d1
    with pytest.raises(ValueError, match="Zero overlapping rows"):
        score_foundation_challenger(pred, obs_no_overlap)

    # Non-finite prediction value rejected
    pred_nan = pred.copy()
    pred_nan.loc[0, "oil_P50"] = np.nan
    with pytest.raises(ValueError, match="non-finite values"):
        score_foundation_challenger(pred_nan, obs)

    # Non-finite observation rows are filtered out; strict_coverage raises
    obs_nan = obs.copy()
    obs_nan.loc[1, "wc_frac"] = np.nan
    score_partial = score_foundation_challenger(pred, obs_nan, strict_coverage=False)
    assert score_partial["n_rows"] == 1
    with pytest.raises(ValueError, match="Strict coverage violation"):
        score_foundation_challenger(pred, obs_nan, strict_coverage=True)

    # All-zero observed oil rates stay finite (no divide-by-zero)
    obs_zero = pd.DataFrame([{"well": "A", "date": d0, "oil_rate_sm3d": 0.0, "wc_frac": 0.0}])
    pred_zero = pd.DataFrame(
        [
            {
                "well": "A",
                "date": d0,
                "oil_P90": 0.0,
                "oil_P50": 0.0,
                "oil_P10": 0.0,
                "wc_P90": 0.0,
                "wc_P50": 0.0,
                "wc_P10": 0.0,
            }
        ]
    )
    score_zero = score_foundation_challenger(pred_zero, obs_zero)
    assert score_zero["oil_wape_pct"] == pytest.approx(0.0)
    assert score_zero["oil_wape_vol_weighted_pct"] == pytest.approx(0.0)
    assert np.isfinite(score_zero["oil_winkler_80"])
    assert np.isfinite(score_zero["wc_winkler_80"])
