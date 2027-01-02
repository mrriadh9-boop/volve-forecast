"""Deterministic CI-safe tests for generic field CSV adapter and CLI subcommands."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volve.adapter import (
    FieldForecastConfig,
    FieldSchema,
    load_field_csv,
    run_field_forecast,
)
from volve.cli import main as cli_main
from volve.cli import parse_args

# ---------------------------------------------------------------------------
# Synthetic Field Generators
# ---------------------------------------------------------------------------


def _make_daily_field_frames(
    n_days: int = 320,
    start_date: str = "2020-01-01",
    with_injectors: bool = True,
    with_sensors: bool = True,
    seed: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date, periods=n_days, freq="D")
    t = np.arange(n_days, dtype=np.float64)

    prod_parts = []
    for idx, (well, q0, wc0) in enumerate((("P-A", 800.0, 0.15), ("P-B", 550.0, 0.25))):
        oil = np.maximum(q0 * np.exp(-0.0012 * t) + rng.normal(0.0, q0 * 0.02, size=n_days), 20.0)
        wc = np.clip(wc0 + 0.0005 * t + rng.normal(0.0, 0.01, size=n_days), 0.05, 0.90)
        wat = oil * wc / (1.0 - wc)
        df = pd.DataFrame(
            {
                "date": dates.strftime("%Y-%m-%d"),
                "well": well,
                "oil_rate": oil,
                "water_rate": wat,
            }
        )
        if with_sensors:
            df["on_stream_hrs"] = 23.0 + rng.uniform(-1.0, 1.0, size=n_days)
            df["bhp"] = 240.0 - 0.04 * t + rng.normal(0.0, 1.0, size=n_days)
            df["whp"] = 40.0 + rng.normal(0.0, 0.8, size=n_days)
            df["wht"] = 68.0 + rng.normal(0.0, 0.5, size=n_days)
            df["choke"] = 50.0 + 2.0 * idx + rng.normal(0.0, 1.0, size=n_days)
        prod_parts.append(df)
    prod_df = pd.concat(prod_parts, ignore_index=True)

    if with_injectors:
        inj_parts = []
        for well, rate in (("I-1", 1000.0), ("I-2", 750.0)):
            wi = np.maximum(rate + rng.normal(0.0, 30.0, size=n_days), 100.0)
            inj_parts.append(
                pd.DataFrame(
                    {
                        "date": dates.strftime("%Y-%m-%d"),
                        "well": well,
                        "water_inj_rate": wi,
                    }
                )
            )
        inj_df = pd.concat(inj_parts, ignore_index=True)
    else:
        inj_df = pd.DataFrame(columns=["date", "well", "water_inj_rate"])

    return prod_df, inj_df


def _make_multiday_field_frames(
    n_steps: int = 80,
    step_days: int = 10,
    start_date: str = "2020-01-01",
    with_injectors: bool = True,
    seed: int = 11,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date, periods=n_steps, freq=f"{step_days}D")
    t = np.arange(n_steps, dtype=np.float64) * float(step_days)

    prod_parts = []
    for well, q0, wc0 in (("M-1", 600.0, 0.10), ("M-2", 420.0, 0.20)):
        oil = np.maximum(q0 * np.exp(-0.0010 * t) + rng.normal(0.0, q0 * 0.02, size=n_steps), 15.0)
        wc = np.clip(wc0 + 0.0004 * t + rng.normal(0.0, 0.01, size=n_steps), 0.02, 0.92)
        wat = oil * wc / (1.0 - wc)
        prod_parts.append(
            pd.DataFrame(
                {
                    "date": dates.strftime("%Y-%m-%d"),
                    "well": well,
                    "oil_rate": oil,
                    "water_rate": wat,
                }
            )
        )
    prod_df = pd.concat(prod_parts, ignore_index=True)

    if with_injectors:
        inj_df = pd.DataFrame(
            {
                "date": dates.strftime("%Y-%m-%d"),
                "well": "MI-1",
                "water_inj_rate": np.maximum(900.0 + rng.normal(0.0, 25.0, size=n_steps), 100.0),
            }
        )
    else:
        inj_df = pd.DataFrame(columns=["date", "well", "water_inj_rate"])
    return prod_df, inj_df


def _assert_non_crossing(df: pd.DataFrame) -> None:
    assert (df["oil_P90_low"] >= 0.0).all()
    assert (df["oil_P90_low"] <= df["oil_P50_mid"] + 1e-9).all()
    assert (df["oil_P50_mid"] <= df["oil_P10_high"] + 1e-9).all()
    assert (df["oil_P90_cal"] >= 0.0).all()
    assert (df["oil_P90_cal"] <= df["oil_P50_mid"] + 1e-9).all()
    assert (df["oil_P50_mid"] <= df["oil_P10_cal"] + 1e-9).all()

    assert (df["wc_P90_low"] >= 0.0).all()
    assert (df["wc_P90_low"] <= df["wc_P50_mid"] + 1e-9).all()
    assert (df["wc_P50_mid"] <= df["wc_P10_high"] + 1e-9).all()
    assert (df["wc_P10_high"] <= 1.0 + 1e-9).all()
    assert (df["wc_P90_cal"] >= 0.0).all()
    assert (df["wc_P90_cal"] <= df["wc_P50_mid"] + 1e-9).all()
    assert (df["wc_P50_mid"] <= df["wc_P10_cal"] + 1e-9).all()
    assert (df["wc_P10_cal"] <= 1.0 + 1e-9).all()


# ---------------------------------------------------------------------------
# Schema Validation & Ingestion Tests
# ---------------------------------------------------------------------------


def test_load_field_csv_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_field_csv(tmp_path / "does_not_exist.csv")


def test_load_field_csv_missing_required_cols(tmp_path: Path) -> None:
    p = tmp_path / "bad.csv"
    pd.DataFrame({"date": ["2020-01-01"], "well": ["W1"], "oil_rate": [100.0]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="water"):
        load_field_csv(p)

    p2 = tmp_path / "bad2.csv"
    pd.DataFrame({"well": ["W1"], "oil_rate": [100.0], "water_rate": [20.0]}).to_csv(p2, index=False)
    with pytest.raises(ValueError, match="date"):
        load_field_csv(p2)


def test_load_field_csv_validation_errors(tmp_path: Path) -> None:
    # Unparseable dates
    p_date = tmp_path / "bad_date.csv"
    pd.DataFrame(
        {
            "date": ["not-a-date", "2020-01-02"],
            "well": ["W1", "W1"],
            "oil_rate": [100.0, 99.0],
            "water_rate": [10.0, 11.0],
        }
    ).to_csv(p_date, index=False)
    with pytest.raises(ValueError, match="Unparseable date"):
        load_field_csv(p_date)

    # Negative oil
    p_neg = tmp_path / "neg_oil.csv"
    pd.DataFrame(
        {
            "date": ["2020-01-01", "2020-01-02"],
            "well": ["W1", "W1"],
            "oil_rate": [-5.0, 99.0],
            "water_rate": [10.0, 11.0],
        }
    ).to_csv(p_neg, index=False)
    with pytest.raises(ValueError, match="Negative"):
        load_field_csv(p_neg)

    # Out-of-range water_cut
    p_wc = tmp_path / "bad_wc.csv"
    pd.DataFrame(
        {"date": ["2020-01-01", "2020-01-02"], "well": ["W1", "W1"], "oil_rate": [100.0, 99.0], "water_cut": [1.2, 0.2]}
    ).to_csv(p_wc, index=False)
    with pytest.raises(ValueError, match="water_cut"):
        load_field_csv(p_wc)

    # Duplicate (well, date) in producers
    p_dup = tmp_path / "dup.csv"
    pd.DataFrame(
        {
            "date": ["2020-01-01", "2020-01-01"],
            "well": ["W1", "W1"],
            "oil_rate": [100.0, 99.0],
            "water_rate": [10.0, 11.0],
        }
    ).to_csv(p_dup, index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        load_field_csv(p_dup)

    # Empty producer table after role split
    p_empty = tmp_path / "empty_prod.csv"
    pd.DataFrame(
        {
            "date": ["2020-01-01"],
            "well": ["I1"],
            "role": ["injection"],
            "oil_rate": [0.0],
            "water_rate": [0.0],
            "water_inj_rate": [500.0],
        }
    ).to_csv(p_empty, index=False)
    with pytest.raises(ValueError, match="empty"):
        load_field_csv(p_empty)


def test_load_field_csv_aliases_unified_and_no_volve_hardcoding(tmp_path: Path) -> None:
    # Unified CSV using case-insensitive aliases and including "15/9-F-5" as a producer.
    dates = pd.date_range("2021-01-01", periods=10, freq="D")
    prod_part = pd.DataFrame(
        {
            "DATEPRD": dates.strftime("%Y-%m-%d"),
            "WELL_NAME": "15/9-F-5",
            "FLOW_KIND": "Production",
            "BORE_OIL_VOL": 300.0,
            "BORE_WAT_VOL": 100.0,
            "BORE_WI_VOL": 0.0,
        }
    )
    inj_part = pd.DataFrame(
        {
            "DATEPRD": dates.strftime("%Y-%m-%d"),
            "WELL_NAME": "INJ-X",
            "FLOW_KIND": "Injection",
            "BORE_OIL_VOL": 0.0,
            "BORE_WAT_VOL": 0.0,
            "BORE_WI_VOL": 700.0,
        }
    )
    p = tmp_path / "unified.csv"
    pd.concat([prod_part, inj_part], ignore_index=True).to_csv(p, index=False)

    ds = load_field_csv(p)
    assert ds.cadence == "daily"
    assert ds.step_days == 1.0
    assert ds.producers == ("15/9-F-5",)  # Zero Volve hardcoding
    assert ds.injectors == ("INJ-X",)
    assert ds.has_injectors is True
    assert ds.has_surface_sensors is False
    assert ds.has_bhp is False
    assert ds.has_uptime is False
    assert (ds.prod_df["ON_STREAM_HRS"] == 24.0).all()

    # Unified CSV without role column (auto-split via positive water_inj with zero oil)
    p_norole = tmp_path / "unified_norole.csv"
    pd.concat([prod_part, inj_part], ignore_index=True).drop(columns=["FLOW_KIND"]).to_csv(p_norole, index=False)
    ds2 = load_field_csv(p_norole)
    assert ds2.producers == ("15/9-F-5",)
    assert ds2.injectors == ("INJ-X",)
    assert ds2.has_injectors is True

    # Explicit exclusion honored when configured via FieldSchema
    with pytest.raises(ValueError, match="empty"):
        load_field_csv(p, schema=FieldSchema(excluded_producers=("15/9-F-5",)))


def test_run_field_forecast_invalid_cutoff_order(tmp_path: Path) -> None:
    prod_df, inj_df = _make_daily_field_frames(n_days=200)
    p_csv, i_csv = tmp_path / "prod.csv", tmp_path / "inj.csv"
    prod_df.to_csv(p_csv, index=False)
    inj_df.to_csv(i_csv, index=False)
    ds = load_field_csv(p_csv, injectors_csv=i_csv)

    with pytest.raises(ValueError, match="Invalid split ordering"):
        run_field_forecast(
            ds,
            config=FieldForecastConfig(val_start="2020-05-01", cutoff_date="2020-04-01", smoke=True, device="cpu"),
        )


# ---------------------------------------------------------------------------
# End-to-End Daily & Multi-Day Forecast Tests
# ---------------------------------------------------------------------------


def _assert_convex_metadata(metadata: dict) -> None:
    assert metadata["stacking_mode"] == "cv_convex"
    assert set(metadata["blend_candidates"]) == {"Q-HistGBR", "Q-GRU", "Q-TCN", "Last-Median", "Rolling-DCA"}
    for key in ("blend_oil_weights", "blend_wc_weights"):
        weights = np.asarray(metadata[key])
        assert weights.shape == (5,)
        assert np.isfinite(weights).all()
        assert (weights >= 0.0).all()
        assert weights.sum() == pytest.approx(1.0)


def test_daily_field_with_injectors_and_sensors_smoke(tmp_path: Path) -> None:
    prod_df, inj_df = _make_daily_field_frames(n_days=300, with_injectors=True, with_sensors=True, seed=7)
    p_csv, i_csv = tmp_path / "prod.csv", tmp_path / "inj.csv"
    prod_df.to_csv(p_csv, index=False)
    inj_df.to_csv(i_csv, index=False)
    out_dir = tmp_path / "out_daily_full"

    ds = load_field_csv(p_csv, injectors_csv=i_csv)
    assert ds.cadence == "daily"
    assert ds.has_injectors is True
    assert ds.has_surface_sensors is True
    assert ds.has_bhp is True
    assert ds.has_uptime is True

    res = run_field_forecast(
        ds,
        config=FieldForecastConfig(
            horizon_days=15,
            seq_len=15,
            min_well_samples=20,
            model_family="blend_all",
            device="cpu",
            smoke=True,
        ),
        output_dir=out_dir,
    )
    assert res.cadence == "daily"
    assert res.feature_set == "v3_crm_physics"
    assert not res.predictions_df.empty
    assert not res.scoreboard_df.empty
    assert not res.calibration_scoreboard_df.empty
    assert not res.portfolio_mc_df.empty
    assert not res.crmp_params_df.empty
    assert not res.koval_params_df.empty
    _assert_non_crossing(res.predictions_df)

    expected_files = (
        "calibrated_predictions.csv",
        "test_scoreboard.csv",
        "calibration_scoreboard.csv",
        "portfolio_mc.csv",
        "run_metadata.json",
        "crmp_parameters.csv",
        "koval_parameters.csv",
    )
    for fname in expected_files:
        assert (out_dir / fname).exists(), f"Missing artifact: {fname}"
    meta = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["feature_set"] == "v3_crm_physics"
    _assert_convex_metadata(meta)
    assert meta == res.metadata


def test_daily_field_sensorless_no_injectors_zero_warnings(tmp_path: Path) -> None:
    prod_df, _ = _make_daily_field_frames(n_days=280, with_injectors=False, with_sensors=False, seed=13)
    p_csv = tmp_path / "prod_minimal.csv"
    prod_df.to_csv(p_csv, index=False)

    ds = load_field_csv(p_csv)
    assert ds.cadence == "daily"
    assert ds.has_injectors is False
    assert ds.has_surface_sensors is False
    assert ds.has_bhp is False
    assert ds.has_uptime is False
    assert ds.injectors == ()

    res = run_field_forecast(
        ds,
        config=FieldForecastConfig(
            horizon_days=15,
            seq_len=15,
            min_well_samples=20,
            model_family="blend_all",
            stacking_mode="fixed",
            device="cpu",
            smoke=True,
        ),
    )
    assert res.feature_set == "v1_baseline"
    assert not res.predictions_df.empty
    assert not res.portfolio_mc_df.empty
    assert res.crmp_params_df.empty
    assert res.koval_params_df.empty
    assert res.metadata["stacking_mode"] == "fixed"
    assert res.metadata["blend_candidates"] == ["Q-GRU", "Q-TCN", "Q-HistGBR"]
    assert res.metadata["blend_oil_weights"] == res.metadata["blend_wc_weights"] == [0.5, 0.25, 0.25]
    _assert_non_crossing(res.predictions_df)


def test_multiday_10d_cadence_smoke(tmp_path: Path) -> None:
    prod_df, inj_df = _make_multiday_field_frames(n_steps=70, step_days=10, with_injectors=True, seed=19)
    p_csv, i_csv = tmp_path / "prod_10d.csv", tmp_path / "inj_10d.csv"
    prod_df.to_csv(p_csv, index=False)
    inj_df.to_csv(i_csv, index=False)

    ds = load_field_csv(p_csv, injectors_csv=i_csv)
    assert ds.cadence == "multi_day"
    assert ds.step_days == pytest.approx(10.0)
    assert ds.has_injectors is True

    res = run_field_forecast(
        ds,
        config=FieldForecastConfig(
            horizon_days=30,
            seq_len=10,
            model_family="blend_all",
            device="cpu",
            smoke=True,
        ),
        output_dir=tmp_path / "out_multiday",
    )
    assert res.cadence == "multi_day"
    assert res.step_days == pytest.approx(10.0)
    assert not res.predictions_df.empty
    assert not res.portfolio_mc_df.empty
    _assert_non_crossing(res.predictions_df)
    _assert_convex_metadata(res.metadata)
    assert (tmp_path / "out_multiday" / "portfolio_mc.csv").exists()
    assert (tmp_path / "out_multiday" / "run_metadata.json").exists()


# ---------------------------------------------------------------------------
# Strict Future-Perturbation Zero-Leakage Tests
# ---------------------------------------------------------------------------


def test_daily_future_perturbation_invariance(tmp_path: Path) -> None:
    prod_df, inj_df = _make_daily_field_frames(n_days=280, with_injectors=True, with_sensors=True, seed=23)
    cutoff_date = "2020-08-01"
    val_start = "2020-06-15"

    p_clean, i_clean = tmp_path / "p_clean.csv", tmp_path / "i_clean.csv"
    prod_df.to_csv(p_clean, index=False)
    inj_df.to_csv(i_clean, index=False)

    # Perturb oil, water, and water injection from the cutoff onward, including a change in WC.
    prod_pert = prod_df.copy()
    m_p = pd.to_datetime(prod_pert["date"]) >= pd.Timestamp(cutoff_date)
    prod_pert.loc[m_p, "oil_rate"] = prod_pert.loc[m_p, "oil_rate"] * 10.0
    prod_pert.loc[m_p, "water_rate"] = prod_pert.loc[m_p, "water_rate"] * 3.0
    inj_pert = inj_df.copy()
    m_i = pd.to_datetime(inj_pert["date"]) >= pd.Timestamp(cutoff_date)
    inj_pert.loc[m_i, "water_inj_rate"] = inj_pert.loc[m_i, "water_inj_rate"] * 10.0

    p_pert, i_pert = tmp_path / "p_pert.csv", tmp_path / "i_pert.csv"
    prod_pert.to_csv(p_pert, index=False)
    inj_pert.to_csv(i_pert, index=False)

    cfg = FieldForecastConfig(
        val_start=val_start,
        cutoff_date=cutoff_date,
        horizon_days=15,
        seq_len=15,
        min_well_samples=20,
        model_family="blend_all",
        ensemble_seeds=(42,),
        max_epochs=2,
        device="cpu",
        smoke=True,
    )
    res_clean = run_field_forecast(load_field_csv(p_clean, injectors_csv=i_clean), config=cfg)
    res_pert = run_field_forecast(load_field_csv(p_pert, injectors_csv=i_pert), config=cfg)
    for key in ("blend_oil_weights", "blend_wc_weights"):
        np.testing.assert_array_equal(res_clean.metadata[key], res_pert.metadata[key])

    # Pre-cutoff CRMP and Koval parameters must be identical within 1e-10.
    pd.testing.assert_frame_equal(res_clean.crmp_params_df, res_pert.crmp_params_df, rtol=1e-10, atol=1e-10)
    pd.testing.assert_frame_equal(res_clean.koval_params_df, res_pert.koval_params_df, rtol=1e-10, atol=1e-10)

    # First blind target date predictions must be identical within 1e-10.
    first_dt = res_clean.predictions_df["target_date"].min()
    sub_c = res_clean.predictions_df.loc[res_clean.predictions_df["target_date"] == first_dt].sort_values("well")
    sub_p = res_pert.predictions_df.loc[res_pert.predictions_df["target_date"] == first_dt].sort_values("well")
    assert len(sub_c) == len(sub_p) and len(sub_c) > 0
    pred_cols = [
        "oil_P90_low",
        "oil_P50_mid",
        "oil_P10_high",
        "oil_P90_cal",
        "oil_P10_cal",
        "wc_P90_low",
        "wc_P50_mid",
        "wc_P10_high",
        "wc_P90_cal",
        "wc_P10_cal",
    ]
    for col in pred_cols:
        np.testing.assert_allclose(sub_c[col].to_numpy(), sub_p[col].to_numpy(), rtol=1e-10, atol=1e-10)


def test_multiday_future_perturbation_invariance(tmp_path: Path) -> None:
    prod_df, inj_df = _make_multiday_field_frames(n_steps=70, step_days=10, with_injectors=True, seed=29)
    cutoff_date = "2021-06-01"
    val_start = "2021-02-01"

    p_clean, i_clean = tmp_path / "m_clean.csv", tmp_path / "mi_clean.csv"
    prod_df.to_csv(p_clean, index=False)
    inj_df.to_csv(i_clean, index=False)

    prod_pert = prod_df.copy()
    m_p = pd.to_datetime(prod_pert["date"]) >= pd.Timestamp(cutoff_date)
    prod_pert.loc[m_p, "oil_rate"] = prod_pert.loc[m_p, "oil_rate"] * 10.0
    prod_pert.loc[m_p, "water_rate"] = prod_pert.loc[m_p, "water_rate"] * 3.0
    inj_pert = inj_df.copy()
    m_i = pd.to_datetime(inj_pert["date"]) >= pd.Timestamp(cutoff_date)
    inj_pert.loc[m_i, "water_inj_rate"] = inj_pert.loc[m_i, "water_inj_rate"] * 10.0

    p_pert, i_pert = tmp_path / "m_pert.csv", tmp_path / "mi_pert.csv"
    prod_pert.to_csv(p_pert, index=False)
    inj_pert.to_csv(i_pert, index=False)

    cfg = FieldForecastConfig(
        val_start=val_start,
        cutoff_date=cutoff_date,
        horizon_days=30,
        seq_len=10,
        model_family="blend_all",
        ensemble_seeds=(42,),
        max_epochs=2,
        device="cpu",
        smoke=True,
    )
    res_clean = run_field_forecast(load_field_csv(p_clean, injectors_csv=i_clean), config=cfg)
    res_pert = run_field_forecast(load_field_csv(p_pert, injectors_csv=i_pert), config=cfg)
    for key in ("blend_oil_weights", "blend_wc_weights"):
        np.testing.assert_array_equal(res_clean.metadata[key], res_pert.metadata[key])

    first_dt = res_clean.predictions_df["target_date"].min()
    sub_c = res_clean.predictions_df.loc[res_clean.predictions_df["target_date"] == first_dt].sort_values("well")
    sub_p = res_pert.predictions_df.loc[res_pert.predictions_df["target_date"] == first_dt].sort_values("well")
    assert len(sub_c) == len(sub_p) and len(sub_c) > 0
    pred_cols = [
        "oil_P90_low",
        "oil_P50_mid",
        "oil_P10_high",
        "oil_P90_cal",
        "oil_P10_cal",
        "wc_P90_low",
        "wc_P50_mid",
        "wc_P10_high",
        "wc_P90_cal",
        "wc_P10_cal",
    ]
    for col in pred_cols:
        np.testing.assert_allclose(sub_c[col].to_numpy(), sub_p[col].to_numpy(), rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# CLI Subcommand Tests
# ---------------------------------------------------------------------------


def test_cli_forecast_subcommand_end_to_end_and_help(tmp_path: Path) -> None:
    prod_df, inj_df = _make_daily_field_frames(n_days=260, with_injectors=True, with_sensors=True, seed=31)
    p_csv, i_csv = tmp_path / "cli_prod.csv", tmp_path / "cli_inj.csv"
    prod_df.to_csv(p_csv, index=False)
    inj_df.to_csv(i_csv, index=False)
    out_dir = tmp_path / "cli_out"

    with pytest.raises(SystemExit) as exc:
        cli_main(["forecast", "--help"])
    assert exc.value.code == 0

    cli_main(
        [
            "forecast",
            "--csv",
            str(p_csv),
            "--injectors-csv",
            str(i_csv),
            "--horizon",
            "15",
            "--seq-len",
            "15",
            "--model-family",
            "gbr",
            "--device",
            "cpu",
            "--smoke",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert (out_dir / "calibrated_predictions.csv").exists()
    assert (out_dir / "test_scoreboard.csv").exists()
    assert (out_dir / "portfolio_mc.csv").exists()
    assert (out_dir / "run_metadata.json").exists()

    # Subprocess sanity check for `--help`
    proc = subprocess.run(
        [sys.executable, "-m", "volve.cli", "forecast", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--injectors-csv" in proc.stdout


def test_cli_legacy_parse_args_backward_compatible() -> None:
    args = parse_args(["--steps", "audit", "--smoke"])
    assert args.steps == ["audit"]
    assert args.smoke is True


def test_post_cutoff_only_surface_sensors_do_not_trigger_v2(tmp_path: Path) -> None:
    prod_df, _ = _make_daily_field_frames(n_days=280, with_injectors=False, with_sensors=True, seed=37)
    cutoff_date = "2020-08-01"
    val_start = "2020-06-15"
    pre_mask = pd.to_datetime(prod_df["date"]) < pd.Timestamp(cutoff_date)
    for col in ("whp", "wht", "choke"):
        prod_df.loc[pre_mask, col] = np.nan

    p_csv = tmp_path / "post_only_sensors.csv"
    prod_df.to_csv(p_csv, index=False)
    ds = load_field_csv(p_csv)
    assert ds.has_surface_sensors is True

    res = run_field_forecast(
        ds,
        config=FieldForecastConfig(
            val_start=val_start,
            cutoff_date=cutoff_date,
            horizon_days=15,
            seq_len=15,
            min_well_samples=20,
            model_family="gbr",
            device="cpu",
            smoke=True,
        ),
    )
    assert res.feature_set == "v1_baseline"
    assert not res.predictions_df.empty
    _assert_non_crossing(res.predictions_df)


def test_multiday_offset_injector_dates_align_causally(tmp_path: Path) -> None:
    from volve.adapter import _build_multiday_features, _build_multiday_sequences

    prod_df, inj_df = _make_multiday_field_frames(n_steps=40, step_days=10, with_injectors=True, seed=41)
    # Shift injector timestamps 1 day before producer timestamps.
    inj_df["date"] = (pd.to_datetime(inj_df["date"]) - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    p_csv, i_csv = tmp_path / "prod_off.csv", tmp_path / "inj_off.csv"
    prod_df.to_csv(p_csv, index=False)
    inj_df.to_csv(i_csv, index=False)

    ds = load_field_csv(p_csv, injectors_csv=i_csv)
    feat_df = _build_multiday_features(
        ds.obs_panel_df, ds.inj_panel_df, horizon_steps=1, lookback_steps=6, wells=ds.producers
    )
    assert (feat_df["f_inj_cur"] > 0.0).all()
    x_seq, _ = _build_multiday_sequences(
        ds.obs_panel_df, ds.inj_panel_df, feat_df.head(5), seq_len=6, wells=ds.producers
    )
    assert (x_seq[:, :, 3] > 0.0).all()


# ---------------------------------------------------------------------------
# Sprint 3A Targeted Regression Tests (B-05, B-06, B-14)
# ---------------------------------------------------------------------------


def test_b05_roleless_unified_csv_shutin_injector_partitioning(tmp_path: Path) -> None:
    dates = pd.date_range("2022-01-01", periods=10, freq="D")
    p1 = pd.DataFrame(
        {"date": dates.strftime("%Y-%m-%d"), "well": "P1", "oil_rate": 200.0, "water_rate": 50.0, "water_inj_rate": 0.0}
    )
    p2 = pd.DataFrame(
        {"date": dates.strftime("%Y-%m-%d"), "well": "P2", "oil_rate": 150.0, "water_rate": 80.0, "water_inj_rate": 0.0}
    )
    # Injector has 6 active injection days and 4 shut-in (0.0) days; no role column provided.
    wi_rates = [500.0] * 6 + [0.0] * 4
    inj = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "well": "INJ-SI",
            "oil_rate": 0.0,
            "water_rate": 0.0,
            "water_inj_rate": wi_rates,
        }
    )
    p = tmp_path / "unified_shutin_inj.csv"
    pd.concat([p1, p2, inj], ignore_index=True).to_csv(p, index=False)

    ds = load_field_csv(p)
    assert "INJ-SI" not in set(ds.obs_panel_df["well"])
    assert set(ds.producers) == {"P1", "P2"}
    assert ds.injectors == ("INJ-SI",)
    inj_rows = ds.inj_panel_df.loc[ds.inj_panel_df["well"] == "INJ-SI", "winj_rate_sm3d"]
    assert len(inj_rows) == 10
    assert int((inj_rows == 0.0).sum()) == 4


def test_b06_water_cut_one_caps_spike_and_warns(tmp_path: Path) -> None:
    dates = pd.date_range("2022-01-01", periods=4, freq="D")
    p = tmp_path / "wc_only_extreme.csv"
    pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "well": "P1",
            "oil_rate": [100.0, 100.0, 100.0, 100.0],
            "water_cut": [0.2, 0.999, 1.0, 0.5],
        }
    ).to_csv(p, index=False)

    with pytest.warns(UserWarning, match="water_cut >= 0.995"):
        ds = load_field_csv(p)

    active = ds.prod_df.loc[ds.prod_df["is_active"] == 1.0]
    assert len(active) == 4
    assert np.isfinite(active["wat_24h"]).all()
    assert (active["wat_24h"] <= 100.0 * active["oil_24h"] + 1e-9).all()


def test_b14_seq_len_lte_lag_tolerance_retains_early_rows() -> None:
    from volve.features import build_calendar_stage2_dataset, build_horizon_dataset

    n_days = 45
    dates = pd.date_range("2021-01-01", periods=n_days, freq="D")
    prod_df = pd.DataFrame(
        {
            "DATEPRD": dates,
            "NPD_WELL_BORE_NAME": "W1",
            "ON_STREAM_HRS": 24.0,
            "BORE_OIL_VOL": np.linspace(500.0, 420.0, n_days),
            "BORE_WAT_VOL": np.linspace(100.0, 140.0, n_days),
            "AVG_DOWNHOLE_PRESSURE": 230.0,
            "AVG_WHP_P": 40.0,
            "AVG_WHT_P": 65.0,
            "AVG_CHOKE_SIZE_P": 50.0,
        }
    )
    field_wi_df = pd.DataFrame(
        {"field_wi_30d": 1000.0, "cum_wi_mm3": np.linspace(0.01, 0.05, n_days)},
        index=dates,
    )
    horizon_days = 5
    seq_len = 5
    lag_tol = 10
    expected_first = dates[0] + pd.Timedelta(days=horizon_days + seq_len - 1)

    ds_h = build_horizon_dataset(
        prod_df,
        field_wi_df,
        horizon_days=horizon_days,
        seq_len=seq_len,
        lag_tolerance_days=lag_tol,
        min_well_samples=10,
        excluded_producers=(),
    )
    assert not ds_h.meta.empty
    assert ds_h.meta["target_date"].min() == expected_first

    ds_cal = build_calendar_stage2_dataset(
        prod_df,
        field_wi_df,
        horizon_days=horizon_days,
        seq_len=seq_len,
        lag_tolerance_days=lag_tol,
        min_well_samples=10,
        excluded_producers=(),
    )
    assert not ds_cal.meta.empty
    assert ds_cal.meta["target_date"].min() == expected_first


def test_roleless_unified_csv_cutoff_blocks_post_cutoff_conversion_leak(tmp_path: Path) -> None:
    dates = pd.date_range("2022-01-01", periods=10, freq="D")
    cutoff = "2022-01-06"
    p1 = pd.DataFrame(
        {"date": dates.strftime("%Y-%m-%d"), "well": "P1", "oil_rate": 200.0, "water_rate": 50.0, "water_inj_rate": 0.0}
    )
    # Well W-CONV is shut-in (0 oil, 0 wi) pre-cutoff and begins injecting post-cutoff.
    w_conv = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "well": "W-CONV",
            "oil_rate": 0.0,
            "water_rate": 0.0,
            "water_inj_rate": [0.0] * 5 + [600.0] * 5,
        }
    )
    # Well INJ-TO-PROD injects pre-cutoff (with a shut-in day) and converts to oil producer post-cutoff.
    inj_to_prod = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "well": "INJ-TO-PROD",
            "oil_rate": [0.0] * 5 + [180.0] * 5,
            "water_rate": [0.0] * 5 + [20.0] * 5,
            "water_inj_rate": [500.0, 500.0, 0.0, 500.0, 500.0] + [0.0] * 5,
        }
    )
    p = tmp_path / "unified_conversion.csv"
    pd.concat([p1, w_conv, inj_to_prod], ignore_index=True).to_csv(p, index=False)

    ds = load_field_csv(p, cutoff_date=cutoff)
    cutoff_ts = pd.Timestamp(cutoff)

    # Pre-cutoff rows of W-CONV must NOT leak into inj_panel_df because injection only starts post-cutoff.
    w_conv_inj_pre = ds.inj_panel_df[(ds.inj_panel_df["well"] == "W-CONV") & (ds.inj_panel_df["date"] < cutoff_ts)]
    assert w_conv_inj_pre.empty
    w_conv_inj_post = ds.inj_panel_df[(ds.inj_panel_df["well"] == "W-CONV") & (ds.inj_panel_df["date"] >= cutoff_ts)]
    assert len(w_conv_inj_post) == 5

    # Pre-cutoff shut-in day of INJ-TO-PROD stays in inj_panel_df; post-cutoff oil days go to prod_df.
    itp_inj_pre = ds.inj_panel_df[(ds.inj_panel_df["well"] == "INJ-TO-PROD") & (ds.inj_panel_df["date"] < cutoff_ts)]
    assert len(itp_inj_pre) == 5
    itp_prod_post = ds.prod_df[
        (ds.prod_df["NPD_WELL_BORE_NAME"] == "INJ-TO-PROD") & (ds.prod_df["DATEPRD"] >= cutoff_ts)
    ]
    assert len(itp_prod_post) == 5


@pytest.mark.parametrize("col", ["oil_rate", "water_rate", "water_inj_rate"])
@pytest.mark.parametrize("bad_val", [np.inf, -np.inf])
def test_load_field_csv_rejects_inf_values(tmp_path: Path, col: str, bad_val: float) -> None:
    df = pd.DataFrame(
        {
            "date": ["2022-01-01", "2022-01-02"],
            "well": ["P1", "P1"],
            "oil_rate": [100.0, 95.0],
            "water_rate": [20.0, 22.0],
            "water_inj_rate": [0.0, 0.0],
        }
    )
    df.loc[1, col] = bad_val
    p = tmp_path / f"inf_{col}_{'pos' if bad_val > 0 else 'neg'}.csv"
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match="Inf"):
        load_field_csv(p)


@pytest.mark.parametrize("bad_wc", [np.inf, -np.inf])
def test_load_field_csv_rejects_inf_water_cut(tmp_path: Path, bad_wc: float) -> None:
    p = tmp_path / f"inf_wc_{'pos' if bad_wc > 0 else 'neg'}.csv"
    pd.DataFrame(
        {
            "date": ["2022-01-01", "2022-01-02"],
            "well": ["P1", "P1"],
            "oil_rate": [100.0, 95.0],
            "water_cut": [0.2, bad_wc],
        }
    ).to_csv(p, index=False)
    with pytest.raises(ValueError, match="Inf"):
        load_field_csv(p)


def test_roleless_unified_csv_pure_injector_leading_shutins(tmp_path: Path) -> None:
    """Pure injector with leading zero-rate shut-in rows must stay in inj_panel_df, never prod_df."""
    dates = pd.date_range("2022-01-01", periods=80, freq="D")
    p1 = pd.DataFrame(
        {"date": dates.strftime("%Y-%m-%d"), "well": "P1", "oil_rate": 250.0, "water_rate": 60.0, "water_inj_rate": 0.0}
    )
    i1 = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "well": "I1",
            "oil_rate": 0.0,
            "water_rate": 0.0,
            "water_inj_rate": [0.0] * 5 + [500.0] * 75,
        }
    )
    p = tmp_path / "leading_shutin_inj.csv"
    pd.concat([p1, i1], ignore_index=True).to_csv(p, index=False)

    for cutoff in (None, "2022-03-01"):
        ds = load_field_csv(p, cutoff_date=cutoff)
        assert ds.producers == ("P1",)
        assert ds.injectors == ("I1",)
        assert "I1" not in set(ds.prod_df["NPD_WELL_BORE_NAME"])
        i1_rows = ds.inj_panel_df.loc[ds.inj_panel_df["well"] == "I1", "winj_rate_sm3d"]
        assert len(i1_rows) == 80
        assert int((i1_rows == 0.0).sum()) == 5


def test_roleless_unified_csv_no_cutoff_future_perturbation_invariance(tmp_path: Path) -> None:
    """Without cutoff_date, post-active injector->producer conversion must not alter pre-cutoff rows."""
    dates = pd.date_range("2022-01-01", periods=10, freq="D")
    cutoff_ts = pd.Timestamp("2022-01-06")

    def _build_df(future_convert: bool) -> pd.DataFrame:
        p1 = pd.DataFrame(
            {
                "date": dates.strftime("%Y-%m-%d"),
                "well": "P1",
                "oil_rate": 200.0,
                "water_rate": 50.0,
                "water_inj_rate": 0.0,
            }
        )
        # Pre-cutoff injector (with leading + mid shut-ins) that optionally converts to producer post-cutoff.
        inj_to_prod = pd.DataFrame(
            {
                "date": dates.strftime("%Y-%m-%d"),
                "well": "INJ-TO-PROD",
                "oil_rate": [0.0] * 5 + ([180.0] * 5 if future_convert else [0.0] * 5),
                "water_rate": [0.0] * 5 + ([20.0] * 5 if future_convert else [0.0] * 5),
                "water_inj_rate": [0.0, 500.0, 0.0, 500.0, 500.0] + ([0.0] * 5 if future_convert else [500.0] * 5),
            }
        )
        return pd.concat([p1, inj_to_prod], ignore_index=True)

    df_clean = _build_df(future_convert=False)
    df_pert = _build_df(future_convert=True)
    df_pert_shuf = df_pert.sample(frac=1.0, random_state=7).reset_index(drop=True)

    p_clean = tmp_path / "clean.csv"
    p_pert = tmp_path / "pert.csv"
    p_shuf = tmp_path / "pert_shuf.csv"
    df_clean.to_csv(p_clean, index=False)
    df_pert.to_csv(p_pert, index=False)
    df_pert_shuf.to_csv(p_shuf, index=False)

    ds_clean = load_field_csv(p_clean)
    ds_pert = load_field_csv(p_pert)
    ds_shuf = load_field_csv(p_shuf)

    # Shuffled row order must produce identical partitioning.
    pd.testing.assert_frame_equal(ds_pert.prod_df, ds_shuf.prod_df)
    pd.testing.assert_frame_equal(ds_pert.inj_panel_df, ds_shuf.inj_panel_df)

    # Pre-cutoff rows must be bit-for-bit invariant to post-cutoff conversion even with cutoff_date=None.
    pd.testing.assert_frame_equal(
        ds_clean.prod_df.loc[ds_clean.prod_df["DATEPRD"] < cutoff_ts].reset_index(drop=True),
        ds_pert.prod_df.loc[ds_pert.prod_df["DATEPRD"] < cutoff_ts].reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        ds_clean.inj_panel_df.loc[ds_clean.inj_panel_df["date"] < cutoff_ts].reset_index(drop=True),
        ds_pert.inj_panel_df.loc[ds_pert.inj_panel_df["date"] < cutoff_ts].reset_index(drop=True),
    )
    # Leading and mid shut-ins of INJ-TO-PROD stay injector pre-cutoff; post-cutoff oil goes to prod_df.
    itp_pre = ds_pert.inj_panel_df[
        (ds_pert.inj_panel_df["well"] == "INJ-TO-PROD") & (ds_pert.inj_panel_df["date"] < cutoff_ts)
    ]
    assert len(itp_pre) == 5
    itp_prod_post = ds_pert.prod_df[
        (ds_pert.prod_df["NPD_WELL_BORE_NAME"] == "INJ-TO-PROD") & (ds_pert.prod_df["DATEPRD"] >= cutoff_ts)
    ]
    assert len(itp_prod_post) == 5


def test_multiday_gru_end_to_end_future_conversion_invariance(tmp_path: Path) -> None:
    """Post-cutoff injector->producer conversion must not alter pre-existing wells' first blind GRU forecast."""
    prod_df, inj_df = _make_multiday_field_frames(n_steps=70, step_days=10, with_injectors=True, seed=31)
    cutoff_date = "2021-06-01"
    val_start = "2021-02-01"
    cutoff_ts = pd.Timestamp(cutoff_date)

    # Unified roleless CSV: pre-cutoff producers M-1, M-2 plus injector I-CONV (named lexicographically before M-1).
    prod_uni = prod_df.copy()
    prod_uni["water_inj_rate"] = 0.0
    inj_base = inj_df.copy()
    inj_base["well"] = "I-CONV"
    inj_base["oil_rate"] = 0.0
    inj_base["water_rate"] = 0.0
    inj_base = inj_base[["date", "well", "oil_rate", "water_rate", "water_inj_rate"]]

    df_clean = pd.concat([prod_uni, inj_base], ignore_index=True)

    # Post-cutoff conversion: I-CONV stops injecting and becomes an oil producer strictly at date >= cutoff_date.
    inj_conv = inj_base.copy()
    post_m = pd.to_datetime(inj_conv["date"]) >= cutoff_ts
    inj_conv.loc[post_m, "oil_rate"] = 320.0
    inj_conv.loc[post_m, "water_rate"] = 80.0
    inj_conv.loc[post_m, "water_inj_rate"] = 0.0
    df_conv = pd.concat([prod_uni, inj_conv], ignore_index=True)

    p_clean = tmp_path / "md_clean.csv"
    p_conv = tmp_path / "md_conv.csv"
    df_clean.to_csv(p_clean, index=False)
    df_conv.to_csv(p_conv, index=False)

    cfg = FieldForecastConfig(
        val_start=val_start,
        cutoff_date=cutoff_date,
        horizon_days=30,
        seq_len=10,
        model_family="gru",
        ensemble_seeds=(42,),
        max_epochs=2,
        device="cpu",
        smoke=True,
    )
    ds_clean = load_field_csv(p_clean, cutoff_date=cutoff_date)
    ds_conv = load_field_csv(p_conv, cutoff_date=cutoff_date)
    assert "I-CONV" not in ds_clean.producers
    assert "I-CONV" in ds_conv.producers

    res_clean = run_field_forecast(ds_clean, config=cfg)
    res_conv = run_field_forecast(ds_conv, config=cfg)

    first_dt = res_clean.predictions_df["target_date"].min()
    sub_c = res_clean.predictions_df.loc[res_clean.predictions_df["target_date"] == first_dt].sort_values("well")
    sub_p = res_conv.predictions_df.loc[res_conv.predictions_df["target_date"] == first_dt].sort_values("well")
    assert sub_c["well"].tolist() == sub_p["well"].tolist() == ["M-1", "M-2"]
    for col in (
        "oil_P90_low",
        "oil_P50_mid",
        "oil_P10_high",
        "oil_P90_cal",
        "oil_P10_cal",
        "wc_P90_low",
        "wc_P50_mid",
        "wc_P10_high",
        "wc_P90_cal",
        "wc_P10_cal",
    ):
        np.testing.assert_allclose(sub_c[col].to_numpy(), sub_p[col].to_numpy(), rtol=0.0, atol=1e-10)


def test_variable_cadence_volume_basis_future_spacing_invariance(tmp_path: Path) -> None:
    """Changing post-cutoff spacing/cadence on volume-basis CSV must not alter pre-cutoff rates or first blind P50."""
    # 31 pre-cutoff steps every 5 days (2020-01-01 .. 2020-05-30) + first blind date 2020-06-04.
    base_dates = pd.date_range("2020-01-01", "2020-06-04", freq="5D")
    assert base_dates[-1] == pd.Timestamp("2020-06-04")
    cutoff_date = "2020-06-04"
    val_start = "2020-04-20"

    # Clean post-cutoff (2020-06-09 onward): 15 steps at 5-day spacing.
    post_clean = pd.date_range("2020-06-09", periods=15, freq="5D")
    # Perturbed post-cutoff (2020-06-09 onward): 45 steps at 10-day spacing (shifts full-series median from 5d to 10d).
    post_pert = pd.date_range("2020-06-09", periods=45, freq="10D")

    def _build_volume_frames(post_dates: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
        all_dates = base_dates.append(post_dates)
        dt_arr = np.full(len(all_dates), 5.0, dtype=np.float64)
        dt_arr[1:] = np.diff(all_dates.to_numpy()).astype("timedelta64[s]").astype(np.float64) / 86400.0
        t_days = (all_dates - all_dates[0]).days.to_numpy(dtype=np.float64)

        prod_parts: list[pd.DataFrame] = []
        for idx, (well, q0, wc0) in enumerate((("M-1", 600.0, 0.12), ("M-2", 420.0, 0.22))):
            # Separate per-channel RNGs so prefix rows <= 2020-06-04 are bit-for-bit identical regardless of tail len.
            noise_oil = np.random.default_rng(100 + idx).normal(0.0, q0 * 0.02, size=len(all_dates))
            noise_wc = np.random.default_rng(200 + idx).normal(0.0, 0.01, size=len(all_dates))
            oil_rate = np.maximum(q0 * np.exp(-0.0012 * t_days) + noise_oil, 20.0)
            wc = np.clip(wc0 + 0.0004 * t_days + noise_wc, 0.05, 0.90)
            wat_rate = oil_rate * wc / (1.0 - wc)
            prod_parts.append(
                pd.DataFrame(
                    {
                        "date": all_dates.strftime("%Y-%m-%d"),
                        "well": well,
                        "bore_oil_vol": oil_rate * dt_arr,
                        "bore_wat_vol": wat_rate * dt_arr,
                    }
                )
            )
        i_rng = np.random.default_rng(300)
        wi_rate = np.maximum(900.0 + i_rng.normal(0.0, 20.0, size=len(all_dates)), 100.0)
        inj_df = pd.DataFrame(
            {
                "date": all_dates.strftime("%Y-%m-%d"),
                "well": "MI-1",
                "bore_wi_vol": wi_rate * dt_arr,
            }
        )
        return pd.concat(prod_parts, ignore_index=True), inj_df

    p_clean_df, i_clean_df = _build_volume_frames(post_clean)
    p_pert_df, i_pert_df = _build_volume_frames(post_pert)

    p_c, i_c = tmp_path / "vol_p_clean.csv", tmp_path / "vol_i_clean.csv"
    p_p, i_p = tmp_path / "vol_p_pert.csv", tmp_path / "vol_i_pert.csv"
    p_clean_df.to_csv(p_c, index=False)
    i_clean_df.to_csv(i_c, index=False)
    p_pert_df.to_csv(p_p, index=False)
    i_pert_df.to_csv(i_p, index=False)

    # 1. Loader with explicit cutoff_date infers step_days strictly from pre-cutoff rows and preserves row-0 rates.
    ds_c_cut = load_field_csv(p_c, injectors_csv=i_c, cutoff_date=cutoff_date)
    ds_p_cut = load_field_csv(p_p, injectors_csv=i_p, cutoff_date=cutoff_date)
    assert ds_c_cut.cadence == ds_p_cut.cadence == "multi_day"
    assert ds_c_cut.step_days == pytest.approx(5.0)
    assert ds_p_cut.step_days == pytest.approx(5.0)
    cut_ts = pd.Timestamp(cutoff_date)
    pd.testing.assert_frame_equal(
        ds_c_cut.obs_panel_df.loc[ds_c_cut.obs_panel_df["date"] < cut_ts].reset_index(drop=True),
        ds_p_cut.obs_panel_df.loc[ds_p_cut.obs_panel_df["date"] < cut_ts].reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        ds_c_cut.inj_panel_df.loc[ds_c_cut.inj_panel_df["date"] < cut_ts].reset_index(drop=True),
        ds_p_cut.inj_panel_df.loc[ds_p_cut.inj_panel_df["date"] < cut_ts].reset_index(drop=True),
    )

    # 2. End-to-end forecast invariance on first blind date (2020-06-04), both WITH and WITHOUT loader cutoff_date.
    cfg = FieldForecastConfig(
        val_start=val_start,
        cutoff_date=cutoff_date,
        horizon_days=15,
        seq_len=6,
        model_family="blend_all",
        ensemble_seeds=(42,),
        max_epochs=2,
        device="cpu",
        smoke=True,
    )
    for load_co in (cutoff_date, None):
        ds_c = load_field_csv(p_c, injectors_csv=i_c, cutoff_date=load_co)
        ds_p = load_field_csv(p_p, injectors_csv=i_p, cutoff_date=load_co)
        res_c = run_field_forecast(ds_c, config=cfg)
        res_p = run_field_forecast(ds_p, config=cfg)

        assert res_c.cadence == res_p.cadence == "multi_day"
        assert res_c.step_days == pytest.approx(5.0)
        assert res_p.step_days == pytest.approx(5.0)
        first_dt = res_c.predictions_df["target_date"].min()
        assert first_dt == cut_ts
        sub_c = res_c.predictions_df.loc[res_c.predictions_df["target_date"] == first_dt].sort_values("well")
        sub_p = res_p.predictions_df.loc[res_p.predictions_df["target_date"] == first_dt].sort_values("well")
        assert sub_c["well"].tolist() == sub_p["well"].tolist() == ["M-1", "M-2"]
        np.testing.assert_allclose(
            sub_c["oil_P50_mid"].to_numpy(), sub_p["oil_P50_mid"].to_numpy(), rtol=0.0, atol=1e-10
        )
        np.testing.assert_allclose(sub_c["wc_P50_mid"].to_numpy(), sub_p["wc_P50_mid"].to_numpy(), rtol=0.0, atol=1e-10)


def test_multiday_torch_sanitizes_non_finite_and_aborts_non_finite_val_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    from volve import adapter_forecast as af
    from volve.models import SingleTargetQuantileGRU

    rng = np.random.default_rng(17)
    n_tr = 30
    x_seq = rng.normal(size=(n_tr, 6, 5))
    x_stat = np.zeros((n_tr, 6), dtype=np.float64)
    x_stat[:, 0] = 1.0
    x_stat[:, 2:] = rng.normal(size=(n_tr, 4))
    y = rng.normal(size=n_tr)
    dates = pd.date_range("2021-01-01", periods=n_tr, freq="10D").to_numpy()
    x_ev = rng.normal(size=(5, 6, 5))
    s_ev = np.zeros((5, 6), dtype=np.float64)
    s_ev[:, 0] = 1.0
    s_ev[:, 2:] = rng.normal(size=(5, 4))

    # 1. Non-finite inputs (NaN, +Inf, -Inf) in sequence/static features sanitize cleanly to finite outputs.
    x_seq_dirty = x_seq.copy()
    x_seq_dirty[0, 0, 0] = np.nan
    x_seq_dirty[1, 2, 1] = np.inf
    x_seq_dirty[2, 3, 2] = -np.inf
    x_stat_dirty = x_stat.copy()
    x_stat_dirty[0, 2] = np.inf
    x_stat_dirty[1, 3] = -np.inf
    x_stat_dirty[2, 4] = np.nan
    x_ev_dirty = x_ev.copy()
    x_ev_dirty[0, 0, 0] = np.inf
    x_ev_dirty[1, 1, 1] = -np.inf
    x_ev_dirty[2, 2, 2] = np.nan

    (out_dirty,) = af._train_predict_multiday_torch(
        SingleTargetQuantileGRU,
        x_seq_dirty,
        x_stat_dirty,
        y,
        dates,
        [x_ev_dirty],
        [s_ev],
        n_wells_oh=2,
        seed=42,
        max_epochs=3,
        device=torch.device("cpu"),
    )
    assert out_dirty.shape == (5, 3)
    assert np.isfinite(out_dirty).all()

    # 2. Non-finite validation loss fails explicitly without stepping LR scheduler or running extra epochs.
    y_nan_val = y.copy()
    y_nan_val[-3:] = np.nan  # strictly in chronological validation tail
    sched_calls: list[float] = []
    orig_step = torch.optim.lr_scheduler.ReduceLROnPlateau.step

    def _spy_step(
        self: torch.optim.lr_scheduler.ReduceLROnPlateau, metrics: float, *args: object, **kwargs: object
    ) -> None:
        sched_calls.append(float(metrics))
        orig_step(self, metrics, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(torch.optim.lr_scheduler.ReduceLROnPlateau, "step", _spy_step)
    val_eval_count = 0
    orig_pinball = af.pinball_loss

    def _spy_pinball(pred: torch.Tensor, target: torch.Tensor, qs: torch.Tensor) -> torch.Tensor:
        nonlocal val_eval_count
        if not torch.is_grad_enabled():
            val_eval_count += 1
        return orig_pinball(pred, target, qs)

    monkeypatch.setattr(af, "pinball_loss", _spy_pinball)

    with pytest.raises(ValueError, match="Non-finite validation loss"):
        af._train_predict_multiday_torch(
            SingleTargetQuantileGRU,
            x_seq,
            x_stat,
            y_nan_val,
            dates,
            [x_ev],
            [s_ev],
            n_wells_oh=2,
            seed=42,
            max_epochs=8,
            device=torch.device("cpu"),
        )
    assert val_eval_count == 1
    assert sched_calls == []

    # 3. Non-finite training loss also fails explicitly before validation or scheduler step.
    val_eval_count = 0
    y_nan_tr = y.copy()
    y_nan_tr[0] = np.nan
    with pytest.raises(ValueError, match="Non-finite training loss"):
        af._train_predict_multiday_torch(
            SingleTargetQuantileGRU,
            x_seq,
            x_stat,
            y_nan_tr,
            dates,
            [x_ev],
            [s_ev],
            n_wells_oh=2,
            seed=42,
            max_epochs=8,
            device=torch.device("cpu"),
        )
    assert val_eval_count == 0
    assert sched_calls == []

    # 4. Valid training remains untouched and responds to opposite targets.
    (out_pos,) = af._train_predict_multiday_torch(
        SingleTargetQuantileGRU,
        x_seq,
        x_stat,
        np.full(n_tr, 2.0, dtype=np.float64),
        dates,
        [x_ev],
        [s_ev],
        n_wells_oh=2,
        seed=42,
        max_epochs=3,
        device=torch.device("cpu"),
    )
    (out_neg,) = af._train_predict_multiday_torch(
        SingleTargetQuantileGRU,
        x_seq,
        x_stat,
        np.full(n_tr, -2.0, dtype=np.float64),
        dates,
        [x_ev],
        [s_ev],
        n_wells_oh=2,
        seed=42,
        max_epochs=3,
        device=torch.device("cpu"),
    )
    assert np.isfinite(out_pos).all() and np.isfinite(out_neg).all()
    assert not np.allclose(out_pos, out_neg)

    # 5. _enforce_calibrated_non_crossing sanitizes NaN/+Inf/-Inf to finite physical bounds.
    bad_df = pd.DataFrame(
        {
            "oil_P90_low": [np.nan, -np.inf],
            "oil_P50_mid": [100.0, np.inf],
            "oil_P10_high": [np.inf, 120.0],
            "oil_P90_cal": [-np.inf, np.nan],
            "oil_P10_cal": [np.nan, np.inf],
            "wc_P90_low": [np.nan, -np.inf],
            "wc_P50_mid": [0.4, np.inf],
            "wc_P10_high": [np.inf, 0.8],
            "wc_P90_cal": [np.nan, -np.inf],
            "wc_P10_cal": [np.inf, np.nan],
        }
    )
    clean_df = af._enforce_calibrated_non_crossing(bad_df)
    assert np.isfinite(clean_df.to_numpy(dtype=np.float64)).all()
    _assert_non_crossing(clean_df)
