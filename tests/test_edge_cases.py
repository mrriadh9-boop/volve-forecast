"""CI-safe edge-case test suite for ``adapter_io``, ``io_utils``, and ``eclipse_parser``."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volve import io_utils
from volve.adapter_io import FieldSchema, load_field_csv
from volve.eclipse_parser import (
    _coerce_date,
    _is_non_default_conn_token,
    _safe_float,
    expand_path_aliases,
    find_record_terminator,
    find_unquoted_slash,
    format_eclipse_date,
    iter_records,
    parse_eclipse_date,
    read_single_record,
    resolve_include_path,
    strip_eclipse_comment,
    tokenize_record,
)
from volve.io_utils import atomic_write_csv, atomic_write_json, atomic_write_text
from volve.norne_deck import parse_norne_schedule_dates_and_wells

# ===========================================================================
# 1. adapter_io.py Edge Cases
# ===========================================================================


class TestAdapterIOEdgeCases:
    """Stress tests for generic waterflood CSV schema resolution and ingestion."""

    def test_field_schema_validation_errors(self) -> None:
        with pytest.raises(ValueError, match="Invalid input_basis"):
            FieldSchema(input_basis="monthly")
        with pytest.raises(ValueError, match="min_on_stream_hrs"):
            FieldSchema(min_on_stream_hrs=-1.0)
        cfg = FieldSchema(input_basis="volume", min_on_stream_hrs=0.0)
        assert cfg.input_basis == "volume"
        assert cfg.min_on_stream_hrs == 0.0

    def test_unsorted_interleaved_dates_match_sorted_output(self, tmp_path: Path) -> None:
        dates = pd.date_range("2022-01-01", periods=6, freq="D").strftime("%Y-%m-%d")
        prod_sorted = pd.DataFrame(
            {
                "date": list(dates) * 2,
                "well": ["P-A"] * 6 + ["P-B"] * 6,
                "oil_rate": [500.0, 490.0, 480.0, 470.0, 460.0, 450.0, 300.0, 295.0, 290.0, 285.0, 280.0, 275.0],
                "water_rate": [50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 100.0, 105.0, 110.0, 115.0, 120.0, 125.0],
            }
        )
        inj_sorted = pd.DataFrame(
            {
                "date": list(dates) * 2,
                "well": ["I-1"] * 6 + ["I-2"] * 6,
                "water_inj_rate": [800.0] * 6 + [600.0] * 6,
            }
        )

        # Interleave wells and reverse/shuffle dates deterministically.
        prod_unsorted = prod_sorted.iloc[[11, 2, 7, 0, 9, 5, 6, 3, 10, 1, 8, 4]].reset_index(drop=True)
        inj_unsorted = inj_sorted.iloc[[10, 5, 0, 11, 3, 8, 1, 7, 4, 9, 2, 6]].reset_index(drop=True)

        p_sorted, i_sorted = tmp_path / "p_sorted.csv", tmp_path / "i_sorted.csv"
        p_unsorted, i_unsorted = tmp_path / "p_unsorted.csv", tmp_path / "i_unsorted.csv"
        prod_sorted.to_csv(p_sorted, index=False, encoding="utf-8")
        inj_sorted.to_csv(i_sorted, index=False, encoding="utf-8")
        prod_unsorted.to_csv(p_unsorted, index=False, encoding="utf-8")
        inj_unsorted.to_csv(i_unsorted, index=False, encoding="utf-8")

        ds_sorted = load_field_csv(p_sorted, injectors_csv=i_sorted)
        ds_unsorted = load_field_csv(p_unsorted, injectors_csv=i_unsorted)

        assert ds_unsorted.cadence == "daily"
        assert ds_unsorted.step_days == pytest.approx(1.0)
        assert (ds_unsorted.obs_panel_df["dt_days"] > 0.0).all()
        assert (ds_unsorted.inj_panel_df["dt_days"] > 0.0).all()
        for _, grp in ds_unsorted.prod_df.groupby("NPD_WELL_BORE_NAME"):
            assert grp["DATEPRD"].is_monotonic_increasing

        pd.testing.assert_frame_equal(ds_unsorted.prod_df, ds_sorted.prod_df)
        pd.testing.assert_frame_equal(ds_unsorted.obs_panel_df, ds_sorted.obs_panel_df)
        pd.testing.assert_frame_equal(ds_unsorted.inj_panel_df, ds_sorted.inj_panel_df)
        pd.testing.assert_frame_equal(ds_unsorted.field_wi_df, ds_sorted.field_wi_df)
        pd.testing.assert_frame_equal(ds_unsorted.inj_df, ds_sorted.inj_df)

    def test_whitespace_padded_headers_well_names_roles_and_overrides(self, tmp_path: Path) -> None:
        raw_csv = tmp_path / "padded.csv"
        raw_csv.write_text(
            "  DatePrd ,  Well_Name  ,  Flow_Kind ,  Oil_Rate , Water_Rate ,  Water_Inj_Rate \n"
            "2022-01-01,  P-1  ,  Production , 400.0, 100.0, 0.0\n"
            "2022-01-02, P-1 ,  PROD  , 390.0, 110.0, 0.0\n"
            "2022-01-01,  I-1  ,  Injection , 0.0, 0.0, 700.0\n"
            "2022-01-02, I-1 ,  INJ , 0.0, 0.0, 720.0\n",
            encoding="utf-8",
        )
        ds = load_field_csv(raw_csv, schema=FieldSchema(anomaly_rows=(("  P-1 ", "2022-01-02"),)))

        assert ds.producers == ("P-1",)
        assert ds.injectors == ("I-1",)
        assert ds.has_injectors is True
        # Explicit anomaly_rows with padded well name masks water columns on 2022-01-02 only.
        row1 = ds.prod_df.loc[ds.prod_df["DATEPRD"] == pd.Timestamp("2022-01-01")].iloc[0]
        row2 = ds.prod_df.loc[ds.prod_df["DATEPRD"] == pd.Timestamp("2022-01-02")].iloc[0]
        assert row1["wat_24h"] == pytest.approx(100.0)
        assert row1["water_cut"] == pytest.approx(0.2)
        assert np.isnan(row2["wat_24h"])
        assert np.isnan(row2["water_cut"])
        assert row2["oil_24h"] == pytest.approx(390.0)

        # Explicit column overrides match case-insensitively with whitespace padding.
        custom_csv = tmp_path / "custom_headers.csv"
        custom_csv.write_text(
            "  My_Day ,  My_Well ,  My_Oil ,  My_Wat \n2022-01-01,  W-A , 120.0, 30.0\n",
            encoding="utf-8",
        )
        ds_custom = load_field_csv(
            custom_csv,
            schema=FieldSchema(
                date_col="  my_day ",
                well_col="MY_WELL",
                oil_col="my_oil",
                water_col="My_Wat",
            ),
        )
        assert ds_custom.producers == ("W-A",)
        assert ds_custom.prod_df["oil_24h"].iloc[0] == pytest.approx(120.0)

        # Non-existent explicit override raises descriptive ValueError.
        with pytest.raises(ValueError, match="Explicit column 'missing_col'"):
            load_field_csv(
                custom_csv,
                schema=FieldSchema(date_col="my_day", well_col="MY_WELL", oil_col="missing_col"),
            )

    def test_unified_role_csv_matches_separate_csvs_and_role_edge_cases(self, tmp_path: Path) -> None:
        dates = ["2022-03-01", "2022-03-02", "2022-03-03"]
        prod_df = pd.DataFrame(
            {
                "date": dates * 2,
                "well": ["P1"] * 3 + ["P2"] * 3,
                "oil_rate": [200.0, 195.0, 190.0, 150.0, 148.0, 145.0],
                "water_rate": [50.0, 52.0, 55.0, 75.0, 76.0, 78.0],
            }
        )
        inj_df = pd.DataFrame(
            {
                "date": dates,
                "well": ["INJ1"] * 3,
                "water_inj_rate": [500.0, 510.0, 520.0],
            }
        )

        # Separate CSVs
        p_sep, i_sep = tmp_path / "sep_prod.csv", tmp_path / "sep_inj.csv"
        prod_df.to_csv(p_sep, index=False, encoding="utf-8")
        inj_df.to_csv(i_sep, index=False, encoding="utf-8")
        ds_sep = load_field_csv(p_sep, injectors_csv=i_sep)

        # Unified CSV using varied valid role aliases ("p", "producer", "water_injection")
        unified_prod = prod_df.copy()
        unified_prod["role"] = ["p", "producer", "oil", "prod", "production", "p"]
        unified_prod["water_inj_rate"] = 0.0
        unified_inj = inj_df.copy()
        unified_inj["role"] = ["injector", "water_injection", "i"]
        unified_inj["oil_rate"] = 0.0
        unified_inj["water_rate"] = 0.0
        p_uni = tmp_path / "unified_roles.csv"
        pd.concat([unified_prod, unified_inj], ignore_index=True).to_csv(p_uni, index=False, encoding="utf-8")
        ds_uni = load_field_csv(p_uni)

        assert ds_uni.producers == ds_sep.producers == ("P1", "P2")
        assert ds_uni.injectors == ds_sep.injectors == ("INJ1",)
        assert ds_uni.has_injectors is True
        pd.testing.assert_frame_equal(ds_uni.prod_df, ds_sep.prod_df)
        pd.testing.assert_frame_equal(ds_uni.obs_panel_df, ds_sep.obs_panel_df)
        pd.testing.assert_frame_equal(ds_uni.inj_panel_df, ds_sep.inj_panel_df)
        pd.testing.assert_frame_equal(ds_uni.field_wi_df, ds_sep.field_wi_df)
        pd.testing.assert_frame_equal(ds_uni.inj_df, ds_sep.inj_df)

        # Passing separate injectors_csv alongside a unified role-tagged producers_csv filters producers by role.
        i_override = tmp_path / "inj_override.csv"
        pd.DataFrame({"date": dates, "well": ["INJ-EXT"] * 3, "water_inj_rate": [900.0] * 3}).to_csv(
            i_override, index=False, encoding="utf-8"
        )
        ds_override = load_field_csv(p_uni, injectors_csv=i_override)
        assert ds_override.producers == ("P1", "P2")
        assert ds_override.injectors == ("INJ-EXT",)

        # Unrecognized role value raises ValueError.
        bad_role = tmp_path / "bad_role.csv"
        pd.DataFrame(
            {
                "date": ["2022-03-01", "2022-03-02"],
                "well": ["P1", "OBS1"],
                "role": ["producer", "observation"],
                "oil_rate": [100.0, 0.0],
                "water_rate": [20.0, 0.0],
            }
        ).to_csv(bad_role, index=False, encoding="utf-8")
        with pytest.raises(ValueError, match="Unrecognized role"):
            load_field_csv(bad_role)

        # Unified CSV with injector role rows but NO water_inj column warns and falls back gracefully.
        no_wi_col = tmp_path / "role_no_wi_col.csv"
        pd.DataFrame(
            {
                "date": ["2022-03-01", "2022-03-01"],
                "well": ["P1", "I1"],
                "role": ["producer", "injector"],
                "oil_rate": [100.0, 0.0],
                "water_rate": [20.0, 0.0],
            }
        ).to_csv(no_wi_col, index=False, encoding="utf-8")
        with pytest.warns(UserWarning, match="no water_inj column was found"):
            ds_no_wi = load_field_csv(no_wi_col)
        assert ds_no_wi.producers == ("P1",)
        assert ds_no_wi.injectors == ()
        assert ds_no_wi.has_injectors is False

        # All-zero water injection sets has_injectors=False while preserving injector metadata.
        zero_wi = tmp_path / "zero_wi.csv"
        pd.DataFrame({"date": dates, "well": ["INJ0"] * 3, "water_inj_rate": [0.0, 0.0, 0.0]}).to_csv(
            zero_wi, index=False, encoding="utf-8"
        )
        ds_zero_wi = load_field_csv(p_sep, injectors_csv=zero_wi)
        assert ds_zero_wi.injectors == ("INJ0",)
        assert ds_zero_wi.has_injectors is False

    def test_water_cut_only_csv_inversion_shutin_and_volume_basis(self, tmp_path: Path) -> None:
        # Rate basis water-cut-only CSV using alias `wwct`, including wc=0 and shut-in oil=0 row.
        p_rate = tmp_path / "wc_only_rate.csv"
        pd.DataFrame(
            {
                "date": ["2022-04-01", "2022-04-02", "2022-04-03"],
                "well": ["W1", "W1", "W1"],
                "oil_rate": [100.0, 80.0, 0.0],
                "wwct": [0.0, 0.20, 0.50],
            }
        ).to_csv(p_rate, index=False, encoding="utf-8")
        ds = load_field_csv(p_rate)
        assert ds.prod_df["wat_24h"].iloc[0] == pytest.approx(0.0)
        assert ds.prod_df["wat_24h"].iloc[1] == pytest.approx(20.0)  # 80 * 0.2 / 0.8 = 20
        assert ds.obs_panel_df["liq_rate_sm3d"].iloc[1] == pytest.approx(100.0)
        assert ds.obs_panel_df["wc_frac"].iloc[1] == pytest.approx(0.20)
        # Shut-in row (oil=0) defaults to 0 on_stream_hrs -> inactive with zero panel rates.
        assert ds.prod_df["is_active"].iloc[2] == 0.0
        assert np.isnan(ds.prod_df["oil_24h"].iloc[2])
        assert ds.obs_panel_df["oil_rate_sm3d"].iloc[2] == pytest.approx(0.0)
        assert ds.obs_panel_df["wat_rate_sm3d"].iloc[2] == pytest.approx(0.0)

        # Volume basis water-cut-only CSV with partial on_stream_hrs (12h -> 24h rate doubles).
        p_vol = tmp_path / "wc_only_vol.csv"
        pd.DataFrame(
            {
                "date": ["2022-04-01", "2022-04-02"],
                "well": ["W1", "W1"],
                "bore_oil_vol": [120.0, 60.0],
                "wc_frac": [0.25, 0.50],
                "on_stream_hrs": [12.0, 24.0],
            }
        ).to_csv(p_vol, index=False, encoding="utf-8")
        ds_vol = load_field_csv(p_vol)
        assert ds_vol.prod_df["oil_24h"].iloc[0] == pytest.approx(240.0)
        assert ds_vol.prod_df["wat_24h"].iloc[0] == pytest.approx(80.0)  # 120*(0.25/0.75) = 40 vol -> 80/24h
        assert ds_vol.prod_df["oil_24h"].iloc[1] == pytest.approx(60.0)
        assert ds_vol.prod_df["wat_24h"].iloc[1] == pytest.approx(60.0)

        # Partial NaN explicit water_cut falls back to water_rate-derived wc when water_rate is present.
        p_mix = tmp_path / "wc_partial_nan.csv"
        pd.DataFrame(
            {
                "date": ["2022-04-01", "2022-04-02"],
                "well": ["W1", "W1"],
                "oil_rate": [100.0, 100.0],
                "water_rate": [100.0, 300.0],
                "water_cut": [0.40, np.nan],
            }
        ).to_csv(p_mix, index=False, encoding="utf-8")
        ds_mix = load_field_csv(p_mix)
        assert ds_mix.prod_df["water_cut"].iloc[0] == pytest.approx(0.40)  # explicit preserved
        assert ds_mix.prod_df["water_cut"].iloc[1] == pytest.approx(0.75)  # computed fallback 300/400

    @pytest.mark.parametrize("bad_wc", [-0.001, -1.0, 1.001, 85.0])
    def test_out_of_range_water_cut_rejected(self, tmp_path: Path, bad_wc: float) -> None:
        p = tmp_path / f"bad_wc_{bad_wc}.csv"
        pd.DataFrame(
            {
                "date": ["2022-01-01", "2022-01-02"],
                "well": ["W1", "W1"],
                "oil_rate": [100.0, 100.0],
                "water_cut": [0.2, bad_wc],
            }
        ).to_csv(p, index=False, encoding="utf-8")
        with pytest.raises(ValueError, match="Out-of-range water_cut"):
            load_field_csv(p)

    def test_negative_oil_water_and_injection_rates_rejected_but_nonpositive_bhp_sanitized(
        self, tmp_path: Path
    ) -> None:
        # Negative oil
        p_neg_oil = tmp_path / "neg_oil.csv"
        pd.DataFrame({"date": ["2022-01-01"], "well": ["P1"], "oil_rate": [-0.1], "water_rate": [10.0]}).to_csv(
            p_neg_oil, index=False, encoding="utf-8"
        )
        with pytest.raises(ValueError, match="Negative value"):
            load_field_csv(p_neg_oil)

        # Negative water
        p_neg_wat = tmp_path / "neg_wat.csv"
        pd.DataFrame({"date": ["2022-01-01"], "well": ["P1"], "oil_rate": [100.0], "water_rate": [-2.5]}).to_csv(
            p_neg_wat, index=False, encoding="utf-8"
        )
        with pytest.raises(ValueError, match="Negative value"):
            load_field_csv(p_neg_wat)

        # Negative water injection in unified CSV
        p_neg_wi_uni = tmp_path / "neg_wi_uni.csv"
        pd.DataFrame(
            {
                "date": ["2022-01-01", "2022-01-01"],
                "well": ["P1", "I1"],
                "role": ["producer", "injector"],
                "oil_rate": [100.0, 0.0],
                "water_rate": [10.0, 0.0],
                "water_inj_rate": [0.0, -50.0],
            }
        ).to_csv(p_neg_wi_uni, index=False, encoding="utf-8")
        with pytest.raises(ValueError, match="Negative value"):
            load_field_csv(p_neg_wi_uni)

        # Negative water injection in separate injectors CSV
        p_ok = tmp_path / "ok_prod.csv"
        pd.DataFrame({"date": ["2022-01-01"], "well": ["P1"], "oil_rate": [100.0], "water_rate": [10.0]}).to_csv(
            p_ok, index=False, encoding="utf-8"
        )
        i_neg = tmp_path / "neg_inj.csv"
        pd.DataFrame({"date": ["2022-01-01"], "well": ["I1"], "water_inj_rate": [-0.01]}).to_csv(
            i_neg, index=False, encoding="utf-8"
        )
        with pytest.raises(ValueError, match="Negative value"):
            load_field_csv(p_ok, injectors_csv=i_neg)

        # Non-positive BHP (0 or negative sensor failure) is sanitized to NaN instead of raising.
        p_bhp = tmp_path / "bad_bhp.csv"
        pd.DataFrame(
            {
                "date": ["2022-01-01", "2022-01-02"],
                "well": ["P1", "P1"],
                "oil_rate": [100.0, 95.0],
                "water_rate": [10.0, 12.0],
                "bhp": [0.0, -15.0],
            }
        ).to_csv(p_bhp, index=False, encoding="utf-8")
        ds_bhp = load_field_csv(p_bhp)
        assert ds_bhp.has_bhp is False
        assert ds_bhp.prod_df["AVG_DOWNHOLE_PRESSURE"].isna().all()

    def test_duplicate_well_date_rows_detected_across_producers_and_injectors(self, tmp_path: Path) -> None:
        # Whitespace-disguised duplicate in producers ("P1" vs "  P1 ")
        p_dup_ws = tmp_path / "dup_ws.csv"
        pd.DataFrame(
            {
                "date": ["2022-01-01", "2022-01-01"],
                "well": ["P1", "  P1 "],
                "oil_rate": [100.0, 105.0],
                "water_rate": [20.0, 21.0],
            }
        ).to_csv(p_dup_ws, index=False, encoding="utf-8")
        with pytest.raises(ValueError, match="Duplicate"):
            load_field_csv(p_dup_ws)

        # Duplicate in separate injectors CSV
        p_ok = tmp_path / "prod_ok.csv"
        pd.DataFrame({"date": ["2022-01-01"], "well": ["P1"], "oil_rate": [100.0], "water_rate": [10.0]}).to_csv(
            p_ok, index=False, encoding="utf-8"
        )
        i_dup = tmp_path / "inj_dup.csv"
        pd.DataFrame(
            {"date": ["2022-01-01", "2022-01-01"], "well": ["I1", " I1 "], "water_inj_rate": [500.0, 520.0]}
        ).to_csv(i_dup, index=False, encoding="utf-8")
        with pytest.raises(ValueError, match="Duplicate"):
            load_field_csv(p_ok, injectors_csv=i_dup)

        # Duplicate injector rows in unified CSV with role column
        u_dup_role = tmp_path / "uni_inj_dup_role.csv"
        pd.DataFrame(
            {
                "date": ["2022-01-01", "2022-01-01", "2022-01-01"],
                "well": ["P1", "I1", "I1"],
                "role": ["producer", "injector", "injector"],
                "oil_rate": [100.0, 0.0, 0.0],
                "water_rate": [10.0, 0.0, 0.0],
                "water_inj_rate": [0.0, 400.0, 450.0],
            }
        ).to_csv(u_dup_role, index=False, encoding="utf-8")
        with pytest.raises(ValueError, match="Duplicate"):
            load_field_csv(u_dup_role)

        # Duplicate injector rows in roleless unified CSV
        u_dup_norole = tmp_path / "uni_inj_dup_norole.csv"
        pd.DataFrame(
            {
                "date": ["2022-01-01", "2022-01-01", "2022-01-01"],
                "well": ["P1", "I1", "I1"],
                "oil_rate": [100.0, 0.0, 0.0],
                "water_rate": [10.0, 0.0, 0.0],
                "water_inj_rate": [0.0, 400.0, 450.0],
            }
        ).to_csv(u_dup_norole, index=False, encoding="utf-8")
        with pytest.raises(ValueError, match="Duplicate"):
            load_field_csv(u_dup_norole)

    def test_empty_csv_and_missing_dates_errors(self, tmp_path: Path) -> None:
        # Header-only producers CSV -> ValueError
        header_only = tmp_path / "header_only.csv"
        header_only.write_text("date,well,oil_rate,water_rate\n", encoding="utf-8")
        with pytest.raises(ValueError, match="is empty"):
            load_field_csv(header_only)

        # 0-byte completely empty CSV -> pandas EmptyDataError
        zero_bytes = tmp_path / "zero_bytes.csv"
        zero_bytes.write_text("", encoding="utf-8")
        with pytest.raises(pd.errors.EmptyDataError):
            load_field_csv(zero_bytes)

        # Valid producers + header-only injectors CSV -> ValueError
        p_ok = tmp_path / "valid_p.csv"
        p_ok.write_text("date,well,oil_rate,water_rate\n2022-01-01,P1,100,20\n", encoding="utf-8")
        empty_inj = tmp_path / "empty_inj.csv"
        empty_inj.write_text("date,well,water_inj_rate\n", encoding="utf-8")
        with pytest.raises(ValueError, match="injectors CSV .* is empty"):
            load_field_csv(p_ok, injectors_csv=empty_inj)

        # Missing injectors file -> FileNotFoundError
        with pytest.raises(FileNotFoundError, match="injectors CSV not found"):
            load_field_csv(p_ok, injectors_csv=tmp_path / "nonexistent_inj.csv")

        # Missing/null date cell -> ValueError
        null_date = tmp_path / "null_date.csv"
        null_date.write_text("date,well,oil_rate,water_rate\n,P1,100,20\n2022-01-02,P1,90,20\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Missing/null date"):
            load_field_csv(null_date)

    @pytest.mark.parametrize(
        ("timestamps", "expected_cadence", "expected_step"),
        [
            # Exact boundary: 1.5 days (36 hours) -> daily
            (["2022-01-01 00:00:00", "2022-01-02 12:00:00", "2022-01-04 00:00:00"], "daily", 1.5),
            # Alternating 1-day and 2-day steps -> median 1.5 days -> daily
            (["2022-01-01", "2022-01-02", "2022-01-04", "2022-01-05", "2022-01-07"], "daily", 1.5),
            # Just above 1.5 days: 36h 1min (1.500694... days) -> multi_day
            (
                ["2022-01-01 00:00:00", "2022-01-02 12:01:00", "2022-01-04 00:02:00"],
                "multi_day",
                1.5 + 1.0 / 1440.0,
            ),
            # 2-day spacing -> multi_day
            (["2022-01-01", "2022-01-03", "2022-01-05"], "multi_day", 2.0),
            # Single observation per well -> default fallback ("daily", 1.0)
            (["2022-01-01"], "daily", 1.0),
        ],
    )
    def test_cadence_inference_boundary(
        self,
        tmp_path: Path,
        timestamps: list[str],
        expected_cadence: str,
        expected_step: float,
    ) -> None:
        p = tmp_path / "cadence.csv"
        pd.DataFrame(
            {
                "date": timestamps,
                "well": ["P1"] * len(timestamps),
                "oil_rate": [100.0] * len(timestamps),
                "water_rate": [20.0] * len(timestamps),
            }
        ).to_csv(p, index=False, encoding="utf-8")

        ds = load_field_csv(p)
        assert ds.cadence == expected_cadence
        assert ds.step_days == pytest.approx(expected_step, rel=1e-6)

    def test_multiday_volume_basis_divides_by_dt_days_and_handles_tz_and_uptime_clip(self, tmp_path: Path) -> None:
        # 10-day volume-basis producer + injector CSV with timezone-aware ISO dates.
        p_csv = tmp_path / "multiday_vol.csv"
        i_csv = tmp_path / "multiday_inj.csv"
        pd.DataFrame(
            {
                "date": ["2022-01-01T00:00:00Z", "2022-01-11T00:00:00Z", "2022-01-21T00:00:00Z"],
                "well": ["P1", "P1", "P1"],
                "bore_oil_vol": [1000.0, 900.0, 800.0],
                "bore_wat_vol": [200.0, 300.0, 400.0],
                "on_stream_hrs": [30.0, 24.0, 2.0],  # 30 clipped to 24; 2 < default min_on_stream_hrs=6 -> inactive
            }
        ).to_csv(p_csv, index=False, encoding="utf-8")
        pd.DataFrame(
            {
                "date": ["2022-01-01T00:00:00Z", "2022-01-11T00:00:00Z", "2022-01-21T00:00:00Z"],
                "well": ["I1", "I1", "I1"],
                "bore_wi_vol": [5000.0, 6000.0, 7000.0],
            }
        ).to_csv(i_csv, index=False, encoding="utf-8")

        ds = load_field_csv(p_csv, injectors_csv=i_csv)
        assert ds.cadence == "multi_day"
        assert ds.step_days == pytest.approx(10.0)
        assert str(ds.prod_df["DATEPRD"].dtype) == "datetime64[ns]"
        assert str(ds.obs_panel_df["date"].dtype) == "datetime64[ns]"
        assert str(ds.inj_panel_df["date"].dtype) == "datetime64[ns]"

        # on_stream_hrs clipped to [0, 24], and row 2 (2h < 6h) marked inactive.
        assert ds.prod_df["ON_STREAM_HRS"].tolist() == pytest.approx([24.0, 24.0, 2.0])
        assert ds.prod_df["is_active"].tolist() == [1.0, 1.0, 0.0]

        # Multi-day volume basis converts cumulative interval volume into Sm3/d via / dt_days (=10).
        assert ds.obs_panel_df["oil_rate_sm3d"].tolist() == pytest.approx([100.0, 90.0, 80.0])
        assert ds.obs_panel_df["wat_rate_sm3d"].tolist() == pytest.approx([20.0, 30.0, 40.0])
        assert ds.inj_panel_df["winj_rate_sm3d"].tolist() == pytest.approx([500.0, 600.0, 700.0])


# ===========================================================================
# 2. io_utils.py Edge Cases
# ===========================================================================


class TestIOUtilsEdgeCases:
    """Atomicity, UTF-8 preservation, and temp-file cleanup tests for ``io_utils``."""

    def test_atomic_write_text_utf8_nested_dirs_overwrite_and_no_tmp(self, tmp_path: Path) -> None:
        target = tmp_path / "nested" / "sub" / "report.txt"
        payload = "Oil rate: 450 Sm³/d (2015–2016) ± 5%\nLine 2 – ΔP"

        atomic_write_text(payload, target)
        assert target.read_text(encoding="utf-8") == payload
        raw_bytes = target.read_bytes()
        assert "Sm³".encode() in raw_bytes
        assert "–".encode() in raw_bytes
        assert list(target.parent.glob("*.tmp")) == []
        assert [p.name for p in target.parent.iterdir()] == ["report.txt"]

        # Overwrite with shorter content replaces completely without leaving temp files.
        shorter = "12 Sm³ – ok"
        atomic_write_text(shorter, target)
        assert target.read_text(encoding="utf-8") == shorter
        assert list(target.parent.glob("*.tmp")) == []

    def test_atomic_write_text_cleanup_on_failure_and_fsync_oserror(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "preserve.txt"
        original = "original Sm³ – intact"
        atomic_write_text(original, target)

        # Failure during os.replace cleans up temp file and preserves original file.
        def _boom_replace(_src: object, _dst: object) -> None:
            raise OSError("simulated replace failure")

        monkeypatch.setattr(io_utils.os, "replace", _boom_replace)
        with pytest.raises(OSError, match="simulated replace failure"):
            atomic_write_text("new content", target)
        assert target.read_text(encoding="utf-8") == original
        assert list(tmp_path.glob("*.tmp")) == []
        assert [p.name for p in tmp_path.iterdir()] == ["preserve.txt"]

        # Encoding failure during write cleans up temp file and preserves original file.
        monkeypatch.undo()
        with pytest.raises(UnicodeEncodeError):
            atomic_write_text("Sm³ – non-ascii", target, encoding="ascii")
        assert target.read_text(encoding="utf-8") == original
        assert list(tmp_path.glob("*.tmp")) == []

        # OSError from os.fsync is suppressed and write still succeeds cleanly.
        def _boom_fsync(_fd: int) -> None:
            raise OSError("fsync unsupported")

        monkeypatch.setattr(io_utils.os, "fsync", _boom_fsync)
        atomic_write_text("updated Sm³ – ok", target)
        assert target.read_text(encoding="utf-8") == "updated Sm³ – ok"
        assert list(tmp_path.glob("*.tmp")) == []

    def test_atomic_write_json_utf8_roundtrip_and_failure_cleanup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "meta" / "summary.json"
        obj = {
            "units": "Sm³/d",
            "window": "2015–2016",
            "metrics": {"wape_pct": 12.5, "wells": ["15/9-F-1 C", "15/9-F-12"]},
        }
        atomic_write_json(obj, target, indent=4)
        loaded = json.loads(target.read_text(encoding="utf-8"))
        assert loaded == obj
        assert list(target.parent.glob("*.tmp")) == []

        # Non-serializable payload raises TypeError without clobbering target or creating .tmp files.
        with pytest.raises(TypeError):
            atomic_write_json({"bad": object()}, target)
        assert json.loads(target.read_text(encoding="utf-8")) == obj
        assert list(target.parent.glob("*.tmp")) == []

        # Failure during os.replace cleans up temp file and preserves existing JSON.
        def _boom_replace(_src: object, _dst: object) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(io_utils.os, "replace", _boom_replace)
        with pytest.raises(OSError, match="disk full"):
            atomic_write_json({"units": "corrupted"}, target)
        assert json.loads(target.read_text(encoding="utf-8")) == obj
        assert list(target.parent.glob("*.tmp")) == []

    def test_atomic_write_csv_utf8_index_and_failure_cleanup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        target = tmp_path / "tables" / "metrics.csv"
        df = pd.DataFrame(
            {
                "well": ["15/9-F-12", "15/9-F-14"],
                "period": ["2015–2016", "2015–2016"],
                "oil_rate (Sm³/d)": [425.5, 310.25],
            },
            index=pd.Index(["r1", "r2"], name="row_id"),
        )

        atomic_write_csv(df, target, index=False)
        raw_bytes = target.read_bytes()
        assert "Sm³".encode() in raw_bytes
        assert "–".encode() in raw_bytes
        # Verify newline="" avoided blank spacer lines on Windows.
        lines = target.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 3
        assert all(line.strip() != "" for line in lines)
        read_back = pd.read_csv(target, encoding="utf-8")
        pd.testing.assert_frame_equal(read_back, df.reset_index(drop=True))
        assert list(target.parent.glob("*.tmp")) == []

        # index=True preserves the index column cleanly.
        target_idx = tmp_path / "tables" / "metrics_idx.csv"
        atomic_write_csv(df, target_idx, index=True)
        read_idx = pd.read_csv(target_idx, encoding="utf-8")
        assert list(read_idx.columns) == ["row_id", "well", "period", "oil_rate (Sm³/d)"]
        assert list(target_idx.parent.glob("*.tmp")) == []

        # Failure inside df.to_csv cleans up temp file and preserves original CSV.
        def _boom_to_csv(*_args: object, **_kwargs: object) -> None:
            raise RuntimeError("csv serialization error")

        monkeypatch.setattr(pd.DataFrame, "to_csv", _boom_to_csv)
        with pytest.raises(RuntimeError, match="csv serialization error"):
            atomic_write_csv(pd.DataFrame({"x": [1]}), target)
        assert len(target.read_text(encoding="utf-8").splitlines()) == 3
        assert list(target.parent.glob("*.tmp")) == []

        # Failure during os.replace cleans up temp file and preserves original CSV.
        monkeypatch.undo()

        def _boom_replace(_src: object, _dst: object) -> None:
            raise OSError("replace blocked")

        monkeypatch.setattr(io_utils.os, "replace", _boom_replace)
        with pytest.raises(OSError, match="replace blocked"):
            atomic_write_csv(pd.DataFrame({"x": [99]}), target)
        assert pd.read_csv(target, encoding="utf-8").equals(df.reset_index(drop=True))
        assert list(target.parent.glob("*.tmp")) == []


# ===========================================================================
# 3. eclipse_parser.py Edge Cases
# ===========================================================================


class TestEclipseParserEdgeCases:
    """Keyword, quote/comment, include resolution, and malformed/empty deck tests."""

    def test_comment_stripping_and_unquoted_slash_edge_cases(self) -> None:
        assert strip_eclipse_comment("") == ""
        assert strip_eclipse_comment("-- full comment line") == ""
        assert strip_eclipse_comment("WCONHIST -- trailing comment") == "WCONHIST "
        assert strip_eclipse_comment("B-1H -5.0 /") == "B-1H -5.0 /"
        # Double-dash inside single quotes MUST be preserved.
        assert strip_eclipse_comment("'WELL--1' 'OPEN' -- real comment") == "'WELL--1' 'OPEN' "
        # Unterminated single quote does not strip `--` inside the unclosed literal.
        assert strip_eclipse_comment("'UNCLOSED--WELL") == "'UNCLOSED--WELL"

        # Quote-aware slash search ignores slashes inside quoted well names or paths.
        assert find_unquoted_slash("") == -1
        assert find_unquoted_slash("'15/9-F-12' 'OPEN'") == -1
        assert find_unquoted_slash("'15/9-F-12 /") == -1  # unterminated quote
        line_well = "'15/9-F-12' 'OPEN' /"
        assert find_unquoted_slash(line_well) == len(line_well) - 1

        # find_record_terminator with allow_unquoted_path=True vs False.
        unquoted = "INCLUDE/SCH/hist.inc /"
        assert find_record_terminator(unquoted, allow_unquoted_path=False) == 7
        assert find_record_terminator(unquoted, allow_unquoted_path=True) == len(unquoted) - 1
        assert find_record_terminator("INCLUDE/SCH/hist.inc/", allow_unquoted_path=True) == 20
        assert find_record_terminator("INCLUDE/SCH/hist.inc", allow_unquoted_path=True) == -1
        assert find_record_terminator("/", allow_unquoted_path=True) == 0
        quoted_inc = "'INCLUDE/SCH/hist.inc' /"
        assert find_record_terminator(quoted_inc, allow_unquoted_path=True) == len(quoted_inc) - 1
        assert find_record_terminator("'INCLUDE/SCH/hist.inc'", allow_unquoted_path=True) == -1

    def test_read_single_record_and_iter_records_edge_cases(self) -> None:
        # Empty input
        assert read_single_record([], 0) == ("", 0)
        assert list(iter_records([], 0)) == []

        # Inline terminated record with trailing comment does not advance start_idx.
        rec, nxt = read_single_record(["NEXT"], 0, inline_rest="1 'JAN' 2005 / -- start")
        assert rec == "1 'JAN' 2005"
        assert nxt == 0

        # Unquoted INCLUDE path split across lines with comments.
        lines_inc = ["-- path follows", "  INCLUDE/SCH/hist.inc", "  /  -- end"]
        rec_inc, nxt_inc = read_single_record(lines_inc, 0, allow_unquoted_path=True)
        assert rec_inc == "INCLUDE/SCH/hist.inc"
        assert nxt_inc == 3

        # Unterminated record reaching EOF returns accumulated buffer cleanly.
        rec_eof, nxt_eof = read_single_record(["1 'JAN'", "2005"], 0)
        assert rec_eof == "1 'JAN' 2005"
        assert nxt_eof == 2

        # Multiple records on a single line + quoted slash + bare terminator.
        multi_lines = [
            "'15/9-F-12' 'OPEN' / 'W--2' 'SHUT' /",
            "-- comment between records",
            "'W3'",
            "  'OPEN' /",
            "/",
            "'AFTER_TERM' 'OPEN' /",
        ]
        gen = iter_records(multi_lines, 0)
        collected: list[str] = []
        stop_idx = -1
        try:
            while True:
                collected.append(next(gen))
        except StopIteration as stop:
            stop_idx = stop.value
        assert collected == ["'15/9-F-12' 'OPEN'", "'W--2' 'SHUT'", "'W3' 'OPEN'"]
        assert stop_idx == 5

        # Empty block (immediate '/') yields nothing.
        assert list(iter_records(["-- empty", "  /  ", "NEXT"], 0)) == []

        # Unterminated block reaching EOF yields only complete slash-terminated records.
        eof_lines = ["'W1' 'OPEN' /", "'W2' 'UNTERMINATED'"]
        assert list(iter_records(eof_lines, 0)) == ["'W1' 'OPEN'"]

    def test_tokenize_dates_and_scalar_helpers(self) -> None:
        assert tokenize_record("") == []
        toks = tokenize_record("'  15/9-F-12  ' '' 3* 0* 10*0.25 1* 'A--B'")
        assert toks == ["15/9-F-12", "", None, None, None, "10*0.25", None, "A--B"]

        # Date formatting and parsing round-trip across all 12 months + Eclipse JLY alias.
        for month in range(1, 13):
            d = dt.date(2005, month, 15)
            formatted = format_eclipse_date(d)
            parsed = parse_eclipse_date(tokenize_record(formatted.rstrip("/")))
            assert parsed == d

        assert parse_eclipse_date(["1", "JLY", "2005"]) == dt.date(2005, 7, 1)
        assert parse_eclipse_date(["1.0", "september", "2005.0"]) == dt.date(2005, 9, 1)
        assert parse_eclipse_date([None, "29", "FEB", "2004"]) == dt.date(2004, 2, 29)  # leap year

        # Malformed dates return None cleanly.
        for bad in (
            [],
            ["1", "JAN"],
            [None, "1", None, "JAN"],
            ["1", "FOO", "2005"],
            ["29", "FEB", "2005"],  # non-leap year
            ["31", "FEB", "2005"],
            ["XX", "JAN", "2005"],
            ["1", "JAN", "YYYY"],
        ):
            assert parse_eclipse_date(bad) is None

        # _coerce_date handles str, date, datetime, and pd.Timestamp.
        assert _coerce_date("2005-09-01") == dt.date(2005, 9, 1)
        assert _coerce_date(dt.date(2005, 9, 1)) == dt.date(2005, 9, 1)
        assert _coerce_date(dt.datetime(2005, 9, 1, 15, 45)) == dt.date(2005, 9, 1)
        assert _coerce_date(pd.Timestamp("2005-09-01 08:30")) == dt.date(2005, 9, 1)

        # _safe_float filters non-finite and unparseable tokens.
        assert _safe_float("12.5") == pytest.approx(12.5)
        assert _safe_float("-1e-3") == pytest.approx(-0.001)
        for bad_num in (None, "", "abc", "nan", "inf", "-inf"):
            assert _safe_float(bad_num) is None

        # _is_non_default_conn_token classifies defaulted vs explicit connection indices.
        for defaulted in (None, "", "  ", "*", "0", "0.0", "-0.0"):
            assert _is_non_default_conn_token(defaulted) is False
        for explicit in ("1", "10", "-1", "5.0", "CONN"):
            assert _is_non_default_conn_token(explicit) is True

    def test_expand_path_aliases_and_resolve_include_path(self, tmp_path: Path) -> None:
        aliases = {"SCH": "./INCLUDE/SCH", "ROOT": "./INCLUDE"}
        assert expand_path_aliases("$SCH/hist.inc", aliases) == "./INCLUDE/SCH/hist.inc"
        assert expand_path_aliases("${sch}/hist.inc", aliases) == "./INCLUDE/SCH/hist.inc"
        assert expand_path_aliases("${ROOT}/GRID/g.inc", aliases) == "./INCLUDE/GRID/g.inc"
        assert expand_path_aliases("$UNKNOWN/hist.inc", aliases) == "$UNKNOWN/hist.inc"

        # Build a miniature deck directory tree in tmp_path.
        sch_dir = tmp_path / "INCLUDE" / "SCH"
        grid_dir = tmp_path / "INCLUDE" / "GRID"
        sch_dir.mkdir(parents=True)
        grid_dir.mkdir(parents=True)

        deck = tmp_path / "CASE.DATA"
        deck.write_text("RUNSPEC\nEND\n", encoding="utf-8")
        hist = sch_dir / "Hist_All.INC"
        hist.write_text("-- hist\n", encoding="utf-8")
        grid = grid_dir / "PORO.GRDECL"
        grid.write_text("-- grid\n", encoding="utf-8")

        # Resolve with backslash normalization, quotes, and aliases.
        assert resolve_include_path(r"  'INCLUDE\SCH\Hist_All.INC'  ", deck, tmp_path) == hist.resolve()
        assert resolve_include_path("$SCH/Hist_All.INC", deck, tmp_path, path_aliases=aliases) == hist.resolve()
        assert resolve_include_path("${SCH}/Hist_All.INC", deck, tmp_path, path_aliases=aliases) == hist.resolve()
        # Fallback relative to deck_root when called from nested include file.
        assert resolve_include_path("INCLUDE/GRID/PORO.GRDECL", hist, tmp_path) == grid.resolve()
        # Case-insensitive recursive lookup.
        assert resolve_include_path("include/sch/hist_all.inc", deck, tmp_path) == hist.resolve()

        # Strict file-only guard rejects directories, dot-paths, blanks, and missing files.
        for invalid in ("", "   ", ".", "./", "..", "../", "INCLUDE/SCH", "INCLUDE/NO_SUCH_FILE.INC"):
            assert resolve_include_path(invalid, deck, tmp_path, path_aliases=aliases) is None

    def test_malformed_empty_and_cyclic_decks_tmp_path_fixtures(self, tmp_path: Path) -> None:
        # 1. Missing deck raises FileNotFoundError.
        with pytest.raises(FileNotFoundError):
            parse_norne_schedule_dates_and_wells(tmp_path / "DOES_NOT_EXIST.DATA")

        # 2. Completely empty 0-byte deck and comment-only deck parse safely to empty structures.
        empty_deck = tmp_path / "EMPTY.DATA"
        empty_deck.write_text("", encoding="utf-8")
        info_empty = parse_norne_schedule_dates_and_wells(empty_deck, t_cut="2005-09-01")
        assert info_empty["start_date"] is None
        assert info_empty["report_dates"] == []
        assert info_empty["welspecs"] == []
        assert info_empty["missing_includes"] == []

        comment_deck = tmp_path / "COMMENTS.DATA"
        comment_deck.write_text("-- only comments\n   \n-- nothing else\n", encoding="utf-8")
        info_comm = parse_norne_schedule_dates_and_wells(comment_deck, t_cut="2005-09-01")
        assert info_comm["start_date"] is None
        assert info_comm["report_dates"] == []

        # 3. Cyclic self-INCLUDE deck terminates cleanly via depth guard without RecursionError.
        loop_inc = tmp_path / "loop.inc"
        loop_inc.write_text("INCLUDE\n  'loop.inc' /\n", encoding="utf-8")
        cyclic_deck = tmp_path / "CYCLIC.DATA"
        cyclic_deck.write_text(
            "RUNSPEC\nSTART 1 'JAN' 2005 /\nSCHEDULE\nINCLUDE\n  'loop.inc' /\nEND\n",
            encoding="utf-8",
        )
        info_cyc = parse_norne_schedule_dates_and_wells(cyclic_deck, t_cut="2005-09-01")
        assert info_cyc["start_date"] == dt.date(2005, 1, 1)
        assert len(info_cyc["parsed_files"]) <= 12

        # 4. Malformed deck: invalid UTF-8 bytes, TSTEP without START, bad DATES, missing & dir INCLUDE,
        #    and trailing records after END (must be ignored).
        (tmp_path / "SUBDIR").mkdir()
        malformed_deck = tmp_path / "MALFORMED.DATA"
        malformed_deck.write_bytes(
            b"RUNSPEC\n"
            b"-- bad bytes \xff\xfe ignored via errors='replace'\n"
            b"SCHEDULE\n"
            b"TSTEP\n"
            b"  10 20 /\n"  # no START date yet -> safely ignored
            b"INCLUDE\n"
            b"  'MISSING_FILE.INC' /\n"
            b"INCLUDE\n"
            b"  './SUBDIR' /\n"  # directory, not a file -> rejected as missing
            b"DATES\n"
            b"  31 'FEB' 2005 /\n"  # impossible calendar date -> skipped
            b"  1 'FOO' 2005 /\n"  # unknown month -> skipped
            b"  1 'JLY' 2005 /\n"  # valid Eclipse JLY alias
            b"/\n"
            b"END\n"
            b"DATES\n"
            b"  1 'DEC' 2005 /\n"
            b"/\n"
            b"WCONHIST\n"
            b"  'POST_END_WELL' 'OPEN' 'ORAT' 500 0 0 /\n"
            b"/\n"
        )
        info_mal = parse_norne_schedule_dates_and_wells(malformed_deck, t_cut="2005-09-01")
        assert info_mal["report_dates"] == [dt.date(2005, 7, 1)]
        assert "MISSING_FILE.INC" in info_mal["missing_includes"]
        assert "./SUBDIR" in info_mal["missing_includes"]
        assert "POST_END_WELL" not in info_mal["all_producers"]

        # 5. Keyword parsing edge-case deck: unquoted INCLUDE path, SKIP_DATA_KEYWORDS containing
        #    fake keyword text, TSTEP repeat syntax (2*10), and quoted well names with `--` and `/`.
        sch_dir = tmp_path / "INCLUDE" / "SCH"
        sch_dir.mkdir(parents=True)
        (sch_dir / "unquoted.inc").write_text(
            "WELSPECS\n"
            "  '15/9-F-12' 'OP' 1 1 2500 'OIL' / -- slash in well name\n"
            "  'W--1'      'OP' 2 1 2500 'OIL' / -- double-dash in well name\n"
            "/\n"
            "WCONHIST\n"
            "  '15/9-F-12' 'OPEN' 'ORAT' 400 50 100 /\n"
            "  'W--1'      'OPEN' 'ORAT' 250 25 50  /\n"
            "/\n"
            "TSTEP\n"
            "  2*10 5 /\n",
            encoding="utf-8",
        )
        edge_deck = tmp_path / "EDGE_KW.DATA"
        edge_deck.write_text(
            "RUNSPEC\n"
            "TITLE\n"
            "  FAKE END SCHEDULE KEYWORDS IN TITLE\n"
            "START 1 'JLY' 2005 /\n"
            "GRID\n"
            "PORO\n"
            "  10*0.25\n"
            "  -- WCONHIST inside skipped grid array must not confuse parser\n"
            "  /\n"
            "SCHEDULE\n"
            "INCLUDE\n"
            "  INCLUDE/SCH/unquoted.inc /\n"
            "END\n",
            encoding="utf-8",
        )
        info_edge = parse_norne_schedule_dates_and_wells(edge_deck, t_cut="2005-09-01")
        assert info_edge["start_date"] == dt.date(2005, 7, 1)
        assert info_edge["welspecs"] == ["15/9-F-12", "W--1"]
        assert info_edge["pre_tcut_open_producers"] == ["15/9-F-12", "W--1"]
        assert info_edge["report_dates"] == [
            dt.date(2005, 7, 11),
            dt.date(2005, 7, 21),
            dt.date(2005, 7, 26),
        ]
        assert info_edge["missing_includes"] == []


# ===========================================================================
# 4. backtest.py Edge Cases
# ===========================================================================


class TestBacktestEdgeCases:
    """Tests for NaN horizon dropping and UTF-8 git subprocess handling in ``backtest.py``."""

    def test_merge_horizon_benchmark_drops_nan_and_non_numeric_horizons(self) -> None:
        from volve.backtest import merge_horizon_benchmark_df
        from volve.config import PipelineConfig

        cfg = PipelineConfig()
        existing_dirty = pd.DataFrame(
            {
                "Horizon (days)": [7, np.nan, "bad", np.inf, 30],
                "Scope": ["Continuous", "Continuous", "All 5 wells", "Continuous", "Continuous"],
                "Oil Blend (%)": [10.0, 99.0, 88.0, 77.0, 15.0],
            }
        )
        new_dirty = pd.DataFrame(
            {
                "Horizon (days)": [30, np.nan],
                "Scope": ["Continuous", "Continuous"],
                "Config": ["v3_h30", "bad"],
                "Feature_Set": ["v3_crm_physics", "v1_baseline"],
                "Oil Blend (%)": [12.5, 50.0],
            }
        )
        merged = merge_horizon_benchmark_df(existing_dirty, new_dirty, cfg)
        assert merged["Horizon (days)"].astype(int).tolist() == [7, 30]
        assert merged.loc[merged["Horizon (days)"].astype(int) == 30, "Oil Blend (%)"].iloc[0] == pytest.approx(12.5)
        assert merged["Config"].notna().all()
        assert merged["Feature_Set"].notna().all()

        # Preserves exact valid-input merge behavior.
        existing_clean = existing_dirty.iloc[[0, 4]].reset_index(drop=True)
        new_clean = new_dirty.iloc[[0]].reset_index(drop=True)
        merged_clean = merge_horizon_benchmark_df(existing_clean, new_clean, cfg)
        pd.testing.assert_frame_equal(merged, merged_clean)

    def test_generate_summary_report_git_subprocess_uses_utf8(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import subprocess

        from volve.backtest import generate_summary_report
        from volve.config import PipelineConfig

        captured_kwargs: dict[str, object] = {}

        def _fake_check_output(cmd: list[str], **kwargs: object) -> str:
            captured_kwargs.update(kwargs)
            return "fix/sm³-guard\n"

        monkeypatch.setattr(subprocess, "check_output", _fake_check_output)
        cfg = PipelineConfig()
        cfg.paths.root = tmp_path
        cfg.paths.tables_dir = tmp_path / "tables"
        cfg.paths.tables_dir.mkdir(parents=True, exist_ok=True)
        out_md = tmp_path / "summary.md"

        generate_summary_report(cfg, out_md)
        assert captured_kwargs.get("encoding") == "utf-8"
        text = out_md.read_text(encoding="utf-8")
        assert "fix/sm³-guard" in text
