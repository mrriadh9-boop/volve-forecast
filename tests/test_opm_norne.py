"""Unit tests for pure-Python Norne OPM Flow blind-restart utilities.

All tests run on synthetic ``.DATA`` / schedule fixtures and synthetic summary DataFrames
with **zero** dependency on live ``flow``, ``resdata``, ``res2df``, or ``opm`` binaries.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volve.opm_norne import (
    NORNE_DEFAULT_TCUT,
    NORNE_POST_ONLY_PRODUCERS,
    POST_TCUT_FORECAST_MARKER,
    aggregate_summary_to_monthly,
    build_norne_base_deck_with_rptrst,
    build_norne_restart_deck,
    check_step1_collapse,
    compute_norne_opm_scoreboard,
    extract_native_step_panel,
    extract_pre_tcut_flowing_controls,
    parse_norne_schedule_dates_and_wells,
    verify_deck_zero_leakage,
)


def _write_synthetic_norne_deck(root: Path) -> Path:
    """Create a minimal Norne-like multi-include Eclipse deck in ``root``."""
    (root / "INCLUDE" / "GRID").mkdir(parents=True, exist_ok=True)
    (root / "INCLUDE" / "SCH").mkdir(parents=True, exist_ok=True)

    (root / "INCLUDE" / "GRID" / "grid.grdecl").write_text("PORO\n  10*0.25 /\n", encoding="utf-8")

    (root / "INCLUDE" / "SCH" / "hist_all.sch").write_text(
        """-- Synthetic Norne schedule with dual-role well C-1H and post-only B-1AH
WELSPECS
  'B-1H'  'OP'  1 1 2500 'OIL' /
  'B-2H'  'OP'  2 1 2500 'OIL' /
  'C-1H'  'OP'  3 1 2500 'OIL' /
  'F-1H'  'INJ' 4 1 2500 'WATER' /
  'B-1AH' 'OP'  5 1 2500 'OIL' /
/
WCONHIST
  'B-1H' 'OPEN' 'RESV' 500 100 1000 /
  'B-2H' 'OPEN' 'ORAT' 300 50 500 /
  'C-1H' 'OPEN' 'RESV' 200 10 400 /
/
WCONINJE
  'F-1H' 'WATER' 'OPEN' 'RATE' 2000 1* 350 /
/
DATES
  1 'AUG' 2005 /
/
-- C-1H switches from producer to injector BEFORE T_cut (frozen role = injector)
WCONINJE
  'C-1H' 'WATER' 'OPEN' 'RATE' 1200 1* 340 /
/
-- B-2H is shut in right before T_cut
WELOPEN
  'B-2H' 'SHUT' /
/
DATES
  1 'SEP' 2005 /
/
-- === Post-T_cut future history (must NEVER leak into Cases 1 or 2) ===
DATES
  1 'OCT' 2005 /
/
WCONHIST
  'B-1H'  'OPEN' 'RESV' 9999 888 7777 /
  'B-1AH' 'OPEN' 'ORAT' 450 20 600 /
/
WCONINJE
  'F-1H' 'WATER' 'OPEN' 'RATE' 3500 1* 360 /
/
-- Dual-role C-1H flips back to producer post-T_cut in raw history (must be ignored in restart)
WCONHIST
  'C-1H' 'OPEN' 'RESV' 150 5 250 /
/
WELOPEN
  'B-2H' 'OPEN' /
/
DATES
  1 'NOV' 2005 /
/
WCONINJE
  'F-1H' 'WATER' 'OPEN' 'RATE' 4100 1* 365 /
/
DATES
  1 'DEC' 2005 /
/
""",
        encoding="utf-8",
    )

    deck_path = root / "NORNE_ATW2013.DATA"
    deck_path.write_text(
        """RUNSPEC
TITLE
  SYNTHETIC NORNE INCLUDE END -- fake keywords in TITLE
PATHS
  'SCH' './INCLUDE/SCH' /
/
START 1 'JLY' 2005 /
GRID
INCLUDE
  './INCLUDE/GRID/grid.grdecl' /
SOLUTION
EQUIL
  2500 260 2700 0 2400 0 /
SUMMARY
FOPR
SCHEDULE
INCLUDE
  '$SCH/hist_all.sch' /
END
""",
        encoding="utf-8",
    )
    return deck_path


def _make_synthetic_summary() -> pd.DataFrame:
    """Build irregular summary spanning 2005-06-01 .. 2005-12-01."""
    dates = pd.to_datetime(
        [
            "2005-06-01",
            "2005-06-15",
            "2005-07-01",
            "2005-07-13",
            "2005-07-22",
            "2005-08-01",
            "2005-08-10",
            "2005-08-20",
            "2005-09-01",  # T_cut
            "2005-10-01",
            "2005-11-01",
            "2005-12-01",
        ]
    )
    n = len(dates)
    # B-1H: steady producer flowing through T_cut
    b1_wopr = np.full(n, 500.0)
    b1_wwpr = np.full(n, 100.0)
    b1_wbhp = np.full(n, 180.0)
    # B-2H: shut-in on 2005-08-20 & 2005-09-01 with spiked static reservoir pressure 275 bara
    b2_wopr = np.array([300.0, 300.0, 290.0, 280.0, 270.0, 260.0, 250.0, 0.0, 0.0, 200.0, 190.0, 180.0])
    b2_wwpr = np.array([50.0, 50.0, 55.0, 60.0, 60.0, 65.0, 70.0, 0.0, 0.0, 80.0, 85.0, 90.0])
    b2_wbhp = np.array([150.0, 150.0, 148.0, 146.0, 144.0, 142.0, 140.0, 275.0, 275.0, 130.0, 128.0, 125.0])
    # B-3H: shut in > 60 days before T_cut (tests fallback_last_flowing)
    b3_wopr = np.array([400.0, 380.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    b3_wwpr = np.array([20.0, 25.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    b3_wbhp = np.array([165.0, 160.0, 280.0, 282.0, 283.0, 284.0, 285.0, 285.0, 285.0, 285.0, 285.0, 285.0])
    # C-1H (dual role): producer early, injector pre-T_cut
    c1_wwir = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1200.0, 1250.0, 1180.0, 1220.0, 1300.0, 1300.0, 1300.0])
    c1_wbhp = np.array([170.0, 170.0, 170.0, 170.0, 170.0, 310.0, 312.0, 308.0, 315.0, 320.0, 320.0, 320.0])
    # F-1H: steady water injector
    f1_wwir = np.full(n, 2000.0)
    f1_wbhp = np.full(n, 320.0)

    return pd.DataFrame(
        {
            "WOPR:B-1H": b1_wopr,
            "WWPR:B-1H": b1_wwpr,
            "WBHP:B-1H": b1_wbhp,
            "WOPR:B-2H": b2_wopr,
            "WWPR:B-2H": b2_wwpr,
            "WBHP:B-2H": b2_wbhp,
            "WOPR:B-3H": b3_wopr,
            "WWPR:B-3H": b3_wwpr,
            "WBHP:B-3H": b3_wbhp,
            "WWIR:C-1H": c1_wwir,
            "WBHP:C-1H": c1_wbhp,
            "WWIR:F-1H": f1_wwir,
            "WBHP:F-1H": f1_wbhp,
            "FOPR": b1_wopr + b2_wopr + b3_wopr,
        },
        index=dates,
    )


def test_parse_schedule_and_dual_role_cohort_freezing(tmp_path: Path) -> None:
    deck = _write_synthetic_norne_deck(tmp_path)
    info = parse_norne_schedule_dates_and_wells(deck, t_cut=NORNE_DEFAULT_TCUT)

    assert info["start_date"] == dt.date(2005, 7, 1)
    assert info["report_dates"] == [
        dt.date(2005, 8, 1),
        dt.date(2005, 9, 1),
        dt.date(2005, 10, 1),
        dt.date(2005, 11, 1),
        dt.date(2005, 12, 1),
    ]
    assert info["date_to_report_step"][dt.date(2005, 9, 1)] == 2
    assert "C-1H" in info["dual_role_wells"]
    # Dual-role C-1H switched to injector BEFORE T_cut -> frozen strictly as injector
    assert info["well_roles_at_tcut"]["C-1H"]["last_role"] == "injector"
    assert info["well_roles_at_tcut"]["C-1H"]["is_dual_role"] is True
    # B-2H shut in pre-T_cut via WELOPEN (must stay producer role with status SHUT)
    assert info["well_roles_at_tcut"]["B-2H"]["last_role"] == "producer"
    assert info["well_roles_at_tcut"]["B-2H"]["last_status"] == "SHUT"
    # Post-only producer B-1AH identified cleanly
    assert info["post_only_producers"] == ["B-1AH"]


def test_shutin_static_bhp_guard_and_zero_future_leakage(tmp_path: Path) -> None:
    deck = _write_synthetic_norne_deck(tmp_path)
    info = parse_norne_schedule_dates_and_wells(deck, t_cut=NORNE_DEFAULT_TCUT)
    smry = _make_synthetic_summary()

    # Perturb post-T_cut rows wildly — controls MUST remain bit-for-bit identical
    smry_pert = smry.copy()
    post_mask = smry_pert.index > pd.Timestamp(NORNE_DEFAULT_TCUT)
    for col in smry_pert.columns:
        smry_pert.loc[post_mask, col] = 99999.0

    ctrl = extract_pre_tcut_flowing_controls(
        smry,
        t_cut=NORNE_DEFAULT_TCUT,
        producer_wells=["B-1H", "B-2H", "B-3H", "C-1H"],  # C-1H must be ignored as producer
        injector_wells=["F-1H", "C-1H"],
        schedule_info=info,
    )
    ctrl_pert = extract_pre_tcut_flowing_controls(
        smry_pert,
        t_cut=NORNE_DEFAULT_TCUT,
        producer_wells=["B-1H", "B-2H", "B-3H", "C-1H"],
        injector_wells=["F-1H", "C-1H"],
        schedule_info=info,
    )
    pd.testing.assert_frame_equal(ctrl, ctrl_pert)

    # C-1H appears strictly once as injector
    c1_rows = ctrl[ctrl["well"] == "C-1H"]
    assert len(c1_rows) == 1
    assert c1_rows.iloc[0]["frozen_role"] == "injector"

    # B-2H shut-in static BHP spike (275 bara) MUST be ignored!
    b2 = ctrl[ctrl["well"] == "B-2H"].iloc[0]
    assert bool(b2["shutin_guard_triggered"]) is True
    assert b2["source_flag"] == "lookback_60d_median"
    assert b2["frozen_wbhp_bara"] == pytest.approx(143.0)  # median of [146,144,142,140] (> 2005-07-03, 60d lookback)
    assert b2["frozen_wbhp_bara"] < 200.0
    assert b2["lrat_bhp_floor_bara"] == pytest.approx(max(50.0, 0.90 * 143.0))

    # B-3H had no flowing step in 60d -> fallback_last_flowing (2005-06-15, WBHP=160)
    b3 = ctrl[ctrl["well"] == "B-3H"].iloc[0]
    assert bool(b3["shutin_guard_triggered"]) is True
    assert b3["source_flag"] == "fallback_last_flowing"
    assert b3["frozen_wbhp_bara"] == pytest.approx(160.0)
    assert b3["last_flowing_date"] == "2005-06-15"


def test_zero_leakage_restart_decks_cases_1_2_3(tmp_path: Path) -> None:
    deck = _write_synthetic_norne_deck(tmp_path)
    info = parse_norne_schedule_dates_and_wells(deck, t_cut=NORNE_DEFAULT_TCUT)
    smry = _make_synthetic_summary()
    ctrl = extract_pre_tcut_flowing_controls(
        smry,
        t_cut=NORNE_DEFAULT_TCUT,
        producer_wells=["B-1H", "B-2H", "C-1H"],
        injector_wells=["F-1H", "C-1H"],
        schedule_info=info,
    )

    # Case 0 base deck injects RPTRST BASIC=2 right before T_cut
    base_ref = build_norne_base_deck_with_rptrst(deck, tmp_path / "case0" / "NORNE_HIST_REF.DATA", NORNE_DEFAULT_TCUT)
    base_text = base_ref.read_text(encoding="utf-8")
    assert "RPTRST" in base_text and "BASIC=2" in base_text
    assert base_text.index("BASIC=2") < base_text.index("1 'SEP' 2005")

    # Cases 1, 2, 3
    d1 = build_norne_restart_deck(
        deck,
        tmp_path / "case1" / "NORNE_C1.DATA",
        "NORNE_HIST_REF",
        2,
        NORNE_DEFAULT_TCUT,
        ctrl,
        "bhp_frozen_inj",
        schedule_info=info,
    )
    d2 = build_norne_restart_deck(
        deck,
        tmp_path / "case2" / "NORNE_C2.DATA",
        "NORNE_HIST_REF",
        2,
        NORNE_DEFAULT_TCUT,
        ctrl,
        "lrat_frozen_inj",
        schedule_info=info,
    )
    d3 = build_norne_restart_deck(
        deck,
        tmp_path / "case3" / "NORNE_C3.DATA",
        "NORNE_HIST_REF",
        2,
        NORNE_DEFAULT_TCUT,
        ctrl,
        "oracle_inj_bhp",
        schedule_info=info,
    )

    for p, mode in [(d1, "bhp_frozen_inj"), (d2, "lrat_frozen_inj"), (d3, "oracle_inj_bhp")]:
        audit = verify_deck_zero_leakage(p, case_mode=mode, frozen_controls_df=ctrl)
        assert audit["verified"] is True
        post = p.read_text(encoding="utf-8").split(POST_TCUT_FORECAST_MARKER, 1)[1]
        assert "WCONHIST" not in post
        assert "WELOPEN" not in post
        assert "B-1AH" not in post  # post-only producer excluded
        if mode in ("bhp_frozen_inj", "lrat_frozen_inj"):
            assert "9999" not in post
            assert "3500" not in post
            assert "4100" not in post
            assert audit["post_dates_wconinje_count"] == 0
        else:
            # Case 3 preserves realized post-T_cut WCONINJE edits for frozen injectors only
            assert "3500.00" in post
            assert "4100.00" in post
            assert audit["post_dates_wconinje_count"] == 2
            assert "C-1H" not in audit["wconprod_wells"]

    post_c1 = d1.read_text(encoding="utf-8").split(POST_TCUT_FORECAST_MARKER, 1)[1]
    post_c2 = d2.read_text(encoding="utf-8").split(POST_TCUT_FORECAST_MARKER, 1)[1]
    assert "'B-1H' 'OPEN' 'BHP' 5* 180.00 1* 0 /" in post_c1
    assert "'B-1H' 'OPEN' 'LRAT' 3* 600.00 1* 162.00 1* 0 /" in post_c2

    # Companion pre-T_cut include must NOT contain any post-T_cut date
    pre_inc_c1 = (tmp_path / "case1" / "NORNE_C1_pre_tcut.inc").read_text(encoding="utf-8")
    assert "1 'OCT' 2005" not in pre_inc_c1
    assert "9999" not in pre_inc_c1


def test_volume_weighted_monthly_aggregation_conservation() -> None:
    # Irregular 1d, 3d, 9d, 12d, 31d report steps across 3 months
    dates = pd.to_datetime(
        [
            "2005-08-01",
            "2005-08-02",  # 1d
            "2005-08-05",  # 3d
            "2005-08-14",  # 9d
            "2005-08-26",  # 12d
            "2005-09-07",  # 12d across month boundary
            "2005-10-08",  # 31d across month boundary
            "2005-11-01",  # 24d
        ]
    )
    t_days = (dates - dates[0]).total_seconds().to_numpy() / 86400.0
    # Non-uniform cumulative oil & water curves
    wopt = 1000.0 + 420.0 * t_days + 1.5 * t_days**1.3
    wwpt = 500.0 + 180.0 * t_days + 2.2 * t_days**1.2
    wopr = np.gradient(wopt, t_days)
    wwpr = np.gradient(wwpt, t_days)

    df = pd.DataFrame(
        {
            "WOPT:B-1H": wopt,
            "WWPT:B-1H": wwpt,
            "WOPR:B-1H": wopr,
            "WWPR:B-1H": wwpr,
        },
        index=dates,
    )
    monthly = aggregate_summary_to_monthly(df, wells=["B-1H"], include_history=False)
    oil_sum = float((monthly["oil_rate_sim"] * monthly["days_in_period"]).sum())
    wat_sum = float((monthly["water_rate_sim"] * monthly["days_in_period"]).sum())

    assert oil_sum == pytest.approx(wopt[-1] - wopt[0], abs=1e-6)
    assert wat_sum == pytest.approx(wwpt[-1] - wwpt[0], abs=1e-6)
    assert ((monthly["wc_sim"] >= 0.0) & (monthly["wc_sim"] <= 1.0)).all()

    # Trapezoidal fallback when cumulative vectors are missing
    df_no_cum = df[["WOPR:B-1H", "WWPR:B-1H"]]
    monthly_fb = aggregate_summary_to_monthly(df_no_cum, wells=["B-1H"], include_history=False)
    assert (monthly_fb["oil_method_sim"] == "trapezoid_fallback").all()
    assert np.isfinite(monthly_fb["oil_rate_sim"]).all()
    assert ((monthly_fb["wc_sim"] >= 0.0) & (monthly_fb["wc_sim"] <= 1.0)).all()


def test_post_tcut_only_exclusion_oracle_guard_and_metric_parity() -> None:
    months = pd.to_datetime(["2005-09-01", "2005-10-01", "2005-11-01"])
    obs_rows = []
    pred_rows = []
    for m in months:
        # Well B-1H: obs oil=100, pred oil=80 (20% WAPE), obs wc=0.20, pred wc=0.25 (5 pts)
        obs_rows.append(
            {
                "month_start": m,
                "days_in_period": 30.0,
                "well": "B-1H",
                "oil_rate_obs": 100.0,
                "water_rate_obs": 25.0,
                "liq_rate_obs": 125.0,
                "wc_obs": 0.20,
                "oil_vol_obs": 3000.0,
            }
        )
        pred_rows.append(
            {
                "month_start": m,
                "days_in_period": 30.0,
                "well": "B-1H",
                "oil_rate_sim": 80.0,
                "water_rate_sim": 26.67,
                "liq_rate_sim": 106.67,
                "wc_sim": 0.25,
                "oil_vol_sim": 2400.0,
            }
        )
        # Well B-2H: obs oil=200, pred oil=220 (10% WAPE), obs wc=0.50, pred wc=0.47 (3 pts)
        obs_rows.append(
            {
                "month_start": m,
                "days_in_period": 30.0,
                "well": "B-2H",
                "oil_rate_obs": 200.0,
                "water_rate_obs": 200.0,
                "liq_rate_obs": 400.0,
                "wc_obs": 0.50,
                "oil_vol_obs": 6000.0,
            }
        )
        pred_rows.append(
            {
                "month_start": m,
                "days_in_period": 30.0,
                "well": "B-2H",
                "oil_rate_sim": 220.0,
                "water_rate_sim": 195.0,
                "liq_rate_sim": 415.0,
                "wc_sim": 0.47,
                "oil_vol_sim": 6600.0,
            }
        )
        # Post-only well B-1AH (MUST be excluded even with horrible 900% error)
        obs_rows.append(
            {
                "month_start": m,
                "days_in_period": 30.0,
                "well": "B-1AH",
                "oil_rate_obs": 10.0,
                "water_rate_obs": 0.0,
                "liq_rate_obs": 10.0,
                "wc_obs": 0.0,
                "oil_vol_obs": 300.0,
            }
        )
        pred_rows.append(
            {
                "month_start": m,
                "days_in_period": 30.0,
                "well": "B-1AH",
                "oil_rate_sim": 100.0,
                "water_rate_sim": 90.0,
                "liq_rate_sim": 190.0,
                "wc_sim": 0.90,
                "oil_vol_sim": 3000.0,
            }
        )

    obs_df = pd.DataFrame(obs_rows)
    pred_df = pd.DataFrame(pred_rows)

    summary, pw = compute_norne_opm_scoreboard(
        pred_df,
        obs_df,
        eval_wells=["B-1H", "B-2H"] + list(NORNE_POST_ONLY_PRODUCERS),
        t_cut=NORNE_DEFAULT_TCUT,
        case_name="opm_blind_bhp_frozen_inj",
        cadence="monthly",
    )
    assert summary["n_scored_wells"] == 2
    assert summary["n_excluded_wells"] == 4
    assert set(pw["well"]) == {"B-1H", "B-2H"}
    assert summary["oil_mean_error_pct"] == pytest.approx(15.0, abs=1e-12)  # macro mean of (20%, 10%)
    assert summary["wc_mean_error_pts"] == pytest.approx(4.0, abs=1e-12)  # macro mean of (5, 3)
    assert summary["blind_oil_eligible"] is True

    # Oracle water-cut reference masks Oil metrics to NaN
    ora_summary, ora_pw = compute_norne_opm_scoreboard(
        pred_df,
        obs_df,
        eval_wells=["B-1H", "B-2H"],
        t_cut=NORNE_DEFAULT_TCUT,
        case_name="wconhist_oracle",
        cadence="monthly",
    )
    assert ora_summary["blind_oil_eligible"] is False
    assert np.isnan(ora_summary["oil_mean_error_pct"])
    assert np.isnan(ora_summary["field_cum_oil_err_pct"])
    assert ora_summary["wc_mean_error_pts"] == pytest.approx(4.0, abs=1e-12)
    assert ora_pw["oil_wape_pct"].isna().all()


def test_step1_collapse_check() -> None:
    pre = pd.DataFrame({"FOPR": [1000.0, 950.0]}, index=pd.to_datetime(["2005-08-01", "2005-09-01"]))
    post_ok = pd.DataFrame({"FOPR": [800.0]}, index=pd.to_datetime(["2005-10-01"]))
    post_bad = pd.DataFrame({"FOPR": [350.0]}, index=pd.to_datetime(["2005-10-01"]))

    res_ok = check_step1_collapse(pre, post_ok, t_cut=NORNE_DEFAULT_TCUT)
    assert res_ok["collapse_detected"] is False
    assert res_ok["rel_change_pct"] == pytest.approx((800.0 - 950.0) / 950.0 * 100.0)

    res_bad = check_step1_collapse(pre, post_bad, t_cut=NORNE_DEFAULT_TCUT)
    assert res_bad["collapse_detected"] is True
    assert "COLLAPSE ALERT" in res_bad["status_msg"]


def test_list_unrst_report_steps_mocked_erst(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify ERst 2026.10 API compatibility (no has_report_step() method)."""
    import sys
    import types

    from volve.opm_norne import list_unrst_report_steps

    dummy_unrst = tmp_path / "NORNE_HIST_REF.UNRST"
    dummy_unrst.write_bytes(b"")

    def _make_ih(d: int, m: int, y: int) -> list[int]:
        arr = [0] * 70
        arr[64], arr[65], arr[66] = d, m, y
        return arr

    data = {
        220: _make_ih(1, 12, 2005),
        218: _make_ih(1, 9, 2005),
    }

    class _FakeERst:
        def __init__(self, _path: str) -> None:
            self.report_steps = [220, 218]

        def __getitem__(self, key: tuple[str, int]) -> list[int]:
            kw, step = key
            assert kw == "INTEHEAD"
            return data[step]

    # Build fake opm.io.ecl module hierarchy
    fake_opm = types.ModuleType("opm")
    fake_io = types.ModuleType("opm.io")
    fake_ecl = types.ModuleType("opm.io.ecl")
    fake_ecl.ERst = _FakeERst  # type: ignore[attr-defined]
    fake_io.ecl = fake_ecl  # type: ignore[attr-defined]
    fake_opm.io = fake_io  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "opm", fake_opm)
    monkeypatch.setitem(sys.modules, "opm.io", fake_io)
    monkeypatch.setitem(sys.modules, "opm.io.ecl", fake_ecl)

    steps = list_unrst_report_steps(dummy_unrst)
    assert steps == [
        (218, dt.date(2005, 9, 1)),
        (220, dt.date(2005, 12, 1)),
    ]


# ---------------------------------------------------------------------------
# Additional Conservation & Cadence Regression Tests
# ---------------------------------------------------------------------------


def test_zero_pre_cutoff_flow_open_well_excluded_like_d3bh(tmp_path: Path) -> None:
    """A zero-rate OPEN placeholder before T_cut (like D-3BH) must be excluded from shared_producers."""
    from volve.opm_norne import qualify_pre_tcut_active_producers

    (tmp_path / "INCLUDE" / "SCH").mkdir(parents=True, exist_ok=True)
    (tmp_path / "INCLUDE" / "SCH" / "s.sch").write_text(
        """WELSPECS
  'B-2H'  'OP' 1 1 2500 'OIL' /
  'D-3BH' 'OP' 2 1 2500 'OIL' /
/
WCONHIST
  'B-2H'  'OPEN' 'ORAT' 500 50 1000 /
  'D-3BH' 'OPEN' 'ORAT' 0 0 0 /
/
DATES
  1 'SEP' 2005 /
/
DATES
  1 'OCT' 2005 /
/
WCONHIST
  'B-2H'  'OPEN' 'ORAT' 480 50 900 /
  'D-3BH' 'OPEN' 'ORAT' 1200 10 2000 /
/
""",
        encoding="utf-8",
    )
    deck = tmp_path / "TEST.DATA"
    deck.write_text(
        "RUNSPEC\nSTART 1 'AUG' 2005 /\nSCHEDULE\nINCLUDE\n  './INCLUDE/SCH/s.sch' /\nEND\n", encoding="utf-8"
    )

    smry = pd.DataFrame(
        {
            "WOPTH:B-2H": [0.0, 15000.0, 30000.0],
            "WOPRH:B-2H": [500.0, 500.0, 480.0],
            "WOPTH:D-3BH": [0.0, 0.0, 36000.0],
            "WOPRH:D-3BH": [0.0, 0.0, 1200.0],
        },
        index=pd.to_datetime(["2005-08-01", "2005-09-01", "2005-10-01"]),
    )

    info = parse_norne_schedule_dates_and_wells(deck, t_cut=NORNE_DEFAULT_TCUT, summary_df=smry)
    assert info["shared_producers"] == ["B-2H"]
    assert "D-3BH" in info["excluded_post_only_producers"]

    qual, excl = qualify_pre_tcut_active_producers(["B-2H", "D-3BH"], smry, t_cut=NORNE_DEFAULT_TCUT)
    assert qual == ["B-2H"]
    assert excl == ["D-3BH"]


def test_restart_anchor_prepend_conserves_month1_volume() -> None:
    """Restart summary missing T_cut anchor row gets anchored and conserves 100% of month-1 volume."""
    from volve.opm_norne import (
        get_common_schedule_dates,
        prepend_tcut_anchor_row,
        verify_scoreboard_obs_conservation,
    )

    base_dates = pd.to_datetime(["2005-08-01", "2005-09-01", "2005-09-14", "2005-10-01", "2005-11-01"])
    base_df = pd.DataFrame(
        {
            "WOPTH:B-2H": [0.0, 10000.0, 16500.0, 25000.0, 40000.0],
            "WWPTH:B-2H": [0.0, 5000.0, 8250.0, 12500.0, 20000.0],
            "WOPT:B-2H": [0.0, 10000.0, 16500.0, 25000.0, 40000.0],
            "WWPT:B-2H": [0.0, 5000.0, 8250.0, 12500.0, 20000.0],
            "WOPRH:B-2H": [500.0, 500.0, 500.0, 500.0, 500.0],
            "WWPRH:B-2H": [250.0, 250.0, 250.0, 250.0, 250.0],
            "WOPR:B-2H": [500.0, 500.0, 500.0, 500.0, 500.0],
            "WWPR:B-2H": [250.0, 250.0, 250.0, 250.0, 250.0],
        },
        index=base_dates,
    )
    # Restart omits 2005-09-01 (starts 2005-09-14)
    restart_df = base_df.loc[base_df.index >= "2005-09-14", ["WOPT:B-2H", "WWPT:B-2H", "WOPR:B-2H", "WWPR:B-2H"]].copy()
    anchored = prepend_tcut_anchor_row(restart_df, base_df, t_cut="2005-09-01")
    assert anchored.index.min() == pd.Timestamp("2005-09-01")

    obs_m = aggregate_summary_to_monthly(base_df, ["B-2H"], include_history=True)
    pred_m = aggregate_summary_to_monthly(
        restart_df, ["B-2H"], include_history=False, anchor_df=base_df, t_cut="2005-09-01"
    )
    assert pd.Timestamp("2005-09-01") in set(pred_m["month_start"])

    target_dates = get_common_schedule_dates(base_df, [restart_df], t_cut="2005-09-01")
    obs_n = extract_native_step_panel(base_df, ["B-2H"], include_history=True, target_dates=target_dates)
    pred_n = extract_native_step_panel(
        restart_df, ["B-2H"], include_history=False, target_dates=target_dates, anchor_df=base_df, t_cut="2005-09-01"
    )
    # Non-zero dv_o on 2005-09-14 (13 days * 500 = 6500 Sm3)
    sep14_vol = float(pred_n.loc[pred_n["date"] == pd.Timestamp("2005-09-14"), "oil_vol_sim"].iloc[0])
    assert sep14_vol == pytest.approx(6500.0, abs=1e-6)

    sm_b, _ = compute_norne_opm_scoreboard(
        pred_m, obs_m, ["B-2H"], "2005-09-01", "opm_blind_bhp_frozen_inj", cadence="monthly"
    )
    sn_b, _ = compute_norne_opm_scoreboard(
        pred_n, obs_n, ["B-2H"], "2005-09-01", "opm_blind_bhp_frozen_inj", cadence="native"
    )
    sm_o, _ = compute_norne_opm_scoreboard(obs_m, obs_m, ["B-2H"], "2005-09-01", "wconhist_oracle", cadence="monthly")
    sn_o, _ = compute_norne_opm_scoreboard(obs_n, obs_n, ["B-2H"], "2005-09-01", "wconhist_oracle", cadence="native")
    sb = pd.DataFrame([sm_b, sn_b, sm_o, sn_o])

    exact = verify_scoreboard_obs_conservation(
        sb, base_df, ["B-2H"], t_cut="2005-09-01", end_date="2005-11-01", tol_ksm3=1e-3
    )
    assert exact == pytest.approx(30.0, abs=1e-6)  # (40000 - 10000) / 1000


def test_mismatched_solver_substeps_do_not_drop_volume() -> None:
    """Non-midnight mismatched Newton substeps must never drop cumulative oil volume."""
    from volve.opm_norne import get_common_schedule_dates

    base_dates = pd.to_datetime(["2005-09-01", "2005-10-01", "2005-10-15 12:34:00", "2005-11-01"], format="mixed")
    rest_dates = pd.to_datetime(["2005-10-01", "2005-10-16 00:00:00", "2005-11-01"], format="mixed")
    t_b = (base_dates - base_dates[0]).total_seconds().to_numpy() / 86400.0
    t_r = (rest_dates - base_dates[0]).total_seconds().to_numpy() / 86400.0

    base_df = pd.DataFrame(
        {"WOPTH:B-2H": 1000.0 * t_b, "WWPTH:B-2H": 200.0 * t_b, "WOPT:B-2H": 1000.0 * t_b, "WWPT:B-2H": 200.0 * t_b},
        index=base_dates,
    )
    rest_df = pd.DataFrame(
        {"WOPT:B-2H": 900.0 * t_r, "WWPT:B-2H": 180.0 * t_r},
        index=rest_dates,
    )
    common = get_common_schedule_dates(base_df, [rest_df], t_cut="2005-09-01")
    assert common == [pd.Timestamp("2005-09-01"), pd.Timestamp("2005-10-01"), pd.Timestamp("2005-11-01")]

    obs_n = extract_native_step_panel(base_df, ["B-2H"], include_history=True, target_dates=common)
    pred_n = extract_native_step_panel(
        rest_df, ["B-2H"], include_history=False, target_dates=common, anchor_df=base_df, t_cut="2005-09-01"
    )
    sn, _ = compute_norne_opm_scoreboard(
        pred_n, obs_n, ["B-2H"], "2005-09-01", "opm_blind_bhp_frozen_inj", cadence="native"
    )
    assert sn["field_cum_oil_obs_ksm3"] == pytest.approx(61.0, abs=1e-6)  # 61 days * 1000 / 1000


def test_dead_sim_well_returns_nan_wc_not_zero() -> None:
    """A shut-in simulated well must report wc_sim=NaN and wc_mae_pts=NaN (never 0.0)."""
    dates = pd.to_datetime(["2005-09-01", "2005-10-01", "2005-11-01"])
    df_obs = pd.DataFrame(
        {
            "WOPTH:D-X": [0.0, 3000.0, 6100.0],
            "WWPTH:D-X": [0.0, 300.0, 610.0],
            "WOPT:D-X": [0.0, 3000.0, 6100.0],
            "WWPT:D-X": [0.0, 300.0, 610.0],
        },
        index=dates,
    )
    df_dead = pd.DataFrame(
        {
            "WOPT:D-X": [0.0, 0.0, 0.0],
            "WWPT:D-X": [0.0, 0.0, 0.0],
            "WOPR:D-X": [0.0, 0.0, 0.0],
            "WWPR:D-X": [0.0, 0.0, 0.0],
        },
        index=dates,
    )
    obs_m = aggregate_summary_to_monthly(df_obs, ["D-X"], include_history=True)
    pred_m = aggregate_summary_to_monthly(df_dead, ["D-X"], include_history=False)
    assert pred_m["wc_sim"].isna().all()

    sm, pwm = compute_norne_opm_scoreboard(
        pred_m, obs_m, ["D-X"], "2005-09-01", "opm_blind_bhp_frozen_inj", cadence="monthly"
    )
    assert np.isnan(sm["wc_mean_error_pts"])
    assert np.isnan(pwm["wc_mae_pts"].iloc[0])

    extract_native_step_panel(df_obs, ["D-X"], include_history=True)
    pred_n = extract_native_step_panel(df_dead, ["D-X"], include_history=False)
    assert pred_n["wc_sim"].isna().all()


def test_regime_stratification_vol_weighted_and_active_only_wape() -> None:
    """Verify exact continuous/intermittent, volume-weighted, median, and active-only WAPE formulas."""
    months = pd.to_datetime(["2005-09-01", "2005-10-01"])
    obs_rows = [
        # Continuous well C1: obs=[100, 100], pred=[90, 110] -> WAPE=10%, vol_err=600/6000, wc MAE=2 pts
        {
            "month_start": months[0],
            "days_in_period": 30.0,
            "well": "C1",
            "oil_rate_obs": 100.0,
            "water_rate_obs": 25.0,
            "liq_rate_obs": 125.0,
            "wc_obs": 0.20,
            "oil_vol_obs": 3000.0,
        },
        {
            "month_start": months[1],
            "days_in_period": 30.0,
            "well": "C1",
            "oil_rate_obs": 100.0,
            "water_rate_obs": 25.0,
            "liq_rate_obs": 125.0,
            "wc_obs": 0.20,
            "oil_vol_obs": 3000.0,
        },
        # Intermittent well I1: obs=[100, 0], pred=[80, 100] -> WAPE=120%, active_only WAPE=20%, wc MAE=10 pts
        {
            "month_start": months[0],
            "days_in_period": 30.0,
            "well": "I1",
            "oil_rate_obs": 100.0,
            "water_rate_obs": 100.0,
            "liq_rate_obs": 200.0,
            "wc_obs": 0.50,
            "oil_vol_obs": 3000.0,
        },
        {
            "month_start": months[1],
            "days_in_period": 30.0,
            "well": "I1",
            "oil_rate_obs": 0.0,
            "water_rate_obs": 0.0,
            "liq_rate_obs": 0.0,
            "wc_obs": np.nan,
            "oil_vol_obs": 0.0,
        },
    ]
    pred_rows = [
        {
            "month_start": months[0],
            "days_in_period": 30.0,
            "well": "C1",
            "oil_rate_sim": 90.0,
            "water_rate_sim": 25.0,
            "liq_rate_sim": 115.0,
            "wc_sim": 0.22,
            "oil_vol_sim": 2700.0,
        },
        {
            "month_start": months[1],
            "days_in_period": 30.0,
            "well": "C1",
            "oil_rate_sim": 110.0,
            "water_rate_sim": 25.0,
            "liq_rate_sim": 135.0,
            "wc_sim": 0.18,
            "oil_vol_sim": 3300.0,
        },
        {
            "month_start": months[0],
            "days_in_period": 30.0,
            "well": "I1",
            "oil_rate_sim": 80.0,
            "water_rate_sim": 100.0,
            "liq_rate_sim": 180.0,
            "wc_sim": 0.60,
            "oil_vol_sim": 2400.0,
        },
        {
            "month_start": months[1],
            "days_in_period": 30.0,
            "well": "I1",
            "oil_rate_sim": 100.0,
            "water_rate_sim": 100.0,
            "liq_rate_sim": 200.0,
            "wc_sim": 0.50,
            "oil_vol_sim": 3000.0,
        },
    ]
    sm, _ = compute_norne_opm_scoreboard(
        pd.DataFrame(pred_rows),
        pd.DataFrame(obs_rows),
        eval_wells=["C1", "I1"],
        t_cut="2005-09-01",
        case_name="opm_blind_bhp_frozen_inj",
        cadence="monthly",
        regime_map={"C1": "continuous", "I1": "intermittent"},
    )
    assert sm["oil_mean_error_pct"] == pytest.approx(65.0, abs=1e-12)  # (10 + 120) / 2
    assert sm["oil_wape_continuous_pct"] == pytest.approx(10.0, abs=1e-12)
    assert sm["wc_mae_continuous_pts"] == pytest.approx(2.0, abs=1e-12)
    assert sm["oil_wape_intermittent_pct"] == pytest.approx(120.0, abs=1e-12)
    # Volume-weighted: (300 + 300 + 600 + 3000) / (3000 + 3000 + 3000 + 0) = 4200 / 9000 = 46.6667%
    assert sm["oil_wape_vol_weighted_pct"] == pytest.approx(4200.0 / 9000.0 * 100.0, abs=1e-12)
    assert sm["oil_wape_median_well_pct"] == pytest.approx(65.0, abs=1e-12)
    assert sm["active_only_oil_wape_all10_pct"] == pytest.approx(15.0, abs=1e-12)  # (10 + 20) / 2


# ---------------------------------------------------------------------------
# Non-Circular Control & Scoring Regression Tests
# ---------------------------------------------------------------------------


def test_eclipse_tcut_boundary_multidate_tamper_and_case3_step1(tmp_path: Path) -> None:
    """Eclipse semantics: keywords AFTER DATES T_cut govern post-T_cut Step 1, never pre-T_cut."""
    (tmp_path / "INCLUDE" / "SCH").mkdir(parents=True, exist_ok=True)
    # Includes: (1) START-less initial event (date=None), (2) keywords immediately after DATES 1 'SEP' 2005,
    # (3) multi-date DATES block spanning T_cut (1 'AUG', 1 'SEP', 14 'SEP').
    (tmp_path / "INCLUDE" / "SCH" / "boundary.sch").write_text(
        """-- Initial START-less pre-T_cut event (date=None must be preserved)
WCONHIST
  'B-1H' 'OPEN' 'ORAT' 500 50 1000 /
  'B-2H' 'OPEN' 'ORAT' 300 40 500 /
/
WCONINJE
  'F-1H' 'WATER' 'OPEN' 'RATE' 2000 1* 350 /
/
DATES
  1 'AUG' 2005 /
  1 'SEP' 2005 /
/
-- === Placed immediately AFTER DATES T_cut (post-T_cut Step 1 in Eclipse/OPM!) ===
WELSPECS
  'POST_NEW' 'OP' 9 9 2500 'OIL' /
/
COMPDAT
  'B-1H' 1 1 1 2 'OPEN' /
/
WEFAC
  'B-1H' 0.50 /
/
WELOPEN
  'B-2H' 'SHUT' /
/
WCONHIST
  'POST_NEW' 'OPEN' 'ORAT' 9999 0 0 /
  'B-1H' 'OPEN' 'ORAT' 9999 888 7777 /
/
WCONINJE
  'F-1H' 'WATER' 'OPEN' 'RATE' 7777 1* 380 /
/
DATES
  14 'SEP' 2005 /
  1 'OCT' 2005 /
/
""",
        encoding="utf-8",
    )
    deck = tmp_path / "BOUNDARY.DATA"
    deck.write_text(
        "RUNSPEC\nTITLE\n  BOUNDARY TEST\nSOLUTION\nEQUIL\n  2500 260 2700 0 2400 0 /\nSUMMARY\nFOPR\nSCHEDULE\nINCLUDE\n  './INCLUDE/SCH/boundary.sch' /\nEND\n",
        encoding="utf-8",
    )
    t_cut = dt.date(2005, 9, 1)
    info = parse_norne_schedule_dates_and_wells(deck, t_cut=t_cut)

    # Initial date=None events preserved; post-T_cut Step-1 events MUST NOT leak into pre-T_cut state
    assert "B-1H" in info["pre_tcut_open_producers"]
    assert "B-2H" in info["pre_tcut_open_producers"]
    assert "POST_NEW" not in info["pre_tcut_open_producers"]
    assert "POST_NEW" in info["post_tcut_open_producers"]
    assert "POST_NEW" in info["post_only_producers"]
    assert info["well_roles_at_tcut"]["B-2H"]["last_status"] == "OPEN"
    assert info["well_roles_at_tcut"]["F-1H"]["last_wconinje_rate"] == pytest.approx(2000.0)

    # Build summary matching pre-T_cut flowing wells
    smry = pd.DataFrame(
        {
            "WOPR:B-1H": [500.0, 500.0, 500.0],
            "WWPR:B-1H": [50.0, 50.0, 50.0],
            "WBHP:B-1H": [180.0, 180.0, 180.0],
            "WOPR:B-2H": [300.0, 300.0, 300.0],
            "WWPR:B-2H": [40.0, 40.0, 40.0],
            "WBHP:B-2H": [160.0, 160.0, 160.0],
            "WWIR:F-1H": [2000.0, 2000.0, 2000.0],
            "WBHP:F-1H": [320.0, 320.0, 320.0],
        },
        index=pd.to_datetime(["2005-08-01", "2005-09-01", "2005-10-01"]),
    )
    ctrl = extract_pre_tcut_flowing_controls(
        smry, t_cut=t_cut, producer_wells=["B-1H", "B-2H"], injector_wells=["F-1H"], schedule_info=info
    )

    # Case 1 restart deck: _pre_tcut.inc ends cleanly right after DATES 1 'SEP' 2005 /
    c1_dir = tmp_path / "c1"
    d1 = build_norne_restart_deck(deck, c1_dir / "C1.DATA", "REF", 2, t_cut, ctrl, "bhp_frozen_inj", schedule_info=info)
    inc1_path = c1_dir / "C1_pre_tcut.inc"
    inc1 = inc1_path.read_text(encoding="utf-8")
    assert "1 'AUG' 2005" in inc1
    assert "1 'SEP' 2005" in inc1
    for leaked in ("POST_NEW", "COMPDAT", "WEFAC", "9999", "7777", "14 'SEP' 2005", "1 'OCT' 2005"):
        assert leaked not in inc1, f"Leaked {leaked!r} into _pre_tcut.inc!"
    audit1 = verify_deck_zero_leakage(d1, "bhp_frozen_inj", ctrl, t_cut=t_cut)
    assert len(audit1["audited_pre_tcut_includes"]) == 1

    # Tampering _pre_tcut.inc with ANY keyword after DATES T_cut MUST fail verification (both with & without t_cut)
    for bad_block in (
        "WELSPECS\n  'POST_NEW' 'OP' 9 9 2500 'OIL' /\n/\n",
        "WEFAC\n  'B-1H' 0.5 /\n/\n",
        "WELTARG\n  'B-1H' 'BHP' 100 /\n/\n",
        "WPIMULT\n  'B-1H' 0.5 /\n/\n",
        "TSTEP\n  10 /\n",
        "INCLUDE\n  'evil.inc' /\n",
        "WCONHIST\n  'B-1H' 'OPEN' 'ORAT' 9999 0 0 /\n/\n",
    ):
        inc1_path.write_text(inc1 + "\n" + bad_block, encoding="utf-8")
        with pytest.raises(ValueError):
            verify_deck_zero_leakage(d1, "bhp_frozen_inj", ctrl, t_cut=t_cut)
        with pytest.raises(ValueError):
            verify_deck_zero_leakage(d1, "bhp_frozen_inj", ctrl)
    # Restore clean include; tampering post-marker with newly expanded forbidden keywords MUST also fail
    inc1_path.write_text(inc1, encoding="utf-8")
    d1_clean = d1.read_text(encoding="utf-8")
    for kw_block in (
        "WEFAC\n  'B-1H' 0.5 /\n/",
        "WELTARG\n  'B-1H' 'BHP' 100 /\n/",
        "WPIMULT\n  'B-1H' 0.5 /\n/",
        "TSTEP\n  5 /\n",
        "INCLUDE\n  'x.inc' /\n",
    ):
        d1.write_text(
            d1_clean.replace(POST_TCUT_FORECAST_MARKER, POST_TCUT_FORECAST_MARKER + "\n" + kw_block), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="Forbidden post-T_cut"):
            verify_deck_zero_leakage(d1, "bhp_frozen_inj", ctrl, t_cut=t_cut)
    d1.write_text(d1_clean, encoding="utf-8")

    # Case 3 MUST replay realized 2005-09-01 oracle WCONINJE (7777.00) BEFORE first post-T_cut DATES
    c3 = build_norne_restart_deck(
        deck, tmp_path / "c3" / "C3.DATA", "REF", 2, t_cut, ctrl, "oracle_inj_bhp", schedule_info=info
    )
    post3 = c3.read_text(encoding="utf-8").split(POST_TCUT_FORECAST_MARKER, 1)[1]
    assert "7777.00" in post3
    assert post3.index("7777.00") < post3.index("14 'SEP' 2005")

    # Multi-date DATES block spanning T_cut: _pre_tcut.inc stops strictly after 1 'SEP' 2005 /
    # while truncate_at_tcut=False preserves RPTRST injection and 14 'SEP' 2005.
    (tmp_path / "INCLUDE" / "SCH" / "multidate.sch").write_text(
        "DATES\n  1 'AUG' 2005 /\n  1 'SEP' 2005 /\n  14 'SEP' 2005 /\n/\nWCONHIST\n  'B-1H' 'OPEN' 'ORAT' 8888 0 0 /\n/\n",
        encoding="utf-8",
    )
    mdeck = tmp_path / "MULTI.DATA"
    mdeck.write_text(
        "RUNSPEC\nSOLUTION\nEQUIL\n  2500 260 2700 0 2400 0 /\nSUMMARY\nFOPR\nSCHEDULE\nINCLUDE\n  './INCLUDE/SCH/multidate.sch' /\nEND\n",
        encoding="utf-8",
    )
    base_m = build_norne_base_deck_with_rptrst(mdeck, tmp_path / "m0" / "M0.DATA", t_cut)
    base_m_txt = base_m.read_text(encoding="utf-8")
    assert "BASIC=2" in base_m_txt and "14 'SEP' 2005" in base_m_txt and "8888" in base_m_txt
    assert base_m_txt.index("BASIC=2") < base_m_txt.index("1 'SEP' 2005")

    c1_m = build_norne_restart_deck(
        mdeck,
        tmp_path / "m1" / "M1.DATA",
        "M0",
        2,
        t_cut,
        ctrl,
        "bhp_frozen_inj",
        schedule_info=parse_norne_schedule_dates_and_wells(mdeck, t_cut=t_cut),
    )
    inc_m = (tmp_path / "m1" / "M1_pre_tcut.inc").read_text(encoding="utf-8")
    assert "1 'AUG' 2005" in inc_m and "1 'SEP' 2005" in inc_m
    assert "14 'SEP' 2005" not in inc_m and "8888" not in inc_m
    assert verify_deck_zero_leakage(c1_m, "bhp_frozen_inj", ctrl, t_cut=t_cut)["verified"] is True


def test_parser_seq_order_and_connection_level_welopen(tmp_path: Path) -> None:
    """Same-date WELOPEN vs WCONHIST follows file order, and connection-level WELOPEN is ignored."""
    deck = tmp_path / "ORDER.DATA"
    deck.write_text(
        """RUNSPEC
START 1 'JLY' 2005 /
SCHEDULE
DATES
  1 'AUG' 2005 /
/
-- P1: WELOPEN SHUT comes BEFORE WCONHIST OPEN -> final status MUST be OPEN
WELOPEN
  'P1' 'SHUT' /
/
WCONHIST
  'P1' 'OPEN' 'ORAT' 500 50 100 /
/
-- P2: WCONHIST OPEN comes BEFORE WELOPEN SHUT -> final status MUST be SHUT
WCONHIST
  'P2' 'OPEN' 'ORAT' 400 40 100 /
/
WELOPEN
  'P2' 'SHUT' /
/
-- P3: connection-level WELOPEN records (I,J,K or C1,C2 non-defaulted) MUST NOT shut whole well
WCONHIST
  'P3' 'OPEN' 'ORAT' 300 30 100 /
/
WELOPEN
  'P3' 'SHUT' 10 20 5 /
  'P3' 'SHUT' 3* 1 2 /
/
-- P4: explicit all-defaulted well-level WELOPEN MUST shut well
WCONHIST
  'P4' 'OPEN' 'ORAT' 300 30 100 /
/
WELOPEN
  'P4' 'SHUT' 5* /
/
DATES
  1 'SEP' 2005 /
/
END
""",
        encoding="utf-8",
    )
    info = parse_norne_schedule_dates_and_wells(deck, t_cut=dt.date(2005, 9, 1))
    roles = info["well_roles_at_tcut"]
    assert roles["P1"]["last_status"] == "OPEN"
    assert roles["P2"]["last_status"] == "SHUT"
    assert roles["P3"]["last_status"] == "OPEN"
    assert roles["P4"]["last_status"] == "SHUT"


def test_injector_guard_dead_well_shut_and_e3ch_lrat_floor() -> None:
    """Producer-role injector skipped, dead fallback well SHUT, active well OPEN, E-3CH floor."""
    from volve.opm_norne import _build_wconprod_block

    dates = pd.to_datetime(["2005-05-01", "2005-06-01", "2005-08-15", "2005-09-01"])
    smry = pd.DataFrame(
        {
            # D-1H: long-dead (last flowed May 2005, n_flow_60d=0, last_step_wopr=0.0) -> forced SHUT
            "WOPR:D-1H": [200.0, 0.0, 0.0, 0.0],
            "WWPR:D-1H": [50.0, 0.0, 0.0, 0.0],
            "WBHP:D-1H": [239.0, 280.0, 280.0, 280.0],
            # A-ACT: flowed within trailing 60d (2005-08-15), momentarily 0 on T_cut -> MUST stay OPEN
            "WOPR:A-ACT": [300.0, 300.0, 280.0, 0.0],
            "WWPR:A-ACT": [50.0, 50.0, 60.0, 0.0],
            "WBHP:A-ACT": [150.0, 150.0, 145.0, 260.0],
            # E-3CH: atmospheric flowing BHP 1.01325 bara
            "WOPR:E-3CH": [1000.0, 1000.0, 950.0, 900.0],
            "WWPR:E-3CH": [100.0, 100.0, 120.0, 150.0],
            "WBHP:E-3CH": [1.01325, 1.01325, 1.01325, 1.01325],
            # N-LOW: 52 bara -> floor 50.00 bara
            "WOPR:N-LOW": [500.0, 500.0, 500.0, 500.0],
            "WWPR:N-LOW": [100.0, 100.0, 100.0, 100.0],
            "WBHP:N-LOW": [52.0, 52.0, 52.0, 52.0],
            # N-NORM: 180 bara -> floor 162.00 bara
            "WOPR:N-NORM": [500.0, 500.0, 500.0, 500.0],
            "WWPR:N-NORM": [100.0, 100.0, 100.0, 100.0],
            "WBHP:N-NORM": [180.0, 180.0, 180.0, 180.0],
            # P-ONLY: producer role passed inside injector_wells (absent from producer_wells) -> MUST be skipped
            "WWIR:P-ONLY": [1000.0, 1000.0, 1000.0, 1000.0],
        },
        index=dates,
    )
    sched_info = {
        "well_roles_at_tcut": {
            "D-1H": {"last_role": "producer", "last_status": "OPEN"},
            "A-ACT": {"last_role": "producer", "last_status": "OPEN"},
            "E-3CH": {"last_role": "producer", "last_status": "OPEN"},
            "N-LOW": {"last_role": "producer", "last_status": "OPEN"},
            "N-NORM": {"last_role": "producer", "last_status": "OPEN"},
            "P-ONLY": {"last_role": "producer", "last_status": "OPEN"},
        },
        "dual_role_wells": [],
    }
    ctrl = extract_pre_tcut_flowing_controls(
        smry,
        t_cut="2005-09-01",
        producer_wells=["D-1H", "A-ACT", "E-3CH", "N-LOW", "N-NORM"],
        injector_wells=["P-ONLY"],
        schedule_info=sched_info,
    )
    assert "P-ONLY" not in set(ctrl["well"])
    assert ctrl.loc[ctrl["well"] == "D-1H", "status_at_tcut"].iloc[0] == "SHUT"
    assert ctrl.loc[ctrl["well"] == "A-ACT", "status_at_tcut"].iloc[0] == "OPEN"
    assert ctrl.loc[ctrl["well"] == "E-3CH", "lrat_bhp_floor_bara"].iloc[0] == pytest.approx(1.01325)
    assert ctrl.loc[ctrl["well"] == "N-LOW", "lrat_bhp_floor_bara"].iloc[0] == pytest.approx(50.0)
    assert ctrl.loc[ctrl["well"] == "N-NORM", "lrat_bhp_floor_bara"].iloc[0] == pytest.approx(162.0)

    # Also test legacy lrat_bhp_floor_bara=50.0 on E-3CH inside _build_wconprod_block
    ctrl_legacy = ctrl.copy()
    ctrl_legacy.loc[ctrl_legacy["well"] == "E-3CH", "lrat_bhp_floor_bara"] = 50.0
    block = "\n".join(_build_wconprod_block(ctrl_legacy, case_mode="lrat_frozen_inj"))
    assert "'E-3CH' 'OPEN' 'LRAT'" in block and "1* 1.01 1* 0 /" in block
    assert "'N-LOW' 'OPEN' 'LRAT'" in block and "1* 50.00 1* 0 /" in block
    assert "'N-NORM' 'OPEN' 'LRAT'" in block and "1* 162.00 1* 0 /" in block
    assert "'D-1H' 'SHUT' 'BHP'" in block
    assert "'A-ACT' 'OPEN' 'LRAT'" in block


def test_leading_pre_tcut_nans_fill_zero_no_bfill() -> None:
    """Leading pre-T_cut NaNs in cumulative vectors must fill to 0.0, never backfill future volume."""
    from volve.opm_norne import _cumulative_from_vector_or_trapezoid, verify_scoreboard_obs_conservation

    dates = pd.to_datetime(["2005-08-01", "2005-09-01", "2005-10-01"])
    t_days = (dates - dates[0]).total_seconds().to_numpy() / 86400.0
    df = pd.DataFrame(
        {
            "WOPTH:W1": [np.nan, np.nan, 3000.0],
            "WOPT:W1": [np.nan, np.nan, 3000.0],
            "WWPTH:W1": [np.nan, np.nan, 600.0],
            "WWPT:W1": [np.nan, np.nan, 600.0],
        },
        index=dates,
    )
    vals, method = _cumulative_from_vector_or_trapezoid(t_days, df, "WOPTH:W1", "WOPRH:W1")
    assert method == "cumulative_vector"
    np.testing.assert_array_equal(vals, [0.0, 0.0, 3000.0])

    # Monthly aggregation keeps all 3.0 kSm3 between T_cut (0.0) and 2005-10-01 (3000.0)
    obs_m = aggregate_summary_to_monthly(df, ["W1"], include_history=True)
    pred_m = aggregate_summary_to_monthly(df, ["W1"], include_history=False)
    sm, _ = compute_norne_opm_scoreboard(
        pred_m, obs_m, ["W1"], "2005-09-01", "opm_blind_bhp_frozen_inj", cadence="monthly"
    )
    assert sm["field_cum_oil_obs_ksm3"] == pytest.approx(3.0, abs=1e-6)
    exact = verify_scoreboard_obs_conservation(
        pd.DataFrame([sm]), df, ["W1"], t_cut="2005-09-01", end_date="2005-10-01"
    )
    assert exact == pytest.approx(3.0, abs=1e-6)


def test_day_weighted_native_metrics_and_wc_parity_counts() -> None:
    """Verify day-weighted Oil WAPE / active WAPE / WC MAE, uniform fallback, and WC denominator counts."""
    dates = pd.to_datetime(["2005-09-02", "2005-10-02"])
    # Step 0 = 1d, Step 1 = 30d.
    # Well W1 (continuous):
    #   step 0 (1d): obs=100, pred=200 (|err|=100), wc_obs=0.20, wc_pred=0.80 (|err|=60 pts)
    #   step 1 (30d): obs=100, pred=100 (|err|=0),  wc_obs=0.20, wc_pred=0.20 (|err|=0 pts)
    # Day-weighted W1 oil WAPE = (1*100 + 30*0) / (31*100) * 100 = 100/31 %
    # Day-weighted W1 wc MAE = (1*60 + 30*0) / 31 = 60/31 pts
    # Uniform W1 oil WAPE = 100/200 * 100 = 50%, wc MAE = 30 pts
    obs_df = pd.DataFrame(
        [
            {
                "date": dates[0],
                "days_in_period": 1.0,
                "well": "W1",
                "oil_rate_obs": 100.0,
                "water_rate_obs": 25.0,
                "liq_rate_obs": 125.0,
                "wc_obs": 0.20,
                "oil_vol_obs": 100.0,
            },
            {
                "date": dates[1],
                "days_in_period": 30.0,
                "well": "W1",
                "oil_rate_obs": 100.0,
                "water_rate_obs": 25.0,
                "liq_rate_obs": 125.0,
                "wc_obs": 0.20,
                "oil_vol_obs": 3000.0,
            },
            {
                "date": dates[0],
                "days_in_period": 1.0,
                "well": "W2",
                "oil_rate_obs": 100.0,
                "water_rate_obs": 25.0,
                "liq_rate_obs": 125.0,
                "wc_obs": 0.20,
                "oil_vol_obs": 100.0,
            },
            {
                "date": dates[1],
                "days_in_period": 30.0,
                "well": "W2",
                "oil_rate_obs": 0.0,
                "water_rate_obs": 0.0,
                "liq_rate_obs": 0.0,
                "wc_obs": np.nan,
                "oil_vol_obs": 0.0,
            },
        ]
    )
    pred_dead_w2 = pd.DataFrame(
        [
            {
                "date": dates[0],
                "well": "W1",
                "oil_rate_sim": 200.0,
                "water_rate_sim": 800.0,
                "liq_rate_sim": 1000.0,
                "wc_sim": 0.80,
                "oil_vol_sim": 200.0,
            },
            {
                "date": dates[1],
                "well": "W1",
                "oil_rate_sim": 100.0,
                "water_rate_sim": 25.0,
                "liq_rate_sim": 125.0,
                "wc_sim": 0.20,
                "oil_vol_sim": 3000.0,
            },
            {
                "date": dates[0],
                "well": "W2",
                "oil_rate_sim": 0.0,
                "water_rate_sim": 0.0,
                "liq_rate_sim": 0.0,
                "wc_sim": np.nan,
                "oil_vol_sim": 0.0,
            },
            {
                "date": dates[1],
                "well": "W2",
                "oil_rate_sim": 0.0,
                "water_rate_sim": 0.0,
                "liq_rate_sim": 0.0,
                "wc_sim": np.nan,
                "oil_vol_sim": 0.0,
            },
        ]
    )
    sm, pw = compute_norne_opm_scoreboard(
        pred_dead_w2,
        obs_df,
        eval_wells=["W1", "W2"],
        t_cut="2005-09-01",
        case_name="case_a",
        cadence="native",
        regime_map={"W1": "continuous", "W2": "intermittent"},
    )
    w1_row = pw.loc[pw["well"] == "W1"].iloc[0]
    assert w1_row["oil_wape_pct"] == pytest.approx(100.0 / 31.0, abs=1e-9)
    assert w1_row["active_only_oil_wape_pct"] == pytest.approx(100.0 / 31.0, abs=1e-9)
    assert w1_row["wc_mae_pts"] == pytest.approx(60.0 / 31.0, abs=1e-9)
    assert sm["n_scored_wells"] == 2
    assert sm["n_wc_scored_wells"] == 1
    assert sm["n_wc_cont_scored_wells"] == 1
    assert sm["n_wc_periods_total"] == 2

    # Uniform fallback when days_in_period is absent or sums to 0
    obs_no_days = obs_df.drop(columns=["days_in_period"])
    sm_u, pw_u = compute_norne_opm_scoreboard(
        pred_dead_w2,
        obs_no_days,
        eval_wells=["W1", "W2"],
        t_cut="2005-09-01",
        case_name="case_a",
        cadence="native",
        regime_map={"W1": "continuous", "W2": "intermittent"},
    )
    w1_u = pw_u.loc[pw_u["well"] == "W1"].iloc[0]
    assert w1_u["oil_wape_pct"] == pytest.approx(50.0, abs=1e-9)
    assert w1_u["wc_mae_pts"] == pytest.approx(30.0, abs=1e-9)

    obs_zero_days = obs_df.copy()
    obs_zero_days["days_in_period"] = 0.0
    _, pw_z = compute_norne_opm_scoreboard(
        pred_dead_w2,
        obs_zero_days,
        eval_wells=["W1", "W2"],
        t_cut="2005-09-01",
        case_name="case_a",
        cadence="native",
        regime_map={"W1": "continuous", "W2": "intermittent"},
    )
    assert pw_z.loc[pw_z["well"] == "W1", "oil_wape_pct"].iloc[0] == pytest.approx(50.0, abs=1e-9)
    assert sm_u["n_wc_scored_wells"] == 1


# ---------------------------------------------------------------------------
# W2A Parser, TSTEP Cutoff, Boundary Leakage, and Finite Formatting Tests
# ---------------------------------------------------------------------------


def test_eclipse_parser_tokenize_repeat_compat_and_safe_float_fortran() -> None:
    """Verify backward-compatible tokenize_record default, opt-in N*val expansion, and Fortran D floats."""
    from volve.opm_norne import _safe_float, tokenize_record

    # Default single-argument behavior preserves unexpanded N*val while expanding bare * and N* defaults.
    default_toks = tokenize_record("'  15/9-F-12  ' * 2* 10*0.25 2*'WELL A' '*'")
    assert default_toks == ["15/9-F-12", None, None, None, "10*0.25", "2*'WELL A'", "*"]

    # Opt-in expand_value_repeats=True expands N*val including quoted strings with spaces/slashes,
    # never expands quoted literals, and never double-expands nested repeat-like strings.
    exp_toks = tokenize_record(
        "* 2* 3*0.25 0*100 2*'OPEN' 2*'WELL A' 2*'15/9-F-12' '2*10' 2*'3*10' 0*'SKIP'",
        expand_value_repeats=True,
    )
    assert exp_toks == [
        None,
        None,
        None,
        "0.25",
        "0.25",
        "0.25",
        "OPEN",
        "OPEN",
        "WELL A",
        "WELL A",
        "15/9-F-12",
        "15/9-F-12",
        "2*10",
        "3*10",
        "3*10",
    ]

    # Fortran D/d exponent support in _safe_float and rejection of malformed/non-finite tokens.
    assert _safe_float("1.5D+02") == pytest.approx(150.0)
    assert _safe_float("2.0d-3") == pytest.approx(0.002)
    assert _safe_float("1.D3") == pytest.approx(1000.0)
    assert _safe_float(".5d+1") == pytest.approx(5.0)
    assert _safe_float("-3.14D0") == pytest.approx(-3.14)
    for bad in ("1.2DD3", "D1", "1d", ".D3", "nan", "inf", "-inf", ""):
        assert _safe_float(bad) is None


def test_eclipse_parser_iter_records_inline_rest_and_resolve_include_paths(tmp_path: Path) -> None:
    """Verify iter_records inline_rest next-line handling and resolve_include_path hidden/../ preservation."""
    from volve.opm_norne import iter_records, resolve_include_path

    # Single-line closed block in inline_rest must not consume the following line.
    lines = ["NEXT_LINE_UNTOUCHED"]
    gen = iter_records(lines, 0, inline_rest="1 'SEP' 2005 / / -- end")
    collected: list[str] = []
    try:
        while True:
            collected.append(next(gen))
    except StopIteration as stop:
        next_idx = stop.value
    assert collected == ["1 'SEP' 2005"]
    assert next_idx == 0

    # Empty inline_rest '/' terminates immediately without advancing.
    gen_empty = iter_records(lines, 0, inline_rest="/")
    with pytest.raises(StopIteration) as stop_empty:
        next(gen_empty)
    assert stop_empty.value.value == 0

    # Multi-line record starting in inline_rest continues onto lines[start_idx].
    cont_lines = ["'ORAT' 500 /", "/", "AFTER_BLOCK"]
    gen_cont = iter_records(cont_lines, 0, inline_rest="'B-1H' 'OPEN'")
    cont_recs: list[str] = []
    try:
        while True:
            cont_recs.append(next(gen_cont))
    except StopIteration as stop:
        cont_next = stop.value
    assert cont_recs == ["'B-1H' 'OPEN' 'ORAT' 500"]
    assert cont_next == 2

    # resolve_include_path preserves leading ../ and dotfiles (hidden names).
    parent_shared = tmp_path / "shared"
    deck_dir = tmp_path / "case"
    decoy_shared = deck_dir / "shared"
    parent_shared.mkdir(parents=True)
    decoy_shared.mkdir(parents=True)

    deck = deck_dir / "CASE.DATA"
    deck.write_text("RUNSPEC\nEND\n", encoding="utf-8")
    hidden = deck_dir / ".hidden.inc"
    hidden.write_text("-- hidden\n", encoding="utf-8")
    visible = deck_dir / "hidden.inc"
    visible.write_text("-- visible\n", encoding="utf-8")
    decoy = decoy_shared / "decoy.inc"
    decoy.write_text("-- decoy inside deck_dir\n", encoding="utf-8")
    real_parent = parent_shared / "Parent_File.INC"
    real_parent.write_text("-- parent file\n", encoding="utf-8")

    # Dotfiles resolve strictly to .hidden.inc, never hidden.inc.
    assert resolve_include_path("./.hidden.inc", deck, deck_dir) == hidden.resolve()
    assert resolve_include_path(".HIDDEN.INC", deck, deck_dir) == hidden.resolve()
    assert resolve_include_path("./.no_such.inc", deck, deck_dir) is None

    # Missing ../ path MUST NOT falsely match deck_dir/shared/decoy.inc.
    assert resolve_include_path("../shared/decoy.inc", deck, deck_dir) is None
    # Existing ../ path resolves to parent_shared/Parent_File.INC (case-insensitively too).
    assert resolve_include_path("../shared/parent_file.inc", deck, deck_dir) == real_parent.resolve()


def test_norne_reader_inline_records_repeats_and_wconhist_safe_float(tmp_path: Path) -> None:
    """Real Norne deck reader handles inline blocks, N*val repeats, Fortran D floats, and bad VFP safely."""
    (tmp_path / "INCLUDE" / "SCH").mkdir(parents=True, exist_ok=True)
    (tmp_path / "INCLUDE" / "SCH" / "inline_rep.sch").write_text(
        """WELSPECS 'B-1H' 'OP' 1 1 2500 'OIL' / 'F-1H' 'INJ' 2 1 2500 'WATER' / /
WCONHIST 'B-1H' * 'ORAT' 2*400.0 1.0D+03 'BAD_VFP' 2* 1.8D+02 / /
WCONINJE 'F-1H' 'WATER' 'OPEN' 'RATE' 2.0D+03 1* 3.5D+02 / /
DATES 1 'AUG' 2005 / /
WELOPEN 'B-1H' 'SHUT' 5*0 / /
WCONHIST
  'B-1H' 'OPEN' 'ORAT' 3*0 1.0D0 /
/
TSTEP 2*1.5D+01 1 /
""",
        encoding="utf-8",
    )
    deck = tmp_path / "INLINE_REP.DATA"
    deck.write_text(
        """RUNSPEC
PATHS 'SCH' './INCLUDE/SCH' / /
START 1 'JLY' 2005 /
SCHEDULE
INCLUDE '$SCH/inline_rep.sch' /
END
""",
        encoding="utf-8",
    )
    info = parse_norne_schedule_dates_and_wells(deck, t_cut=dt.date(2005, 9, 1))
    assert info["welspecs"] == ["B-1H", "F-1H"]
    assert info["report_dates"] == [
        dt.date(2005, 8, 1),
        dt.date(2005, 8, 16),
        dt.date(2005, 8, 31),
        dt.date(2005, 9, 1),
    ]
    first_hist = info["wconhist_events"][0]
    assert first_hist["status"] == "OPEN"
    assert first_hist["orat"] == pytest.approx(400.0)
    assert first_hist["wrat"] == pytest.approx(400.0)
    assert first_hist["grat"] == pytest.approx(1000.0)
    assert first_hist["vfp"] == 0  # non-numeric VFP handled cleanly via _safe_float
    assert first_hist["bhp"] == pytest.approx(180.0)

    second_hist = info["wconhist_events"][1]
    assert second_hist["orat"] == pytest.approx(0.0)
    assert second_hist["wrat"] == pytest.approx(0.0)
    assert second_hist["grat"] == pytest.approx(0.0)
    assert second_hist["vfp"] == 1

    # WELOPEN with 5*0 expanded to five zeros -> well-level event recorded (not ignored as connection-level).
    assert len(info["welopen_events"]) == 1
    assert info["welopen_events"][0]["well"] == "B-1H"
    assert info["welopen_events"][0]["status"] == "SHUT"

    # WCONINJE Fortran D float parsed accurately.
    assert info["wconinje_events"][0]["rate"] == pytest.approx(2000.0)
    assert info["wconinje_events"][0]["bhp"] == pytest.approx(350.0)


def test_norne_tstep_cutoff_repeats_and_fail_closed_ambiguous_timing(tmp_path: Path) -> None:
    """_build_pre_tcut_schedule_lines and _audit_pre_tcut_include enforce TSTEP cutoffs and fail closed."""
    from volve.opm_norne import _audit_pre_tcut_include, _build_pre_tcut_schedule_lines

    (tmp_path / "INCLUDE" / "SCH").mkdir(parents=True, exist_ok=True)
    (tmp_path / "INCLUDE" / "SCH" / "tstep.sch").write_text(
        """WELSPECS
  'B-1H' 'OP' 1 1 2500 'OIL' /
  'F-1H' 'INJ' 2 1 2500 'WATER' /
/
WCONHIST
  'B-1H' 'OPEN' 'ORAT' 500 50 1000 /
/
WCONINJE
  'F-1H' 'WATER' 'OPEN' 'RATE' 2000 1* 350 /
/
TSTEP
  2*31 30 /
WCONHIST
  'B-1H' 'OPEN' 'ORAT' 9999 0 0 /
/
""",
        encoding="utf-8",
    )
    deck = tmp_path / "TSTEP_DECK.DATA"
    deck.write_text(
        "RUNSPEC\nSTART 1 'JLY' 2005 /\nSOLUTION\nEQUIL\n  2500 260 2700 0 2400 0 /\n"
        "SUMMARY\nFOPR\nSCHEDULE\nINCLUDE\n  './INCLUDE/SCH/tstep.sch' /\nEND\n",
        encoding="utf-8",
    )
    t_cut = dt.date(2005, 9, 1)
    info = parse_norne_schedule_dates_and_wells(deck, t_cut=t_cut)
    assert info["report_dates"] == [dt.date(2005, 8, 1), dt.date(2005, 9, 1), dt.date(2005, 10, 1)]

    # Base deck injects RPTRST BASIC=2 before step 2 (reaching 2005-09-01) and retains post-T_cut step 30.
    base_ref = build_norne_base_deck_with_rptrst(deck, tmp_path / "base" / "BASE_TSTEP.DATA", t_cut)
    base_txt = base_ref.read_text(encoding="utf-8")
    assert "BASIC=2" in base_txt
    assert "31 30 /" in base_txt
    assert base_txt.index("31 /") < base_txt.index("BASIC=2") < base_txt.index("31 30 /")

    # Restart deck truncates TSTEP strictly at T_cut (31 31 /) and passes full zero-leakage audit.
    smry = pd.DataFrame(
        {
            "WOPR:B-1H": [500.0, 500.0, 500.0],
            "WWPR:B-1H": [50.0, 50.0, 50.0],
            "WBHP:B-1H": [180.0, 180.0, 180.0],
            "WWIR:F-1H": [2000.0, 2000.0, 2000.0],
            "WBHP:F-1H": [320.0, 320.0, 320.0],
        },
        index=pd.to_datetime(["2005-08-01", "2005-09-01", "2005-10-01"]),
    )
    ctrl = extract_pre_tcut_flowing_controls(
        smry, t_cut=t_cut, producer_wells=["B-1H"], injector_wells=["F-1H"], schedule_info=info
    )
    c1 = build_norne_restart_deck(
        deck, tmp_path / "c1" / "C1_TSTEP.DATA", "BASE_TSTEP", 2, t_cut, ctrl, "bhp_frozen_inj", schedule_info=info
    )
    inc_path = tmp_path / "c1" / "C1_TSTEP_pre_tcut.inc"
    inc_txt = inc_path.read_text(encoding="utf-8")
    assert "31 31 /" in inc_txt
    assert "30" not in inc_txt and "9999" not in inc_txt
    assert verify_deck_zero_leakage(c1, "bhp_frozen_inj", ctrl, t_cut=t_cut)["verified"] is True

    # Negative audit tests on TSTEP: exceeds cutoff (repeat), missing anchor, missing t_cut, bad token.
    bad_over = tmp_path / "bad_over.inc"
    bad_over.write_text("TSTEP\n  2*31 1 /\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Post-T_cut TSTEP"):
        _audit_pre_tcut_include(
            bad_over, t_cut_d=t_cut, first_post_date=dt.date(2005, 10, 1), start_date=dt.date(2005, 7, 1)
        )

    # Ambiguous timing: no START or preceding DATES anchor -> fail closed.
    with pytest.raises(ValueError, match="Ambiguous TSTEP"):
        _audit_pre_tcut_include(inc_path, t_cut_d=t_cut, first_post_date=dt.date(2005, 10, 1), start_date=None)

    # Ambiguous timing: t_cut_d=None -> fail closed on TSTEP.
    with pytest.raises(ValueError, match="Ambiguous TSTEP"):
        _audit_pre_tcut_include(
            inc_path, t_cut_d=None, first_post_date=dt.date(2005, 10, 1), start_date=dt.date(2005, 7, 1)
        )

    # Ambiguous token (defaulted or non-positive) -> fail closed.
    bad_tok = tmp_path / "bad_tok.inc"
    bad_tok.write_text("TSTEP\n  10 1* /\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Ambiguous or invalid TSTEP"):
        _audit_pre_tcut_include(
            bad_tok, t_cut_d=t_cut, first_post_date=dt.date(2005, 10, 1), start_date=dt.date(2005, 7, 1)
        )

    # _build_pre_tcut_schedule_lines fails closed when TSTEP has no START/DATES anchor.
    no_start_deck = tmp_path / "NO_START.DATA"
    no_start_deck.write_text("RUNSPEC\nSCHEDULE\nTSTEP\n  10 20 /\nEND\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Ambiguous TSTEP"):
        _build_pre_tcut_schedule_lines(
            no_start_deck, tmp_path, {}, t_cut_d=t_cut, inject_rptrst_from_date=None, truncate_at_tcut=True
        )


def test_norne_trailing_kws_with_cutoff_schedule_info_tcut_and_post_dates_wconprod(tmp_path: Path) -> None:
    """Enforce trailing keywords with t_cut, reject stale schedule_info t_cut, ban post-DATES WCONPROD."""
    from volve.opm_norne import _audit_pre_tcut_include

    # 1. Trailing forbidden keyword after last DATES (< t_cut) MUST raise even when t_cut_d is supplied.
    trailing_inc = tmp_path / "trailing.inc"
    trailing_inc.write_text(
        "DATES\n  1 'AUG' 2005 /\n/\nWCONHIST\n  'B-1H' 'OPEN' 'ORAT' 9999 0 0 /\n/\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Control/well keywords"):
        _audit_pre_tcut_include(trailing_inc, t_cut_d=dt.date(2005, 9, 1), first_post_date=dt.date(2005, 10, 1))

    # 2. Stale schedule_info with mismatched t_cut is NOT reused in build_norne_restart_deck
    #    and raises ValueError in extract_pre_tcut_flowing_controls.
    deck = _write_synthetic_norne_deck(tmp_path / "deck_tcut")
    smry = _make_synthetic_summary()
    wrong_info = parse_norne_schedule_dates_and_wells(deck, t_cut=dt.date(2005, 10, 1))
    with pytest.raises(ValueError, match="does not match t_cut"):
        extract_pre_tcut_flowing_controls(
            smry,
            t_cut=dt.date(2005, 9, 1),
            producer_wells=["B-1H", "B-2H"],
            injector_wells=["F-1H", "C-1H"],
            schedule_info=wrong_info,
        )

    good_info = parse_norne_schedule_dates_and_wells(deck, t_cut=dt.date(2005, 9, 1))
    ctrl = extract_pre_tcut_flowing_controls(
        smry,
        t_cut=dt.date(2005, 9, 1),
        producer_wells=["B-1H", "B-2H"],
        injector_wells=["F-1H", "C-1H"],
        schedule_info=good_info,
    )
    # Pass corrupted stale schedule_info (wrong t_cut and missing post-Sept dates) -> must re-parse cleanly.
    stale_info = dict(wrong_info)
    stale_info["report_dates"] = [dt.date(2005, 8, 1)]
    c3 = build_norne_restart_deck(
        deck,
        tmp_path / "c3_reparse" / "C3.DATA",
        "NORNE_HIST_REF",
        2,
        dt.date(2005, 9, 1),
        ctrl,
        "oracle_inj_bhp",
        schedule_info=stale_info,
    )
    c3_txt = c3.read_text(encoding="utf-8")
    assert "1 'OCT' 2005" in c3_txt.split(POST_TCUT_FORECAST_MARKER, 1)[1]

    # 3. Post-DATES WCONPROD is banned even in oracle_inj_bhp mode (including inline WCONPROD).
    tampered_oracle = tmp_path / "c3_reparse" / "C3_BAD_WCONPROD.DATA"
    tampered_oracle.write_text(
        c3_txt.replace("END", "WCONPROD 'B-1H' 'OPEN' 'BHP' 5* 150.00 1* 0 / /\nEND"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="WCONPROD edits after post-T_cut DATES"):
        verify_deck_zero_leakage(tampered_oracle, "oracle_inj_bhp", ctrl, t_cut=dt.date(2005, 9, 1))


def test_norne_finite_formatting_infinite_lrat_and_floor() -> None:
    """_build_wconprod_block and _build_wconinje_block never emit inf/nan even on non-finite inputs."""
    from volve.opm_norne import _build_wconinje_block, _build_wconprod_block

    prod_df = pd.DataFrame(
        [
            {
                "well": "P-1",
                "status_at_tcut": "OPEN",
                "frozen_wbhp_bara": 180.0,
                "frozen_wlpr_sm3d": np.inf,
                "lrat_bhp_floor_bara": np.inf,
            },
            {
                "well": "P-2",
                "status_at_tcut": "OPEN",
                "frozen_wbhp_bara": 180.0,
                "frozen_wlpr_sm3d": -np.inf,
                "lrat_bhp_floor_bara": -np.inf,
            },
            {
                "well": "P-3",
                "status_at_tcut": "OPEN",
                "frozen_wbhp_bara": 180.0,
                "frozen_wlpr_sm3d": 600.0,
                "lrat_bhp_floor_bara": 162.0,
            },
        ]
    )
    wconprod_txt = "\n".join(_build_wconprod_block(prod_df, case_mode="lrat_frozen_inj"))
    assert "inf" not in wconprod_txt.lower()
    assert "nan" not in wconprod_txt.lower()
    assert "'P-1' 'OPEN' 'LRAT' 3* 0.00 1* 162.00 1* 0 /" in wconprod_txt
    assert "'P-2' 'OPEN' 'LRAT' 3* 0.00 1* 162.00 1* 0 /" in wconprod_txt
    assert "'P-3' 'OPEN' 'LRAT' 3* 600.00 1* 162.00 1* 0 /" in wconprod_txt

    inj_df = pd.DataFrame(
        [
            {
                "well": "I-1",
                "inj_fluid": "WATER",
                "status_at_tcut": "OPEN",
                "frozen_inj_rate_sm3d": np.inf,
                "frozen_inj_bhp_limit_bara": np.inf,
            },
            {
                "well": "I-2",
                "inj_fluid": "WATER",
                "status_at_tcut": "OPEN",
                "frozen_inj_rate_sm3d": 1500.0,
                "frozen_inj_bhp_limit_bara": 360.0,
            },
        ]
    )
    wconinje_txt = "\n".join(_build_wconinje_block(inj_df))
    assert "inf" not in wconinje_txt.lower()
    assert "nan" not in wconinje_txt.lower()
    assert "'I-1' 'WATER' 'SHUT' 'RATE' 0.00 1* 400.00 1* 0 /" in wconinje_txt
    assert "'I-2' 'WATER' 'OPEN' 'RATE' 1500.00 1* 360.00 1* 0 /" in wconinje_txt


# ---------------------------------------------------------------------------
# Final-Gate Audit Adversarial Regression Tests (S3, B1)
# ---------------------------------------------------------------------------


def test_b1_subdaily_tstep_preserves_exact_report_step_identity(tmp_path: Path) -> None:
    """Subdaily TSTEP (4*0.5 1 /) must preserve exact datetime step numbers (Jan 3 -> step 4, not 3)."""
    deck = tmp_path / "SUBDAILY_TSTEP.DATA"
    deck.write_text(
        """RUNSPEC
START 1 'JAN' 2005 /
SCHEDULE
WELSPECS
  'B-1H' 'OP' 1 1 2500 'OIL' /
/
WCONHIST
  'B-1H' 'OPEN' 'ORAT' 500 50 1000 /
/
TSTEP
  4*0.5 1 /
END
""",
        encoding="utf-8",
    )
    info = parse_norne_schedule_dates_and_wells(deck, t_cut=dt.date(2005, 1, 3))
    # 5 exact report steps: Jan 1 12:00 (1), Jan 2 00:00 (2), Jan 2 12:00 (3), Jan 3 00:00 (4), Jan 4 00:00 (5).
    assert info["date_to_report_step"][dt.date(2005, 1, 3)] == 4
    assert info["date_to_report_step"][dt.date(2005, 1, 4)] == 5
    assert info["datetime_to_report_step"][dt.datetime(2005, 1, 3, 0, 0)] == 4
    assert len(info["report_datetimes"]) == 5


def test_b1_tstep_straddling_tcut_stopping_early_rejected(tmp_path: Path) -> None:
    """TSTEP 1 2 / stopping at Jan 2 when t_cut is Jan 3 must fail cutoff boundary validation."""
    from volve.opm_norne import _audit_pre_tcut_include

    deck = tmp_path / "STRADDLE_TSTEP.DATA"
    deck.write_text(
        """RUNSPEC
START 1 'JAN' 2005 /
SOLUTION
EQUIL
  2500 260 2700 0 2400 0 /
SUMMARY
FOPR
SCHEDULE
WELSPECS
  'B-1H' 'OP' 1 1 2500 'OIL' /
  'F-1H' 'INJ' 2 1 2500 'WATER' /
/
WCONHIST
  'B-1H' 'OPEN' 'ORAT' 500 50 1000 /
/
WCONINJE
  'F-1H' 'WATER' 'OPEN' 'RATE' 2000 1* 350 /
/
TSTEP
  1 2 /
END
""",
        encoding="utf-8",
    )
    t_cut = dt.date(2005, 1, 3)
    info = parse_norne_schedule_dates_and_wells(deck, t_cut=t_cut)
    smry = pd.DataFrame(
        {
            "WOPR:B-1H": [500.0, 500.0, 500.0],
            "WWPR:B-1H": [50.0, 50.0, 50.0],
            "WBHP:B-1H": [180.0, 180.0, 180.0],
            "WWIR:F-1H": [2000.0, 2000.0, 2000.0],
            "WBHP:F-1H": [320.0, 320.0, 320.0],
        },
        index=pd.to_datetime(["2005-01-01", "2005-01-02", "2005-01-04"]),
    )
    ctrl = extract_pre_tcut_flowing_controls(
        smry, t_cut=t_cut, producer_wells=["B-1H"], injector_wells=["F-1H"], schedule_info=info
    )
    with pytest.raises(ValueError):
        build_norne_restart_deck(
            deck, tmp_path / "c1" / "C1.DATA", "REF", 1, t_cut, ctrl, "bhp_frozen_inj", schedule_info=info
        )

    # Direct audit of an include stopping at Jan 2 when t_cut is Jan 3 must also fail closed.
    short_inc = tmp_path / "short_jan2.inc"
    short_inc.write_text("TSTEP\n  1 /\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cutoff boundary"):
        _audit_pre_tcut_include(
            short_inc, t_cut_d=t_cut, first_post_date=dt.date(2005, 1, 4), start_date=dt.date(2005, 1, 1)
        )


def test_b1_tstep_ending_past_tcut_midnight_rejected(tmp_path: Path) -> None:
    """Jan 2 noon + TSTEP 1 / (ending Jan 3 noon > Jan 3 midnight) must be rejected."""
    from volve.opm_norne import _audit_pre_tcut_include

    t_cut = dt.date(2005, 1, 3)

    # Direct audit: Jan 2 noon (START Jan 1 + 1.5d) + TSTEP 1 / -> Jan 3 12:00 (> Jan 3 00:00).
    past_noon_inc = tmp_path / "past_midnight.inc"
    past_noon_inc.write_text("TSTEP\n  1.5 1 /\n", encoding="utf-8")
    with pytest.raises(ValueError, match="2005-01-03T12:00:00"):
        _audit_pre_tcut_include(
            past_noon_inc, t_cut_d=t_cut, first_post_date=dt.date(2005, 1, 4), start_date=dt.date(2005, 1, 1)
        )

    # End-to-end restart build on Jan 2 noon + TSTEP 1 / must reject instead of silently stopping at Jan 2 noon.
    deck = tmp_path / "NOON_TSTEP.DATA"
    deck.write_text(
        """RUNSPEC
START 1 'JAN' 2005 /
SOLUTION
EQUIL
  2500 260 2700 0 2400 0 /
SUMMARY
FOPR
SCHEDULE
WELSPECS
  'B-1H' 'OP' 1 1 2500 'OIL' /
  'F-1H' 'INJ' 2 1 2500 'WATER' /
/
WCONHIST
  'B-1H' 'OPEN' 'ORAT' 500 50 1000 /
/
WCONINJE
  'F-1H' 'WATER' 'OPEN' 'RATE' 2000 1* 350 /
/
TSTEP
  1.5 1 1 /
END
""",
        encoding="utf-8",
    )
    info = parse_norne_schedule_dates_and_wells(deck, t_cut=t_cut)
    smry = pd.DataFrame(
        {
            "WOPR:B-1H": [500.0, 500.0, 500.0],
            "WWPR:B-1H": [50.0, 50.0, 50.0],
            "WBHP:B-1H": [180.0, 180.0, 180.0],
            "WWIR:F-1H": [2000.0, 2000.0, 2000.0],
            "WBHP:F-1H": [320.0, 320.0, 320.0],
        },
        index=pd.to_datetime(["2005-01-01", "2005-01-02", "2005-01-04"]),
    )
    ctrl = extract_pre_tcut_flowing_controls(
        smry, t_cut=t_cut, producer_wells=["B-1H"], injector_wells=["F-1H"], schedule_info=info
    )
    with pytest.raises(ValueError):
        build_norne_restart_deck(
            deck, tmp_path / "c1_noon" / "C1.DATA", "REF", 2, t_cut, ctrl, "bhp_frozen_inj", schedule_info=info
        )


def test_s3_norne_trailing_same_line_control_after_slash_caught(tmp_path: Path) -> None:
    """Same-line controls immediately after an empty '/' terminator must never be silently discarded."""
    from volve.opm_norne import _audit_pre_tcut_include

    # 1. Pre-T_cut include with WCONHIST on same line after DATES closing '/'.
    same_line_inc = tmp_path / "same_line_leak.inc"
    same_line_inc.write_text(
        "DATES 1 'SEP' 2005 / / WCONHIST 'B-1H' 'OPEN' 'ORAT' 9999 0 0 / /\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="WCONHIST"):
        _audit_pre_tcut_include(same_line_inc, t_cut_d=dt.date(2005, 9, 1), first_post_date=dt.date(2005, 10, 1))

    # 2. Post-marker deck with WCONPROD on same line after DATES closing '/' (even in oracle_inj_bhp).
    deck = _write_synthetic_norne_deck(tmp_path / "same_line_deck")
    smry = _make_synthetic_summary()
    info = parse_norne_schedule_dates_and_wells(deck, t_cut=dt.date(2005, 9, 1))
    ctrl = extract_pre_tcut_flowing_controls(
        smry,
        t_cut=dt.date(2005, 9, 1),
        producer_wells=["B-1H", "B-2H"],
        injector_wells=["F-1H", "C-1H"],
        schedule_info=info,
    )
    c3 = build_norne_restart_deck(
        deck,
        tmp_path / "c3_sl" / "C3.DATA",
        "NORNE_HIST_REF",
        2,
        dt.date(2005, 9, 1),
        ctrl,
        "oracle_inj_bhp",
        schedule_info=info,
    )
    c3_txt = c3.read_text(encoding="utf-8")
    tampered = tmp_path / "c3_sl" / "C3_SAME_LINE.DATA"
    tampered.write_text(
        c3_txt.replace(
            "END",
            "DATES 15 'DEC' 2005 / / WCONPROD 'B-1H' 'OPEN' 'BHP' 5* 150.00 1* 0 / /\nEND",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="WCONPROD"):
        verify_deck_zero_leakage(tampered, "oracle_inj_bhp", ctrl, t_cut=dt.date(2005, 9, 1))


def test_b1_dates_explicit_time_of_day_followed_by_tstep_fails_midnight_cutoff(tmp_path: Path) -> None:
    """DATES 2 'JAN' 2005 12:00:00 / / + TSTEP 1 / reaches 2005-01-03 12:00:00 and fails Jan 3 midnight cutoff."""
    from volve.opm_norne import _audit_pre_tcut_include

    inc = tmp_path / "dates_noon_tstep.inc"
    inc.write_text("DATES 2 'JAN' 2005 12:00:00 / /\nTSTEP 1 /\n", encoding="utf-8")
    with pytest.raises(ValueError, match="2005-01-03T12:00:00"):
        _audit_pre_tcut_include(inc, t_cut_d=dt.date(2005, 1, 3), first_post_date=dt.date(2005, 1, 4))

    deck = tmp_path / "DATES_NOON.DATA"
    deck.write_text(
        "RUNSPEC\nSTART 1 'JAN' 2005 /\nSCHEDULE\nDATES 2 'JAN' 2005 12:00:00 / /\nTSTEP 1 /\nEND\n",
        encoding="utf-8",
    )
    info = parse_norne_schedule_dates_and_wells(deck, t_cut=dt.date(2005, 1, 3))
    assert info["report_datetimes"] == [dt.datetime(2005, 1, 2, 12, 0), dt.datetime(2005, 1, 3, 12, 0)]
