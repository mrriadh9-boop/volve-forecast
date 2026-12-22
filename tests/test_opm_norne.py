"""Unit tests for pure-Python Norne OPM Flow blind-restart utilities (Phase 3B-A1).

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
        deck, tmp_path / "case1" / "NORNE_C1.DATA", "NORNE_HIST_REF", 2, NORNE_DEFAULT_TCUT, ctrl, "bhp_frozen_inj", schedule_info=info
    )
    d2 = build_norne_restart_deck(
        deck, tmp_path / "case2" / "NORNE_C2.DATA", "NORNE_HIST_REF", 2, NORNE_DEFAULT_TCUT, ctrl, "lrat_frozen_inj", schedule_info=info
    )
    d3 = build_norne_restart_deck(
        deck, tmp_path / "case3" / "NORNE_C3.DATA", "NORNE_HIST_REF", 2, NORNE_DEFAULT_TCUT, ctrl, "oracle_inj_bhp", schedule_info=info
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
        obs_rows.append({"month_start": m, "days_in_period": 30.0, "well": "B-1H", "oil_rate_obs": 100.0, "water_rate_obs": 25.0, "liq_rate_obs": 125.0, "wc_obs": 0.20, "oil_vol_obs": 3000.0})
        pred_rows.append({"month_start": m, "days_in_period": 30.0, "well": "B-1H", "oil_rate_sim": 80.0, "water_rate_sim": 26.67, "liq_rate_sim": 106.67, "wc_sim": 0.25, "oil_vol_sim": 2400.0})
        # Well B-2H: obs oil=200, pred oil=220 (10% WAPE), obs wc=0.50, pred wc=0.47 (3 pts)
        obs_rows.append({"month_start": m, "days_in_period": 30.0, "well": "B-2H", "oil_rate_obs": 200.0, "water_rate_obs": 200.0, "liq_rate_obs": 400.0, "wc_obs": 0.50, "oil_vol_obs": 6000.0})
        pred_rows.append({"month_start": m, "days_in_period": 30.0, "well": "B-2H", "oil_rate_sim": 220.0, "water_rate_sim": 195.0, "liq_rate_sim": 415.0, "wc_sim": 0.47, "oil_vol_sim": 6600.0})
        # Post-only well B-1AH (MUST be excluded even with horrible 900% error)
        obs_rows.append({"month_start": m, "days_in_period": 30.0, "well": "B-1AH", "oil_rate_obs": 10.0, "water_rate_obs": 0.0, "liq_rate_obs": 10.0, "wc_obs": 0.0, "oil_vol_obs": 300.0})
        pred_rows.append({"month_start": m, "days_in_period": 30.0, "well": "B-1AH", "oil_rate_sim": 100.0, "water_rate_sim": 90.0, "liq_rate_sim": 190.0, "wc_sim": 0.90, "oil_vol_sim": 3000.0})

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
    assert summary["n_excluded_wells"] == 3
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
