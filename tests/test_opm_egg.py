"""CI-safe unit and zero-leakage tests for ``volve.opm_egg``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volve.egg_benchmark import generate_synthetic_egg_dataset
from volve.opm_egg import (
    EGG_FIELD_SUMMARY_VECTORS,
    EGG_INJECTORS,
    EGG_PRIOR_REALIZATIONS,
    EGG_PRODUCERS,
    EGG_START_DATE,
    EGG_TCUT_DAYS,
    EGG_TRUTH_REALIZATION,
    EGG_WELL_SUMMARY_VECTORS,
    POST_TCUT_FORECAST_MARKER,
    aggregate_ensemble_forecast,
    build_egg_realization_deck,
    compute_egg_scoreboard,
    compute_pre_tcut_posterior_weights,
    generate_egg_injection_schedule,
    validate_twin_isolation,
    verify_egg_deck_zero_leakage,
    verify_egg_obs_conservation,
)
from volve.opm_norne import format_eclipse_date


def _write_minimal_base_deck(path):
    content = "\n".join(
        [
            "RUNSPEC",
            "TITLE",
            "  Egg Model Base Deck",
            "DIMENS",
            "  60 60 7 /",
            "OIL",
            "WATER",
            "METRIC",
            "GRID",
            "INCLUDE",
            "  'PERM0_ECL.INC' /",
            "SUMMARY",
            "FOPR",
            "SCHEDULE",
            "END",
        ]
    )
    path.write_text(content + "\n", encoding="utf-8")
    return path


def test_validate_twin_isolation_passes_and_rejects():
    validate_twin_isolation(EGG_TRUTH_REALIZATION, EGG_PRIOR_REALIZATIONS)
    with pytest.raises(ValueError, match="isolation violation"):
        validate_twin_isolation(0, [0, 1, 2])
    with pytest.raises(ValueError, match="Duplicate"):
        validate_twin_isolation(0, [1, 2, 2, 3])


def test_generate_egg_injection_schedule_deterministic_and_bounded():
    s1 = generate_egg_injection_schedule(
        start_date=EGG_START_DATE, total_days=360, step_days=10, change_interval_days=60, seed=2026
    )
    s2 = generate_egg_injection_schedule(
        start_date=EGG_START_DATE, total_days=360, step_days=10, change_interval_days=60, seed=2026
    )
    pd.testing.assert_frame_equal(s1, s2)
    assert list(EGG_INJECTORS) == [c for c in s1.columns if c.startswith("INJECT")]
    for inj in EGG_INJECTORS:
        assert s1[inj].min() >= 40.0
        assert s1[inj].max() <= 120.0
        assert s1[inj].std() > 1.0  # genuine excitation


def test_build_egg_deck_and_zero_leakage_guard(tmp_path):
    base = _write_minimal_base_deck(tmp_path / "BASE.DATA")
    sched = generate_egg_injection_schedule(total_days=300, step_days=10, change_interval_days=60, seed=7)
    expected_start = format_eclipse_date(pd.Timestamp(sched["date"].iloc[0]).date())
    out_deck = tmp_path / "EGG_R1_BLIND.DATA"
    build_egg_realization_deck(
        base_deck_path=base,
        perm_include_path="PERM1_ECL.INC",
        output_deck_path=out_deck,
        schedule_df=sched,
        t_cut_days=180,
        frozen_post_tcut=True,
    )
    text = out_deck.read_text(encoding="utf-8")
    lines = [ln.strip() for ln in text.splitlines()]
    assert "PERM1_ECL.INC" in text
    assert "PERM0_ECL.INC" not in text
    assert expected_start in text
    assert "500.0 /" in text
    assert "420.0 /" not in text
    for wvec in EGG_WELL_SUMMARY_VECTORS:
        idx = lines.index(wvec)
        assert lines[idx + 1] == "/", f"Well summary vector {wvec} must be followed by '/'"
    for fvec in EGG_FIELD_SUMMARY_VECTORS:
        assert fvec in lines
    assert POST_TCUT_FORECAST_MARKER in text
    res = verify_egg_deck_zero_leakage(out_deck, frozen_post_tcut=True)
    assert res["ok"] is True
    assert res["forbidden_hits"] == 0
    assert res["n_post_tcut_dates"] > 0

    # Negative test: inject a post-T_cut WCONINJE control update and verify guard catches it.
    leaked = tmp_path / "EGG_R1_LEAKED.DATA"
    leaked_text = text.replace(
        POST_TCUT_FORECAST_MARKER,
        POST_TCUT_FORECAST_MARKER + "\nWCONINJE\n  'INJECT1' 'WATER' 'OPEN' 'RATE' 99.0 1* 500.0 /\n/",
    )
    leaked.write_text(leaked_text, encoding="utf-8")
    with pytest.raises(AssertionError, match="Post-T_cut leakage"):
        verify_egg_deck_zero_leakage(leaked, frozen_post_tcut=True)


def test_build_egg_deck_rewrites_start_and_mdarcy_include(tmp_path):
    base = tmp_path / "EGG_MDARCY.DATA"
    base.write_text(
        "\n".join(
            [
                "RUNSPEC",
                "START",
                "  1 JAN 2000 /",
                "DIMENS",
                "  60 60 7 /",
                "OIL",
                "WATER",
                "METRIC",
                "GRID",
                "INCLUDE",
                "  'mDARCY.INC' /",
                "INCLUDE",
                "  'ACTNUM.INC' /",
                "SUMMARY",
                "SCHEDULE",
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    sched = generate_egg_injection_schedule(
        start_date="2010-01-01", total_days=120, step_days=10, change_interval_days=60, seed=3
    )
    out_deck = tmp_path / "EGG_R2.DATA"
    build_egg_realization_deck(
        base_deck_path=base,
        perm_include_path="PERM/PERM2_ECL.INC",
        output_deck_path=out_deck,
        schedule_df=sched,
        t_cut_days=60,
        frozen_post_tcut=True,
    )
    text = out_deck.read_text(encoding="utf-8")
    assert "1 JAN 2000" not in text
    assert format_eclipse_date(pd.Timestamp(sched["date"].iloc[0]).date()) in text
    assert "mDARCY.INC" not in text
    assert "PERM/PERM2_ECL.INC" in text
    assert "ACTNUM.INC" in text
    assert text.count("PERM/PERM2_ECL.INC") == 1


def test_posterior_weights_invariant_to_post_tcut_perturbations():
    ds = generate_synthetic_egg_dataset(n_prior=5, total_days=400, step_days=10, t_cut_days=240, seed=11)
    obs = ds["obs_df"].copy()
    priors = {k: v.copy() for k, v in ds["prior_frozen"].items()}

    w_base = compute_pre_tcut_posterior_weights(obs, priors, t_cut_days=240, temperature=1.0)
    assert np.isclose(w_base["weight"].sum(), 1.0)
    assert 1.0 <= w_base["effective_sample_size"].iloc[0] <= len(priors)

    # Corrupt all post-T_cut observations and prior outputs violently.
    obs_pert = obs.copy()
    obs_pert.loc[obs_pert["days"] > 240, "oil_rate_sm3d"] *= 50.0
    obs_pert.loc[obs_pert["days"] > 240, "wc_frac"] = 0.99
    priors_pert = {}
    for k, df in priors.items():
        d2 = df.copy()
        for p in EGG_PRODUCERS:
            d2.loc[d2["days"] > 240, f"WOPR:{p}"] = 9999.0
            d2.loc[d2["days"] > 240, f"WWCT:{p}"] = 0.0
        priors_pert[k] = d2

    w_pert = compute_pre_tcut_posterior_weights(obs_pert, priors_pert, t_cut_days=240, temperature=1.0)
    pd.testing.assert_frame_equal(w_base, w_pert)


def test_aggregate_ensemble_non_crossing_and_conservation():
    ds = generate_synthetic_egg_dataset(n_prior=5, total_days=300, step_days=10, t_cut_days=180, seed=19)
    agg = aggregate_ensemble_forecast(ds["prior_frozen"])
    assert (agg["oil_P90"] >= 0.0).all()
    assert (agg["oil_P90"] <= agg["oil_P50"] + 1e-12).all()
    assert (agg["oil_P50"] <= agg["oil_P10"] + 1e-12).all()
    assert (agg["wc_P90"] >= 0.0).all()
    assert (agg["wc_P90"] <= agg["wc_P50"] + 1e-12).all()
    assert (agg["wc_P50"] <= agg["wc_P10"] + 1e-12).all()
    assert (agg["wc_P10"] <= 1.0).all()

    r1, _ = compute_egg_scoreboard(agg, ds["obs_df"], "Case A", t_cut_days=180)
    r2, _ = compute_egg_scoreboard(agg, ds["obs_df"], "Case B", t_cut_days=180)
    sb = pd.DataFrame([r1, r2])
    drift = verify_egg_obs_conservation(sb, r1["field_cum_oil_obs_ksm3"], tol_ksm3=1e-3)
    assert drift <= 1e-6

    # Negative test: conservation violation must raise AssertionError.
    sb_bad = sb.copy()
    sb_bad.loc[1, "field_cum_oil_obs_ksm3"] += 0.05
    with pytest.raises(AssertionError, match="conservation violated"):
        verify_egg_obs_conservation(sb_bad, r1["field_cum_oil_obs_ksm3"], tol_ksm3=1e-3)
