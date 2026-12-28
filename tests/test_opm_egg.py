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
    align_summary_to_schedule_days,
    build_egg_realization_deck,
    compute_egg_scoreboard,
    compute_pre_tcut_posterior_weights,
    generate_egg_injection_schedule,
    synthesize_observed_egg_panel,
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
    assert "/ /" not in text  # negative regression guard against double slash on START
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


def test_schedule_inclusive_endpoint_and_no_tcut_block_bleed():
    sched = generate_egg_injection_schedule(
        start_date=EGG_START_DATE, total_days=3600, step_days=10, change_interval_days=180, seed=2026
    )
    assert len(sched) == 361
    assert int(sched["days"].iloc[0]) == 0
    assert int(sched["days"].iloc[-1]) == 3600
    assert int((sched["days"] > EGG_TCUT_DAYS).sum()) == 144

    # Eclipse semantics: day=2160 belongs to pre-T_cut block (same as day=2150),
    # day=2170 begins post-T_cut block, and day=3600 matches day=3590 (no 1-step final block).
    r_2150 = sched.loc[sched["days"] == 2150, list(EGG_INJECTORS)].to_numpy()
    r_2160 = sched.loc[sched["days"] == 2160, list(EGG_INJECTORS)].to_numpy()
    r_2170 = sched.loc[sched["days"] == 2170, list(EGG_INJECTORS)].to_numpy()
    r_3590 = sched.loc[sched["days"] == 3590, list(EGG_INJECTORS)].to_numpy()
    r_3600 = sched.loc[sched["days"] == 3600, list(EGG_INJECTORS)].to_numpy()
    np.testing.assert_allclose(r_2160, r_2150)
    assert not np.allclose(r_2170, r_2160)
    np.testing.assert_allclose(r_3600, r_3590)


def test_build_egg_deck_resolves_relative_includes_and_multiline_slash(tmp_path):
    raw_dir = tmp_path / "raw_egg"
    sub_dir = raw_dir / "SUB"
    run_dir = tmp_path / "run_outside"
    sub_dir.mkdir(parents=True)
    run_dir.mkdir(parents=True)

    active_inc = raw_dir / "ACTIVE.INC"
    props_inc = sub_dir / "PROPS.INC"
    perm0_inc = raw_dir / "mDARCY.INC"
    perm1_inc = raw_dir / "PERM1_ECL.INC"
    for p in (active_inc, props_inc, perm0_inc, perm1_inc):
        p.write_text("-- dummy\n", encoding="utf-8")

    base = raw_dir / "EGG_MODEL_ECL.DATA"
    base.write_text(
        "\n".join(
            [
                "RUNSPEC",
                "START",
                "  1 'JAN' 2000",
                "  /",
                "DIMENS",
                "  60 60 7 /",
                "GRID",
                "INCLUDE",
                "  'mDARCY.INC'",
                "/",
                "INCLUDE",
                "  'ACTIVE.INC' /",
                "PROPS",
                "INCLUDE",
                "  SUB/PROPS.INC /",
                "SOLUTION",
                "SUMMARY",
                "SCHEDULE",
                "END",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    sched = generate_egg_injection_schedule(total_days=120, step_days=10, change_interval_days=60, seed=5)
    out_deck = run_dir / "EGG_R1.DATA"
    build_egg_realization_deck(
        base_deck_path=base,
        perm_include_path=perm1_inc,
        output_deck_path=out_deck,
        schedule_df=sched,
        t_cut_days=60,
        frozen_post_tcut=True,
    )
    text = out_deck.read_text(encoding="utf-8")
    assert "/ /" not in text
    assert perm1_inc.resolve().as_posix() in text
    assert active_inc.resolve().as_posix() in text
    assert props_inc.resolve().as_posix() in text
    assert "mDARCY.INC" not in text
    # Verify no orphan standalone '/' immediately after the perm INCLUDE line.
    lines = [ln.strip() for ln in text.splitlines()]
    p_idx = next(i for i, ln in enumerate(lines) if perm1_inc.resolve().as_posix() in ln)
    assert lines[p_idx].endswith("/")
    assert lines[p_idx + 1] != "/"


def test_align_summary_to_schedule_days_filters_ministeps_and_checks_missing():
    sched_days = [0.0, 10.0, 20.0, 30.0]
    dates = pd.to_datetime(
        [pd.Timestamp(EGG_START_DATE) + pd.Timedelta(days=d) for d in (0.0, 3.5, 10.0, 14.2, 20.0005, 30.0)]
    )
    df = pd.DataFrame(
        {
            "date": dates,
            "FOPR": [0.0, 50.0, 100.0, 110.0, 120.0, 130.0],
        }
    )
    aligned = align_summary_to_schedule_days(df, sched_days, start_date=EGG_START_DATE, tol_days=1e-3)
    assert aligned["days"].tolist() == sched_days
    assert aligned["FOPR"].tolist() == [0.0, 100.0, 120.0, 130.0]
    assert str(aligned["date"].dtype) == "datetime64[ns]"

    # Negative test: missing scheduled day raises ValueError.
    with pytest.raises(ValueError, match="missing 1 scheduled day"):
        align_summary_to_schedule_days(df, [0.0, 10.0, 20.0, 30.0, 40.0], start_date=EGG_START_DATE)


def test_synthesize_observed_egg_panel_dt0_zero_flow_and_high_wc_guard():
    days = np.array([0.0, 10.0, 20.0, 30.0])
    data = {"days": days}
    for p in EGG_PRODUCERS:
        data[f"WOPR:{p}"] = np.array([0.0, 100.0, 5.0, 1.0])
        data[f"WWPR:{p}"] = np.array([0.0, 10.0, 95.0, 199.0])
        data[f"WLPR:{p}"] = data[f"WOPR:{p}"] + data[f"WWPR:{p}"]
        data[f"WWCT:{p}"] = np.array([0.0, 0.09, 0.95, 0.995])
        data[f"WBHP:{p}"] = np.full(4, 395.0)
    for inj in EGG_INJECTORS:
        data[f"WWIR:{inj}"] = np.full(4, 80.0)
    truth = pd.DataFrame(data)
    obs, inj = synthesize_observed_egg_panel(truth, seed=1, oil_noise_rel=0.02, wc_noise_abs=0.02)
    t0_rows = obs.loc[obs["days"] == 0.0]
    assert (t0_rows["dt_days"] == 0.0).all()
    assert (t0_rows["oil_rate_sm3d"] == 0.0).all()
    assert (t0_rows["wc_frac"] == 0.0).all()
    # High-WC step must never explode via 1/(1 - wc) division.
    high_wc_rows = obs.loc[obs["days"] == 30.0]
    assert (high_wc_rows["wat_rate_sm3d"] < 300.0).all()
    assert str(obs["date"].dtype) == "datetime64[ns]"
    assert str(inj["date"].dtype) == "datetime64[ns]"


def test_scoreboard_raw_panel_and_duplicate_guard_and_posterior_missing_step():
    ds = generate_synthetic_egg_dataset(n_prior=3, total_days=300, step_days=10, t_cut_days=180, seed=21)
    raw_pred = ds["obs_df"][["well", "days", "date", "oil_rate_sm3d", "wc_frac"]].copy()
    row, _ = compute_egg_scoreboard(raw_pred, ds["obs_df"], "Raw Pred", t_cut_days=180)
    assert row["oil_wape_pct"] < 1e-9

    dup_pred = pd.concat([raw_pred, raw_pred.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        compute_egg_scoreboard(dup_pred, ds["obs_df"], "Dup Pred", t_cut_days=180)

    # Missing pre-T_cut step in posterior weighting must raise ValueError.
    bad_priors = {k: v.copy() for k, v in ds["prior_frozen"].items()}
    bad_priors[1] = bad_priors[1].loc[bad_priors[1]["days"] != 100.0].copy()
    with pytest.raises(ValueError, match="missing pre-T_cut steps"):
        compute_pre_tcut_posterior_weights(ds["obs_df"], bad_priors, t_cut_days=180)


# ---------------------------------------------------------------------------
# Sprint 3A Targeted Regression Tests (B-09, B-10)
# ---------------------------------------------------------------------------


def test_b09_partial_post_tcut_wconinje_caught_by_verifier(tmp_path):
    from volve.opm_egg import verify_counterfactual_deck_causality

    base = _write_minimal_base_deck(tmp_path / "BASE_CF.DATA")
    inj_sub = ("INJECT1", "INJECT2")
    sched = generate_egg_injection_schedule(
        total_days=240, step_days=10, change_interval_days=60, seed=5, injectors=inj_sub
    )
    t_cut = 120
    # Fix pre-T_cut trailing window so frozen rates are exact 80.0 each (total 160.0).
    sched.loc[(sched["days"] > t_cut - 30) & (sched["days"] <= t_cut), list(inj_sub)] = 80.0

    ref_deck = tmp_path / "ref_frozen.DATA"
    build_egg_realization_deck(
        base_deck_path=base,
        perm_include_path="PERM1_ECL.INC",
        output_deck_path=ref_deck,
        schedule_df=sched,
        t_cut_days=t_cut,
        frozen_post_tcut=True,
        injectors=inj_sub,
    )

    # Partial post-T_cut block updates only INJECT1 to 100.0 while INJECT2 stays at pre-T_cut 80.0 -> total 180.0.
    ref_text = ref_deck.read_text(encoding="utf-8")
    partial_block = (
        f"{POST_TCUT_FORECAST_MARKER}\n"
        "WCONINJE\n"
        "  'INJECT1' 'WATER' 'OPEN' 'RATE' 100.000 1* 500.0 /\n"
        "/"
    )
    cf_partial = tmp_path / "cf_partial.DATA"
    cf_partial.write_text(ref_text.replace(POST_TCUT_FORECAST_MARKER, partial_block), encoding="utf-8")

    with pytest.raises(AssertionError, match="exceeds capacity"):
        verify_counterfactual_deck_causality(
            cf_partial, ref_deck, total_inj_cap_sm3d=170.0, injectors=inj_sub
        )
    with pytest.raises(AssertionError, match="equality cap"):
        verify_counterfactual_deck_causality(
            cf_partial, ref_deck, total_inj_cap_sm3d=200.0, injectors=inj_sub, equality_total_inj=True
        )
    # If expected injector set contains an injector absent from pre-T_cut WCONINJE, equality check must fail.
    with pytest.raises(AssertionError, match="incomplete"):
        verify_counterfactual_deck_causality(
            cf_partial,
            ref_deck,
            total_inj_cap_sm3d=200.0,
            injectors=("INJECT1", "INJECT2", "INJECT3"),
            equality_total_inj=True,
        )


def test_b10_posterior_weights_nonfinite_handling():
    from volve.opm_egg import _summary_to_producer_panel

    ds = generate_synthetic_egg_dataset(n_prior=3, total_days=200, step_days=10, t_cut_days=120, seed=17)
    obs = ds["obs_df"].copy()
    priors = {k: _summary_to_producer_panel(v) for k, v in ds["prior_frozen"].items()}

    # Non-finite observed oil or wc raises ValueError.
    obs_nan_oil = obs.copy()
    obs_nan_oil.loc[obs_nan_oil["days"] == 50.0, "oil_rate_sm3d"] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        compute_pre_tcut_posterior_weights(obs_nan_oil, priors, t_cut_days=120)

    obs_inf_wc = obs.copy()
    obs_inf_wc.loc[obs_inf_wc["days"] == 50.0, "wc_frac"] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        compute_pre_tcut_posterior_weights(obs_inf_wc, priors, t_cut_days=120)

    # Single realization with NaN/Inf gets zero weight; remaining finite weights sum to 1.0.
    priors_one_bad = {k: v.copy() for k, v in priors.items()}
    bad_rid = sorted(priors_one_bad.keys())[-1]
    priors_one_bad[bad_rid].loc[priors_one_bad[bad_rid]["days"] == 50.0, "oil_rate_sm3d"] = np.nan
    w_df = compute_pre_tcut_posterior_weights(obs, priors_one_bad, t_cut_days=120)
    bad_w = float(w_df.loc[w_df["realization_id"] == bad_rid, "weight"].iloc[0])
    good_w = w_df.loc[w_df["realization_id"] != bad_rid, "weight"].to_numpy(dtype=np.float64)
    assert bad_w == 0.0
    assert np.isclose(np.sum(good_w), 1.0)
    ess = float(w_df["effective_sample_size"].iloc[0])
    assert np.isfinite(ess)
    assert 1.0 <= ess <= len(good_w) + 1e-9

    # Also test Inf value gets zero weight and all realizations non-finite raises ValueError.
    priors_all_bad = {}
    for k, df in priors.items():
        d2 = df.copy()
        d2.loc[d2["days"] == 50.0, "wc_frac"] = np.inf
        priors_all_bad[k] = d2
    with pytest.raises(ValueError, match="Zero finite"):
        compute_pre_tcut_posterior_weights(obs, priors_all_bad, t_cut_days=120)

