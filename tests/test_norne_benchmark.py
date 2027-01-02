"""Synthetic CI-safe unit tests for Norne head-to-head benchmark."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from volve import norne_rolling
from volve.norne_benchmark import (
    FLOWING_OIL_RATE_THRESHOLD_SM3D,
    MonthlyCRMPKovalModel,
    _build_norne_ml_split_masks,
    _scale_seq_stat_pre_split,
    assert_norne_obs_conservation,
    build_norne_monthly_causal_dataset,
    calibrate_norne_cqr_aci,
    fit_predict_norne_ml_split,
    run_mode1_open_loop_benchmark,
    run_mode2_rolling_benchmark,
    simulate_monthly_correlated_cumulative_oil,
)


def _make_synthetic_norne_monthly(
    n_months: int = 42,
    t_cut: str = "2005-09-01",
    seed: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], dict[str, str]]:
    """Build lightweight synthetic monthly producer + injector panels (zero real files)."""
    rng = np.random.default_rng(seed)
    t_cut_ts = pd.Timestamp(t_cut)
    # 30 months pre-cutoff, 12 months blind (or exact split around t_cut)
    start_m = t_cut_ts - pd.DateOffset(months=30)
    months = pd.date_range(start=start_m, periods=n_months, freq="MS")
    days_arr = np.array([float(m.days_in_month) for m in months], dtype=np.float64)

    inj_rows = []
    for t, m in enumerate(months):
        w1 = 4000.0 + 500.0 * np.sin(t / 4.0)
        w2 = 2500.0 + 300.0 * np.cos(t / 5.0)
        g1 = 200000.0 if (t % 3 == 0) else 50000.0
        inj_rows.append(
            {
                "month_start": m,
                "days_in_period": days_arr[t],
                "winj_rate::INJ-1": w1,
                "ginj_rate::INJ-1": g1,
                "tot_inj_rate::INJ-1": w1 + 0.004 * g1,
                "winj_rate::INJ-2": w2,
                "ginj_rate::INJ-2": 0.0,
                "tot_inj_rate::INJ-2": w2,
                "field_winj_rate": w1 + w2,
                "field_ginj_rate": g1,
                "field_tot_inj_rate": w1 + w2 + 0.004 * g1,
            }
        )
    inj_df = pd.DataFrame(inj_rows)

    eval_wells = ["W-CONT-1", "W-CONT-2", "W-INTERM"]
    regime_map = {"W-CONT-1": "continuous", "W-CONT-2": "continuous", "W-INTERM": "intermittent"}
    obs_rows = []
    for wi, w in enumerate(eval_wells):
        base_liq = [2200.0, 1600.0, 1100.0][wi]
        for t, m in enumerate(months):
            if w == "W-INTERM" and (t in (10, 11, 35, 36, 37)):
                oil, wat, liq, wc = 0.0, 0.0, 0.0, np.nan
            else:
                liq = max(100.0, base_liq * np.exp(-0.006 * t) + 120.0 * rng.standard_normal())
                wc = float(np.clip(0.15 + 0.012 * t + 0.02 * wi + 0.015 * rng.standard_normal(), 0.02, 0.90))
                oil = liq * (1.0 - wc)
                wat = liq * wc
            obs_rows.append(
                {
                    "month_start": m,
                    "days_in_period": days_arr[t],
                    "well": w,
                    "oil_rate_obs": oil,
                    "water_rate_obs": wat,
                    "liq_rate_obs": liq,
                    "wc_obs": wc,
                    "oil_vol_obs": oil * days_arr[t],
                    "water_vol_obs": wat * days_arr[t],
                }
            )
    obs_df = pd.DataFrame(obs_rows)
    return obs_df, inj_df, eval_wells, regime_map


def test_causal_window_alignment_h1_and_h3() -> None:
    obs_df, inj_df, wells, rmap = _make_synthetic_norne_monthly(n_months=36)
    t_cut = pd.Timestamp("2005-09-01")
    crmp = MonthlyCRMPKovalModel().fit(obs_df, inj_df, eval_wells=wells, fit_cutoff=t_cut)

    for H in (1, 3):
        ds = build_norne_monthly_causal_dataset(
            obs_df, inj_df, wells, horizon_months=H, crmp_model=crmp, seq_len=6, regime_map=rmap
        )
        meta = ds["meta_df"]
        assert not meta.empty
        for r in meta.itertuples(index=False):
            td = pd.Timestamp(r.target_date)
            wd = pd.Timestamp(r.win_end_date)
            expected_wd = td - pd.DateOffset(months=H)
            assert wd == expected_wd, f"H={H}: expected win_end={expected_wd}, got {wd} for target={td}"
            assert wd < td
        assert ds["X_seq"].shape[1:] == (6, 12)


def test_zero_leakage_pre_tcut_fit_invariance() -> None:
    obs_df, inj_df, wells, rmap = _make_synthetic_norne_monthly(n_months=42)
    t_cut = "2005-09-01"
    t_cut_ts = pd.Timestamp(t_cut)

    # Wildly perturb ALL >= T_cut rows (oil, water, liq, WC, injection)
    obs_pert = obs_df.copy()
    inj_pert = inj_df.copy()
    m_o = obs_pert["month_start"] >= t_cut_ts
    obs_pert.loc[m_o, ["oil_rate_obs", "water_rate_obs", "liq_rate_obs", "oil_vol_obs", "water_vol_obs"]] = 99999.0
    obs_pert.loc[m_o, "wc_obs"] = 0.99
    m_i = inj_pert["month_start"] >= t_cut_ts
    for col in inj_pert.columns:
        if col not in ("month_start", "days_in_period"):
            inj_pert.loc[m_i, col] = 88888.0

    # 1. Mode 1 pre-T_cut predictions (naive, DCA, CRMP+Koval frozen_inj) MUST be bit-for-bit invariant
    r_clean = run_mode1_open_loop_benchmark(
        obs_df, inj_df, opm_dir=None, eval_wells=wells, excluded_wells=("EX-1",), t_cut=t_cut, regime_map=rmap
    )
    r_pert = run_mode1_open_loop_benchmark(
        obs_pert, inj_pert, opm_dir=None, eval_wells=wells, excluded_wells=("EX-1",), t_cut=t_cut, regime_map=rmap
    )

    for cname in ("naive_frozen_tcut", "arps_dca_open_loop", "crmp_koval_open_loop_frozen_inj"):
        pd.testing.assert_frame_equal(
            r_clean["pred_panels"][cname], r_pert["pred_panels"][cname], atol=1e-12, rtol=1e-12
        )

    # 2. MonthlyCRMPKovalModel fitted parameters MUST be identical
    for w in wells:
        p1, p2 = r_clean["crmp_model"].params[w], r_pert["crmp_model"].params[w]
        assert p1.tau_months == pytest.approx(p2.tau_months, abs=1e-12)
        assert p1.q0 == pytest.approx(p2.q0, abs=1e-12)
        assert p1.K_val == pytest.approx(p2.K_val, abs=1e-12)
        assert p1.V_p == pytest.approx(p2.V_p, abs=1e-12)
        for iw in p1.f_weights:
            assert p1.f_weights[iw] == pytest.approx(p2.f_weights[iw], abs=1e-12)

    # 3. Pre-split scalers MUST be bit-for-bit invariant to post-T_cut perturbation
    ds1 = build_norne_monthly_causal_dataset(
        obs_df, inj_df, wells, horizon_months=1, crmp_model=r_clean["crmp_model"], regime_map=rmap
    )
    ds2 = build_norne_monthly_causal_dataset(
        obs_pert, inj_pert, wells, horizon_months=1, crmp_model=r_pert["crmp_model"], regime_map=rmap
    )
    tr_mask = (ds1["meta_df"]["target_date"] < t_cut_ts).to_numpy(dtype=bool) & ds1["meta_df"]["has_started"].to_numpy(
        dtype=bool
    )
    _, _, sq1, st1 = _scale_seq_stat_pre_split(ds1["X_seq"], ds1["X_stat"], tr_mask, ds1["n_cont_stat"])
    _, _, sq2, st2 = _scale_seq_stat_pre_split(ds2["X_seq"], ds2["X_stat"], tr_mask, ds2["n_cont_stat"])
    np.testing.assert_allclose(sq1.mean_, sq2.mean_, atol=1e-12)
    np.testing.assert_allclose(sq1.scale_, sq2.scale_, atol=1e-12)
    np.testing.assert_allclose(st1.mean_, st2.mean_, atol=1e-12)
    np.testing.assert_allclose(st1.scale_, st2.scale_, atol=1e-12)


def test_exact_obs_conservation_mode1_and_guard() -> None:
    obs_df, inj_df, wells, rmap = _make_synthetic_norne_monthly(n_months=42)
    t_cut = "2005-09-01"
    res = run_mode1_open_loop_benchmark(
        obs_df, inj_df, opm_dir=None, eval_wells=wells, excluded_wells=("EX-1", "EX-2"), t_cut=t_cut, regime_map=rmap
    )
    sb = res["scoreboard_df"]
    assert (sb["n_excluded_wells"] == 2).all()
    exact_k = assert_norne_obs_conservation(sb, obs_df, eval_wells=wells, t_cut=t_cut, tol_ksm3=1e-3)
    expected = float(obs_df.loc[(obs_df["month_start"] >= pd.Timestamp(t_cut)), "oil_vol_obs"].sum() / 1000.0)
    assert exact_k == pytest.approx(expected, abs=1e-6)

    # Perturbing one row's observed cum oil by > tol MUST raise ValueError
    sb_bad = sb.copy()
    sb_bad.loc[sb_bad.index[0], "field_cum_oil_obs_ksm3"] += 0.05
    with pytest.raises(ValueError, match="conservation FAILED"):
        assert_norne_obs_conservation(sb_bad, obs_df, eval_wells=wells, t_cut=t_cut, tol_ksm3=1e-3)


def test_non_crossing_quantiles_and_cqr_aci_h_month_delay() -> None:
    obs_df, inj_df, wells, rmap = _make_synthetic_norne_monthly(n_months=42)
    t_cut_ts = pd.Timestamp("2005-09-01")
    val_start_ts = pd.Timestamp("2005-05-01")
    test_end_ts = obs_df["month_start"].max()
    crmp = MonthlyCRMPKovalModel().fit(obs_df, inj_df, eval_wells=wells, fit_cutoff=t_cut_ts)

    for H in (1, 3):
        ds = build_norne_monthly_causal_dataset(
            obs_df, inj_df, wells, horizon_months=H, crmp_model=crmp, seq_len=6, regime_map=rmap
        )
        ml = fit_predict_norne_ml_split(
            ds,
            train_end_excl=t_cut_ts,
            val_start=val_start_ts,
            test_start=t_cut_ts,
            test_end_incl=test_end_ts,
            horizon_months=H,
            seeds=(42,),
            max_epochs=8,
            device=torch.device("cpu"),
        )
        for mn, pdf in ml["preds"].items():
            # Raw non-crossing & bounds
            assert (pdf["oil_P90_low"] >= 0.0).all(), mn
            assert (pdf["oil_P90_low"] <= pdf["oil_P50_mid"] + 1e-9).all(), mn
            assert (pdf["oil_P50_mid"] <= pdf["oil_P10_high"] + 1e-9).all(), mn
            wc_ok = pdf["wc_P50_mid"].notna()
            assert (pdf.loc[wc_ok, "wc_P90_low"] >= 0.0).all(), mn
            assert (pdf.loc[wc_ok, "wc_P90_low"] <= pdf.loc[wc_ok, "wc_P50_mid"] + 1e-9).all(), mn
            assert (pdf.loc[wc_ok, "wc_P50_mid"] <= pdf.loc[wc_ok, "wc_P10_high"] + 1e-9).all(), mn
            assert (pdf.loc[wc_ok, "wc_P10_high"] <= 1.0 + 1e-9).all(), mn

        # CQR+ACI strict H-month causal delay check on Blend
        blend_df = ml["preds"]["Blend (50/25/25)"]
        cal_clean, uq = calibrate_norne_cqr_aci(blend_df, warmup_df=None, horizon_months=H, min_hist=3)
        assert (cal_clean["oil_P90_cal"] <= cal_clean["oil_P50_mid"] + 1e-9).all()
        assert (cal_clean["oil_P50_mid"] <= cal_clean["oil_P10_cal"] + 1e-9).all()
        assert np.isfinite(uq["oil_winkler_cal"])

        # Perturb observed targets strictly within the unresolved [m - (H-1), m] window
        target_m = pd.Timestamp("2006-04-01")
        delay_start = target_m - pd.DateOffset(months=H - 1)
        blend_pert = blend_df.copy()
        unres = (blend_pert["target_date"] >= delay_start) & (blend_pert["target_date"] <= target_m)
        blend_pert.loc[unres, "oil_actual"] = 999999.0
        blend_pert.loc[unres & blend_pert["wc_actual"].notna(), "wc_actual"] = 0.99
        cal_pert, _ = calibrate_norne_cqr_aci(blend_pert, warmup_df=None, horizon_months=H, min_hist=3)

        c1 = cal_clean.loc[cal_clean["target_date"] == target_m].sort_values("well").reset_index(drop=True)
        c2 = cal_pert.loc[cal_pert["target_date"] == target_m].sort_values("well").reset_index(drop=True)
        np.testing.assert_allclose(c1["oil_P90_cal"], c2["oil_P90_cal"], atol=1e-12)
        np.testing.assert_allclose(c1["oil_P10_cal"], c2["oil_P10_cal"], atol=1e-12)
        np.testing.assert_allclose(c1["wc_P90_cal"], c2["wc_P90_cal"], atol=1e-12)
        np.testing.assert_allclose(c1["wc_P10_cal"], c2["wc_P10_cal"], atol=1e-12)


def test_monthly_portfolio_mc_conservation_and_no_leakage() -> None:
    _obs_df, _inj_df, wells, _rmap = _make_synthetic_norne_monthly(n_months=42)
    oof_months = pd.date_range("2004-09-01", "2005-08-01", freq="MS")
    pred_months = pd.date_range("2005-09-01", "2006-08-01", freq="MS")

    def _mock_panel(m_list: pd.DatetimeIndex, factor: float = 1.0) -> pd.DataFrame:
        rows = []
        for w in wells:
            for m in m_list:
                o = 1000.0
                rows.append(
                    {
                        "well": w,
                        "target_date": m,
                        "days_in_period": float(m.days_in_month),
                        "oil_actual": o * factor,
                        "oil_vol_obs": o * factor * float(m.days_in_month),
                        "oil_P90_low": 800.0,
                        "oil_P50_mid": 1000.0,
                        "oil_P10_high": 1200.0,
                        "oil_P90_cal": 800.0,
                        "oil_P10_cal": 1200.0,
                    }
                )
        return pd.DataFrame(rows)

    oof_df = _mock_panel(oof_months, factor=1.02)
    pred_df = _mock_panel(pred_months, factor=1.0)
    mc = simulate_monthly_correlated_cumulative_oil(pred_df, oof_df, n_sims=1000, seed=42)
    assert mc["mc_p90_ksm3"] <= mc["mc_p50_ksm3"] <= mc["mc_p10_ksm3"]
    assert abs(mc["mc_p50_drift_pct"]) < 5.0
    expected_act = float(pred_df["oil_vol_obs"].sum() / 1000.0)
    assert mc["actual_total_ksm3"] == pytest.approx(expected_act, abs=1e-6)

    # Leakage guard: OOF overlapping pred_min MUST raise ValueError
    oof_leak = _mock_panel(pd.date_range("2004-10-01", "2005-09-01", freq="MS"))
    with pytest.raises(ValueError, match="Post-cutoff residual leakage"):
        simulate_monthly_correlated_cumulative_oil(pred_df, oof_leak, n_sims=200, seed=42)


def test_active_period_oil_training_mask_excludes_shutin_and_zero_anchor() -> None:
    """Regression test: Mode 2 oil training/val masks retain active-to-active rows only."""
    obs_df, inj_df, wells, rmap = _make_synthetic_norne_monthly(n_months=42, seed=11)
    t_cut_ts = pd.Timestamp("2005-09-01")
    val_start_ts = pd.Timestamp("2005-03-01")
    months = sorted(obs_df["month_start"].unique())
    test_end_ts = months[-1]

    # Inject shut-in blocks in train (t=8,9,10 -> 0.0; t=11 -> 0.5 <= 1.0), val (t=24,25 -> 0.0),
    # active restarts (t=12,26,27,28 -> >= 900.0 Sm3/d), and a blind shut-in (t=35 -> 0.0).
    obs_mut = obs_df.copy()
    is_interm = obs_mut["well"] == "W-INTERM"
    for ti in (8, 9, 10, 24, 25, 35):
        m = is_interm & (obs_mut["month_start"] == months[ti])
        obs_mut.loc[m, ["oil_rate_obs", "water_rate_obs", "liq_rate_obs", "oil_vol_obs", "water_vol_obs"]] = 0.0
        obs_mut.loc[m, "wc_obs"] = np.nan
    m_sub = is_interm & (obs_mut["month_start"] == months[11])
    days_11 = float(obs_mut.loc[m_sub, "days_in_period"].iloc[0])
    obs_mut.loc[m_sub, "oil_rate_obs"] = 0.5
    obs_mut.loc[m_sub, "water_rate_obs"] = 0.5
    obs_mut.loc[m_sub, "liq_rate_obs"] = 1.0
    obs_mut.loc[m_sub, "wc_obs"] = 0.5
    obs_mut.loc[m_sub, "oil_vol_obs"] = 0.5 * days_11
    obs_mut.loc[m_sub, "water_vol_obs"] = 0.5 * days_11
    for ti in (12, 26, 27, 28):
        m = is_interm & (obs_mut["month_start"] == months[ti])
        days_t = float(obs_mut.loc[m, "days_in_period"].iloc[0])
        obs_mut.loc[m, "oil_rate_obs"] = 900.0
        obs_mut.loc[m, "water_rate_obs"] = 200.0
        obs_mut.loc[m, "liq_rate_obs"] = 1100.0
        obs_mut.loc[m, "wc_obs"] = 200.0 / 1100.0
        obs_mut.loc[m, "oil_vol_obs"] = 900.0 * days_t
        obs_mut.loc[m, "water_vol_obs"] = 200.0 * days_t

    crmp = MonthlyCRMPKovalModel().fit(obs_mut, inj_df, eval_wells=wells, fit_cutoff=t_cut_ts)
    for H in (1, 3):
        ds = build_norne_monthly_causal_dataset(
            obs_mut, inj_df, wells, horizon_months=H, crmp_model=crmp, seq_len=6, regime_map=rmap
        )
        meta = ds["meta_df"]
        y_oil = ds["y_oil"]
        masks = _build_norne_ml_split_masks(
            meta,
            train_end_excl=t_cut_ts,
            val_start=val_start_ts,
            test_start=t_cut_ts,
            test_end_incl=test_end_ts,
        )

        # Unfiltered started masks genuinely contain shut-in targets, zero-anchor rows & +6..+8 spikes
        assert (meta.loc[masks["tr_oil_started_nn"], "oil_actual"] <= FLOWING_OIL_RATE_THRESHOLD_SM3D).any()
        assert (meta.loc[masks["tr_oil_started_nn"], "anchor_oil"] <= FLOWING_OIL_RATE_THRESHOLD_SM3D).any()
        assert float(y_oil[masks["tr_oil_started_nn"]].max()) > 6.0
        assert float(y_oil[masks["va_oil_started_nn"]].max()) > 6.0

        # Filtered active-to-active oil masks strictly exclude shut-in targets & zero-anchor rows
        for mname in ("tr_oil_nn", "va_oil_nn", "tr_oil_gbr"):
            msk = masks[mname]
            assert bool(msk.any()), f"Empty {mname} for H={H}m"
            assert bool(meta.loc[msk, "has_started"].all()), f"Unstarted row in {mname} for H={H}m"
            assert bool((meta.loc[msk, "oil_actual"] > FLOWING_OIL_RATE_THRESHOLD_SM3D).all()), mname
            assert bool((meta.loc[msk, "anchor_oil"] > FLOWING_OIL_RATE_THRESHOLD_SM3D).all()), mname
            assert float(np.max(np.abs(y_oil[msk]))) < 2.0, f"Unbounded |y_oil| in {mname} for H={H}m"

        # Blind test mask remains unfiltered (still contains shut-in rows)
        assert (meta.loc[masks["te_mask"], "oil_actual"] <= FLOWING_OIL_RATE_THRESHOLD_SM3D).any()

        ml = fit_predict_norne_ml_split(
            ds,
            train_end_excl=t_cut_ts,
            val_start=val_start_ts,
            test_start=t_cut_ts,
            test_end_incl=test_end_ts,
            horizon_months=H,
            seeds=(42,),
            max_epochs=4,
            device=torch.device("cpu"),
        )
        audit = ml["mask_audit"]
        assert audit["n_tr_oil_nn_zero_anchor"] > 0
        assert audit["n_tr_oil_nn_shutin_target"] > 0
        assert audit["n_spikes_gt5p5_before"] > 0
        assert audit["n_spikes_gt5p5_after"] == 0
        assert audit["y_oil_tr_oil_gbr_max_after"] < 2.0

        expected_obs_vol = float(meta.loc[masks["te_mask"], "oil_vol_obs"].sum())
        for mn, pdf in ml["preds"].items():
            assert len(pdf) == int(masks["te_mask"].sum()), mn
            assert float(pdf["oil_vol_obs"].sum()) == pytest.approx(expected_obs_vol, abs=1e-6), mn
            assert (pdf["oil_P90_low"] <= pdf["oil_P50_mid"] + 1e-9).all(), mn
            assert (pdf["oil_P50_mid"] <= pdf["oil_P10_high"] + 1e-9).all(), mn


def test_monthly_portfolio_mc_adversarial_wide_band_no_p50_collapse() -> None:
    """Adversarial 990x wide bands + shut-in OOF rows must not collapse monthly MC P50."""
    wells = ["W-1", "W-2", "W-3"]
    oof_months = pd.date_range("2004-09-01", "2005-08-01", freq="MS")
    pred_months = pd.date_range("2005-09-01", "2006-08-01", freq="MS")

    oof_rows = []
    for wi, w in enumerate(wells):
        for ti, m in enumerate(oof_months):
            is_shutin = wi == 2 and ti in (2, 3, 4)
            act = 0.0 if is_shutin else 1000.0 * (1.0 + 0.08 * np.sin(ti + wi))
            oof_rows.append(
                {
                    "well": w,
                    "target_date": m,
                    "days_in_period": float(m.days_in_month),
                    "has_started": True,
                    "anchor_oil": 1000.0,
                    "oil_actual": act,
                    "oil_vol_obs": act * float(m.days_in_month),
                    "oil_P90_low": 700.0,
                    "oil_P50_mid": 1000.0,
                    "oil_P10_high": 1300.0,
                    "oil_P90_cal": 1.0,
                    "oil_P10_cal": 990000.0,
                }
            )
    pred_rows = []
    for w in wells:
        for m in pred_months:
            pred_rows.append(
                {
                    "well": w,
                    "target_date": m,
                    "days_in_period": float(m.days_in_month),
                    "has_started": True,
                    "anchor_oil": 1000.0,
                    "oil_actual": 1000.0,
                    "oil_vol_obs": 1000.0 * float(m.days_in_month),
                    "oil_P90_low": 700.0,
                    "oil_P50_mid": 1000.0,
                    "oil_P10_high": 1300.0,
                    "oil_P90_cal": 1.0,
                    "oil_P10_cal": 990000.0,
                }
            )
    mc = simulate_monthly_correlated_cumulative_oil(
        pd.DataFrame(pred_rows), pd.DataFrame(oof_rows), n_sims=1500, seed=42
    )
    assert mc["mc_p90_ksm3"] <= mc["mc_p50_ksm3"] <= mc["mc_p10_ksm3"]
    assert abs(mc["mc_p50_drift_pct"]) < 5.0, (
        f"Monthly MC wide-band P50 collapse detected: {mc['mc_p50_drift_pct']:.2f}%"
    )


def test_monthly_crmp_koval_convergence_and_zero_injection() -> None:
    """Scaled monthly CRMP+Koval must converge with non-flat weights and warn/zero on zero injection."""
    months = pd.date_range("2001-01-01", periods=48, freq="MS")
    days_arr = np.array([float(m.days_in_month) for m in months], dtype=np.float64)
    rng = np.random.default_rng(123)

    # Realistic O(10^4) Sm3/d injector rates with distinct temporal profiles
    i1 = 12000.0 + 4000.0 * np.sin(np.arange(48) / 3.0) + 1500.0 * (np.arange(48) >= 18)
    i2 = 8000.0 + 3500.0 * np.cos(np.arange(48) / 4.5) - 2000.0 * (np.arange(48) >= 24)
    inj_df = pd.DataFrame(
        {
            "month_start": months,
            "days_in_period": days_arr,
            "winj_rate::INJ-1": i1,
            "ginj_rate::INJ-1": 0.0,
            "tot_inj_rate::INJ-1": i1,
            "winj_rate::INJ-2": i2,
            "ginj_rate::INJ-2": 0.0,
            "tot_inj_rate::INJ-2": i2,
            "field_winj_rate": i1 + i2,
            "field_ginj_rate": 0.0,
            "field_tot_inj_rate": i1 + i2,
        }
    )

    from volve.physics import _crm_exp_filter

    tau_true = 3.0
    q_w1 = (
        4000.0 * np.exp(-np.arange(48) / tau_true)
        + 0.55 * _crm_exp_filter(i1, tau_true)
        + 0.05 * _crm_exp_filter(i2, tau_true)
    )
    q_w1 = np.clip(q_w1 + rng.normal(0.0, 80.0, size=48), 50.0, None)
    q_w2 = (
        2500.0 * np.exp(-np.arange(48) / tau_true)
        + 0.05 * _crm_exp_filter(i1, tau_true)
        + 0.50 * _crm_exp_filter(i2, tau_true)
    )
    q_w2 = np.clip(q_w2 + rng.normal(0.0, 80.0, size=48), 50.0, None)
    obs_rows = []
    for w, q_arr in (("P-1", q_w1), ("P-2", q_w2)):
        for t, m in enumerate(months):
            wc = float(np.clip(0.10 + 0.012 * t, 0.05, 0.85))
            obs_rows.append(
                {
                    "month_start": m,
                    "days_in_period": days_arr[t],
                    "well": w,
                    "oil_rate_obs": q_arr[t] * (1.0 - wc),
                    "water_rate_obs": q_arr[t] * wc,
                    "liq_rate_obs": q_arr[t],
                    "wc_obs": wc,
                    "oil_vol_obs": q_arr[t] * (1.0 - wc) * days_arr[t],
                    "water_vol_obs": q_arr[t] * wc * days_arr[t],
                }
            )
    obs_df = pd.DataFrame(obs_rows)
    model = MonthlyCRMPKovalModel().fit(obs_df, inj_df, eval_wells=["P-1", "P-2"], fit_cutoff="2005-01-01")
    for w in ("P-1", "P-2"):
        p = model.params[w]
        assert p.converged is True
        assert p.opt_status == 0
        assert p.koval_converged is True
        assert p.r2_liq_train > 0.70
        fvals = list(p.f_weights.values())
        assert (max(fvals) - min(fvals)) > 0.15, f"Flat degenerate weights for {w}: {p.f_weights}"

    # Degenerate all-zero injection MUST emit UserWarning and force f_weights == 0.0
    inj_zero = inj_df.copy()
    for c in inj_zero.columns:
        if c not in ("month_start", "days_in_period"):
            inj_zero[c] = 0.0
    with pytest.warns(UserWarning, match="zero-variance|zero-injection"):
        model_z = MonthlyCRMPKovalModel().fit(obs_df, inj_zero, eval_wells=["P-1", "P-2"], fit_cutoff="2005-01-01")
    for w in ("P-1", "P-2"):
        assert all(v == 0.0 for v in model_z.params[w].f_weights.values())


@pytest.mark.parametrize("duplicate_candidate", ["rolling_naive", "Q-HistGBR"])
def test_mode2_stack_candidates_reject_duplicate_keys(duplicate_candidate) -> None:
    meta = pd.DataFrame({"well": ["W-1"], "target_date": [pd.Timestamp("2005-01-01")]})
    baseline = meta.rename(columns={"target_date": "month_start"}).assign(oil_rate_sim=10.0, wc_sim=0.2)
    baselines = {name: baseline for name in ("rolling_naive", "rolling_dca")}
    learned = {"Q-HistGBR": meta}
    candidates = baselines if duplicate_candidate in baselines else learned
    candidates[duplicate_candidate] = pd.concat([candidates[duplicate_candidate]] * 2, ignore_index=True)
    with pytest.raises(ValueError, match=r"unique \(well, target_date\) keys"):
        norne_rolling._norne_stack_candidates(meta, baselines, learned)


def test_mode2_wc_scored_wells_parity_baselines_vs_ml(tmp_path) -> None:
    """All Mode 2 cases must score the same water-cut wells and periods."""
    obs_df, inj_df, wells, rmap = _make_synthetic_norne_monthly(n_months=42, seed=21)
    # Force an intermittent well to be shut-in at m - H across blind window so baselines would drop it without carry-forward
    obs_mut = obs_df.copy()
    months = sorted(obs_mut["month_start"].unique())
    for ti in (29, 30, 31, 32):
        m = (obs_mut["well"] == "W-INTERM") & (obs_mut["month_start"] == months[ti])
        obs_mut.loc[m, ["oil_rate_obs", "water_rate_obs", "liq_rate_obs", "oil_vol_obs", "water_vol_obs"]] = 0.0
        obs_mut.loc[m, "wc_obs"] = np.nan

    res = run_mode2_rolling_benchmark(
        obs_mut,
        inj_df,
        horizons=(1, 3),
        eval_wells=wells,
        excluded_wells=("EX-1",),
        t_cut="2005-09-01",
        cv_folds=(("2004-09-01", "2005-02-01"), ("2005-03-01", "2005-08-01")),
        regime_map=rmap,
        seeds=(42,),
        max_epochs=3,
        mc_n_sims=100,
    )
    sb = res["scoreboard_df"]
    stack_name = "Ensemble (CV-Stack)"
    for H in (1, 3):
        sub = sb.loc[sb["horizon_months"] == H]
        assert len(sub) == 8
        assert {stack_name, "Blend (50/25/25)"}.issubset(sub["case_name"])
        assert set(sub["n_wc_scored_wells"].unique()) == {len(wells)}, (
            f"H={H}: mismatched n_wc_scored_wells={sub[['case_name', 'n_wc_scored_wells']].to_dict('records')}"
        )
        assert sub["n_wc_periods_total"].nunique() == 1, (
            f"H={H}: mismatched n_wc_periods_total={sub[['case_name', 'n_wc_periods_total']].to_dict('records')}"
        )
        assert ((res["cv_df"]["case_name"] == stack_name) & (res["cv_df"]["horizon_months"] == H)).any()
        assert (
            (res["per_well_df"]["case_name"] == stack_name) & (res["per_well_df"]["horizon_months"] == H)
        ).sum() == len(wells)
        pred = res["blind_preds_by_h"][H][stack_name]
        first_src = pred.loc[pred["target_date"].eq(pred["target_date"].min()), "cal_source"]
        assert len(first_src) == len(wells) and first_src.notna().all() and first_src.ne("raw").all()
        for target in ("oil", "wc"):
            q = pred[[f"{target}_P90_cal", f"{target}_P50_mid", f"{target}_P10_cal"]].to_numpy()
            assert np.isfinite(q).all() and (q >= 0.0).all() and (np.diff(q, axis=1) >= 0.0).all()
            if target == "wc":
                assert (q <= 1.0).all()
        weights = res["stack_weights_by_h"][H]
        assert weights["candidate_names"] == ("Last-Median", "Rolling-DCA", "Q-HistGBR", "Q-GRU", "Q-TCN")
        for target in ("oil", "wc"):
            w = np.asarray(weights[f"{target}_weights"])
            assert w.shape == (5,) and (w >= 0.0).all()
            np.testing.assert_allclose(w.sum(), 1.0, rtol=0.0, atol=1e-12)

        for name, bundles in ((stack_name, "stack_mc_bundles"), ("Blend (50/25/25)", "mc_bundles")):
            row = sub.loc[sub["case_name"].eq(name)].iloc[0]
            mc = res[bundles][H]
            assert row["mc_p90_ksm3"] <= row["mc_p50_ksm3"] <= row["mc_p10_ksm3"]
            assert row["mc_p50_ksm3"] == mc["mc_p50_ksm3"]
            assert abs(mc["actual_total_ksm3"] - res["exact_obs_ksm3"]) <= 1e-3

    assert np.abs(sb["field_cum_oil_obs_ksm3"] - res["exact_obs_ksm3"]).max() <= 1e-3
    figure_path = tmp_path / "rolling.png"
    norne_rolling._plot_mode2_figure({"scoreboard_df": sb.iloc[:0]}, res, figure_path)
    assert figure_path.stat().st_size > 0
    fallback_path = tmp_path / "rolling_from_scoreboard.png"
    norne_rolling._plot_mode2_figure(
        {"scoreboard_df": sb.iloc[:0]}, res | {"mc_bundles": {}, "stack_mc_bundles": {}}, fallback_path
    )
    assert fallback_path.stat().st_size > 0


def test_mode2_dynamic_val_start_custom_tcut(monkeypatch) -> None:
    """Custom cutoffs derive their own validation windows and fit causal stack weights."""
    custom_tcut = "2004-06-01"
    obs_df, inj_df, wells, rmap = _make_synthetic_norne_monthly(n_months=42, t_cut=custom_tcut, seed=31)
    blind = obs_df["month_start"] >= pd.Timestamp(custom_tcut)
    # One well first produces during the blind window, after all CV weight fits.
    unstarted_history = obs_df["well"].eq("W-INTERM") & ~blind
    production_cols = ["oil_rate_obs", "water_rate_obs", "liq_rate_obs", "oil_vol_obs", "water_vol_obs"]
    obs_df.loc[unstarted_history, production_cols] = 0.0
    obs_df.loc[unstarted_history, "wc_obs"] = np.nan

    fits = []
    fit_weights = norne_rolling.fit_convex_blend_weights

    def capture_fit(predictions, actuals, fit_wells, **kwargs):
        dates = kwargs["oof_dates"]
        assert (dates < kwargs["cutoff_date"]).all()
        assert kwargs["step_days"] == 30.4375
        assert "W-INTERM" not in fit_wells.values
        fits.append((kwargs["target"], len(dates)))
        return fit_weights(predictions, actuals, fit_wells, **kwargs)

    monkeypatch.setattr(norne_rolling, "fit_convex_blend_weights", capture_fit)
    options = dict(
        horizons=(1,),
        eval_wells=wells,
        excluded_wells=("EX-1",),
        t_cut=custom_tcut,
        cv_folds=None,
        regime_map=rmap,
        seeds=(42,),
        max_epochs=3,
        mc_n_sims=100,
    )
    res = run_mode2_rolling_benchmark(obs_df, inj_df, **options)
    audit = res["mask_audit_by_h"][1]
    assert audit["val_start_blind"] == "2003-12-01"
    assert audit["blind"]["n_tr_oil_nn_active"] > 0
    assert audit["blind"]["n_va_oil_nn_active"] > 0
    assert set(audit["cv_regime_map"].keys()) == set(wells)
    sb = res["scoreboard_df"]
    expected_obs = float(obs_df.loc[blind, "oil_vol_obs"].sum() / 1000.0)
    assert np.abs(sb["field_cum_oil_obs_ksm3"] - expected_obs).max() <= 1e-3
    stack = res["blind_preds_by_h"][1]["Ensemble (CV-Stack)"]
    unstarted = stack.loc[~stack["has_started"]]
    assert not unstarted.empty
    assert unstarted.filter(regex=r"^oil_P").eq(0.0).to_numpy().all()
    assert unstarted.filter(regex=r"^wc_P").isna().to_numpy().all()

    expected_fits = [(target, n) for n in (0, 12, 24, 36) for target in ("oil", "wc")]
    assert fits == expected_fits
    perturbed_obs = obs_df.copy()
    perturbed_obs.loc[blind, production_cols] *= 3.0
    perturbed_obs.loc[blind, "wc_obs"] = 0.99
    perturbed = run_mode2_rolling_benchmark(perturbed_obs, inj_df, **options)
    assert fits == expected_fits * 2
    actual = perturbed["stack_weights_by_h"][1]
    expected = res["stack_weights_by_h"][1]
    assert actual["candidate_names"] == expected["candidate_names"]
    for target in ("oil", "wc"):
        assert np.allclose(actual[f"{target}_weights"], expected[f"{target}_weights"], atol=1e-10, rtol=0.0)


def test_norne_cli_help_parse_args_and_runtime_warning(tmp_path) -> None:
    """Verify norne_benchmark CLI --help exits cleanly, NORNE_TCUT is str, and corrupt opm_report warns."""
    import subprocess
    import sys

    from volve.norne_benchmark import NORNE_TCUT, OPM_RUNTIME_SEC, _load_opm_runtime_sec, parse_args

    assert isinstance(NORNE_TCUT, str) and NORNE_TCUT == "2005-09-01"

    ns = parse_args(["--norne-dir", str(tmp_path), "--t-cut", "2004-06-01", "--seeds", "1", "2", "--max-epochs", "5"])
    assert ns.norne_dir == str(tmp_path)
    assert ns.t_cut == "2004-06-01"
    assert ns.seeds == [1, 2]
    assert ns.max_epochs == 5

    proc = subprocess.run(
        [sys.executable, "-m", "volve.norne_benchmark", "--help"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"norne_benchmark --help failed: {proc.stderr}"
    assert "--norne-dir" in proc.stdout and "--t-cut" in proc.stdout

    # Malformed opm_report.md emits UserWarning and falls back to OPM_RUNTIME_SEC
    (tmp_path / "opm_report.md").write_text("Case Timings (s): `{'case0_hist_ref': 'not_a_float'}`\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="Failed to parse OPM runtime timings"):
        timings = _load_opm_runtime_sec(tmp_path)
    assert timings == OPM_RUNTIME_SEC


def test_norne_plot_without_opm_and_report_custom_dir_and_tcut(tmp_path) -> None:
    """Verify _plot_mode1_figure works without OPM CSVs and summary_report honors --norne-dir & --t-cut."""
    from pathlib import Path

    from volve.norne_benchmark import (
        _plot_mode1_figure,
        load_norne_panels,
        run_mode1_open_loop_benchmark,
        write_norne_summary_report,
    )

    repo_norne = Path(__file__).resolve().parents[1] / "outputs" / "norne"
    obs, inj = load_norne_panels(norne_dir=repo_norne)
    custom_tcut = "2005-03-01"

    # Mode 1 without opm_dir (no opm_scoreboard.csv / opm_per_well_metrics.csv)
    m1 = run_mode1_open_loop_benchmark(obs, inj, opm_dir=None, t_cut=custom_tcut)
    fig_path = tmp_path / "open_loop_no_opm.png"
    _plot_mode1_figure(obs, m1, None, fig_path, pd.Timestamp(custom_tcut))
    assert fig_path.is_file() and fig_path.stat().st_size > 0

    # Custom opm_report.md inside tmp_path must be read by write_norne_summary_report (not hardcoded outputs/norne)
    (tmp_path / "opm_report.md").write_text(
        "Case Timings (s): `{'case0_hist_ref': 123.45, 'opm_blind_bhp_frozen_inj': 11.11, "
        "'opm_blind_lrat_frozen_inj': 22.22, 'opm_oracle_inj_bhp': 33.33}`\n",
        encoding="utf-8",
    )
    sb2_stub = m1["scoreboard_df"].head(1).copy()
    sb2_stub["horizon_months"] = 1
    for col in (
        "oil_cov_cal_pct",
        "oil_cov_cal_active_pct",
        "wc_cov_cal_pct",
        "oil_winkler_cal",
        "wc_winkler_cal",
        "max_oil_p10_cal",
        "mc_p90_ksm3",
        "mc_p10_ksm3",
        "mc_p50_drift_pct",
        "mc_width_reduction_pct",
        "mc_actual_in_band",
    ):
        sb2_stub[col] = np.nan
    pw_cmp = m1["per_well_df"].copy()
    pw_cmp["mode"] = "mode1_open_loop"
    rep_path = tmp_path / "summary_report.md"
    write_norne_summary_report(m1, {"scoreboard_df": sb2_stub, "cv_df": sb2_stub}, pw_cmp, rep_path, t_cut=custom_tcut)
    rep_txt = rep_path.read_text(encoding="utf-8")
    assert "`123.45s`" in rep_txt and "`11.11–33.33s`" in rep_txt
    assert "`21` blind months `2005-03-01 .. 2006-11-01`" in rep_txt
