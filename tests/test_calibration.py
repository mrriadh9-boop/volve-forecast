"""Causality, non-crossing quantile, warmup guard, and cumulative oil accounting tests."""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from volve.calibration import (
    SM3_TO_BBL,
    apply_causal_cqr_aci,
    compute_cumulative_oil,
    evaluate_blind_rolling_portfolio_mc,
    fit_residual_correlation_model,
    simulate_correlated_cumulative_oil,
    validate_portfolio_mc_calibration,
)
from volve.config import CalibrationConfig


def _make_synthetic_preds(start: str, n_days: int, well: str = "15/9-F-11", seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=n_days, freq="D")
    oil_mid = 1000.0 + rng.normal(0.0, 60.0, size=n_days)
    wc_mid = np.clip(0.50 + rng.normal(0.0, 0.03, size=n_days), 0.05, 0.95)
    return pd.DataFrame(
        {
            "well": well,
            "regime": "Continuous",
            "target_date": dates,
            "lag_date": dates - pd.Timedelta(days=30),
            "oil_actual": np.clip(oil_mid + rng.normal(0.0, 120.0, size=n_days), 50.0, None),
            "anchor_oil": oil_mid + 40.0,
            "oil_P90_low": np.clip(oil_mid - 80.0, 1.0, None),
            "oil_P50_mid": oil_mid,
            "oil_P10_high": oil_mid + 80.0,
            "wc_actual": np.clip(wc_mid + rng.normal(0.0, 0.06, size=n_days), 0.0, 1.0),
            "anchor_wc": np.clip(wc_mid - 0.01, 0.0, 1.0),
            "wc_P90_low": np.clip(wc_mid - 0.04, 0.0, 1.0),
            "wc_P50_mid": wc_mid,
            "wc_P10_high": np.clip(wc_mid + 0.04, 0.0, 1.0),
        }
    )


@pytest.mark.parametrize("asymmetric", [False, True])
@pytest.mark.parametrize("use_warmup", [False, True])
def test_cqr_aci_strictly_causal_no_future_peek(asymmetric, use_warmup):
    """Mutating outcomes after t0 must NOT change calibrated bands for any target_date < t0 + H."""
    h = 30
    warm = _make_synthetic_preds("2015-03-01", 80, seed=1) if use_warmup else None
    pred = pd.concat(
        [
            _make_synthetic_preds("2015-06-01", 180, well="15/9-F-11", seed=2),
            _make_synthetic_preds("2015-06-01", 180, well="15/9-F-12", seed=3),
        ],
        ignore_index=True,
    )
    t0 = pd.Timestamp("2015-08-15")
    pred_mut = pred.copy()
    fut = pred_mut["target_date"] > t0
    pred_mut.loc[fut, "oil_actual"] = pred_mut.loc[fut, "oil_actual"] * 10.0 + 5000.0
    pred_mut.loc[fut, "wc_actual"] = 1.0 - pred_mut.loc[fut, "wc_actual"]

    cal_orig = apply_causal_cqr_aci(
        pred,
        horizon_days=h,
        min_hist=20,
        max_hist=60,
        use_aci=True,
        aci_gamma=0.03,
        warmup_df=warm,
        asymmetric=asymmetric,
    )
    cal_mut = apply_causal_cqr_aci(
        pred_mut,
        horizon_days=h,
        min_hist=20,
        max_hist=60,
        use_aci=True,
        aci_gamma=0.03,
        warmup_df=warm,
        asymmetric=asymmetric,
    )

    # Strictly before t0 + H, outcome mutations strictly after t0 cannot have resolved yet
    check_mask = cal_orig["target_date"] < (t0 + pd.Timedelta(days=h))
    assert check_mask.sum() > 100
    for col in ("oil_P90_cal", "oil_P10_cal", "wc_P90_cal", "wc_P10_cal"):
        np.testing.assert_array_equal(
            cal_orig.loc[check_mask, col].to_numpy(),
            cal_mut.loc[check_mask, col].to_numpy(),
        )


def test_cqr_defaults_match_calibration_config():
    """Ensure apply_causal_cqr_aci defaults stay aligned with CalibrationConfig and selected_config.json."""
    sig = inspect.signature(apply_causal_cqr_aci)
    cfg = CalibrationConfig()
    for name in ("alpha", "min_hist", "max_hist", "use_aci", "aci_gamma", "asymmetric"):
        assert sig.parameters[name].default == getattr(cfg, name), (
            f"Default mismatch for {name}: fn={sig.parameters[name].default!r} vs cfg={getattr(cfg, name)!r}"
        )
    assert cfg.min_hist == 15
    assert cfg.max_hist == 90
    assert cfg.aci_gamma == 0.01
    assert cfg.asymmetric is False
    assert cfg.causal_val_warmup is True


def test_cqr_warmup_rejects_overlapping_dates():
    warm = _make_synthetic_preds("2015-05-01", 40, seed=1)  # overlaps 2015-06-01
    pred = _make_synthetic_preds("2015-06-01", 60, seed=2)
    with pytest.raises(ValueError, match="Warmup leakage detected"):
        apply_causal_cqr_aci(pred, horizon_days=30, warmup_df=warm)


@pytest.mark.parametrize("asymmetric", [False, True])
def test_non_crossing_quantiles_adversarial_edges(asymmetric):
    """Verify 0 <= P90 <= P50 <= P10 (and WC <= 1) under inverted, zero-width, and extreme inputs."""
    df = _make_synthetic_preds("2015-06-01", 120, seed=7)
    # Intentionally inject crossed quantiles, zero widths, and extreme bounds
    df.loc[0:10, "oil_P90_low"] = df.loc[0:10, "oil_P10_high"] + 200.0
    df.loc[11:20, "oil_P90_low"] = df.loc[11:20, "oil_P50_mid"]
    df.loc[11:20, "oil_P10_high"] = df.loc[11:20, "oil_P50_mid"]
    df.loc[21:40, "wc_P90_low"] = 0.0
    df.loc[21:40, "wc_P50_mid"] = 0.0
    df.loc[21:40, "wc_P10_high"] = 0.0
    df.loc[41:60, "wc_P90_low"] = 0.99
    df.loc[41:60, "wc_P50_mid"] = 1.0
    df.loc[41:60, "wc_P10_high"] = 1.0
    # Very narrow outcomes triggering negative conformal scores
    df.loc[0:80, "oil_actual"] = df.loc[0:80, "oil_P50_mid"]
    df.loc[0:80, "wc_actual"] = df.loc[0:80, "wc_P50_mid"]

    cal = apply_causal_cqr_aci(
        df, horizon_days=30, min_hist=15, max_hist=60, use_aci=True, aci_gamma=0.05, asymmetric=asymmetric
    )

    assert (cal["oil_P90_cal"] >= 0.0).all()
    assert (cal["oil_P90_cal"] <= cal["oil_P50_mid"]).all()
    assert (cal["oil_P50_mid"] <= cal["oil_P10_cal"]).all()

    assert (cal["wc_P90_cal"] >= 0.0).all()
    assert (cal["wc_P90_cal"] <= cal["wc_P50_mid"]).all()
    assert (cal["wc_P50_mid"] <= cal["wc_P10_cal"]).all()
    assert (cal["wc_P10_cal"] <= 1.0).all()


def test_asymmetric_cqr_isolates_one_sided_miss():
    """Purely downside misses must widen lower P90 without inflating upper P10 like symmetric CQR."""
    df = _make_synthetic_preds("2015-06-01", 120, seed=19)
    df["oil_P90_low"] = 900.0
    df["oil_P50_mid"] = 1000.0
    df["oil_P10_high"] = 1100.0
    # Pure downside misses: actual drops to 550, never exceeds P50
    df["oil_actual"] = 550.0

    cal_sym = apply_causal_cqr_aci(
        df, horizon_days=30, min_hist=15, max_hist=60, use_aci=True, aci_gamma=0.02, asymmetric=False
    )
    cal_asym = apply_causal_cqr_aci(
        df, horizon_days=30, min_hist=15, max_hist=60, use_aci=True, aci_gamma=0.02, asymmetric=True
    )

    tail = slice(70, 120)
    assert cal_asym["oil_P90_cal"].iloc[tail].mean() < 700.0
    assert cal_sym["oil_P10_cal"].iloc[tail].mean() > 1400.0
    assert cal_asym["oil_P10_cal"].iloc[tail].mean() < cal_sym["oil_P10_cal"].iloc[tail].mean()
    assert cal_asym["oil_P10_cal"].iloc[tail].max() <= 1100.0 + 1e-6


def test_cumulative_oil_rollup_and_units():
    df = pd.concat(
        [
            _make_synthetic_preds("2015-06-01", 30, well="15/9-F-11", seed=10),
            _make_synthetic_preds("2015-06-01", 20, well="15/9-F-12", seed=11),
        ],
        ignore_index=True,
    )
    cal = apply_causal_cqr_aci(df, horizon_days=30, min_hist=15, max_hist=60)
    cum = compute_cumulative_oil(cal, sm3_to_bbl=SM3_TO_BBL)
    tot = cum[cum["Well"].str.startswith("FIELD TOTAL")].iloc[0]
    wells = cum[~cum["Well"].str.startswith("FIELD TOTAL")]

    assert int(tot["Test Days"]) == len(cal)
    assert np.isclose(tot["Actual (kSm3)"], wells["Actual (kSm3)"].sum())
    assert np.isclose(tot["Actual (kbbl)"], tot["Actual (kSm3)"] * SM3_TO_BBL)
    assert np.isclose(tot["P50 (kSm3)"], wells["P50 (kSm3)"].sum())
    assert tot["Sum P90_cqr (kSm3)*"] <= tot["P50 (kSm3)"] <= tot["Sum P10_cqr (kSm3)*"]


def _make_multiwell_mc_frames(seed: int = 123):
    rng = np.random.default_rng(seed)
    wells = ["15/9-F-11", "15/9-F-12", "15/9-F-14"]
    oof_parts, te_parts = [], []
    for wi, w in enumerate(wells):
        oof_d = pd.date_range("2014-12-01", "2015-05-31", freq="D")
        n_o = len(oof_d)
        base = 1000.0 - 200.0 * wi
        err = np.zeros(n_o)
        for t in range(1, n_o):
            err[t] = 0.55 * err[t - 1] + rng.normal(0.0, 0.08)
        mid_o = np.full(n_o, base)
        oof_parts.append(
            pd.DataFrame(
                {
                    "well": w,
                    "regime": "Continuous",
                    "target_date": oof_d,
                    "lag_date": oof_d - pd.Timedelta(days=30),
                    "oil_actual": mid_o * np.exp(err),
                    "oil_P90_cal": mid_o * np.exp(-0.22),
                    "oil_P50_mid": mid_o,
                    "oil_P10_cal": mid_o * np.exp(0.22),
                    "wc_actual": 0.4,
                    "wc_P90_cal": 0.35,
                    "wc_P50_mid": 0.4,
                    "wc_P10_cal": 0.45,
                }
            )
        )
        te_d = pd.date_range("2015-06-01", periods=150, freq="D")
        n_t = len(te_d)
        mid_t = np.full(n_t, base * 0.9)
        te_parts.append(
            pd.DataFrame(
                {
                    "well": w,
                    "regime": "Continuous",
                    "target_date": te_d,
                    "lag_date": te_d - pd.Timedelta(days=30),
                    "oil_actual": mid_t * np.exp(rng.normal(0.0, 0.09, size=n_t)),
                    "oil_P90_cal": mid_t * np.exp(-0.22),
                    "oil_P50_mid": mid_t,
                    "oil_P10_cal": mid_t * np.exp(0.22),
                }
            )
        )
    return pd.concat(oof_parts, ignore_index=True), pd.concat(te_parts, ignore_index=True)


@pytest.mark.parametrize("method", ["gaussian_ar1", "gaussian_ar1_bias", "moving_block"])
def test_portfolio_mc_narrower_ordered_and_deterministic(method):
    oof_df, te_df = _make_multiwell_mc_frames()
    s1, b1 = simulate_correlated_cumulative_oil(te_df, oof_df, n_sims=400, seed=42, method=method, block_days=14)
    s2, b2 = simulate_correlated_cumulative_oil(te_df, oof_df, n_sims=400, seed=42, method=method, block_days=14)

    assert (s1["P90_mc (kSm3)"] <= s1["P50_mc (kSm3)"]).all()
    assert (s1["P50_mc (kSm3)"] <= s1["P10_mc (kSm3)"]).all()
    tot = s1.iloc[-1]
    assert tot["MC_Width (kSm3)"] < tot["Naive_Width (kSm3)"]
    assert tot["Width_Reduction (%)"] > 0.0

    np.testing.assert_array_equal(s1["P90_mc (kSm3)"].to_numpy(), s2["P90_mc (kSm3)"].to_numpy())
    np.testing.assert_array_equal(s1["P50_mc (kSm3)"].to_numpy(), s2["P50_mc (kSm3)"].to_numpy())
    np.testing.assert_array_equal(s1["P10_mc (kSm3)"].to_numpy(), s2["P10_mc (kSm3)"].to_numpy())
    np.testing.assert_array_equal(b1["final_portfolio_draws"], b2["final_portfolio_draws"])


@pytest.mark.parametrize("method", ["gaussian_ar1", "gaussian_ar1_bias", "moving_block"])
def test_portfolio_mc_no_lognormal_mean_inflation(method):
    """Ensure Jensen centering keeps P50_mc within 3% of P50_daily_sum even under elevated skewed volatility."""
    rng = np.random.default_rng(77)
    wells = ["15/9-F-11", "15/9-F-12", "15/9-F-1 C"]
    oof_parts, te_parts = [], []
    for wi, w in enumerate(wells):
        oof_d = pd.date_range("2014-09-01", "2015-05-31", freq="D")
        base = 1000.0 - 250.0 * wi
        sig_lo, sig_hi = (0.45, 0.55) if wi == 2 else (0.28, 0.35)
        e = np.zeros(len(oof_d))
        for t in range(1, len(oof_d)):
            e[t] = 0.70 * e[t - 1] + rng.normal(0.0, 0.20)
        oof_parts.append(
            pd.DataFrame(
                {
                    "well": w,
                    "regime": "Cyclic" if wi == 2 else "Continuous",
                    "target_date": oof_d,
                    "lag_date": oof_d - pd.Timedelta(days=30),
                    "oil_actual": np.full(len(oof_d), base) * np.exp(e),
                    "oil_P90_cal": np.full(len(oof_d), base * np.exp(-1.28155 * sig_lo)),
                    "oil_P50_mid": np.full(len(oof_d), base),
                    "oil_P10_cal": np.full(len(oof_d), base * np.exp(1.28155 * sig_hi)),
                }
            )
        )
        te_d = pd.date_range("2015-06-01", periods=360, freq="D")
        te_parts.append(
            pd.DataFrame(
                {
                    "well": w,
                    "regime": "Cyclic" if wi == 2 else "Continuous",
                    "target_date": te_d,
                    "lag_date": te_d - pd.Timedelta(days=30),
                    "oil_actual": np.full(len(te_d), base * 0.95),
                    "oil_P90_cal": np.full(len(te_d), base * np.exp(-1.28155 * sig_lo)),
                    "oil_P50_mid": np.full(len(te_d), base),
                    "oil_P10_cal": np.full(len(te_d), base * np.exp(1.28155 * sig_hi)),
                }
            )
        )
    oof_df = pd.concat(oof_parts, ignore_index=True)
    te_df = pd.concat(te_parts, ignore_index=True)
    sum_df, _ = simulate_correlated_cumulative_oil(te_df, oof_df, n_sims=1500, seed=42, method=method, block_days=14)
    rel_drift = (sum_df["P50_mc (kSm3)"] - sum_df["P50_daily_sum (kSm3)"]).abs() / sum_df["P50_daily_sum (kSm3)"]
    assert (rel_drift < 0.03).all(), f"Lognormal mean inflation detected for {method}: {rel_drift.to_dict()}"


def test_portfolio_mc_zero_post_cutoff_residual_leakage():
    oof_df, te_df = _make_multiwell_mc_frames()

    # Reject overlapping OOF dates
    bad_oof = pd.concat([oof_df, te_df.iloc[:5]], ignore_index=True)
    with pytest.raises(ValueError, match="Post-cutoff residual leakage"):
        simulate_correlated_cumulative_oil(te_df, bad_oof, n_sims=100, seed=42)
    with pytest.raises(ValueError, match="Post-cutoff residual leakage"):
        evaluate_blind_rolling_portfolio_mc(te_df, bad_oof, n_sims=100, seed=42)

    # Mutating post-cutoff actuals must NOT change fitted correlation/gamma model or MC quantiles
    te_mut = te_df.copy()
    te_mut["oil_actual"] = te_mut["oil_actual"] * 10.0 + 5000.0

    cm1 = fit_residual_correlation_model(oof_df, cutoff_date="2015-06-01")
    assert cm1.oof_max_date < "2015-06-01"
    for method in ("gaussian_ar1", "gaussian_ar1_bias"):
        s1, _ = simulate_correlated_cumulative_oil(te_df, oof_df, n_sims=300, seed=42, method=method)
        s2, _ = simulate_correlated_cumulative_oil(te_mut, oof_df, n_sims=300, seed=42, method=method)
        for col in ("P90_mc (kSm3)", "P50_mc (kSm3)", "P10_mc (kSm3)", "Phi_AR1", "Gamma_Bias"):
            np.testing.assert_array_equal(s1[col].to_numpy(), s2[col].to_numpy())

    blind_df = evaluate_blind_rolling_portfolio_mc(
        te_df, oof_df, window_days=(30, 90), step_days=14, n_sims=150, seed=42
    )
    assert len(blind_df) == 6
    assert set(blind_df["Method"].unique()) == {"gaussian_ar1", "gaussian_ar1_bias", "moving_block"}
    assert (blind_df["MC Cov 80 (%)"] >= 40.0).all()
    assert (blind_df["MC Cov 80 (%)"] <= 100.0).all()
    assert (blind_df["Mean P50 Drift (%)"].abs() < 5.0).all()


def test_portfolio_mc_rolling_oof_validation():
    oof_df, _ = _make_multiwell_mc_frames()
    val_df = validate_portfolio_mc_calibration(
        oof_df,
        window_days=(30, 90),
        step_days=14,
        n_sims=150,
        seed=42,
        methods=("gaussian_ar1", "gaussian_ar1_bias", "moving_block"),
        block_days=14,
    )
    assert len(val_df) == 6
    assert set(val_df["Window (days)"].unique()) == {30, 90}
    assert set(val_df["Method"].unique()) == {"gaussian_ar1", "gaussian_ar1_bias", "moving_block"}
    assert (val_df["MC Cov 80 (%)"] >= 40.0).all()
    assert (val_df["MC Cov 80 (%)"] <= 100.0).all()
    assert (val_df["Mean P50 Drift (%)"].abs() < 5.0).all()
    assert (val_df["MC Mean Width (kSm3)"] > 0.0).all()
    assert "Mean P50 Drift (%)" in val_df.columns


@pytest.mark.parametrize("method", ["gaussian_ar1", "gaussian_ar1_bias", "moving_block"])
def test_portfolio_mc_adversarial_wide_band_no_p50_collapse(method):
    """Adversarial 990x wide CQR-exploded bands must not collapse P50_mc via clipped-support mismatch."""
    oof_df, te_df = _make_multiwell_mc_frames(seed=99)
    te_wide = te_df.copy()
    te_wide["oil_P50_mid"] = 1000.0
    te_wide["oil_P90_cal"] = 1.0
    te_wide["oil_P10_cal"] = 990000.0

    sum_df, _ = simulate_correlated_cumulative_oil(te_wide, oof_df, n_sims=1200, seed=42, method=method, block_days=14)
    assert (sum_df["P90_mc (kSm3)"] <= sum_df["P50_mc (kSm3)"]).all()
    assert (sum_df["P50_mc (kSm3)"] <= sum_df["P10_mc (kSm3)"]).all()
    assert (sum_df["P50_Drift (%)"].abs() < 5.0).all(), (
        f"Wide-band P50 collapse detected for {method}: {sum_df[['Well', 'P50_Drift (%)']].to_dict('records')}"
    )


@pytest.mark.parametrize("asymmetric", [False, True])
def test_cqr_aci_max_oil_cap_and_causal_score_mask(asymmetric):
    """Verify physical max_oil_cap and causal oil_score_mask_col exclusion of shut-ins."""
    df = _make_synthetic_preds("2015-06-01", 150, seed=23)
    df["oil_P90_low"] = 900.0
    df["oil_P50_mid"] = 1000.0
    df["oil_P10_high"] = 1100.0
    df["oil_actual"] = 1010.0
    # Inject 50 shut-in rows (0.0) that would explode symmetric log-space CQR if unmasked
    shutin_idx = np.arange(0, 100, 2)
    df.loc[shutin_idx, "oil_actual"] = 0.0
    df["oil_score_valid"] = df["oil_actual"] > 1.0

    max_cap = 3500.0
    cal_masked = apply_causal_cqr_aci(
        df,
        horizon_days=30,
        min_hist=15,
        max_hist=60,
        use_aci=True,
        aci_gamma=0.02,
        asymmetric=asymmetric,
        max_oil_cap=max_cap,
        oil_score_mask_col="oil_score_valid",
    )
    assert (cal_masked["oil_P10_cal"] <= max_cap + 1e-9).all()
    assert (cal_masked["oil_P90_cal"] >= 0.0).all()
    assert (cal_masked["oil_P90_cal"] <= cal_masked["oil_P50_mid"] + 1e-9).all()
    assert (cal_masked["oil_P50_mid"] <= cal_masked["oil_P10_cal"] + 1e-9).all()
    # Shut-in exclusion keeps late bands tightly anchored around ~1000 (no explosion)
    assert float(cal_masked["oil_P10_cal"].iloc[100:].max()) < 1500.0

    # Strict causality: mutating future outcomes & mask values past t0 cannot affect rows < t0 + H
    t0 = pd.Timestamp("2015-08-20")
    df_mut = df.copy()
    fut = df_mut["target_date"] > t0
    df_mut.loc[fut, "oil_actual"] = 50000.0
    df_mut.loc[fut, "oil_score_valid"] = False
    cal_mut = apply_causal_cqr_aci(
        df_mut,
        horizon_days=30,
        min_hist=15,
        max_hist=60,
        use_aci=True,
        aci_gamma=0.02,
        asymmetric=asymmetric,
        max_oil_cap=max_cap,
        oil_score_mask_col="oil_score_valid",
    )
    chk = cal_masked["target_date"] < (t0 + pd.Timedelta(days=30))
    np.testing.assert_array_equal(
        cal_masked.loc[chk, "oil_P90_cal"].to_numpy(), cal_mut.loc[chk, "oil_P90_cal"].to_numpy()
    )
    np.testing.assert_array_equal(
        cal_masked.loc[chk, "oil_P10_cal"].to_numpy(), cal_mut.loc[chk, "oil_P10_cal"].to_numpy()
    )


def test_portfolio_mc_causal_only_no_right_boundary_leakage():
    """validate_portfolio_mc_calibration(causal_only=True) must only fit on target_date < window_start."""
    oof_df, _ = _make_multiwell_mc_frames(seed=77)
    val_causal = validate_portfolio_mc_calibration(
        oof_df,
        window_days=(30,),
        step_days=14,
        n_sims=100,
        seed=42,
        methods=("gaussian_ar1",),
        causal_only=True,
    )
    val_legacy = validate_portfolio_mc_calibration(
        oof_df,
        window_days=(30,),
        step_days=14,
        n_sims=100,
        seed=42,
        methods=("gaussian_ar1",),
        causal_only=False,
    )
    assert len(val_causal) == 1
    assert len(val_legacy) == 1
    # Causal mode skips earliest windows lacking 40 prior rows, so N Windows <= legacy
    assert int(val_causal["N Windows"].iloc[0]) < int(val_legacy["N Windows"].iloc[0])

    # Tiny OOF frame (< 40 prior rows for every window) must return empty DataFrame under causal_only=True
    tiny = oof_df.sort_values("target_date").iloc[:35].copy()
    val_tiny = validate_portfolio_mc_calibration(
        tiny,
        window_days=(7,),
        step_days=7,
        n_sims=50,
        seed=42,
        methods=("gaussian_ar1",),
        causal_only=True,
    )
    assert len(val_tiny) == 0

    # M1: >= 40 prior rows spread across only 25 calendar days (< 30) must be skipped
    all_dates = sorted(oof_df["target_date"].unique())
    df_25_plus_7 = oof_df[oof_df["target_date"].isin(all_dates[:25] + all_dates[25:32])].copy()
    # Prior rows before window_start=all_dates[25]: 25 days * 3 wells = 75 rows (>= 40), only 25 unique dates (< 30)
    val_25 = validate_portfolio_mc_calibration(
        df_25_plus_7,
        window_days=(7,),
        step_days=25,
        n_sims=50,
        seed=42,
        methods=("gaussian_ar1",),
        causal_only=True,
    )
    assert len(val_25) == 0

    # Expanding to 31 prior calendar days (>= 30) allows the window through
    df_31_plus_7 = oof_df[oof_df["target_date"].isin(all_dates[:38])].copy()
    val_31 = validate_portfolio_mc_calibration(
        df_31_plus_7,
        window_days=(7,),
        step_days=31,
        n_sims=50,
        seed=42,
        methods=("gaussian_ar1",),
        causal_only=True,
    )
    assert len(val_31) == 1
    assert int(val_31["N Windows"].iloc[0]) == 1


def _make_coupled_calendar_frames(seed: int = 202):
    rng = np.random.default_rng(seed)
    wells = ["15/9-F-11", "15/9-F-12", "15/9-F-1 C"]
    oof_d = pd.date_range("2014-09-01", "2015-05-31", freq="D")
    te_d = pd.date_range("2015-06-01", periods=150, freq="D")

    # Shared field turnaround windows (>= 3 wells shut in simultaneously)
    oof_ta = np.zeros(len(oof_d), dtype=bool)
    oof_ta[60:67] = True
    oof_ta[180:185] = True

    oof_rate_parts, oof_up_parts, te_parts = [], [], []
    for wi, w in enumerate(wells):
        base = 1000.0 - 250.0 * wi
        reg = "Cyclic" if wi == 2 else "Continuous"
        n_o = len(oof_d)
        u_o = rng.uniform(0.85, 1.0, size=n_o)
        if wi == 2:
            # Cyclic well has periodic shut-ins
            for st in range(10, n_o, 25):
                u_o[st : min(n_o, st + 8)] = 0.0
        else:
            u_o[rng.choice(n_o, size=10, replace=False)] = 0.0
        u_o[oof_ta] = 0.0
        act_o = (u_o >= 0.25).astype(int)
        err_o = np.zeros(n_o)
        for t in range(1, n_o):
            err_o[t] = 0.55 * err_o[t - 1] + rng.normal(0.0, 0.07)
        r_hat_o = np.full(n_o, base)
        oof_rate_parts.append(
            pd.DataFrame(
                {
                    "well": w,
                    "regime": reg,
                    "target_date": oof_d,
                    "lag_date": oof_d - pd.Timedelta(days=30),
                    "oil_actual": r_hat_o * np.exp(err_o),
                    "oil_P90_cal": r_hat_o * np.exp(-0.20),
                    "oil_P50_mid": r_hat_o,
                    "oil_P10_cal": r_hat_o * np.exp(0.20),
                    "oil_P90_low": r_hat_o * np.exp(-0.18),
                    "oil_P10_high": r_hat_o * np.exp(0.18),
                }
            )
        )
        oof_up_parts.append(
            pd.DataFrame(
                {
                    "well": w,
                    "regime": reg,
                    "target_date": oof_d,
                    "uptime_frac": u_o,
                    "is_active_target": act_o,
                    "selected_uptime_hat": np.full(n_o, float(np.clip(u_o.mean(), 0.2, 0.98))),
                    "booked_oil_actual": u_o * r_hat_o * np.exp(err_o),
                    "stage2_oil_24h_hat": r_hat_o,
                    "stage2_oil_P90_cal": r_hat_o * np.exp(-0.20),
                    "stage2_oil_P10_cal": r_hat_o * np.exp(0.20),
                }
            )
        )

        n_t = len(te_d)
        r_hat_t = np.full(n_t, base * 0.95)
        u_hat_t = np.full(n_t, 0.60 if wi == 2 else 0.92)
        u_act_t = np.clip(
            rng.choice([0.0, 0.9, 1.0], size=n_t, p=[0.35, 0.15, 0.50] if wi == 2 else [0.08, 0.12, 0.80]), 0.0, 1.0
        )
        te_parts.append(
            pd.DataFrame(
                {
                    "well": w,
                    "regime": reg,
                    "target_date": te_d,
                    "uptime_frac": u_act_t,
                    "selected_uptime_hat": u_hat_t,
                    "booked_oil_actual": u_act_t * r_hat_t * np.exp(rng.normal(0.0, 0.08, size=n_t)),
                    "stage2_oil_24h_hat": r_hat_t,
                    "stage2_oil_P90_cal": r_hat_t * np.exp(-0.20),
                    "stage2_oil_P10_cal": r_hat_t * np.exp(0.20),
                }
            )
        )
    return (
        pd.concat(oof_rate_parts, ignore_index=True),
        pd.concat(oof_up_parts, ignore_index=True),
        pd.concat(te_parts, ignore_index=True),
    )


@pytest.mark.parametrize("uptime_method", ["markov_turnaround", "moving_block_uptime"])
def test_coupled_calendar_mc_methods_bounds_drift_and_determinism(uptime_method):
    from volve.calibration import simulate_coupled_calendar_oil

    oof_rt, oof_up, te_cal = _make_coupled_calendar_frames()
    s1, b1 = simulate_coupled_calendar_oil(
        te_cal, oof_rt, oof_up, n_sims=600, seed=42, uptime_method=uptime_method, rate_method="gaussian_ar1_bias"
    )
    s2, b2 = simulate_coupled_calendar_oil(
        te_cal, oof_rt, oof_up, n_sims=600, seed=42, uptime_method=uptime_method, rate_method="gaussian_ar1_bias"
    )

    assert 0.0 <= b1["u_sim_min"] <= b1["u_sim_max"] <= 1.0
    assert b1["v_sim_min"] >= 0.0
    assert (s1["MC P90 (kSm3)"] <= s1["MC P50 (kSm3)"]).all()
    assert (s1["MC P50 (kSm3)"] <= s1["MC P10 (kSm3)"]).all()
    assert (s1["P50 Drift (%)"].abs() <= 2.5).all(), (
        f"Excessive P50 drift for {uptime_method}: {s1[['Well', 'P50 Drift (%)']].to_dict('records')}"
    )
    np.testing.assert_array_equal(b1["final_portfolio_draws"], b2["final_portfolio_draws"])
    pd.testing.assert_frame_equal(s1, s2)


def test_coupled_calendar_mc_rejects_leakage_and_validates_causally():
    from volve.calibration import simulate_coupled_calendar_oil, validate_calendar_mc_calibration

    oof_rt, oof_up, te_cal = _make_coupled_calendar_frames()
    # Overlapping uptime OOF dates must raise ValueError
    bad_up = pd.concat([oof_up, te_cal.iloc[:3]], ignore_index=True)
    with pytest.raises(ValueError, match="Post-cutoff uptime leakage"):
        simulate_coupled_calendar_oil(te_cal, oof_rt, bad_up, n_sims=50, seed=42)

    # Overlapping rate OOF dates must raise ValueError
    bad_rt = pd.concat([oof_rt, oof_rt.iloc[:1].assign(target_date=te_cal["target_date"].min())], ignore_index=True)
    with pytest.raises(ValueError, match="Post-cutoff rate residual leakage"):
        simulate_coupled_calendar_oil(te_cal, bad_rt, oof_up, n_sims=50, seed=42)

    val_df, sel_method = validate_calendar_mc_calibration(
        oof_up,
        oof_rate_df=oof_rt,
        window_days=(30, 90),
        step_days=21,
        n_sims=80,
        seed=42,
        uptime_methods=("markov_turnaround", "moving_block_uptime"),
        causal_only=True,
    )
    assert sel_method in {"markov_turnaround", "moving_block_uptime"}
    assert len(val_df) == 4
    assert set(val_df["Uptime Method"].unique()) == {"markov_turnaround", "moving_block_uptime"}


def test_calendar_mc_full_uptime_history_bias_and_method_selector():
    from volve.calibration import (
        fit_uptime_stochastic_model,
        select_calendar_mc_method,
        validate_calendar_mc_calibration,
    )

    oof_rt, oof_up, _ = _make_coupled_calendar_frames()
    # Prepend 200 days of earlier uptime history prior to oof_up.min()
    early_d = pd.date_range(oof_up["target_date"].min() - pd.Timedelta(days=200), periods=200, freq="D")
    rng = np.random.default_rng(7)
    early_parts = []
    for w in sorted(oof_up["well"].unique()):
        u_e = rng.choice([0.0, 0.9, 1.0], size=len(early_d), p=[0.18, 0.12, 0.70])
        early_parts.append(
            pd.DataFrame(
                {
                    "well": w,
                    "regime": "Continuous",
                    "target_date": early_d,
                    "uptime_frac": u_e,
                    "is_active_target": (u_e >= 0.25).astype(int),
                    "selected_uptime_hat": np.full(len(early_d), 0.80),
                    "booked_oil_actual": u_e * 800.0,
                    "stage2_oil_24h_hat": np.full(len(early_d), 800.0),
                }
            )
        )
    full_hist = pd.concat(early_parts + [oof_up], ignore_index=True)

    um = fit_uptime_stochastic_model(full_hist, cutoff_date="2015-06-01", block_days=14)
    assert um.oof_min_date == early_d.min().strftime("%Y-%m-%d")
    assert all(0.0 <= v <= 0.30 for v in um.sigma_u_bias_per_well.values())
    assert um.u_err_panel.shape == (full_hist["target_date"].nunique(), len(um.well_names))
    assert np.isfinite(um.u_err_corr_matrix).all()

    val_df, sel_method = validate_calendar_mc_calibration(
        oof_up,
        oof_rate_df=oof_rt,
        uptime_history_df=full_hist,
        window_days=(30, 90),
        step_days=21,
        n_sims=80,
        seed=42,
        uptime_methods=("markov_turnaround", "moving_block_uptime"),
        causal_only=True,
    )
    assert sel_method in {"markov_turnaround", "moving_block_uptime"}
    assert len(val_df) == 4

    # select_calendar_mc_method must prefer method with mean(|P50 Drift|) <= 2.5% over out-of-drift method
    fake_val = pd.DataFrame(
        [
            {
                "Uptime Method": "markov_turnaround",
                "Window (days)": 30,
                "MC Cov 80 (%)": 80.0,
                "MC Winkler (kSm3)": 80.0,
                "Mean P50 Drift (%)": -4.0,
            },
            {
                "Uptime Method": "markov_turnaround",
                "Window (days)": 90,
                "MC Cov 80 (%)": 80.0,
                "MC Winkler (kSm3)": 100.0,
                "Mean P50 Drift (%)": -2.0,
            },
            {
                "Uptime Method": "moving_block_uptime",
                "Window (days)": 30,
                "MC Cov 80 (%)": 72.0,
                "MC Winkler (kSm3)": 95.0,
                "Mean P50 Drift (%)": -1.5,
            },
            {
                "Uptime Method": "moving_block_uptime",
                "Window (days)": 90,
                "MC Cov 80 (%)": 78.0,
                "MC Winkler (kSm3)": 110.0,
                "Mean P50 Drift (%)": 0.5,
            },
        ]
    )
    assert select_calendar_mc_method(fake_val) == "moving_block_uptime"


@pytest.mark.parametrize("method", ["gaussian_ar1", "gaussian_ar1_bias", "moving_block"])
def test_portfolio_mc_zero_p50_produces_no_phantom_oil(method):
    oof_df, te_df = _make_multiwell_mc_frames(seed=17)
    te_zero = te_df.copy()
    z_mask = te_zero["well"] == "15/9-F-14"
    for col in ("oil_P50_mid", "oil_P90_cal", "oil_P10_cal"):
        te_zero.loc[z_mask, col] = 0.0
    te_zero.loc[z_mask, "oil_actual"] = 0.0

    sum_df, _ = simulate_correlated_cumulative_oil(te_zero, oof_df, n_sims=300, seed=42, method=method, block_days=14)
    z_row = sum_df.loc[sum_df["Well"] == "15/9-F-14"].iloc[0]
    assert z_row["P90_mc (kSm3)"] == 0.0
    assert z_row["P50_mc (kSm3)"] == 0.0
    assert z_row["P10_mc (kSm3)"] == 0.0

    from volve.egg_benchmark import _portfolio_mc_bands

    egg_zero = pd.DataFrame(
        {
            "well": ["P1"] * 5,
            "days": [10.0, 20.0, 30.0, 40.0, 50.0],
            "dt_days": [10.0] * 5,
            "oil_P90": [0.0] * 5,
            "oil_P50": [0.0] * 5,
            "oil_P10": [0.0] * 5,
        }
    )
    res_egg = _portfolio_mc_bands(egg_zero, oof_df=None, n_paths=200, seed=42)
    assert res_egg["mc_cum_oil_p90_ksm3"] == 0.0
    assert res_egg["mc_cum_oil_p50_ksm3"] == 0.0
    assert res_egg["mc_cum_oil_p10_ksm3"] == 0.0


def test_dynamic_oil_log_floor_and_stripper_well_mc():
    from volve.calibration import _dynamic_oil_log_floor, _extract_log_scales
    from volve.egg_benchmark import _portfolio_mc_bands

    assert _dynamic_oil_log_floor(np.array([100.0, 200.0, 500.0])) == 1.0
    assert _dynamic_oil_log_floor(np.array([0.4, 0.4, 0.4])) == pytest.approx(0.04)

    oof_d = pd.date_range("2015-01-01", "2015-05-31", freq="D")
    te_d = pd.date_range("2015-06-01", periods=90, freq="D")
    rng = np.random.default_rng(13)
    oof_strip = pd.DataFrame(
        {
            "well": "STRIP-1",
            "regime": "Continuous",
            "target_date": oof_d,
            "lag_date": oof_d - pd.Timedelta(days=30),
            "oil_actual": np.clip(0.4 + rng.normal(0.0, 0.03, size=len(oof_d)), 0.1, None),
            "oil_P90_low": 0.3,
            "oil_P50_mid": 0.4,
            "oil_P10_high": 0.5,
        }
    )
    te_strip = pd.DataFrame(
        {
            "well": "STRIP-1",
            "regime": "Continuous",
            "target_date": te_d,
            "lag_date": te_d - pd.Timedelta(days=30),
            "oil_actual": 0.4,
            "oil_P90_low": 0.3,
            "oil_P50_mid": 0.4,
            "oil_P10_high": 0.5,
        }
    )
    mid_log, sig_lo, sig_hi = _extract_log_scales(te_strip)
    np.testing.assert_allclose(np.exp(mid_log), 0.4, rtol=1e-6)
    assert np.all(sig_lo > 0.02) and np.all(sig_hi > 0.02)

    sum_df, _ = simulate_correlated_cumulative_oil(te_strip, oof_strip, n_sims=500, seed=42, method="gaussian_ar1")
    row = sum_df.loc[sum_df["Well"] == "STRIP-1"].iloc[0]
    p50_expected = 0.4 * len(te_d) / 1000.0
    assert row["P50_daily_sum (kSm3)"] == pytest.approx(p50_expected, rel=1e-9)
    assert abs(row["P50_mc (kSm3)"] - p50_expected) / p50_expected < 0.05

    egg_strip = pd.DataFrame(
        {
            "well": ["STRIP-1"] * 10,
            "days": np.arange(10, 110, 10, dtype=np.float64),
            "dt_days": [10.0] * 10,
            "oil_P90": [0.3] * 10,
            "oil_P50": [0.4] * 10,
            "oil_P10": [0.5] * 10,
        }
    )
    res_egg = _portfolio_mc_bands(egg_strip, oof_df=None, n_paths=500, seed=42)
    egg_expected = 0.4 * 100.0 / 1000.0
    assert abs(res_egg["mc_cum_oil_p50_ksm3"] - egg_expected) / egg_expected < 0.05


def test_conformal_quantile_filters_non_finite_and_preserves_valid_math():
    from volve.cqr import conformal_quantile

    valid = np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float64)
    dirty = np.array([0.1, np.nan, 0.2, np.inf, 0.3, -np.inf, 0.4, 0.5], dtype=np.float64)

    q_valid = conformal_quantile(valid, 0.20)
    q_dirty = conformal_quantile(dirty, 0.20)
    assert np.isfinite(q_dirty)
    assert q_dirty == pytest.approx(q_valid, rel=0.0, abs=0.0)
    assert conformal_quantile(np.array([np.nan, np.inf, -np.inf]), 0.20) == 0.0


def test_select_calendar_mc_method_guards_nan_scores_as_inf():
    from volve.calendar_mc import select_calendar_mc_method

    # NaN cov placed first alphabetically so unguarded min() would wrongly pick it.
    df_nan_cov = pd.DataFrame(
        [
            {
                "Uptime Method": "markov_turnaround",
                "MC Cov 80 (%)": np.nan,
                "MC Winkler (kSm3)": 50.0,
                "Mean P50 Drift (%)": 0.5,
            },
            {
                "Uptime Method": "moving_block_uptime",
                "MC Cov 80 (%)": 76.0,
                "MC Winkler (kSm3)": 95.0,
                "Mean P50 Drift (%)": 0.5,
            },
        ]
    )
    assert select_calendar_mc_method(df_nan_cov) == "moving_block_uptime"

    # Equal cov, NaN winkler placed first -> finite winkler must win.
    df_nan_winkler = pd.DataFrame(
        [
            {
                "Uptime Method": "markov_turnaround",
                "MC Cov 80 (%)": 78.0,
                "MC Winkler (kSm3)": np.nan,
                "Mean P50 Drift (%)": 0.5,
            },
            {
                "Uptime Method": "moving_block_uptime",
                "MC Cov 80 (%)": 78.0,
                "MC Winkler (kSm3)": 110.0,
                "Mean P50 Drift (%)": 0.5,
            },
        ]
    )
    assert select_calendar_mc_method(df_nan_winkler) == "moving_block_uptime"

    # Mixed-pool S1 regression: unscorable NaN cov/Winkler with 1% drift must NEVER beat
    # a valid finite candidate with 80% coverage and 3% drift.
    df_mixed_pool = pd.DataFrame(
        [
            {
                "Uptime Method": "markov_turnaround",
                "MC Cov 80 (%)": np.nan,
                "MC Winkler (kSm3)": np.nan,
                "Mean P50 Drift (%)": 1.0,
            },
            {
                "Uptime Method": "moving_block_uptime",
                "MC Cov 80 (%)": 80.0,
                "MC Winkler (kSm3)": 95.0,
                "Mean P50 Drift (%)": 3.0,
            },
        ]
    )
    assert select_calendar_mc_method(df_mixed_pool) == "moving_block_uptime"

    # Also guard single-metric NaN (NaN cov or NaN winkler) with low drift against finite candidate with >2.5% drift.
    df_mixed_cov_nan = df_mixed_pool.copy()
    df_mixed_cov_nan.loc[0, "MC Winkler (kSm3)"] = 40.0
    assert select_calendar_mc_method(df_mixed_cov_nan) == "moving_block_uptime"

    df_mixed_wk_nan = df_mixed_pool.copy()
    df_mixed_wk_nan.loc[0, "MC Cov 80 (%)"] = 80.0
    assert select_calendar_mc_method(df_mixed_wk_nan) == "moving_block_uptime"

    # All methods non-finite -> default_method fallback.
    df_all_nan = pd.DataFrame(
        [
            {
                "Uptime Method": "markov_turnaround",
                "MC Cov 80 (%)": np.nan,
                "MC Winkler (kSm3)": np.nan,
                "Mean P50 Drift (%)": np.nan,
            },
            {
                "Uptime Method": "moving_block_uptime",
                "MC Cov 80 (%)": np.nan,
                "MC Winkler (kSm3)": np.nan,
                "Mean P50 Drift (%)": np.nan,
            },
        ]
    )
    assert select_calendar_mc_method(df_all_nan, default_method="moving_block_uptime") == "moving_block_uptime"


def test_validate_calendar_mc_non_causal_excludes_full_window(monkeypatch: pytest.MonkeyPatch):
    from volve import calendar_mc as cmc

    oof_rt, oof_up, _ = _make_coupled_calendar_frames(seed=303)
    observed_fit_ranges: list[tuple[pd.Timestamp, pd.Timestamp, set[pd.Timestamp], set[pd.Timestamp]]] = []

    orig_fit_up = cmc.fit_uptime_stochastic_model
    orig_fit_rt = cmc.fit_residual_correlation_model
    orig_sim = cmc.simulate_coupled_calendar_oil

    last_fit_up_dates: set[pd.Timestamp] = set()
    last_fit_rt_dates: set[pd.Timestamp] = set()

    def _spy_fit_up(df: pd.DataFrame, *args: object, **kwargs: object):
        nonlocal last_fit_up_dates
        last_fit_up_dates = set(pd.to_datetime(df["target_date"]))
        return orig_fit_up(df, *args, **kwargs)  # type: ignore[arg-type]

    def _spy_fit_rt(df: pd.DataFrame, *args: object, **kwargs: object):
        nonlocal last_fit_rt_dates
        last_fit_rt_dates = set(pd.to_datetime(df["target_date"]))
        return orig_fit_rt(df, *args, **kwargs)  # type: ignore[arg-type]

    def _spy_sim(win_df: pd.DataFrame, *args: object, **kwargs: object):
        wd = pd.to_datetime(win_df["target_date"])
        observed_fit_ranges.append((wd.min(), wd.max(), set(last_fit_up_dates), set(last_fit_rt_dates)))
        return orig_sim(win_df, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(cmc, "fit_uptime_stochastic_model", _spy_fit_up)
    monkeypatch.setattr(cmc, "fit_residual_correlation_model", _spy_fit_rt)
    monkeypatch.setattr(cmc, "simulate_coupled_calendar_oil", _spy_sim)

    val_df, _ = cmc.validate_calendar_mc_calibration(
        oof_up,
        oof_rate_df=oof_rt,
        window_days=(30,),
        step_days=45,
        n_sims=40,
        seed=42,
        uptime_methods=("moving_block_uptime",),
        causal_only=False,
    )
    assert len(val_df) == 1
    assert int(val_df["N Windows"].iloc[0]) >= 2
    assert len(observed_fit_ranges) >= 2
    for st, en, up_dates, rt_dates in observed_fit_ranges:
        win_dates = set(pd.date_range(st, en, freq="D"))
        assert win_dates.isdisjoint(up_dates), f"Non-causal uptime fit leaked dates inside [{st}, {en}]"
        assert win_dates.isdisjoint(rt_dates), f"Non-causal rate fit leaked dates inside [{st}, {en}]"

    # Short-history regression: 40-day single-well history with window_days=(15,) leaves only 25 rows (< 40).
    # Non-causal mode must skip every window instead of restoring [st, en].
    first_well = str(sorted(oof_up["well"].unique())[0])
    short_dates = sorted(pd.to_datetime(oof_up["target_date"]).unique())[:40]
    short_up = oof_up.loc[(oof_up["well"] == first_well) & (oof_up["target_date"].isin(short_dates))].copy()
    short_rt = oof_rt.loc[(oof_rt["well"] == first_well) & (oof_rt["target_date"].isin(short_dates))].copy()
    assert len(short_up) == 40 and len(short_rt) == 40

    observed_fit_ranges.clear()
    short_fit_calls = 0

    def _forbid_fit(*_args: object, **_kwargs: object) -> None:
        nonlocal short_fit_calls
        short_fit_calls += 1
        raise AssertionError("Short-history non-causal window must be skipped, not fit on restored held-out data.")

    monkeypatch.setattr(cmc, "fit_uptime_stochastic_model", _forbid_fit)
    monkeypatch.setattr(cmc, "fit_residual_correlation_model", _forbid_fit)

    short_val_df, short_sel = cmc.validate_calendar_mc_calibration(
        short_up,
        oof_rate_df=short_rt,
        window_days=(15,),
        step_days=1,
        n_sims=20,
        seed=42,
        uptime_methods=("moving_block_uptime",),
        causal_only=False,
    )
    assert short_fit_calls == 0
    assert observed_fit_ranges == []
    assert short_val_df.empty
    assert short_sel == "moving_block_uptime"
