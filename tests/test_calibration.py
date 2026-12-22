"""Causality, non-crossing quantile, warmup guard, and cumulative oil accounting tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from volve.calibration import SM3_TO_BBL, apply_causal_cqr_aci, compute_cumulative_oil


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
        pred, horizon_days=h, min_hist=20, max_hist=60, use_aci=True, aci_gamma=0.03, warmup_df=warm, asymmetric=asymmetric
    )
    cal_mut = apply_causal_cqr_aci(
        pred_mut, horizon_days=h, min_hist=20, max_hist=60, use_aci=True, aci_gamma=0.03, warmup_df=warm, asymmetric=asymmetric
    )

    # Strictly before t0 + H, outcome mutations strictly after t0 cannot have resolved yet
    check_mask = cal_orig["target_date"] < (t0 + pd.Timedelta(days=h))
    assert check_mask.sum() > 100
    for col in ("oil_P90_cal", "oil_P10_cal", "wc_P90_cal", "wc_P10_cal"):
        np.testing.assert_array_equal(
            cal_orig.loc[check_mask, col].to_numpy(),
            cal_mut.loc[check_mask, col].to_numpy(),
        )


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

    cal_sym = apply_causal_cqr_aci(df, horizon_days=30, min_hist=15, max_hist=60, use_aci=True, aci_gamma=0.02, asymmetric=False)
    cal_asym = apply_causal_cqr_aci(df, horizon_days=30, min_hist=15, max_hist=60, use_aci=True, aci_gamma=0.02, asymmetric=True)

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
