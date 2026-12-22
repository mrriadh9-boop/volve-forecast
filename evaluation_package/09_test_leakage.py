"""Zero-leakage causality, future-perturbation invariance, and pre-cutoff fitting tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volve.data import build_field_water_injection, load_raw_volve, prepare_producer_daily
from volve.features import PreCutoffScaler, build_horizon_dataset

RAW_EXCEL = Path(__file__).resolve().parents[1] / "data" / "raw" / "Volve production data.xlsx"


@pytest.fixture(scope="module")
def volve_data():
    if not RAW_EXCEL.exists():
        pytest.skip("Raw Volve Excel file not available.")
    raw = load_raw_volve(RAW_EXCEL)
    wi = build_field_water_injection(raw)
    prod = prepare_producer_daily(raw, excluded_producers=("15/9-F-5",))
    return raw, wi, prod


@pytest.mark.parametrize("horizon_days", [7, 30, 90])
@pytest.mark.parametrize("feature_set", ["v1_baseline", "v2_physics"])
def test_window_end_and_lag_gap_strictly_causal(volve_data, horizon_days, feature_set):
    _, wi, prod = volve_data
    ds = build_horizon_dataset(prod, wi, horizon_days=horizon_days, feature_set=feature_set)
    meta = ds.meta
    assert (meta["win_end_date"] == meta["target_date"] - pd.Timedelta(days=horizon_days)).all()
    lag_gaps = (meta["target_date"] - meta["lag_date"]).dt.days
    assert lag_gaps.between(horizon_days, horizon_days + 10).all()
    assert len(meta) > 0


@pytest.mark.parametrize("horizon_days", [7, 30, 90])
def test_excluded_producer_f5_kept_in_wi_excluded_from_producers(volve_data, horizon_days):
    raw, wi, prod = volve_data
    # 15/9-F-5 injection must be present in raw & contribute to field WI
    f5_inj = raw[(raw["NPD_WELL_BORE_NAME"] == "15/9-F-5") & (raw["FLOW_KIND"] == "injection")]
    assert (f5_inj["BORE_WI_VOL"].fillna(0) > 0).sum() > 100
    assert wi["cum_wi_mm3"].iloc[-1] > 0.0

    # 15/9-F-5 must never appear in producer dataset or built horizon datasets
    assert "15/9-F-5" not in prod["NPD_WELL_BORE_NAME"].unique()
    ds = build_horizon_dataset(prod, wi, horizon_days=horizon_days, feature_set="v1_baseline")
    assert "15/9-F-5" not in ds.meta["well"].unique()


@pytest.mark.parametrize("feature_set", ["v1_baseline", "v2_physics"])
def test_future_perturbation_invariance(volve_data, feature_set):
    """Mutating ALL data strictly after t0 must NOT change any feature with win_end_date <= t0."""
    raw, _, _ = volve_data
    t0 = pd.Timestamp("2015-05-01")
    rng = np.random.default_rng(123)

    wi_orig = build_field_water_injection(raw)
    prod_orig = prepare_producer_daily(raw, excluded_producers=("15/9-F-5",))
    ds_orig = build_horizon_dataset(prod_orig, wi_orig, horizon_days=30, feature_set=feature_set)

    # Perturb all rows strictly after t0 with extreme values
    raw_mut = raw.copy()
    fut = raw_mut["DATEPRD"] > t0
    for col in ("BORE_OIL_VOL", "BORE_WAT_VOL", "BORE_WI_VOL", "AVG_DOWNHOLE_PRESSURE", "AVG_WHP_P", "AVG_WHT_P", "AVG_CHOKE_SIZE_P"):
        if col in raw_mut.columns:
            raw_mut.loc[fut, col] = raw_mut.loc[fut, col].fillna(0.0) + rng.uniform(500.0, 5000.0, size=int(fut.sum()))

    wi_mut = build_field_water_injection(raw_mut)
    prod_mut = prepare_producer_daily(raw_mut, excluded_producers=("15/9-F-5",))
    ds_mut = build_horizon_dataset(prod_mut, wi_mut, horizon_days=30, feature_set=feature_set)

    # Compare rows whose entire feature window ends on or before t0
    m_orig = ds_orig.meta["win_end_date"] <= t0
    m_mut = ds_mut.meta["win_end_date"] <= t0

    keys_orig = ds_orig.meta.loc[m_orig, ["well", "target_date", "win_end_date", "lag_date"]].reset_index(drop=True)
    keys_mut = ds_mut.meta.loc[m_mut, ["well", "target_date", "win_end_date", "lag_date"]].reset_index(drop=True)

    # Target active flag could change on post-t0 target_dates, so align on exact shared (well, target_date)
    idx_orig = pd.MultiIndex.from_frame(ds_orig.meta.loc[m_orig, ["well", "target_date"]])
    idx_mut = pd.MultiIndex.from_frame(ds_mut.meta.loc[m_mut, ["well", "target_date"]])
    shared = idx_orig.intersection(idx_mut)
    assert len(shared) > 500

    pos_orig = np.where(m_orig)[0][idx_orig.get_indexer(shared)]
    pos_mut = np.where(m_mut)[0][idx_mut.get_indexer(shared)]

    np.testing.assert_array_equal(
        np.nan_to_num(ds_orig.X_seq_raw[pos_orig], nan=-999999.0),
        np.nan_to_num(ds_mut.X_seq_raw[pos_mut], nan=-999999.0),
    )
    np.testing.assert_array_equal(
        np.nan_to_num(ds_orig.static_raw[pos_orig], nan=-999999.0),
        np.nan_to_num(ds_mut.static_raw[pos_mut], nan=-999999.0),
    )
    np.testing.assert_array_equal(
        np.nan_to_num(ds_orig.X_tab.iloc[pos_orig].to_numpy(dtype=np.float64), nan=-999999.0),
        np.nan_to_num(ds_mut.X_tab.iloc[pos_mut].to_numpy(dtype=np.float64), nan=-999999.0),
    )
    np.testing.assert_array_equal(
        ds_orig.meta.iloc[pos_orig]["anchor_oil"].to_numpy(),
        ds_mut.meta.iloc[pos_mut]["anchor_oil"].to_numpy(),
    )
    np.testing.assert_array_equal(
        ds_orig.meta.iloc[pos_orig]["anchor_wc"].to_numpy(),
        ds_mut.meta.iloc[pos_mut]["anchor_wc"].to_numpy(),
    )


def test_pre_cutoff_scaler_and_regime_zero_test_leakage(volve_data):
    """Mutating post-cutoff (>= 2015-06-01) data must leave scaler & regimes bit-for-bit identical."""
    _, wi, prod = volve_data
    ds = build_horizon_dataset(prod, wi, horizon_days=30, feature_set="v2_physics")
    td = ds.meta["target_date"]
    tr_mask = (td < pd.Timestamp("2015-03-01")).to_numpy()
    reg_mask = (td < pd.Timestamp("2015-06-01")).to_numpy()
    te_mask = (td >= pd.Timestamp("2015-06-01")).to_numpy()

    sc1 = PreCutoffScaler().fit(ds, fit_mask=tr_mask, regime_mask=reg_mask, cutoff_date="2015-06-01")

    # Mutate all post-cutoff samples violently
    ds_mut_x = ds.X_seq_raw.copy()
    ds_mut_x[te_mask] = 1e6
    ds_mut_s = ds.static_raw.copy()
    ds_mut_s[te_mask] = -1e6
    ds_mut_meta = ds.meta.copy()
    ds_mut_meta.loc[te_mask, "shut_in_30d_lag"] = 1.0
    ds_mut = type(ds)(
        X_seq_raw=ds_mut_x,
        static_raw=ds_mut_s,
        X_tab=ds.X_tab.copy(),
        meta=ds_mut_meta,
        seq_feature_names=ds.seq_feature_names,
        binary_seq_indices=ds.binary_seq_indices,
        static_feature_names=ds.static_feature_names,
        scale_static_indices=ds.scale_static_indices,
        horizon_days=ds.horizon_days,
        feature_set=ds.feature_set,
        well_names=ds.well_names,
    )
    sc2 = PreCutoffScaler().fit(ds_mut, fit_mask=tr_mask, regime_mask=reg_mask, cutoff_date="2015-06-01")

    np.testing.assert_array_equal(sc1.seq_mean, sc2.seq_mean)
    np.testing.assert_array_equal(sc1.seq_std, sc2.seq_std)
    np.testing.assert_array_equal(sc1.static_mean, sc2.static_mean)
    np.testing.assert_array_equal(sc1.static_std, sc2.static_std)
    assert sc1.well_weight_map == sc2.well_weight_map
    assert sc1.well_regime == sc2.well_regime


def test_exact_baseline_blind_test_count(volve_data):
    """Ensure H=30 produces the exact 1,724 blind-test well-days (>= 2015-06-01)."""
    _, wi, prod = volve_data
    ds = build_horizon_dataset(prod, wi, horizon_days=30, feature_set="v1_baseline")
    n_test = int((ds.meta["target_date"] >= pd.Timestamp("2015-06-01")).sum())
    assert n_test == 1724, f"Expected 1724 blind test well-days, got {n_test}"
