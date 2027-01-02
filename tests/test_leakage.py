"""Zero-leakage causality, future-perturbation invariance, and pre-cutoff fitting tests.

Core leakage tests run deterministically in CI using an in-memory synthetic Volve fixture
(no external Excel required). Real-data exact-count checks remain gated on RAW_EXCEL and
can be skipped with VOLVE_SKIP_REAL_DATA=1 to simulate CI locally.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volve.data import (
    audit_gauge_health,
    build_field_water_injection,
    load_raw_volve,
    prepare_producer_daily,
)
from volve.features import PreCutoffScaler, build_horizon_dataset
from volve.models import fit_convex_blend_weights

RAW_EXCEL = Path(__file__).resolve().parents[1] / "data" / "raw" / "Volve production data.xlsx"


@pytest.mark.parametrize("leak_date", ["2015-06-01", "2015-06-02", None])
def test_convex_stacking_rejects_unresolved_or_undated_oof_rows(leak_date):
    with pytest.raises(ValueError, match="strictly before cutoff_date"):
        fit_convex_blend_weights(
            [np.array([100.0, np.nan])],
            np.array([100.0, 110.0]),
            ["a", "a"],
            oof_dates=["2015-05-31", leak_date],
            cutoff_date="2015-06-01",
        )


def _make_synthetic_volve_raw(seed: int = 42) -> pd.DataFrame:
    """Create a deterministic synthetic Volve DataFrame with 3 mock producers + 15/9-F-5.

    Includes:
      - SYN-F-11: healthy continuous producer (~96% active, intact PDG)
      - SYN-F-12: continuous producer with permanent mid-history PDG failure (day 400+)
      - SYN-F-1 C: cyclic producer (~35% pre-cutoff shut-in blocks, escalating post-cutoff)
      - 15/9-F-5: water injector converted to producer strictly post-cutoff (2016-04-11)
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2013-01-01", "2016-06-30", freq="D")
    n = len(dates)
    t = np.arange(n, dtype=np.float64)
    cutoff = pd.Timestamp("2015-06-01")
    rows = []

    def _add_producer(name: str, q0: float, decline: float, wc0: float, pdg_fail_day: int | None, cyclic: bool) -> None:
        is_act = np.ones(n, dtype=bool)
        if cyclic:
            is_act[:] = True
            k = 10
            while k < n:
                is_post = dates[k] >= cutoff
                blk = int(rng.integers(7, 15)) if is_post else int(rng.integers(7, 13))
                run = int(rng.integers(7, 12)) if is_post else int(rng.integers(14, 21))
                is_act[k : min(n, k + blk)] = False
                k += blk + run
        else:
            # ~4% random short shut-ins
            off_idx = rng.choice(n, size=max(1, int(0.04 * n)), replace=False)
            is_act[off_idx] = False

        oil = q0 * np.exp(-decline * t) + rng.normal(0.0, q0 * 0.03, size=n)
        oil = np.clip(oil, 50.0, None)
        wc = np.clip(wc0 + 0.00025 * t + rng.normal(0.0, 0.015, size=n), 0.02, 0.95)
        liq = oil / (1.0 - wc)
        wat = liq - oil
        pdg = 280.0 - 0.03 * t + rng.normal(0.0, 1.5, size=n)
        if pdg_fail_day is not None:
            pdg[pdg_fail_day:] = 0.0

        on_hrs = np.where(is_act, rng.uniform(20.0, 24.0, size=n), 0.0)
        vol_scale = on_hrs / 24.0
        rows.append(
            pd.DataFrame(
                {
                    "DATEPRD": dates,
                    "NPD_WELL_BORE_NAME": name,
                    "FLOW_KIND": "production",
                    "ON_STREAM_HRS": on_hrs,
                    "AVG_DOWNHOLE_PRESSURE": np.where(is_act, pdg, 0.0),
                    "AVG_DOWNHOLE_TEMPERATURE": np.where(is_act, 102.0 + rng.normal(0.0, 0.5, size=n), 0.0),
                    "AVG_DP_TUBING": np.where(is_act, 150.0 + rng.normal(0.0, 2.0, size=n), 0.0),
                    "AVG_ANNULUS_PRESS": np.where(is_act, 10.0 + rng.normal(0.0, 0.5, size=n), 0.0),
                    "AVG_CHOKE_SIZE_P": np.where(is_act, 55.0 + rng.normal(0.0, 3.0, size=n), 0.0),
                    "AVG_WHP_P": np.where(is_act, 45.0 + rng.normal(0.0, 1.5, size=n), 0.0),
                    "AVG_WHT_P": np.where(is_act, 72.0 + rng.normal(0.0, 1.0, size=n), 0.0),
                    "DP_CHOKE_SIZE": np.where(is_act, 18.0 + rng.normal(0.0, 1.0, size=n), 0.0),
                    "BORE_OIL_VOL": np.where(is_act, oil * vol_scale, 0.0),
                    "BORE_GAS_VOL": np.where(is_act, oil * 150.0 * vol_scale, 0.0),
                    "BORE_WAT_VOL": np.where(is_act, wat * vol_scale, 0.0),
                    "BORE_WI_VOL": 0.0,
                }
            )
        )

    _add_producer("SYN-F-11", q0=1500.0, decline=0.0007, wc0=0.20, pdg_fail_day=None, cyclic=False)
    _add_producer("SYN-F-12", q0=1100.0, decline=0.0005, wc0=0.45, pdg_fail_day=400, cyclic=False)
    _add_producer("SYN-F-1 C", q0=650.0, decline=0.0008, wc0=0.35, pdg_fail_day=None, cyclic=True)

    # 15/9-F-5: injector until 2016-04-10, converts to producer strictly post-cutoff
    conv_date = pd.Timestamp("2016-04-11")
    inj_mask = dates < conv_date
    prod_mask = ~inj_mask
    rows.append(
        pd.DataFrame(
            {
                "DATEPRD": dates[inj_mask],
                "NPD_WELL_BORE_NAME": "15/9-F-5",
                "FLOW_KIND": "injection",
                "ON_STREAM_HRS": 24.0,
                "AVG_DOWNHOLE_PRESSURE": 0.0,
                "AVG_DOWNHOLE_TEMPERATURE": 0.0,
                "AVG_DP_TUBING": 0.0,
                "AVG_ANNULUS_PRESS": 0.0,
                "AVG_CHOKE_SIZE_P": 0.0,
                "AVG_WHP_P": 0.0,
                "AVG_WHT_P": 0.0,
                "DP_CHOKE_SIZE": 0.0,
                "BORE_OIL_VOL": 0.0,
                "BORE_GAS_VOL": 0.0,
                "BORE_WAT_VOL": 0.0,
                "BORE_WI_VOL": 3000.0 + rng.normal(0.0, 200.0, size=int(inj_mask.sum())),
            }
        )
    )
    n_p = int(prod_mask.sum())
    rows.append(
        pd.DataFrame(
            {
                "DATEPRD": dates[prod_mask],
                "NPD_WELL_BORE_NAME": "15/9-F-5",
                "FLOW_KIND": "production",
                "ON_STREAM_HRS": 22.0,
                "AVG_DOWNHOLE_PRESSURE": 0.0,
                "AVG_DOWNHOLE_TEMPERATURE": 95.0,
                "AVG_DP_TUBING": 120.0,
                "AVG_ANNULUS_PRESS": 8.0,
                "AVG_CHOKE_SIZE_P": 40.0,
                "AVG_WHP_P": 38.0,
                "AVG_WHT_P": 65.0,
                "DP_CHOKE_SIZE": 12.0,
                "BORE_OIL_VOL": 350.0 + rng.normal(0.0, 20.0, size=n_p),
                "BORE_GAS_VOL": 50000.0,
                "BORE_WAT_VOL": 120.0,
                "BORE_WI_VOL": 0.0,
            }
        )
    )
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module")
def synthetic_volve_data():
    raw = _make_synthetic_volve_raw(seed=42)
    wi = build_field_water_injection(raw)
    prod = prepare_producer_daily(raw, excluded_producers=("15/9-F-5",))
    return raw, wi, prod


@pytest.fixture(scope="module")
def real_volve_data():
    if os.environ.get("VOLVE_SKIP_REAL_DATA") == "1" or not RAW_EXCEL.exists():
        pytest.skip("Raw Volve Excel file not available (or VOLVE_SKIP_REAL_DATA=1).")
    raw = load_raw_volve(RAW_EXCEL)
    wi = build_field_water_injection(raw)
    prod = prepare_producer_daily(raw, excluded_producers=("15/9-F-5",))
    return raw, wi, prod


def _assert_future_perturbation_invariant(raw: pd.DataFrame, feature_set: str, t0_str: str) -> None:
    t0 = pd.Timestamp(t0_str)
    rng = np.random.default_rng(123)

    wi_orig = build_field_water_injection(raw)
    prod_orig = prepare_producer_daily(raw, excluded_producers=("15/9-F-5",))
    ds_orig = build_horizon_dataset(prod_orig, wi_orig, horizon_days=30, feature_set=feature_set)

    raw_mut = raw.copy()
    fut = raw_mut["DATEPRD"] > t0
    for col in (
        "BORE_OIL_VOL",
        "BORE_WAT_VOL",
        "BORE_WI_VOL",
        "AVG_DOWNHOLE_PRESSURE",
        "AVG_WHP_P",
        "AVG_WHT_P",
        "AVG_CHOKE_SIZE_P",
    ):
        if col in raw_mut.columns:
            raw_mut.loc[fut, col] = raw_mut.loc[fut, col].fillna(0.0) + rng.uniform(500.0, 5000.0, size=int(fut.sum()))

    wi_mut = build_field_water_injection(raw_mut)
    prod_mut = prepare_producer_daily(raw_mut, excluded_producers=("15/9-F-5",))
    ds_mut = build_horizon_dataset(prod_mut, wi_mut, horizon_days=30, feature_set=feature_set)

    m_orig = ds_orig.meta["win_end_date"] <= t0
    m_mut = ds_mut.meta["win_end_date"] <= t0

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


@pytest.mark.parametrize("horizon_days", [7, 30, 90])
@pytest.mark.parametrize("feature_set", ["v1_baseline", "v2_physics"])
def test_window_end_and_lag_gap_strictly_causal(synthetic_volve_data, horizon_days, feature_set):
    _, wi, prod = synthetic_volve_data
    ds = build_horizon_dataset(prod, wi, horizon_days=horizon_days, feature_set=feature_set)
    meta = ds.meta
    assert (meta["win_end_date"] == meta["target_date"] - pd.Timedelta(days=horizon_days)).all()
    lag_gaps = (meta["target_date"] - meta["lag_date"]).dt.days
    assert lag_gaps.between(horizon_days, horizon_days + 10).all()
    assert len(meta) > 0


@pytest.mark.parametrize("horizon_days", [7, 30, 90])
def test_excluded_producer_f5_kept_in_wi_excluded_from_producers(synthetic_volve_data, horizon_days):
    raw, wi, prod = synthetic_volve_data
    f5_inj = raw[(raw["NPD_WELL_BORE_NAME"] == "15/9-F-5") & (raw["FLOW_KIND"] == "injection")]
    assert (f5_inj["BORE_WI_VOL"].fillna(0) > 0).sum() > 100
    assert wi["cum_wi_mm3"].iloc[-1] > 0.0

    assert "15/9-F-5" not in prod["NPD_WELL_BORE_NAME"].unique()
    ds = build_horizon_dataset(prod, wi, horizon_days=horizon_days, feature_set="v1_baseline")
    assert "15/9-F-5" not in ds.meta["well"].unique()


@pytest.mark.parametrize("feature_set", ["v1_baseline", "v2_physics"])
def test_future_perturbation_invariance(synthetic_volve_data, feature_set):
    """Mutating ALL data strictly after t0 must NOT change any feature with win_end_date <= t0."""
    raw, _, _ = synthetic_volve_data
    _assert_future_perturbation_invariant(raw, feature_set=feature_set, t0_str="2015-05-01")


def test_v3_crm_physics_zero_post_cutoff_target_and_future_injection_leakage(synthetic_volve_data):
    """v3_crm_physics must fit strictly < cutoff and never leak post-cutoff targets or future injection."""
    from volve.features import V3_CRM_SEQ_NAMES, V3_CRM_STATIC_NAMES, V3_CRM_TAB_COLS
    from volve.physics import build_per_injector_daily

    raw, wi_orig, prod_orig = synthetic_volve_data
    inj_orig = build_per_injector_daily(raw)
    cutoff_str = "2015-06-01"
    cutoff = pd.Timestamp(cutoff_str)
    horizon_days = 30

    # Guard: refusing full-series leakage when neither pre-fitted models nor physics_fit_cutoff is supplied
    with pytest.raises(ValueError, match="physics_fit_cutoff"):
        build_horizon_dataset(
            prod_orig,
            wi_orig,
            horizon_days=horizon_days,
            feature_set="v3_crm_physics",
            inj_df=inj_orig,
        )

    ds_orig = build_horizon_dataset(
        prod_orig,
        wi_orig,
        horizon_days=horizon_days,
        feature_set="v3_crm_physics",
        inj_df=inj_orig,
        physics_fit_cutoff=cutoff_str,
    )
    assert set(V3_CRM_SEQ_NAMES).issubset(ds_orig.seq_feature_names)
    assert set(V3_CRM_STATIC_NAMES).issubset(ds_orig.static_feature_names)
    assert set(V3_CRM_TAB_COLS).issubset(ds_orig.X_tab.columns)
    assert "koval_wc_pred" in ds_orig.meta.columns
    assert "15/9-F-5" not in ds_orig.meta["well"].unique()
    assert (ds_orig.meta["win_end_date"] == ds_orig.meta["target_date"] - pd.Timedelta(days=horizon_days)).all()
    assert (
        (ds_orig.meta["target_date"] - ds_orig.meta["lag_date"]).dt.days.between(horizon_days, horizon_days + 10).all()
    )

    # 1. Perturb ALL post-cutoff producer targets, sensors, and water injection (>= cutoff)
    rng = np.random.default_rng(321)
    raw_mut = raw.copy()
    post = raw_mut["DATEPRD"] >= cutoff
    for col in (
        "BORE_OIL_VOL",
        "BORE_WAT_VOL",
        "BORE_WI_VOL",
        "AVG_DOWNHOLE_PRESSURE",
        "AVG_WHP_P",
        "AVG_WHT_P",
        "AVG_CHOKE_SIZE_P",
    ):
        if col in raw_mut.columns:
            raw_mut.loc[post, col] = raw_mut.loc[post, col].fillna(0.0) + rng.uniform(
                1000.0, 9000.0, size=int(post.sum())
            )

    wi_mut = build_field_water_injection(raw_mut)
    inj_mut = build_per_injector_daily(raw_mut)
    prod_mut = prepare_producer_daily(raw_mut, excluded_producers=("15/9-F-5",))
    ds_mut = build_horizon_dataset(
        prod_mut,
        wi_mut,
        horizon_days=horizon_days,
        feature_set="v3_crm_physics",
        inj_df=inj_mut,
        physics_fit_cutoff=cutoff_str,
    )

    # All samples with win_end_date < cutoff (including rows whose target_date >= cutoff)
    # must have bit-for-bit identical features, anchors, and Koval predictions.
    m_orig = ds_orig.meta["win_end_date"] < cutoff
    m_mut = ds_mut.meta["win_end_date"] < cutoff
    idx_orig = pd.MultiIndex.from_frame(ds_orig.meta.loc[m_orig, ["well", "target_date"]])
    idx_mut = pd.MultiIndex.from_frame(ds_mut.meta.loc[m_mut, ["well", "target_date"]])
    shared = idx_orig.intersection(idx_mut)
    assert len(shared) > 500

    pos_orig = np.where(m_orig)[0][idx_orig.get_indexer(shared)]
    pos_mut = np.where(m_mut)[0][idx_mut.get_indexer(shared)]

    # Verify the invariance check genuinely covers rows whose post-cutoff targets were mutated
    post_target_mask = (ds_orig.meta.iloc[pos_orig]["target_date"] >= cutoff).to_numpy()
    assert post_target_mask.any()
    assert not np.allclose(
        ds_orig.meta.iloc[pos_orig[post_target_mask]]["oil_actual"].to_numpy(),
        ds_mut.meta.iloc[pos_mut[post_target_mask]]["oil_actual"].to_numpy(),
    )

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
    for meta_col in ("anchor_oil", "anchor_wc", "koval_wc_pred"):
        np.testing.assert_array_equal(
            ds_orig.meta.iloc[pos_orig][meta_col].to_numpy(),
            ds_mut.meta.iloc[pos_mut][meta_col].to_numpy(),
        )

    # PreCutoffScaler fitted strictly < cutoff on v3_crm_physics must also be invariant to post-cutoff mutation
    tr_orig = (ds_orig.meta["target_date"] < pd.Timestamp("2015-03-01")).to_numpy()
    reg_orig = (ds_orig.meta["target_date"] < cutoff).to_numpy()
    tr_mut = (ds_mut.meta["target_date"] < pd.Timestamp("2015-03-01")).to_numpy()
    reg_mut = (ds_mut.meta["target_date"] < cutoff).to_numpy()
    sc1 = PreCutoffScaler().fit(ds_orig, fit_mask=tr_orig, regime_mask=reg_orig, cutoff_date=cutoff_str)
    sc2 = PreCutoffScaler().fit(ds_mut, fit_mask=tr_mut, regime_mask=reg_mut, cutoff_date=cutoff_str)
    np.testing.assert_array_equal(sc1.seq_mean, sc2.seq_mean)
    np.testing.assert_array_equal(sc1.seq_std, sc2.seq_std)
    np.testing.assert_array_equal(sc1.static_mean, sc2.static_mean)
    np.testing.assert_array_equal(sc1.static_std, sc2.static_std)
    assert sc1.well_regime == sc2.well_regime

    # 2. Pure future-injection perturbation strictly >= t0 (during [win_end_date + 1, target_date])
    t0_str = "2015-05-01"
    t0 = pd.Timestamp(t0_str)
    raw_inj_mut = raw.copy()
    fut_inj = (raw_inj_mut["DATEPRD"] >= t0) & (raw_inj_mut["FLOW_KIND"] == "injection")
    raw_inj_mut.loc[fut_inj, "BORE_WI_VOL"] = raw_inj_mut.loc[fut_inj, "BORE_WI_VOL"].fillna(0.0) * 10.0 + 25000.0

    ds_t0_orig = build_horizon_dataset(
        prod_orig,
        wi_orig,
        horizon_days=horizon_days,
        feature_set="v3_crm_physics",
        inj_df=inj_orig,
        physics_fit_cutoff=t0_str,
    )
    ds_t0_mut = build_horizon_dataset(
        prod_orig,
        build_field_water_injection(raw_inj_mut),
        horizon_days=horizon_days,
        feature_set="v3_crm_physics",
        inj_df=build_per_injector_daily(raw_inj_mut),
        physics_fit_cutoff=t0_str,
    )
    m_t0_orig = (ds_t0_orig.meta["win_end_date"] < t0).to_numpy()
    m_t0_mut = (ds_t0_mut.meta["win_end_date"] < t0).to_numpy()
    assert np.array_equal(m_t0_orig, m_t0_mut)
    assert m_t0_orig.sum() > 500
    assert (ds_t0_orig.meta.loc[m_t0_orig, "target_date"] >= t0).any()
    np.testing.assert_array_equal(
        np.nan_to_num(ds_t0_orig.X_seq_raw[m_t0_orig], nan=-999999.0),
        np.nan_to_num(ds_t0_mut.X_seq_raw[m_t0_mut], nan=-999999.0),
    )
    np.testing.assert_array_equal(
        np.nan_to_num(ds_t0_orig.static_raw[m_t0_orig], nan=-999999.0),
        np.nan_to_num(ds_t0_mut.static_raw[m_t0_mut], nan=-999999.0),
    )
    np.testing.assert_array_equal(
        np.nan_to_num(ds_t0_orig.X_tab.iloc[m_t0_orig].to_numpy(dtype=np.float64), nan=-999999.0),
        np.nan_to_num(ds_t0_mut.X_tab.iloc[m_t0_mut].to_numpy(dtype=np.float64), nan=-999999.0),
    )
    np.testing.assert_array_equal(
        ds_t0_orig.meta.loc[m_t0_orig, "koval_wc_pred"].to_numpy(),
        ds_t0_mut.meta.loc[m_t0_mut, "koval_wc_pred"].to_numpy(),
    )


def test_pre_cutoff_scaler_and_regime_zero_test_leakage(synthetic_volve_data):
    """Mutating post-cutoff (>= 2015-06-01) data must leave scaler & regimes bit-for-bit identical."""
    _, wi, prod = synthetic_volve_data
    ds = build_horizon_dataset(prod, wi, horizon_days=30, feature_set="v2_physics")
    td = ds.meta["target_date"]
    tr_mask = (td < pd.Timestamp("2015-03-01")).to_numpy()
    reg_mask = (td < pd.Timestamp("2015-06-01")).to_numpy()
    te_mask = (td >= pd.Timestamp("2015-06-01")).to_numpy()

    sc1 = PreCutoffScaler().fit(ds, fit_mask=tr_mask, regime_mask=reg_mask, cutoff_date="2015-06-01")
    assert sc1.well_regime["SYN-F-1 C"] == "Cyclic"
    assert sc1.well_regime["SYN-F-11"] == "Continuous"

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


def test_synthetic_gauge_audit_flags_pdg_failure_and_f5(synthetic_volve_data):
    """Ensure gauge audit detects mid-history PDG failure and excludes 15/9-F-5."""
    raw, _, _ = synthetic_volve_data
    audit = audit_gauge_health(raw, cutoff_date="2015-06-01", excluded_producers=("15/9-F-5",))
    f12 = audit[audit["well"] == "SYN-F-12"].iloc[0]
    f5 = audit[audit["well"] == "15/9-F-5"].iloc[0]
    assert f12["pdg_strategy"] == "Surface fallback + pdg_miss"
    assert bool(f12["included_in_modeling"]) is True
    assert f5["pdg_strategy"] == "Excluded (injector->producer)"
    assert bool(f5["included_in_modeling"]) is False


def test_real_data_future_perturbation_invariance(real_volve_data):
    """Verify bit-for-bit future perturbation invariance on real Equinor Volve Excel."""
    raw, _, _ = real_volve_data
    _assert_future_perturbation_invariant(raw, feature_set="v1_baseline", t0_str="2015-05-01")


def test_exact_baseline_blind_test_count(real_volve_data):
    """Ensure H=30 produces the exact 1,724 blind-test well-days (>= 2015-06-01)."""
    _, wi, prod = real_volve_data
    ds = build_horizon_dataset(prod, wi, horizon_days=30, feature_set="v1_baseline")
    n_test = int((ds.meta["target_date"] >= pd.Timestamp("2015-06-01")).sum())
    assert n_test == 1724, f"Expected 1724 blind test well-days, got {n_test}"


def test_compute_pre_cutoff_cv_group_importance_rejects_post_cutoff(synthetic_volve_data):
    """compute_pre_cutoff_cv_group_importance must assert/raise if any row has target_date >= test_cutoff."""
    from volve.config import PipelineConfig
    from volve.evaluation import _build_cv_folds, compute_pre_cutoff_cv_group_importance

    _, wi, prod = synthetic_volve_data
    ds = build_horizon_dataset(prod, wi, horizon_days=30, feature_set="v1_baseline")
    cfg = PipelineConfig()
    cfg.splits.test_cutoff = "2015-06-01"
    folds = _build_cv_folds(ds, cfg)

    # Full synthetic dataset includes post-cutoff rows -> MUST raise AssertionError
    assert (ds.meta["target_date"] >= pd.Timestamp(cfg.splits.test_cutoff)).any()
    with pytest.raises(AssertionError, match="target_date >= test_cutoff"):
        compute_pre_cutoff_cv_group_importance(ds, folds, cfg, n_repeats=1, seed=42)

    # Strictly pre-cutoff subset succeeds and tags provenance='pre_cutoff_cv'
    pre_m = (ds.meta["target_date"] < pd.Timestamp(cfg.splits.test_cutoff)).to_numpy()
    ds_pre = type(ds)(
        X_seq_raw=ds.X_seq_raw[pre_m],
        static_raw=ds.static_raw[pre_m],
        X_tab=ds.X_tab.loc[pre_m].reset_index(drop=True),
        meta=ds.meta.loc[pre_m].reset_index(drop=True),
        seq_feature_names=ds.seq_feature_names,
        binary_seq_indices=ds.binary_seq_indices,
        static_feature_names=ds.static_feature_names,
        scale_static_indices=ds.scale_static_indices,
        horizon_days=ds.horizon_days,
        feature_set=ds.feature_set,
        well_names=ds.well_names,
    )
    folds_pre = _build_cv_folds(ds_pre, cfg)
    res = compute_pre_cutoff_cv_group_importance(ds_pre, folds_pre, cfg, n_repeats=1, seed=42)
    assert res["pruning_spec"]["provenance"] == "pre_cutoff_cv"
    assert pd.Timestamp(res["max_target_date"]) < pd.Timestamp(cfg.splits.test_cutoff)
    assert len(res["importance_df"]) > 0

    # B3: all drop_seq, drop_static, drop_tab entries must be str present in dataset column names
    from volve.features import build_target_feature_slices

    for res_chk in (
        res,
        compute_pre_cutoff_cv_group_importance(
            ds_pre, folds_pre, cfg, n_repeats=1, seed=42, drop_tol_oil_pct=1e6, drop_tol_wc_pts=1e6
        ),
    ):
        spec = res_chk["pruning_spec"]
        for t in ("oil", "wc"):
            for key, valid_cols in (
                ("drop_seq", set(ds_pre.seq_feature_names)),
                ("drop_static", set(ds_pre.static_feature_names)),
                ("drop_tab", set(ds_pre.X_tab.columns)),
            ):
                entries = spec[t][key]
                assert all(isinstance(x, str) for x in entries), f"{t}.{key} contains non-str: {entries}"
                assert set(entries).issubset(valid_cols), f"{t}.{key} has unknown cols: {set(entries) - valid_cols}"

        if res_chk is not res:
            # High tolerance guarantees non-empty drop lists and round-trips cleanly into build_target_feature_slices
            assert len(spec["oil"]["drop_seq"]) > 0 and len(spec["wc"]["drop_seq"]) > 0
            slices = build_target_feature_slices(
                ds_pre.seq_feature_names,
                ds_pre.static_feature_names,
                n_wells_oh=len(ds_pre.well_names),
                tab_cols=list(ds_pre.X_tab.columns),
                oil_pruning_preset="cv_derived",
                wc_pruning_preset="cv_derived",
                custom_pruning_spec=spec,
            )
            assert not set(spec["oil"]["drop_seq"]).intersection(slices["oil"].seq_names)
            assert not set(spec["wc"]["drop_seq"]).intersection(slices["wc"].seq_names)
            assert not set(spec["oil"]["drop_static"]).intersection(slices["oil"].static_names)
            assert not set(spec["wc"]["drop_tab"]).intersection(slices["wc"].tab_cols)


def test_multi_origin_backtest_causality_and_schema(synthetic_volve_data, tmp_path):
    """Multi-origin backtest fits strictly < origin_date and returns complete summary rows."""
    from volve.backtest import run_multi_origin_backtest
    from volve.config import PipelineConfig
    from volve.physics import build_per_injector_daily

    raw, _, _ = synthetic_volve_data
    t_cut = pd.Timestamp("2014-12-01")

    def _run_on(raw_df: pd.DataFrame, out_name: str) -> pd.DataFrame:
        wi_d = build_field_water_injection(raw_df)
        inj_d = build_per_injector_daily(raw_df)
        prod_d = prepare_producer_daily(raw_df, excluded_producers=("15/9-F-5",))
        cfg = PipelineConfig()
        cfg.paths.root = tmp_path / out_name
        cfg.paths.models_dir = tmp_path / out_name / "models"
        cfg.paths.tables_dir = tmp_path / out_name / "outputs" / "tables"
        cfg.paths.figures_dir = tmp_path / out_name / "outputs" / "figures"
        cfg.model.blend_gru_weight = 0.5
        cfg.model.blend_tcn_weight = 0.25
        cfg.model.blend_gbr_weight = 0.25
        cfg.model.batch_size = 64
        cfg.model.device = "cpu"
        return run_multi_origin_backtest(
            prod_d,
            wi_d,
            inj_d,
            cfg,
            smoke=True,
            origins=[("2014-09-01", "2014-12-01", True), ("2015-03-01", "2015-06-01", False)],
        )

    df1 = _run_on(raw, "orig1")
    expected_cols = {
        "origin_start",
        "eval_end",
        "n_wells",
        "n_rows",
        "oil_naive_pct",
        "oil_ens_pct",
        "oil_margin_pct",
        "oil_mase",
        "wc_naive_pts",
        "wc_ens_pts",
        "wc_margin_pts",
        "oil_cov_cal_pct",
        "wc_cov_cal_pct",
        "in_cv_window",
    }
    assert expected_cols.issubset(df1.columns)
    assert len(df1) == 2
    assert (df1["n_rows"] > 0).all()

    # Mutate all data >= 2014-12-01 -> Origin 1 (2014-09-01..2014-12-01) must remain bit-for-bit identical
    raw_mut = raw.copy()
    fut = raw_mut["DATEPRD"] >= t_cut
    raw_mut.loc[fut, "BORE_OIL_VOL"] = raw_mut.loc[fut, "BORE_OIL_VOL"].fillna(0.0) + 5000.0
    raw_mut.loc[fut, "BORE_WAT_VOL"] = raw_mut.loc[fut, "BORE_WAT_VOL"].fillna(0.0) + 5000.0
    df2 = _run_on(raw_mut, "orig2")

    pd.testing.assert_series_equal(df1.iloc[0], df2.iloc[0])


def test_prepare_producer_daily_masks_known_f12_water_anomalies():
    """Verify verified 15/9-F-12 May 2008 water-spike rows mask BORE_WAT_VOL/wat_24h/water_cut and propagate cleanly."""
    dates = pd.date_range("2008-03-01", periods=180, freq="D")
    n = len(dates)
    oil_vals = np.full(n, 5030.0)
    wat_vals = np.full(n, 15.0)
    date_map = {
        pd.Timestamp("2008-05-23"): (5019.23, 19.71),
        pd.Timestamp("2008-05-24"): (5034.28, 8019.72),
        pd.Timestamp("2008-05-25"): (5045.72, 8019.74),
        pd.Timestamp("2008-05-26"): (5053.01, 19.77),
    }
    for i, dt_val in enumerate(dates):
        if dt_val in date_map:
            oil_vals[i], wat_vals[i] = date_map[dt_val]

    raw = pd.DataFrame(
        {
            "DATEPRD": dates,
            "NPD_WELL_BORE_NAME": ["15/9-F-12"] * n,
            "FLOW_KIND": ["production"] * n,
            "ON_STREAM_HRS": np.full(n, 24.0),
            "AVG_DOWNHOLE_PRESSURE": np.full(n, 250.0),
            "AVG_WHP_P": np.full(n, 80.0),
            "AVG_WHT_P": np.full(n, 70.0),
            "AVG_CHOKE_SIZE_P": np.full(n, 43.0),
            "BORE_OIL_VOL": oil_vals,
            "BORE_WAT_VOL": wat_vals,
            "BORE_WI_VOL": np.zeros(n),
        }
    )
    prod = prepare_producer_daily(raw)
    prod_idx = prod.set_index("DATEPRD")
    assert len(prod_idx) == n

    for anom_dt, exp_oil in (("2008-05-24", 5034.28), ("2008-05-25", 5045.72)):
        row = prod_idx.loc[pd.Timestamp(anom_dt)]
        assert np.isnan(row["BORE_WAT_VOL"])
        assert np.isnan(row["wat_24h"])
        assert np.isnan(row["water_cut"])
        assert row["BORE_OIL_VOL"] == pytest.approx(exp_oil)
        assert row["oil_24h"] == pytest.approx(exp_oil)

    for ok_dt, exp_oil, exp_wat in (("2008-05-23", 5019.23, 19.71), ("2008-05-26", 5053.01, 19.77)):
        row = prod_idx.loc[pd.Timestamp(ok_dt)]
        assert row["BORE_WAT_VOL"] == pytest.approx(exp_wat)
        assert row["wat_24h"] == pytest.approx(exp_wat)
        assert row["water_cut"] == pytest.approx(exp_wat / (exp_oil + exp_wat))
        assert row["oil_24h"] == pytest.approx(exp_oil)

    wi = build_field_water_injection(raw)
    ds = build_horizon_dataset(prod, wi, horizon_days=30, seq_len=30, min_well_samples=50)
    assert len(ds.meta) > 0
    assert np.isfinite(ds.meta["wc_actual"].to_numpy()).all()
    assert np.isfinite(ds.meta["anchor_wc"].to_numpy()).all()
    assert np.isfinite(ds.X_seq_raw).all()
    # Anomaly dates must be absent as target rows (guarded finite wc_actual)
    t_dates = set(pd.to_datetime(ds.meta["target_date"]))
    assert pd.Timestamp("2008-05-24") not in t_dates
    assert pd.Timestamp("2008-05-25") not in t_dates
    # wc_ff channel must never spike above 0.05 across all sequences spanning May 24-25
    wc_ff_idx = ds.seq_feature_names.index("wc_ff")
    assert float(ds.X_seq_raw[:, :, wc_ff_idx].max()) < 0.05
