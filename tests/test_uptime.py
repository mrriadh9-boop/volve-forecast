"""Workstream 2B unit tests: calendar-day uptime dataset, future-perturbation invariance & exact error decomposition."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from test_leakage import _make_synthetic_volve_raw
from volve.data import build_field_water_injection, prepare_producer_daily
from volve.features import build_calendar_stage2_dataset, build_horizon_dataset
from volve.plotting import plot_step6c_booked_calendar_oil
from volve.uptime import (
    Stage1UptimePredictor,
    build_booked_calendar_oil_table,
    build_calendar_uptime_dataset,
)


@pytest.fixture(scope="module")
def synthetic_bundle():
    raw = _make_synthetic_volve_raw(seed=101)
    wi = build_field_water_injection(raw)
    prod = prepare_producer_daily(raw, excluded_producers=("15/9-F-5",))
    return raw, wi, prod


def test_calendar_uptime_dataset_causal_includes_shutins_excludes_f5(synthetic_bundle):
    raw, wi, prod = synthetic_bundle
    assert (raw.loc[raw["NPD_WELL_BORE_NAME"] == "15/9-F-5", "BORE_WI_VOL"].fillna(0) > 0).sum() > 100
    assert wi["cum_wi_mm3"].iloc[-1] > 0.0

    uds = build_calendar_uptime_dataset(prod, wi, horizon_days=30, seq_len=30, excluded_producers=("15/9-F-5",))
    meta = uds.meta

    assert (meta["win_end_date"] == meta["target_date"] - pd.Timedelta(days=30)).all()
    assert "15/9-F-5" not in meta["well"].unique()
    assert meta["uptime_frac"].between(0.0, 1.0).all()
    assert (meta["is_active_target"] == 0).sum() > 100, "Must include shut-in days!"
    assert (meta["is_active_target"] == 1).sum() > 500
    assert not uds.X["well_id"].isna().any()


def test_calendar_uptime_future_perturbation_invariance(synthetic_bundle):
    """Mutating ALL raw columns strictly after t0 must NOT change any uptime feature with win_end_date <= t0."""
    raw, _, _ = synthetic_bundle
    t0 = pd.Timestamp("2015-05-01")
    rng = np.random.default_rng(77)

    wi_orig = build_field_water_injection(raw)
    prod_orig = prepare_producer_daily(raw, excluded_producers=("15/9-F-5",))
    uds_orig = build_calendar_uptime_dataset(prod_orig, wi_orig, horizon_days=30, seq_len=30)

    raw_mut = raw.copy()
    fut = raw_mut["DATEPRD"] > t0
    for col in (
        "ON_STREAM_HRS",
        "BORE_OIL_VOL",
        "BORE_WAT_VOL",
        "BORE_WI_VOL",
        "AVG_DOWNHOLE_PRESSURE",
        "AVG_WHP_P",
        "AVG_WHT_P",
        "AVG_CHOKE_SIZE_P",
    ):
        if col in raw_mut.columns:
            raw_mut.loc[fut, col] = rng.uniform(0.0, 24.0, size=int(fut.sum())) if col == "ON_STREAM_HRS" else (
                raw_mut.loc[fut, col].fillna(0.0) + rng.uniform(500.0, 5000.0, size=int(fut.sum()))
            )

    wi_mut = build_field_water_injection(raw_mut)
    prod_mut = prepare_producer_daily(raw_mut, excluded_producers=("15/9-F-5",))
    uds_mut = build_calendar_uptime_dataset(prod_mut, wi_mut, horizon_days=30, seq_len=30)

    m_orig = uds_orig.meta["win_end_date"] <= t0
    m_mut = uds_mut.meta["win_end_date"] <= t0

    idx_orig = pd.MultiIndex.from_frame(uds_orig.meta.loc[m_orig, ["well", "target_date"]])
    idx_mut = pd.MultiIndex.from_frame(uds_mut.meta.loc[m_mut, ["well", "target_date"]])
    shared = idx_orig.intersection(idx_mut)
    assert len(shared) > 1000

    pos_orig = np.where(m_orig)[0][idx_orig.get_indexer(shared)]
    pos_mut = np.where(m_mut)[0][idx_mut.get_indexer(shared)]

    np.testing.assert_array_equal(
        np.nan_to_num(uds_orig.X.iloc[pos_orig].to_numpy(dtype=np.float64), nan=-999999.0),
        np.nan_to_num(uds_mut.X.iloc[pos_mut].to_numpy(dtype=np.float64), nan=-999999.0),
    )
    np.testing.assert_array_equal(
        uds_orig.meta.iloc[pos_orig]["anchor_oil_ff"].to_numpy(),
        uds_mut.meta.iloc[pos_mut]["anchor_oil_ff"].to_numpy(),
    )
    np.testing.assert_array_equal(
        uds_orig.meta.iloc[pos_orig]["trailing_uptime_30d"].to_numpy(),
        uds_mut.meta.iloc[pos_mut]["trailing_uptime_30d"].to_numpy(),
    )


def test_calendar_stage2_dataset_matches_active_and_is_causal(synthetic_bundle):
    raw, wi, prod = synthetic_bundle
    ds_act = build_horizon_dataset(prod, wi, horizon_days=30, feature_set="v1_baseline")
    ds_cal = build_calendar_stage2_dataset(prod, wi, horizon_days=30, feature_set="v1_baseline")

    assert len(ds_cal.meta) > len(ds_act.meta)
    assert (ds_cal.meta["win_end_date"] == ds_cal.meta["target_date"] - pd.Timedelta(days=30)).all()
    assert (ds_cal.meta["lag_date"] <= ds_cal.meta["win_end_date"]).all()
    assert "15/9-F-5" not in ds_cal.meta["well"].unique()

    # Exact parity on all shared active rows with lag_gap <= H + 10
    idx_act = pd.MultiIndex.from_frame(ds_act.meta[["well", "target_date"]])
    idx_cal = pd.MultiIndex.from_frame(ds_cal.meta[["well", "target_date"]])
    shared = idx_act.intersection(idx_cal)
    assert len(shared) == len(ds_act.meta)
    p_act = idx_act.get_indexer(shared)
    p_cal = idx_cal.get_indexer(shared)

    np.testing.assert_array_equal(
        np.nan_to_num(ds_act.X_seq_raw[p_act], nan=-999999.0),
        np.nan_to_num(ds_cal.X_seq_raw[p_cal], nan=-999999.0),
    )
    np.testing.assert_array_equal(
        np.nan_to_num(ds_act.static_raw[p_act], nan=-999999.0),
        np.nan_to_num(ds_cal.static_raw[p_cal], nan=-999999.0),
    )
    np.testing.assert_array_equal(
        ds_act.meta.iloc[p_act]["anchor_oil"].to_numpy(),
        ds_cal.meta.iloc[p_cal]["anchor_oil"].to_numpy(),
    )

    # Future-perturbation invariance check on calendar Stage-2 dataset
    t0 = pd.Timestamp("2015-05-01")
    raw_mut = raw.copy()
    fut = raw_mut["DATEPRD"] > t0
    raw_mut.loc[fut, "BORE_OIL_VOL"] = raw_mut.loc[fut, "BORE_OIL_VOL"].fillna(0.0) + 2500.0
    raw_mut.loc[fut, "ON_STREAM_HRS"] = 0.0
    wi_mut = build_field_water_injection(raw_mut)
    prod_mut = prepare_producer_daily(raw_mut, excluded_producers=("15/9-F-5",))
    ds_cal_mut = build_calendar_stage2_dataset(prod_mut, wi_mut, horizon_days=30, feature_set="v1_baseline")

    m1 = ds_cal.meta["win_end_date"] <= t0
    m2 = ds_cal_mut.meta["win_end_date"] <= t0
    i1 = pd.MultiIndex.from_frame(ds_cal.meta.loc[m1, ["well", "target_date"]])
    i2 = pd.MultiIndex.from_frame(ds_cal_mut.meta.loc[m2, ["well", "target_date"]])
    sh = i1.intersection(i2)
    q1 = np.where(m1)[0][i1.get_indexer(sh)]
    q2 = np.where(m2)[0][i2.get_indexer(sh)]
    np.testing.assert_array_equal(
        np.nan_to_num(ds_cal.X_seq_raw[q1], nan=-999999.0),
        np.nan_to_num(ds_cal_mut.X_seq_raw[q2], nan=-999999.0),
    )


@pytest.mark.parametrize("ml_mode", ["hurdle_cls_cond", "direct_hgb_reg"])
def test_stage1_uptime_predictors_and_exact_error_decomposition(synthetic_bundle, ml_mode):
    _, wi, prod = synthetic_bundle
    uds = build_calendar_uptime_dataset(prod, wi, horizon_days=30, seq_len=30)
    cutoff = "2015-06-01"
    td = pd.to_datetime(uds.meta["target_date"])
    tr = (td < pd.Timestamp(cutoff)).to_numpy()
    te = (td >= pd.Timestamp(cutoff)).to_numpy()

    m_ml = Stage1UptimePredictor(mode=ml_mode, max_iter=30, random_state=42).fit(
        uds.X.loc[tr], uds.meta.loc[tr], cutoff_date=cutoff
    )
    m_nai = Stage1UptimePredictor(mode="naive_trailing_30d").fit(
        uds.X.loc[tr], uds.meta.loc[tr], cutoff_date=cutoff
    )

    with pytest.raises(ValueError, match="Uptime Stage-1 leakage"):
        Stage1UptimePredictor(mode=ml_mode, max_iter=10).fit(uds.X, uds.meta, cutoff_date=cutoff)

    te_meta = uds.meta.loc[te].copy().reset_index(drop=True)
    u_ml = m_ml.predict(uds.X.loc[te], te_meta)
    u_nai = m_nai.predict(uds.X.loc[te], te_meta)
    assert np.all((u_ml >= 0.0) & (u_ml <= 1.0))
    assert np.all((u_nai >= 0.0) & (u_nai <= 1.0))

    te_meta["regime"] = np.where(te_meta["well"] == "SYN-F-1 C", "Cyclic", "Continuous")
    te_meta["hurdle_uptime_hat"] = u_ml
    te_meta["naive_uptime_hat"] = u_nai
    te_meta["selected_uptime_hat"] = u_nai
    te_meta["stage2_oil_24h_hat"] = np.maximum(te_meta["anchor_oil_ff"] * 0.97, 0.0)

    tbl = build_booked_calendar_oil_table(
        te_meta, selected_uptime_label="naive_trailing_30d", ml_uptime_label=ml_mode
    )
    assert len(tbl) == 5  # 3 synthetic wells + FIELD TOTAL + MEAN |Well Err|
    well_rows = tbl.iloc[:3]
    tot_row = tbl.iloc[3]
    macro_row = tbl.iloc[4]

    for _, row in pd.concat([well_rows, tot_row.to_frame().T], ignore_index=True).iterrows():
        total_err = row["CV-Selected 2-Stage (kSm3)"] - row["Actual Booked (kSm3)"]
        decomp_sum = row["Shut-In / Uptime Err (kSm3)"] + row["Rate Err (kSm3)"]
        assert np.isclose(decomp_sum, total_err, atol=1e-9)

    assert np.isclose(macro_row["Naive Err (%)"], well_rows["Naive Err (%)"].abs().mean())
    assert np.isclose(macro_row["CV-Selected Err (%)"], well_rows["CV-Selected Err (%)"].abs().mean())
    assert np.isclose(macro_row["ML Hurdle Err (%)"], well_rows["ML Hurdle Err (%)"].abs().mean())


def test_step6c_stage2_rate_change_updates_booked_oil_and_exact_identity(synthetic_bundle, tmp_path):
    """Changing Stage-2 oil rate predictions must update Step 6C totals, errors, and keep exact identity."""
    _, wi, prod = synthetic_bundle
    uds = build_calendar_uptime_dataset(prod, wi, horizon_days=30, seq_len=30)
    cutoff = "2015-06-01"
    td = pd.to_datetime(uds.meta["target_date"])
    te = (td >= pd.Timestamp(cutoff)).to_numpy()
    te_meta = uds.meta.loc[te].copy().reset_index(drop=True)
    te_meta["regime"] = np.where(te_meta["well"] == "SYN-F-1 C", "Cyclic", "Continuous")
    te_meta["hurdle_uptime_hat"] = np.clip(te_meta["trailing_uptime_30d"], 0.0, 1.0)
    te_meta["naive_uptime_hat"] = np.clip(te_meta["trailing_uptime_60d"], 0.0, 1.0)
    te_meta["selected_uptime_hat"] = te_meta["naive_uptime_hat"]

    base_meta = te_meta.copy()
    base_meta["stage2_oil_24h_hat"] = np.maximum(base_meta["anchor_oil_ff"], 0.0)
    shifted_meta = te_meta.copy()
    shifted_meta["stage2_oil_24h_hat"] = base_meta["stage2_oil_24h_hat"] * 0.90

    tbl_base = build_booked_calendar_oil_table(
        base_meta, selected_uptime_label="naive_trailing_60d", ml_uptime_label="hurdle_cls_cond"
    )
    tbl_shift = build_booked_calendar_oil_table(
        shifted_meta, selected_uptime_label="naive_trailing_60d", ml_uptime_label="hurdle_cls_cond"
    )

    tot_base = tbl_base.iloc[3]
    tot_shift = tbl_shift.iloc[3]
    mac_base = tbl_base.iloc[4]
    mac_shift = tbl_shift.iloc[4]
    assert tot_shift["CV-Selected 2-Stage (kSm3)"] < tot_base["CV-Selected 2-Stage (kSm3)"] * 0.95
    assert not np.isclose(tot_shift["Rate Err (kSm3)"], tot_base["Rate Err (kSm3)"], atol=1e-3)
    assert not np.isclose(mac_shift["CV-Selected Err (%)"], mac_base["CV-Selected Err (%)"], atol=1e-3)

    for tbl in (tbl_base, tbl_shift):
        for _, row in tbl.iloc[:4].iterrows():
            lhs = row["CV-Selected 2-Stage (kSm3)"] - row["Actual Booked (kSm3)"]
            rhs = row["Shut-In / Uptime Err (kSm3)"] + row["Rate Err (kSm3)"]
            assert np.isclose(lhs, rhs, atol=1e-9)

    fig_path = tmp_path / "step6c_booked_calendar_oil.png"
    plot_step6c_booked_calendar_oil(tbl_shift, fig_path, show=False)
    assert fig_path.exists() and fig_path.stat().st_size > 10_000


def test_zero_hour_positive_oil_quarantine_preserves_step6c_identity(synthetic_bundle):
    """Adversarial ON_STREAM_HRS == 0 & BORE_OIL_VOL == 120 must warn, quarantine, and pass Step 6C identity."""
    _, wi, prod = synthetic_bundle
    prod_bad = prod.copy()
    target_mask = (prod_bad["NPD_WELL_BORE_NAME"] == "SYN-F-11") & (prod_bad["DATEPRD"] == pd.Timestamp("2015-06-15"))
    assert int(target_mask.sum()) == 1
    prod_bad.loc[target_mask, "ON_STREAM_HRS"] = 0.0
    prod_bad.loc[target_mask, "BORE_OIL_VOL"] = 120.0

    with pytest.warns(UserWarning, match=r"Quarantined 1 row\(s\).*120\.00 Sm3"):
        uds = build_calendar_uptime_dataset(prod_bad, wi, horizon_days=30, seq_len=30)

    q_rows = uds.meta.loc[
        (uds.meta["well"] == "SYN-F-11") & (uds.meta["target_date"] == pd.Timestamp("2015-06-15"))
    ]
    assert len(q_rows) == 1
    assert float(q_rows["raw_zero_hr_oil_vol"].iloc[0]) == pytest.approx(120.0)
    assert float(q_rows["booked_oil_actual"].iloc[0]) == pytest.approx(0.0)
    assert float(q_rows["oil_24h_eff"].iloc[0]) == pytest.approx(0.0)

    te_meta = uds.meta.loc[uds.meta["target_date"] >= pd.Timestamp("2015-06-01")].copy().reset_index(drop=True)
    te_meta["regime"] = "Continuous"
    te_meta["hurdle_uptime_hat"] = np.clip(te_meta["trailing_uptime_30d"], 0.0, 1.0)
    te_meta["naive_uptime_hat"] = np.clip(te_meta["trailing_uptime_60d"], 0.0, 1.0)
    te_meta["selected_uptime_hat"] = te_meta["naive_uptime_hat"]
    te_meta["stage2_oil_24h_hat"] = np.maximum(te_meta["anchor_oil_ff"], 0.0)

    tbl = build_booked_calendar_oil_table(
        te_meta, selected_uptime_label="naive_trailing_60d", ml_uptime_label="hurdle_cls_cond"
    )
    for _, row in tbl.iloc[:4].iterrows():
        lhs = row["CV-Selected 2-Stage (kSm3)"] - row["Actual Booked (kSm3)"]
        rhs = row["Shut-In / Uptime Err (kSm3)"] + row["Rate Err (kSm3)"]
        assert np.isclose(lhs, rhs, atol=1e-9)
