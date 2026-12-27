"""CI-safe end-to-end smoke tests for ``volve.egg_benchmark``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from volve.egg_benchmark import (
    _panel_to_monthly_crmp_inputs,
    _train_predict_torch_quantile,
    generate_synthetic_egg_dataset,
    main as egg_cli_main,
    run_egg_mode1_open_loop,
    run_egg_mode2_rolling,
)
from volve.models import SingleTargetQuantileTCN
from volve.opm_egg import EGG_PRODUCERS, verify_egg_obs_conservation


def test_egg_mode1_and_mode2_smoke_end_to_end():
    ds = generate_synthetic_egg_dataset(
        n_prior=5, total_days=900, step_days=10, t_cut_days=600, seed=123
    )

    m1 = run_egg_mode1_open_loop(
        obs_df=ds["obs_df"],
        inj_df=ds["inj_df"],
        prior_frozen_summaries=ds["prior_frozen"],
        t_cut_days=ds["t_cut_days"],
        oracle_geology_summary=ds["oracle_geo_frozen"],
        prior_oracle_inj_summaries=ds["prior_oracle_inj"],
    )
    sb1 = m1["scoreboard"]
    expected_obs = m1["expected_obs_ksm3"]
    assert len(sb1) == 7
    assert verify_egg_obs_conservation(sb1, expected_obs, tol_ksm3=1e-3) <= 1e-3
    assert "OPM Prior (N=5)" in set(sb1["case"])
    assert "OPM Pre-T_cut Posterior (N=5)" in set(sb1["case"])
    assert "CRMP + Koval" in set(sb1["case"])

    m2 = run_egg_mode2_rolling(
        obs_df=ds["obs_df"],
        inj_df=ds["inj_df"],
        t_cut_days=ds["t_cut_days"],
        horizons_days=(30, 90),
        step_days=ds["step_days"],
        seeds=(42,),
        max_epochs=2,
        n_mc_paths=200,
    )
    sb2 = m2["scoreboard"]
    assert verify_egg_obs_conservation(sb2, expected_obs, tol_ksm3=1e-3) <= 1e-3
    cv_df = m2["cv_summary"]
    assert cv_df.shape[0] >= 10
    assert {"Last-30d Median", "Q-HistGBR", "Q-GRU", "Q-TCN", "Ensemble (raw)"}.issubset(set(cv_df["model"]))

    # Verify non-crossing calibrated quantiles and pre-cutoff OOF warmup activation.
    for h in (30, 90):
        ens = m2["predictions"][h]["Ensemble (50/25/25) CQR+ACI"]
        assert (ens["oil_P90"] >= 0.0).all()
        assert (ens["oil_P90"] <= ens["oil_P50"] + 1e-9).all()
        assert (ens["oil_P50"] <= ens["oil_P10"] + 1e-9).all()
        assert (ens["wc_P90"] >= 0.0).all()
        assert (ens["wc_P90"] <= ens["wc_P50"] + 1e-9).all()
        assert (ens["wc_P50"] <= ens["wc_P10"] + 1e-9).all()
        assert (ens["wc_P10"] <= 1.0).all()
        assert "cal_source" in ens.columns
        first_src = ens.sort_values(["well", "days"]).groupby("well")["cal_source"].first()
        assert (first_src != "raw").all(), f"Expected CQR+ACI warmup on Day 1 for H={h}d, got {first_src.to_dict()}"

        mc_info = m2["portfolio_mc"][f"H={h}d"]
        assert mc_info["mc_cum_oil_p90_ksm3"] <= mc_info["mc_cum_oil_p50_ksm3"] <= mc_info["mc_cum_oil_p10_ksm3"]
        assert np.isfinite(mc_info["mean_phi_ar1"])
        assert mc_info["width_reduction_pct"] > 0.0


    # Verify H=90d WC blend weight metadata is recorded.
    h90_ens_row = sb2.loc[(sb2["horizon_days"] == 90) & (sb2["model"] == "Ensemble (50/25/25) CQR+ACI")]
    assert not h90_ens_row.empty
    assert "0.25/0.25/0.50" in str(h90_ens_row["wc_blend_weights"].iloc[0])


def test_egg_cli_smoke_writes_csv_only(tmp_path):
    rc = egg_cli_main(["--egg-dir", str(tmp_path), "--seeds", "42", "--max-epochs", "2", "--smoke"])
    assert rc == 0
    files = sorted(p.name for p in tmp_path.iterdir())
    assert "egg_mode1_scoreboard.csv" in files
    assert "egg_mode2_scoreboard.csv" in files
    assert "egg_posterior_weights.csv" in files
    assert "egg_portfolio_mc.csv" in files
    # No pickles allowed
    assert all(not name.endswith((".pkl", ".pickle")) for name in files)
    df1 = pd.read_csv(tmp_path / "egg_mode1_scoreboard.csv")
    df2 = pd.read_csv(tmp_path / "egg_mode2_scoreboard.csv")
    assert not df1.empty and not df2.empty


def test_egg_cli_from_summaries_round_trip(tmp_path):
    sdir = tmp_path / "summaries"
    odir = tmp_path / "out"
    sdir.mkdir(parents=True, exist_ok=True)
    ds = generate_synthetic_egg_dataset(
        n_prior=4, total_days=900, step_days=10, t_cut_days=600, seed=99
    )
    ds["obs_df"].to_csv(sdir / "egg_observed_panel.csv", index=False)
    ds["inj_df"].to_csv(sdir / "egg_injector_panel.csv", index=False)
    ds["oracle_geo_frozen"].to_csv(sdir / "oracle_geology_frozen.csv", index=False)
    for rid, df in ds["prior_frozen"].items():
        df.to_csv(sdir / f"prior_frozen_r{rid:02d}.csv", index=False)
    for rid, df in ds["prior_oracle_inj"].items():
        df.to_csv(sdir / f"prior_oracle_inj_r{rid:02d}.csv", index=False)

    rc = egg_cli_main(
        [
            "--from-summaries",
            str(sdir),
            "--egg-dir",
            str(odir),
            "--t-cut-days",
            "600",
            "--step-days",
            "10",
            "--seeds",
            "42",
            "--max-epochs",
            "2",
        ]
    )
    assert rc == 0
    files = sorted(p.name for p in odir.iterdir())
    assert "egg_mode1_scoreboard.csv" in files
    assert "egg_mode2_scoreboard.csv" in files
    assert all(not name.endswith((".pkl", ".pickle")) for name in files)
    sb1 = pd.read_csv(odir / "egg_mode1_scoreboard.csv")
    assert "OPM Prior (N=4)" in set(sb1["case"])
    assert "OPM Pre-T_cut Posterior (N=4)" in set(sb1["case"])


def test_crmp_complete_30d_bins_without_partial_boundary():
    ds = generate_synthetic_egg_dataset(n_prior=3, total_days=900, step_days=10, t_cut_days=600, seed=55)
    obs_m, inj_m, _cutoff_ts, bin_to_ts, step_d = _panel_to_monthly_crmp_inputs(
        ds["obs_df"], ds["inj_df"], cutoff_days=600.0
    )
    assert step_d == 10.0
    assert len(bin_to_ts) == 20  # exact 20 complete 30d bins (10..600)
    assert (obs_m["days_in_period"] == 30.0).all()
    assert len(inj_m) == 20


def test_mode2_opm_quarterly_honest_label_and_exact_h90_parity():
    ds = generate_synthetic_egg_dataset(n_prior=3, total_days=900, step_days=10, t_cut_days=600, seed=77)
    obs_blind = ds["obs_df"].loc[(ds["obs_df"]["days"] > 600) & (ds["obs_df"]["well"].isin(EGG_PRODUCERS))].copy()
    # Synthesize a stitched quarterly 10-90d open-loop OPM panel (origins 600, 690, 780, 870)
    q_rows = obs_blind[["well", "date", "days", "oil_rate_sm3d", "wc_frac"]].copy()
    q_rows["origin_days"] = 600.0 + 90.0 * np.floor((q_rows["days"] - 601.0) / 90.0)
    q_rows["lead_days"] = q_rows["days"] - q_rows["origin_days"]
    q_rows["oil_P90"] = q_rows["oil_rate_sm3d"] * 0.9
    q_rows["oil_P50"] = q_rows["oil_rate_sm3d"] * 1.02
    q_rows["oil_P10"] = q_rows["oil_rate_sm3d"] * 1.1
    q_rows["wc_P90"] = np.clip(q_rows["wc_frac"] - 0.05, 0.0, 1.0)
    q_rows["wc_P50"] = q_rows["wc_frac"]
    q_rows["wc_P10"] = np.clip(q_rows["wc_frac"] + 0.05, 0.0, 1.0)
    q_panel = q_rows.drop(columns=["oil_rate_sm3d", "wc_frac"])

    m2 = run_egg_mode2_rolling(
        obs_df=ds["obs_df"],
        inj_df=ds["inj_df"],
        t_cut_days=600,
        horizons_days=(90,),
        step_days=10,
        seeds=(42,),
        max_epochs=2,
        n_mc_paths=200,
        opm_quarterly_open_loop_panel=q_panel,
    )
    sb2 = m2["scoreboard"]
    models_full = set(sb2["model"])
    assert "OPM Quarterly Open-Loop (10-90d avg)" in models_full
    assert "OPM Rolling 90d Posterior (exact H=90d)" not in models_full

    parity = m2["h90_exact_parity"]
    assert not parity.empty
    models_ex = set(parity["model"])
    assert "OPM Rolling 90d Posterior (exact H=90d)" in models_ex
    assert "OPM Quarterly Open-Loop (10-90d avg)" not in models_ex
    assert "Ensemble (50/25/25) CQR+ACI" in models_ex
    # Exact matched subset conservation check
    expected_matched = float(parity["field_cum_oil_obs_ksm3"].iloc[0])
    assert verify_egg_obs_conservation(parity, expected_matched, tol_ksm3=1e-3) <= 1e-6


def test_tcn_trainer_handles_batch_size_remainder_one():
    rng = np.random.default_rng(7)
    # 76 rows -> 85% train = 65 rows -> batch_size=64 leaves trailing batch of size 1.
    n_all = 76
    x_seq = rng.normal(size=(n_all, 12, 5))
    x_stat = rng.normal(size=(n_all, 8))
    x_stat[:, :4] = 0.0
    x_stat[:, 0] = 1.0
    y = rng.normal(size=n_all)
    days = np.arange(1, n_all + 1, dtype=np.float64) * 10.0
    out = _train_predict_torch_quantile(
        SingleTargetQuantileTCN,
        x_seq,
        x_stat,
        y,
        days,
        x_seq[:5],
        x_stat[:5],
        n_wells_oh=4,
        seed=42,
        max_epochs=2,
        batch_size=64,
    )
    assert out.shape == (5, 3)
    assert np.isfinite(out).all()
