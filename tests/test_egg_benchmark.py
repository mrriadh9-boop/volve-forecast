"""CI-safe end-to-end smoke tests for ``volve.egg_benchmark``."""

from __future__ import annotations

import pandas as pd

from volve.egg_benchmark import (
    generate_synthetic_egg_dataset,
    main as egg_cli_main,
    run_egg_mode1_open_loop,
    run_egg_mode2_rolling,
)
from volve.opm_egg import verify_egg_obs_conservation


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
    assert m2["cv_summary"].shape[0] >= 4

    # Verify non-crossing calibrated quantiles for Ensemble CQR+ACI at H=30 and H=90.
    for h in (30, 90):
        ens = m2["predictions"][h]["Ensemble (50/25/25) CQR+ACI"]
        assert (ens["oil_P90"] >= 0.0).all()
        assert (ens["oil_P90"] <= ens["oil_P50"] + 1e-9).all()
        assert (ens["oil_P50"] <= ens["oil_P10"] + 1e-9).all()
        assert (ens["wc_P90"] >= 0.0).all()
        assert (ens["wc_P90"] <= ens["wc_P50"] + 1e-9).all()
        assert (ens["wc_P50"] <= ens["wc_P10"] + 1e-9).all()
        assert (ens["wc_P10"] <= 1.0).all()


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
