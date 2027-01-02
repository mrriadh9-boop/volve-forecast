"""CI-safe end-to-end smoke tests for ``volve.egg_benchmark``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from volve import egg_mode2
from volve.egg_benchmark import (
    _panel_to_monthly_crmp_inputs,
    _train_predict_torch_quantile,
    generate_synthetic_egg_dataset,
    run_egg_mode1_open_loop,
    run_egg_mode2_rolling,
)
from volve.egg_benchmark import main as egg_cli_main
from volve.models import SingleTargetQuantileTCN
from volve.opm_egg import EGG_PRODUCERS, verify_egg_obs_conservation


def test_egg_mode1_and_mode2_smoke_end_to_end(monkeypatch):
    ds = generate_synthetic_egg_dataset(n_prior=5, total_days=900, step_days=10, t_cut_days=600, seed=123)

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

    fits = []
    fit_weights = egg_mode2.fit_convex_blend_weights

    def capture_fit(*args, **kwargs):
        dates = kwargs["oof_dates"]
        assert (dates < kwargs["cutoff_date"]).all()
        assert kwargs["step_days"] == 10.0
        fits.append((kwargs["target"], len(dates)))
        return fit_weights(*args, **kwargs)

    monkeypatch.setattr(egg_mode2, "fit_convex_blend_weights", capture_fit)
    options = dict(
        inj_df=ds["inj_df"],
        t_cut_days=ds["t_cut_days"],
        step_days=ds["step_days"],
        seeds=(42,),
        max_epochs=2,
        n_mc_paths=200,
    )
    m2 = run_egg_mode2_rolling(ds["obs_df"], horizons_days=(30, 90), **options)
    sb2 = m2["scoreboard"]
    assert verify_egg_obs_conservation(sb2, expected_obs, tol_ksm3=1e-3) <= 1e-3
    cv_df = m2["cv_summary"]
    assert {"Last-30d Median", "Q-HistGBR", "Q-GRU", "Q-TCN", "Ensemble (raw)"}.issubset(set(cv_df["model"]))

    stack_case = "Ensemble (CV-Stack) CQR+ACI"
    for h in (30, 90):
        for case in ("Ensemble (50/25/25) CQR+ACI", stack_case):
            ens = m2["predictions"][h][case]
            for target in ("oil", "wc"):
                q = ens[[f"{target}_P90", f"{target}_P50", f"{target}_P10"]].to_numpy()
                assert np.isfinite(q).all() and (q >= 0.0).all() and (np.diff(q, axis=1) >= 0.0).all()
                if target == "wc":
                    assert (q <= 1.0).all()
            first_src = ens.sort_values(["well", "days"]).groupby("well")["cal_source"].first()
            assert (first_src != "raw").all(), f"Expected CQR+ACI warmup on Day 1 for H={h}d, got {first_src.to_dict()}"

        stack_cv = cv_df.loc[cv_df["horizon_days"].eq(h) & cv_df["model"].eq("Ensemble (CV-Stack)")]
        assert stack_cv["fold"].tolist() == [1, 2, 3]
        fit_counts = np.r_[0, stack_cv["n_rows"].cumsum().to_numpy()]
        expected_fits = [(target, n) for n in fit_counts for target in ("oil", "wc")]
        assert fits[:8] == expected_fits
        del fits[:8]

        weights = m2["stack_weights"][h]
        assert weights["candidate_names"] == ("Last-Median", "Rolling-DCA", "Q-HistGBR", "Q-GRU", "Q-TCN")
        stack_row = sb2.loc[sb2["horizon_days"].eq(h) & sb2["model"].eq(stack_case)].iloc[0]
        for target in ("oil", "wc"):
            w = np.asarray(weights[f"{target}_weights"])
            assert w.shape == (5,) and (w >= 0.0).all()
            np.testing.assert_allclose(w.sum(), 1.0, rtol=0.0, atol=1e-12)
            names, values = stack_row[f"{target}_blend_weights"].split("=")
            assert tuple(names.split("/")) == weights["candidate_names"]
            np.testing.assert_allclose([float(value) for value in values.split("/")], w, rtol=0.0, atol=1e-12)
        assert stack_case in m2["per_well"].loc[m2["per_well"]["horizon_days"].eq(h), "model"].values

        mc_info = m2["portfolio_mc"][f"H={h}d"]
        assert mc_info["mc_cum_oil_p90_ksm3"] <= mc_info["mc_cum_oil_p50_ksm3"] <= mc_info["mc_cum_oil_p10_ksm3"]
        assert np.isfinite(mc_info["mean_phi_ar1"])
        assert mc_info["width_reduction_pct"] > 0.0

    # Verify H=90d WC blend weight metadata is recorded.
    h90_ens_row = sb2.loc[(sb2["horizon_days"] == 90) & (sb2["model"] == "Ensemble (50/25/25) CQR+ACI")]
    assert not h90_ens_row.empty
    assert "0.25/0.25/0.50" in str(h90_ens_row["wc_blend_weights"].iloc[0])

    perturbed_obs = ds["obs_df"].copy()
    blind = perturbed_obs["days"] > ds["t_cut_days"]
    perturbed_obs.loc[blind, ["oil_rate_sm3d", "liq_rate_sm3d"]] *= 3.0
    perturbed_obs.loc[blind, "wc_frac"] = 0.99
    perturbed = run_egg_mode2_rolling(perturbed_obs, horizons_days=(30,), **options)
    actual = perturbed["stack_weights"][30]
    expected = m2["stack_weights"][30]
    assert actual["candidate_names"] == expected["candidate_names"]
    for target in ("oil", "wc"):
        assert np.allclose(actual[f"{target}_weights"], expected[f"{target}_weights"], atol=1e-10, rtol=0.0)


def test_egg_rolling_dca_empty_rows():
    rows = pd.DataFrame(columns=["well", "origin_days", "days", "f_oil_med3", "f_wc_med3"])
    oil, wc = egg_mode2._predict_egg_rolling_dca(pd.DataFrame(), rows, EGG_PRODUCERS)
    assert oil.shape == wc.shape == (0,)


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
    ds = generate_synthetic_egg_dataset(n_prior=4, total_days=900, step_days=10, t_cut_days=600, seed=99)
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
    assert "Ensemble (CV-Stack) CQR+ACI" in models_ex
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


def test_egg_mode1_open_loop_future_injector_perturbation_and_unsorted_fw_days():
    from volve.egg_mode1 import _fit_predict_crmp_koval_open_loop

    ds = generate_synthetic_egg_dataset(n_prior=3, total_days=900, step_days=10, t_cut_days=600, seed=61)
    obs_df = ds["obs_df"]
    inj_clean = ds["inj_df"]
    t_cut = float(ds["t_cut_days"])
    blind_days = np.array(sorted(obs_df.loc[obs_df["days"] > t_cut, "days"].unique()), dtype=np.float64)

    # Perturb post-t_cut injection rates and add a strictly post-t_cut-only injector well.
    inj_pert = inj_clean.copy()
    post_m = inj_pert["days"] > t_cut
    inj_pert.loc[post_m, "winj_rate_sm3d"] = inj_pert.loc[post_m, "winj_rate_sm3d"] * 10.0 + 5000.0
    post_only = inj_clean.loc[post_m & (inj_clean["well"] == inj_clean["well"].iloc[0])].copy()
    post_only["well"] = "INJ_POST_ONLY"
    post_only["winj_rate_sm3d"] = 9999.0
    inj_pert = pd.concat([inj_pert, post_only], ignore_index=True)

    fc_clean = _fit_predict_crmp_koval_open_loop(obs_df, inj_clean, t_cut, blind_days)
    fc_pert = _fit_predict_crmp_koval_open_loop(obs_df, inj_pert, t_cut, blind_days)

    pd.testing.assert_frame_equal(fc_clean, fc_pert, rtol=0.0, atol=0.0)
    assert np.isfinite(fc_pert["oil_P50"].to_numpy()).all()
    assert np.isfinite(fc_pert["wc_P50"].to_numpy()).all()

    # Non-30d-aligned t_cut_days where t_cut_days > fut_bins[0]*30+15 (e.g. obs stops at 600, t_cut_days=650).
    # Verify exact sorted-interpolation reference values and prove unsorted np.interp would diverge materially.
    obs_gap = obs_df.loc[(obs_df["days"] <= 600.0) | (obs_df["days"] > 650.0)].copy()
    inj_gap = inj_clean.loc[(inj_clean["days"] <= 600.0) | (inj_clean["days"] > 650.0)].copy()
    blind_gap = np.array(sorted(obs_gap.loc[obs_gap["days"] > 650.0, "days"].unique()), dtype=np.float64)
    fc_gap = _fit_predict_crmp_koval_open_loop(obs_gap, inj_gap, 650.0, blind_gap)
    assert not fc_gap.empty
    assert np.isfinite(fc_gap["oil_P50"].to_numpy()).all()
    assert (fc_gap["oil_P50"] >= 0.0).all()
    assert fc_gap["wc_P50"].between(0.0, 1.0).all()

    # Reconstruct exact CRMP+Koval monthly simulation knots for the gap case to verify sorted vs unsorted interp.
    from volve.norne_open_loop import MonthlyCRMPKovalModel

    obs_m_g, inj_m_g, cutoff_ts_g, bin_to_ts_g, step_d_g = _panel_to_monthly_crmp_inputs(obs_gap, inj_gap, 650.0)
    ref_model = MonthlyCRMPKovalModel(min_crm_active_months=4, min_koval_active_months=3)
    ref_model.fit(obs_m_g, inj_m_g, eval_wells=EGG_PRODUCERS, fit_cutoff=cutoff_ts_g)
    inj_pre_g = inj_gap.loc[(inj_gap["days"] > 0.0) & (inj_gap["days"] <= 650.0)]
    trail_g = inj_pre_g.loc[(inj_pre_g["days"] > 620.0) & (inj_pre_g["days"] <= 650.0)]
    if trail_g.empty:
        trail_g = inj_pre_g
    frozen_g = {
        w: float(trail_g.loc[trail_g["well"] == w, "winj_rate_sm3d"].mean()) for w in sorted(inj_pre_g["well"].unique())
    }
    last_b = max(bin_to_ts_g)
    max_fb = int(np.floor((float(np.max(blind_gap)) - step_d_g + 1e-9) / 30.0))
    fut_bins_g = list(range(last_b + 1, max(max_fb + 1, last_b + 2)))
    fut_inj_g, fut_obs_g = [], []
    for b in fut_bins_g:
        ts_b = bin_to_ts_g[last_b] + pd.DateOffset(months=int(b - last_b))
        row_i = {"bin_id": b, "month_start": ts_b, **{f"tot_inj_rate::{w}": v for w, v in frozen_g.items()}}
        fut_inj_g.append(row_i)
        for w in EGG_PRODUCERS:
            fut_obs_g.append(
                {
                    "well": w,
                    "bin_id": b,
                    "month_start": ts_b,
                    "days_in_period": 30.0,
                    "liq_rate_obs": np.nan,
                    "oil_rate_obs": np.nan,
                    "water_rate_obs": np.nan,
                    "wc_obs": np.nan,
                }
            )
    fc_raw_g = ref_model.predict_open_loop(
        pd.concat([obs_m_g, pd.DataFrame(fut_obs_g)], ignore_index=True),
        pd.concat([inj_m_g, pd.DataFrame(fut_inj_g)], ignore_index=True),
        eval_wells=EGG_PRODUCERS,
        t_cut=cutoff_ts_g,
        frozen_inj=True,
    )
    max_unsorted_err = 0.0
    for w in EGG_PRODUCERS:
        fw_w = fc_raw_g.loc[fc_raw_g["well"] == w].sort_values("month_start")
        w_pre = obs_gap.loc[(obs_gap["well"] == w) & (obs_gap["days"] > 0.0) & (obs_gap["days"] <= 650.0)].sort_values(
            "days"
        )
        w_tr = w_pre.loc[w_pre["days"] > 620.0]
        if w_tr.empty:
            w_tr = w_pre.tail(1)
        anc_o = float(w_tr["oil_rate_sm3d"].mean())
        anc_w = float(w_tr["wc_frac"].mean())
        fw_days_raw = np.concatenate(
            [[650.0], np.array([float(b * 30.0 + 15.0) for b in fut_bins_g[: len(fw_w)]], dtype=np.float64)]
        )
        assert fw_days_raw[0] > fw_days_raw[1], "Expected unsorted knot order before mergesort."
        o_vals_raw = np.concatenate([[anc_o], fw_w["oil_rate_sim"].fillna(0.0).to_numpy(dtype=np.float64)])
        wc_vals_raw = np.concatenate([[anc_w], fw_w["wc_sim"].fillna(0.0).to_numpy(dtype=np.float64)])
        ord_g = np.argsort(fw_days_raw, kind="mergesort")
        ref_o = np.maximum(np.interp(blind_gap, fw_days_raw[ord_g], o_vals_raw[ord_g]), 0.0)
        ref_wc = np.clip(np.interp(blind_gap, fw_days_raw[ord_g], wc_vals_raw[ord_g]), 0.0, 1.0)
        unsorted_o = np.maximum(np.interp(blind_gap, fw_days_raw, o_vals_raw), 0.0)
        max_unsorted_err = max(max_unsorted_err, float(np.max(np.abs(ref_o - unsorted_o))))

        got_w = fc_gap.loc[fc_gap["well"] == w].sort_values("days")
        np.testing.assert_allclose(got_w["oil_P50"].to_numpy(), ref_o, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(got_w["wc_P50"].to_numpy(), ref_wc, rtol=1e-12, atol=1e-12)
    assert max_unsorted_err > 10.0, f"Expected unsorted interpolation divergence > 10 Sm3/d, got {max_unsorted_err}"


def test_egg_mode1_arps_dca_finite_dedup_polyfit_and_exp_overflow_guard():
    from volve.egg_mode1 import _fit_predict_arps_dca

    # 1. Valid clean exponential decline matches analytical log-linear math exactly.
    t_clean = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dtype=np.float64)
    q0, d_rate = 500.0, -0.005
    obs_valid = pd.DataFrame(
        {
            "well": ["PROD1"] * len(t_clean),
            "days": t_clean,
            "date": pd.Timestamp("2011-01-01") + pd.to_timedelta(t_clean, unit="D"),
            "oil_rate_sm3d": q0 * np.exp(d_rate * (t_clean - t_clean[0])),
            "wc_frac": np.clip(0.10 + 0.002 * (t_clean - t_clean[0]), 0.0, 1.0),
        }
    )
    targ = np.array([70.0, 100.0], dtype=np.float64)
    out_valid = _fit_predict_arps_dca(obs_valid, origin_days=60.0, target_days=targ, wells=("PROD1",))
    expected_q = q0 * np.exp(d_rate * (targ - t_clean[0]))
    np.testing.assert_allclose(out_valid["oil_P50"].to_numpy(), expected_q, rtol=1e-10, atol=1e-10)

    # 2. Duplicate timestamps + NaN/Inf values do not raise RankWarning/LinAlgError or emit NaN/Inf.
    obs_dirty = pd.DataFrame(
        {
            "well": ["PROD1"] * 7,
            "days": [10.0, 10.0, 10.0, 10.0, 20.0, 30.0, 40.0],
            "date": pd.Timestamp("2011-01-01") + pd.to_timedelta([10, 10, 10, 10, 20, 30, 40], unit="D"),
            "oil_rate_sm3d": [100.0, np.inf, np.nan, 200.0, 180.0, -np.inf, 160.0],
            "wc_frac": [0.2, np.nan, np.inf, 0.25, 0.30, np.nan, 0.35],
        }
    )
    out_dirty = _fit_predict_arps_dca(obs_dirty, origin_days=40.0, target_days=targ, wells=("PROD1",))
    assert np.isfinite(out_dirty["oil_P50"].to_numpy()).all()
    assert (out_dirty["oil_P50"] >= 0.0).all()
    assert np.isfinite(out_dirty["wc_P50"].to_numpy()).all()
    assert out_dirty["wc_P50"].between(0.0, 1.0).all()

    # 3. Large finite rate (1e23) preserves exact finite parity (no arbitrary clip at exp(50)).
    obs_large = pd.DataFrame(
        {
            "well": ["PROD1"] * len(t_clean),
            "days": t_clean,
            "date": pd.Timestamp("2011-01-01") + pd.to_timedelta(t_clean, unit="D"),
            "oil_rate_sm3d": np.full(len(t_clean), 1e23, dtype=np.float64),
            "wc_frac": np.full(len(t_clean), 0.25, dtype=np.float64),
        }
    )
    out_large = _fit_predict_arps_dca(obs_large, origin_days=60.0, target_days=targ, wells=("PROD1",))
    np.testing.assert_allclose(out_large["oil_P50"].to_numpy(), np.full(len(targ), 1e23), rtol=1e-10, atol=0.0)

    # 4. Normal float64 underflow is preserved (exp(-1000) -> 0.0) while actual float64 overflow (>709.78) is capped.
    t_late = np.array([40000.0, 40010.0, 40020.0, 40030.0], dtype=np.float64)
    obs_overflow = pd.DataFrame(
        {
            "well": ["PROD1"] * 4,
            "days": t_late,
            "date": pd.Timestamp("2011-01-01") + pd.to_timedelta(t_late, unit="D"),
            "oil_rate_sm3d": 500.0 * np.exp(-0.02 * (t_late - t_late[0])),
            "wc_frac": [0.2, 0.22, 0.24, 0.26],
        }
    )
    # target_days=0.0 -> exp_arg ~ +806 > log(finfo.max); target_days=90000.0 -> exp_arg ~ -994 -> underflows to 0.0
    out_ovf = _fit_predict_arps_dca(
        obs_overflow,
        origin_days=40030.0,
        target_days=np.array([0.0, 90000.0], dtype=np.float64),
        wells=("PROD1",),
    )
    vals_ovf = out_ovf["oil_P50"].to_numpy()
    assert np.isfinite(vals_ovf).all()
    assert np.isclose(vals_ovf[0], float(np.exp(np.log(np.finfo(np.float64).max))), rtol=1e-12, atol=0.0)
    assert vals_ovf[1] == 0.0
