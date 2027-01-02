"""Deterministic CI-safe tests for waterflood surrogate optimization and counterfactual decks."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volve.cli import main as cli_main
from volve.egg_benchmark import _simulate_toy_egg_summary
from volve.opm_egg import (
    EGG_INJECTORS,
    EGG_PRODUCERS,
    EGG_START_DATE,
    build_egg_counterfactual_deck,
    build_egg_realization_deck,
    evaluate_egg_counterfactual_policies,
    generate_egg_injection_schedule,
    synthesize_observed_egg_panel,
    verify_counterfactual_deck_causality,
)
from volve.optimize import (
    OptimizationConfig,
    WaterfloodSurrogateEnsemble,
    optimize_waterflood_allocation,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_asymmetric_toy_twin(
    total_days: int = 1800,
    step_days: int = 10,
    t_cut_days: int = 1080,
    seed: int = 101,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Build an asymmetric 2-producer, 2-injector toy reservoir where one channel wastes water.

    I1 connects primarily to P1 (high wc_speed -> already watered out by T_cut).
    I2 connects primarily to P2 (low wc_speed -> fresh oil remaining).
    """
    sched = generate_egg_injection_schedule(
        start_date=EGG_START_DATE,
        total_days=total_days,
        step_days=step_days,
        change_interval_days=120,
        seed=seed,
        min_rate_sm3d=40.0,
        max_rate_sm3d=120.0,
        injectors=("I1", "I2"),
    )
    # Bias pre-cutoff injection slightly toward the watered-out injector I1 so frozen != optimal.
    pre_trail = (sched["days"] > t_cut_days - 60) & (sched["days"] <= t_cut_days)
    sched.loc[pre_trail, "I1"] = 100.0
    sched.loc[pre_trail, "I2"] = 60.0

    conn = np.array(
        [
            [0.90, 0.08],  # P1: strongly connected to I1 (watered out)
            [0.08, 0.90],  # P2: strongly connected to I2 (oil-rich)
        ],
        dtype=np.float64,
    )
    # Custom summary with asymmetric wc_speed per producer.
    days = sched["days"].to_numpy(dtype=np.float64)
    dates = pd.to_datetime(sched["date"]).astype("datetime64[ns]").to_numpy()
    n_steps = len(days)
    dt_arr = np.zeros(n_steps, dtype=np.float64)
    dt_arr[1:] = np.maximum(np.diff(days), 0.0)
    alpha = float(np.exp(-float(step_days) / 80.0))
    inj_mat = sched[["I1", "I2"]].to_numpy(dtype=np.float64)

    data = {"days": days, "date": dates, "WWIR:I1": inj_mat[:, 0], "WWIR:I2": inj_mat[:, 1]}
    fopr = np.zeros(n_steps, dtype=np.float64)
    fwpr = np.zeros(n_steps, dtype=np.float64)
    for p_idx, (prod, wc_spd, pv, k_val) in enumerate((("P1", 8.0, 50000.0, 3.0), ("P2", 0.55, 220000.0, 2.2))):
        q_state = 80.0
        cum_alloc = 0.0
        q_o = np.zeros(n_steps, dtype=np.float64)
        q_w = np.zeros(n_steps, dtype=np.float64)
        q_l = np.zeros(n_steps, dtype=np.float64)
        wc_arr = np.zeros(n_steps, dtype=np.float64)
        for s in range(n_steps):
            drive = float(np.dot(conn[p_idx], inj_mat[s]))
            q_state = alpha * q_state + (1.0 - alpha) * drive
            q_l[s] = max(q_state, 5.0)
            cum_alloc += drive * dt_arr[s]
            x = max((cum_alloc / pv) * wc_spd - (0.05 if p_idx == 0 else 0.45), 0.0)
            if x <= 0.0:
                wc_s = 0.02
            else:
                num = k_val * np.sqrt(x)
                wc_s = float(np.clip(num / (1.0 + num), 0.02, 0.96))
            wc_arr[s] = wc_s
            q_w[s] = q_l[s] * wc_s
            q_o[s] = q_l[s] * (1.0 - wc_s)
        data[f"WOPR:{prod}"] = q_o
        data[f"WWPR:{prod}"] = q_w
        data[f"WLPR:{prod}"] = q_l
        data[f"WWCT:{prod}"] = wc_arr
        fopr += q_o
        fwpr += q_w
    data["FOPR"] = fopr
    data["FWPR"] = fwpr
    summary = pd.DataFrame(data)
    obs_df, inj_df = synthesize_observed_egg_panel(
        summary, seed=seed, oil_noise_rel=0.01, wc_noise_abs=0.005, producers=("P1", "P2"), injectors=("I1", "I2")
    )
    return obs_df, inj_df, sched, conn


def _simulate_asymmetric_truth(
    sched_df: pd.DataFrame,
    conn: np.ndarray,
    step_days: float = 10.0,
) -> pd.DataFrame:
    days = sched_df["days"].to_numpy(dtype=np.float64)
    dates = pd.to_datetime(sched_df["date"]).astype("datetime64[ns]").to_numpy()
    n_steps = len(days)
    dt_arr = np.zeros(n_steps, dtype=np.float64)
    dt_arr[1:] = np.maximum(np.diff(days), 0.0)
    alpha = float(np.exp(-float(step_days) / 80.0))
    inj_mat = sched_df[["I1", "I2"]].to_numpy(dtype=np.float64)
    data = {"days": days, "date": dates, "WWIR:I1": inj_mat[:, 0], "WWIR:I2": inj_mat[:, 1]}
    for p_idx, (prod, wc_spd, pv, k_val) in enumerate((("P1", 8.0, 50000.0, 3.0), ("P2", 0.55, 220000.0, 2.2))):
        q_state = 80.0
        cum_alloc = 0.0
        q_o = np.zeros(n_steps, dtype=np.float64)
        q_w = np.zeros(n_steps, dtype=np.float64)
        for s in range(n_steps):
            drive = float(np.dot(conn[p_idx], inj_mat[s]))
            q_state = alpha * q_state + (1.0 - alpha) * drive
            q_l = max(q_state, 5.0)
            cum_alloc += drive * dt_arr[s]
            x = max((cum_alloc / pv) * wc_spd - (0.05 if p_idx == 0 else 0.45), 0.0)
            wc_s = 0.02 if x <= 0.0 else float(np.clip((k_val * np.sqrt(x)) / (1.0 + k_val * np.sqrt(x)), 0.02, 0.96))
            q_w[s] = q_l * wc_s
            q_o[s] = q_l * (1.0 - wc_s)
        data[f"WOPR:{prod}"] = q_o
        data[f"WWPR:{prod}"] = q_w
    return pd.DataFrame(data)


def _write_minimal_base_egg_deck(path: Path) -> Path:
    path.write_text(
        "\n".join(
            [
                "RUNSPEC",
                "DIMENS",
                "  60 60 7 /",
                "GRID",
                "INCLUDE",
                "  'mDARCY.INC' /",
                "SUMMARY",
                "SCHEDULE",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# Surrogate Fitting, Mass Balance & T_cut Anchor Continuity
# ---------------------------------------------------------------------------


def test_surrogate_mass_balance_and_tcut_anchor() -> None:
    obs_df, inj_df, _sched, _conn = _make_asymmetric_toy_twin()
    cfg = OptimizationConfig(horizon_days=720, step_days=10.0, n_bootstrap=6, seed=42)
    ens = WaterfloodSurrogateEnsemble().fit(obs_df, inj_df, cutoff=1080, config=cfg)

    assert ens.is_fitted
    assert len(ens.members) == 6
    for m in ens.members:
        for iw in ens.injectors:
            col_sum = sum(m.f_weights[p][iw] for p in ens.producers)
            assert col_sum <= 1.0 + 1e-9
            for p in ens.producers:
                assert 0.0 <= m.f_weights[p][iw] <= 1.0
        for p in ens.producers:
            assert 5.0 <= m.tau_days[p] <= 180.0
            assert 1.05 <= m.K_val[p] <= 40.0
            assert 0.5 <= m.wor_beta[p] <= 6.0
            assert m.V_p[p] > 0.0
            assert m.cum_liq_0[p] > 0.0

    conn_df = ens.to_connectivity_df()
    assert {"wor_beta_mean", "wor_beta_std", "cum_liq_0_sm3"}.issubset(conn_df.columns)

    # Zero-step simulation anchor continuity: starting liquid rate matches trailing 30d mean.
    frozen = np.array([[ens.frozen_inj_rates[iw] for iw in ens.injectors]])
    sim0 = ens.simulate_schedule(frozen, np.array([1e-6]))
    m0 = ens.members[0]
    for pj, p in enumerate(ens.producers):
        q_step = float(sim0["oil_traj"][0, 0, pj] + sim0["wat_traj"][0, 0, pj])
        assert q_step == pytest.approx(m0.q_liq_0[p], rel=1e-4, abs=1e-2)


# ---------------------------------------------------------------------------
# Strict Pre-Cutoff Future-Perturbation Zero-Leakage Test
# ---------------------------------------------------------------------------


def test_optimize_future_perturbation_zero_leakage() -> None:
    obs_df, inj_df, _sched, _conn = _make_asymmetric_toy_twin()
    t_cut = 1080

    obs_pert = obs_df.copy()
    m_o = obs_pert["days"] > t_cut
    obs_pert.loc[m_o, "oil_rate_sm3d"] *= 10.0
    obs_pert.loc[m_o, "wat_rate_sm3d"] *= 10.0
    obs_pert.loc[m_o, "liq_rate_sm3d"] *= 10.0
    inj_pert = inj_df.copy()
    inj_pert.loc[inj_pert["days"] > t_cut, "winj_rate_sm3d"] *= 10.0

    cfg = OptimizationConfig(horizon_days=720, step_days=10.0, n_bootstrap=5, seed=77, risk_aversion=0.5)
    res_clean = optimize_waterflood_allocation(obs_df, inj_df, cutoff=t_cut, config=cfg)
    res_pert = optimize_waterflood_allocation(obs_pert, inj_pert, cutoff=t_cut, config=cfg)

    pd.testing.assert_frame_equal(res_clean.connectivity_df, res_pert.connectivity_df, rtol=1e-10, atol=1e-10)
    pd.testing.assert_frame_equal(res_clean.optimal_schedule_df, res_pert.optimal_schedule_df, rtol=1e-10, atol=1e-10)
    for k in ("optimized_oil_mean_ksm3", "optimized_oil_p90_ksm3", "baseline_oil_mean_ksm3"):
        assert res_clean.surrogate_summary[k] == pytest.approx(res_pert.surrogate_summary[k], rel=1e-10, abs=1e-10)


# ---------------------------------------------------------------------------
# Hard Constraints: Bounds, Capacity & Staged Ramp Cap
# ---------------------------------------------------------------------------


def test_optimize_hard_constraints_staged_ramp_and_capacity() -> None:
    obs_df, inj_df, _sched, _conn = _make_asymmetric_toy_twin()
    cfg = OptimizationConfig(
        horizon_days=720,
        step_days=10.0,
        n_control_blocks=4,
        inj_min_sm3d=40.0,
        inj_max_sm3d=120.0,
        total_inj_cap_sm3d=160.0,
        max_ramp_sm3d=15.0,
        risk_aversion=0.5,
        n_bootstrap=6,
        seed=2026,
    )
    res = optimize_waterflood_allocation(obs_df, inj_df, cutoff=1080, config=cfg)
    sched = res.optimal_schedule_df
    assert len(sched) == 4
    rates = sched[list(res.injectors)].to_numpy(dtype=np.float64)
    assert np.all(rates >= 40.0 - 1e-6)
    assert np.all(rates <= 120.0 + 1e-6)
    assert np.all(np.sum(rates, axis=1) <= 160.0 + 1e-6)
    for k in range(1, 4):
        assert np.all(np.abs(rates[k] - rates[k - 1]) <= 15.0 + 1e-6)
    assert res.surrogate_summary["optimized_risk_obj_ksm3"] >= res.surrogate_summary["baseline_risk_obj_ksm3"] - 1e-9


# ---------------------------------------------------------------------------
# Independent Synthetic Twin Verification
# ---------------------------------------------------------------------------


def test_optimizer_beats_frozen_and_equal_on_asymmetric_twin() -> None:
    obs_df, inj_df, sched_base, conn = _make_asymmetric_toy_twin()
    t_cut = 1080
    cfg = OptimizationConfig(
        horizon_days=720,
        step_days=10.0,
        n_control_blocks=1,
        inj_min_sm3d=40.0,
        inj_max_sm3d=120.0,
        total_inj_cap_sm3d=160.0,
        risk_aversion=0.5,
        n_bootstrap=8,
        seed=2026,
    )
    opt_res = optimize_waterflood_allocation(obs_df, inj_df, cutoff=t_cut, config=cfg)

    def _build_sched(rates_i1_i2: tuple[float, float]) -> pd.DataFrame:
        s = sched_base[["days", "date", "I1", "I2"]].copy()
        s.loc[s["days"] > t_cut, "I1"] = rates_i1_i2[0]
        s.loc[s["days"] > t_cut, "I2"] = rates_i1_i2[1]
        return s

    frozen_rates = (opt_res.frozen_rates_sm3d["I1"], opt_res.frozen_rates_sm3d["I2"])
    equal_rates = (80.0, 80.0)
    opt_rates = (
        float(opt_res.optimal_schedule_df["I1"].iloc[0]),
        float(opt_res.optimal_schedule_df["I2"].iloc[0]),
    )
    summaries = {
        "Frozen Pre-T_cut": _simulate_asymmetric_truth(_build_sched(frozen_rates), conn),
        "Equal Allocation": _simulate_asymmetric_truth(_build_sched(equal_rates), conn),
        "Optimized": _simulate_asymmetric_truth(_build_sched(opt_rates), conn),
    }
    eval_df = evaluate_egg_counterfactual_policies(
        summaries,
        baseline_key="Frozen Pre-T_cut",
        t_cut_days=t_cut,
        water_cost_ratio=0.05,
        producers=("P1", "P2"),
        injectors=("I1", "I2"),
    )
    oil_map = dict(zip(eval_df["policy"], eval_df["cum_oil_ksm3"], strict=True))
    assert opt_rates[1] > opt_rates[0]  # Shifts water to oil-rich I2
    assert oil_map["Optimized"] > oil_map["Frozen Pre-T_cut"]
    assert oil_map["Optimized"] > oil_map["Equal Allocation"]
    assert (eval_df["pre_tcut_drift_ksm3"] <= 1e-10).all()


# ---------------------------------------------------------------------------
# Counterfactual Deck Builder, Causality Verifier & Conservation Tests
# ---------------------------------------------------------------------------


def test_counterfactual_deck_builder_and_verifier(tmp_path: Path) -> None:
    base_deck = _write_minimal_base_egg_deck(tmp_path / "base.DATA")
    perm_inc = tmp_path / "mDARCY.INC"
    perm_inc.write_text("PERMX\n  100 /\n", encoding="utf-8")
    sched = generate_egg_injection_schedule(total_days=240, step_days=10, change_interval_days=60, seed=5)
    t_cut = 120
    ref_deck = tmp_path / "ref_frozen.DATA"
    build_egg_realization_deck(base_deck, perm_inc, ref_deck, sched, t_cut_days=t_cut, frozen_post_tcut=True)

    post_df = sched.loc[sched["days"] > t_cut, ["days", "date", *EGG_INJECTORS]].copy()
    for iw in EGG_INJECTORS:
        post_df[iw] = 80.0
    cf_deck = tmp_path / "cf_ok.DATA"
    build_egg_counterfactual_deck(base_deck, perm_inc, cf_deck, sched, post_df, t_cut_days=t_cut)

    rep = verify_counterfactual_deck_causality(cf_deck, ref_deck, total_inj_cap_sm3d=640.0)
    assert rep["ok"] is True
    assert rep["n_post_wconinje_blocks"] >= 1

    # Post-T_cut WCONHIST fails
    bad_hist = tmp_path / "cf_wconhist.DATA"
    bad_hist.write_text(cf_deck.read_text(encoding="utf-8").replace("END", "WCONHIST\n/\nEND"), encoding="utf-8")
    with pytest.raises(AssertionError, match="WCONHIST"):
        verify_counterfactual_deck_causality(bad_hist, ref_deck, total_inj_cap_sm3d=640.0)

    # Over-capacity rate fails
    with pytest.raises(AssertionError, match="exceeds capacity"):
        verify_counterfactual_deck_causality(cf_deck, ref_deck, total_inj_cap_sm3d=600.0)

    # Equality check passes at exact 640.0 and fails when total < 680.0
    rep_eq = verify_counterfactual_deck_causality(cf_deck, ref_deck, total_inj_cap_sm3d=640.0, equality_total_inj=True)
    assert rep_eq["ok"] is True
    with pytest.raises(AssertionError, match="equality cap"):
        verify_counterfactual_deck_causality(cf_deck, ref_deck, total_inj_cap_sm3d=680.0, equality_total_inj=True)

    # Out-of-bounds rate fails
    with pytest.raises(AssertionError, match="outside bounds"):
        verify_counterfactual_deck_causality(cf_deck, ref_deck, total_inj_cap_sm3d=800.0, inj_min_sm3d=90.0)

    # Altered pre-T_cut line fails
    tampered = tmp_path / "cf_tampered.DATA"
    # Specifically alter first WCONINJE numeric rate
    parts = cf_deck.read_text(encoding="utf-8").splitlines()
    for idx, ln in enumerate(parts):
        if "'INJECT1' 'WATER' 'OPEN' 'RATE'" in ln:
            parts[idx] = "  'INJECT1' 'WATER' 'OPEN' 'RATE' 999.999 1* 500.0 /"
            break
    tampered.write_text("\n".join(parts) + "\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="Pre-T_cut deck mismatch"):
        verify_counterfactual_deck_causality(tampered, ref_deck, total_inj_cap_sm3d=640.0)


def test_evaluate_egg_counterfactual_policies_catches_pre_tcut_drift() -> None:
    sched = generate_egg_injection_schedule(total_days=200, step_days=10, change_interval_days=50, seed=3)
    conn = np.full((len(EGG_PRODUCERS), len(EGG_INJECTORS)), 0.12)
    s_base = _simulate_toy_egg_summary(
        sched, perm_scale=1.0, conn_matrix=conn, tau_days=100.0, wc_speed=1.0, koval_k=2.5
    )
    s_drift = s_base.copy()
    s_drift.loc[s_drift["days"] <= 100, "WOPR:PROD1"] *= 1.05
    with pytest.raises(AssertionError, match="conservation violated"):
        evaluate_egg_counterfactual_policies({"base": s_base, "drift": s_drift}, baseline_key="base", t_cut_days=100)


# ---------------------------------------------------------------------------
# CLI Subcommand Tests
# ---------------------------------------------------------------------------


def test_cli_optimize_subcommand_end_to_end_and_help(tmp_path: Path) -> None:
    obs_df, inj_df, _sched, _conn = _make_asymmetric_toy_twin()
    p_csv = tmp_path / "opt_prod.csv"
    i_csv = tmp_path / "opt_inj.csv"
    obs_df[["date", "well", "oil_rate_sm3d", "wat_rate_sm3d"]].rename(
        columns={"oil_rate_sm3d": "oil_rate", "wat_rate_sm3d": "water_rate"}
    ).to_csv(p_csv, index=False)
    inj_df[["date", "well", "winj_rate_sm3d"]].rename(columns={"winj_rate_sm3d": "water_inj_rate"}).to_csv(
        i_csv, index=False
    )
    out_dir = tmp_path / "opt_out"

    with pytest.raises(SystemExit) as exc:
        cli_main(["optimize", "--help"])
    assert exc.value.code == 0

    cli_main(
        [
            "optimize",
            "--csv",
            str(p_csv),
            "--injectors-csv",
            str(i_csv),
            "--horizon",
            "360",
            "--blocks",
            "2",
            "--n-bootstrap",
            "4",
            "--output-dir",
            str(out_dir),
        ]
    )
    for fname in (
        "optimal_schedule.csv",
        "connectivity_bootstrap.csv",
        "member_outcomes.csv",
        "optimization_summary.json",
    ):
        assert (out_dir / fname).exists(), f"Missing {fname}"
    summary = json.loads((out_dir / "optimization_summary.json").read_text(encoding="utf-8"))
    assert summary["n_control_blocks"] == 2

    proc = subprocess.run(
        [sys.executable, "-m", "volve.cli", "optimize", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--total-inj-cap" in proc.stdout


def test_crmp_bases_lfilter_parity_and_point_estimate_only() -> None:
    from volve.optimize import _crmp_bases

    rng = np.random.default_rng(123)
    t_len, n_inj = 45, 3
    inj_mat = rng.uniform(20.0, 120.0, size=(t_len, n_inj))
    dt_uniform = np.full(t_len, 10.0, dtype=np.float64)
    dt_loop_ref = dt_uniform.copy()
    dt_loop_ref[1::2] = 7.5
    dt_loop_ref[2::2] = 12.5
    tau = 85.0

    # Manual exact reference loops (uniform and genuinely non-uniform dt).
    a_ref = float(np.exp(-10.0 / tau))
    e_ref = np.empty(t_len, dtype=np.float64)
    b_ref = np.zeros((t_len, n_inj), dtype=np.float64)
    e_ref[0] = 1.0
    for k in range(1, t_len):
        e_ref[k] = e_ref[k - 1] * a_ref
        b_ref[k] = b_ref[k - 1] * a_ref + (1.0 - a_ref) * inj_mat[k]

    e_loop_ref = np.empty(t_len, dtype=np.float64)
    b_loop_ref = np.zeros((t_len, n_inj), dtype=np.float64)
    e_loop_ref[0] = 1.0
    for k in range(1, t_len):
        a_k = float(np.exp(-dt_loop_ref[k] / tau))
        e_loop_ref[k] = e_loop_ref[k - 1] * a_k
        b_loop_ref[k] = b_loop_ref[k - 1] * a_k + (1.0 - a_k) * inj_mat[k]

    e_fast, b_fast = _crmp_bases(dt_uniform, inj_mat, tau)
    np.testing.assert_allclose(e_fast, e_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(b_fast, b_ref, rtol=1e-11, atol=1e-11)

    e_var, b_var = _crmp_bases(dt_loop_ref, inj_mat, tau)
    np.testing.assert_allclose(e_var, e_loop_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(b_var, b_loop_ref, rtol=1e-11, atol=1e-11)

    # point_estimate_only optimizes member 0 while returning full n_bootstrap member outcomes.
    obs_df, inj_df, _sched, _conn = _make_asymmetric_toy_twin()
    cfg = OptimizationConfig(
        horizon_days=360,
        step_days=10.0,
        n_bootstrap=6,
        risk_aversion=0.0,
        point_estimate_only=True,
        seed=2026,
    )
    res = optimize_waterflood_allocation(obs_df, inj_df, cutoff=1080, config=cfg)
    assert len(res.member_outcomes_df) == 6
    assert res.surrogate_summary["optimized_risk_obj_ksm3"] == pytest.approx(
        float(res.member_outcomes_df["optimized_net_value_ksm3"].iloc[0]), rel=1e-12, abs=1e-12
    )


def test_gentil_and_koval_modes_equality_vs_throttling() -> None:
    obs_df, inj_df, _sched, _conn = _make_asymmetric_toy_twin()
    # Invalid fractional_flow_model rejected
    with pytest.raises(ValueError, match="fractional_flow_model"):
        OptimizationConfig(fractional_flow_model="invalid")

    # Default gentil_wor with equality_total_inj=True preserves exact total injection
    cfg_g = OptimizationConfig(
        horizon_days=360,
        step_days=10.0,
        n_control_blocks=2,
        total_inj_cap_sm3d=160.0,
        fractional_flow_model="gentil_wor",
        equality_total_inj=True,
        n_bootstrap=5,
        seed=2026,
    )
    res_g = optimize_waterflood_allocation(obs_df, inj_df, cutoff=1080, config=cfg_g)
    for tot in res_g.optimal_schedule_df["total_inj_sm3d"].to_numpy(dtype=np.float64):
        assert abs(tot - 160.0) <= 1e-5

    # koval mode with equality_total_inj=True also preserves exact total injection
    cfg_k = OptimizationConfig(
        horizon_days=360,
        step_days=10.0,
        n_control_blocks=1,
        total_inj_cap_sm3d=160.0,
        fractional_flow_model="koval",
        equality_total_inj=True,
        n_bootstrap=5,
        seed=2026,
    )
    res_k = optimize_waterflood_allocation(obs_df, inj_df, cutoff=1080, config=cfg_k)
    assert abs(float(res_k.optimal_schedule_df["total_inj_sm3d"].iloc[0]) - 160.0) <= 1e-5

    # equality_total_inj=False allows throttling below cap under high water disposal cost
    cfg_t = OptimizationConfig(
        horizon_days=360,
        step_days=10.0,
        n_control_blocks=1,
        total_inj_cap_sm3d=200.0,
        water_cost_ratio=2.0,
        fractional_flow_model="gentil_wor",
        equality_total_inj=False,
        n_bootstrap=5,
        seed=2026,
    )
    res_t = optimize_waterflood_allocation(obs_df, inj_df, cutoff=1080, config=cfg_t)
    assert float(res_t.optimal_schedule_df["total_inj_sm3d"].iloc[0]) < 200.0 - 1e-3
    assert (
        res_t.surrogate_summary["optimized_risk_obj_ksm3"] >= res_t.surrogate_summary["baseline_risk_obj_ksm3"] - 1e-9
    )


# ---------------------------------------------------------------------------
# Sprint 3A Targeted Regression Tests (B-01, B-02, B-07, B-08)
# ---------------------------------------------------------------------------


def test_b01_koval_use_alloc_simulation_parity() -> None:
    from volve.optimize import _koval_fw_vec

    obs_df, inj_df, _sched, _conn = _make_asymmetric_toy_twin()
    cfg = OptimizationConfig(
        horizon_days=120,
        step_days=10.0,
        n_bootstrap=2,
        seed=42,
        fractional_flow_model="koval",
    )
    ens = WaterfloodSurrogateEnsemble().fit(obs_df, inj_df, cutoff=1080, config=cfg)

    # Choose injection rates far from equilibrium q_liq_0 so drive != q_liq across steps.
    inj_rates = np.array(
        [[180.0, 20.0], [160.0, 30.0], [190.0, 15.0], [170.0, 25.0], [150.0, 35.0], [180.0, 20.0]],
        dtype=np.float64,
    )
    dt_steps = np.full(len(inj_rates), 10.0, dtype=np.float64)
    # Place initial dimensionless times firmly inside the Koval transition zone (1/K, K).
    ens._td0_mat[:] = 1.0 / np.maximum(ens._k_mat, 1.0 + 1e-6) + 0.08

    def _manual_koval(use_alloc: bool) -> tuple[np.ndarray, np.ndarray]:
        n_boot, n_prod = ens._tau.shape
        q_liq = ens._q0_mat.copy()
        td = ens._td0_mat.copy()
        cum_oil = np.zeros((n_boot, n_prod), dtype=np.float64)
        cum_wat = np.zeros((n_boot, n_prod), dtype=np.float64)
        for s in range(len(dt_steps)):
            dt_s = float(dt_steps[s])
            i_s = np.maximum(inj_rates[s], 0.0)
            drive = np.einsum("bpi,i->bp", ens._f_mat, i_s)
            a = np.exp(-dt_s / np.maximum(ens._tau, 1e-6))
            q_liq = np.maximum(q_liq * a + (1.0 - a) * drive, 0.0)
            d_w = np.maximum(drive, 0.0) * dt_s if use_alloc else q_liq * dt_s
            td = td + d_w / np.maximum(ens._vp_mat, 1.0)
            fw = _koval_fw_vec(td, ens._k_mat)
            cum_oil += q_liq * (1.0 - fw) * dt_s / 1000.0
            cum_wat += q_liq * fw * dt_s / 1000.0
        return np.sum(cum_oil, axis=1), np.sum(cum_wat, axis=1)

    ens._use_alloc[:] = True
    sim_alloc = ens.simulate_schedule(inj_rates, dt_steps, fractional_flow_model="koval")
    exp_oil_alloc, exp_wat_alloc = _manual_koval(use_alloc=True)
    np.testing.assert_allclose(sim_alloc["cum_oil_ksm3"], exp_oil_alloc, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sim_alloc["cum_wat_ksm3"], exp_wat_alloc, rtol=1e-12, atol=1e-12)

    ens._use_alloc[:] = False
    sim_liq = ens.simulate_schedule(inj_rates, dt_steps, fractional_flow_model="koval")
    exp_oil_liq, exp_wat_liq = _manual_koval(use_alloc=False)
    np.testing.assert_allclose(sim_liq["cum_oil_ksm3"], exp_oil_liq, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sim_liq["cum_wat_ksm3"], exp_wat_liq, rtol=1e-12, atol=1e-12)

    assert not np.allclose(sim_alloc["cum_oil_ksm3"], sim_liq["cum_oil_ksm3"], rtol=1e-4, atol=1e-4)
    assert not np.allclose(sim_alloc["cum_wat_ksm3"], sim_liq["cum_wat_ksm3"], rtol=1e-4, atol=1e-4)


def test_b02_string_vs_numeric_cutoff_parity_shifted_origin() -> None:
    obs_df, inj_df, _sched, _conn = _make_asymmetric_toy_twin()
    obs_s = obs_df.copy()
    inj_s = inj_df.copy()
    obs_s["days"] = obs_s["days"] + 50.0
    inj_s["days"] = inj_s["days"] + 50.0

    cut_d = 1080.0 + 50.0
    cut_date = pd.Timestamp(obs_s.loc[obs_s["days"] == cut_d, "date"].iloc[0]).strftime("%Y-%m-%d")
    cfg = OptimizationConfig(horizon_days=360, step_days=10.0, n_bootstrap=3, seed=19)

    ens_num = WaterfloodSurrogateEnsemble().fit(obs_s, inj_s, cutoff=cut_d, config=cfg)
    ens_str = WaterfloodSurrogateEnsemble().fit(obs_s, inj_s, cutoff=cut_date, config=cfg)

    assert ens_num.cutoff_days == pytest.approx(ens_str.cutoff_days, rel=1e-9, abs=1e-9)
    assert ens_num.producers == ens_str.producers
    assert ens_num.injectors == ens_str.injectors
    for iw in ens_num.injectors:
        assert ens_num.frozen_inj_rates[iw] == pytest.approx(ens_str.frozen_inj_rates[iw], rel=1e-9, abs=1e-9)
    np.testing.assert_allclose(ens_num._tau, ens_str._tau, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(ens_num._f_mat, ens_str._f_mat, rtol=1e-9, atol=1e-9)

    inj_bad = inj_s.copy()
    inj_bad["days"] = inj_bad["days"] + 5.0
    with pytest.raises(ValueError, match="Inconsistent 'days' origin"):
        WaterfloodSurrogateEnsemble().fit(obs_s, inj_bad, cutoff=cut_date, config=cfg)


def test_b07_slsqp_convergence_metadata_and_post_projection_ranking(monkeypatch: pytest.MonkeyPatch) -> None:
    from scipy.optimize import OptimizeResult

    import volve.optimize as opt_mod
    from volve.optimize import _crmp_bases

    obs_df, inj_df, _sched, _conn = _make_asymmetric_toy_twin()
    cfg = OptimizationConfig(horizon_days=360, step_days=10.0, n_bootstrap=3, seed=42)
    res = optimize_waterflood_allocation(obs_df, inj_df, cutoff=1080, config=cfg)
    for conv_key, tot_key in (
        ("crmp_converged_count", "crmp_total_fits"),
        ("koval_converged_count", "koval_total_fits"),
        ("opt_converged_starts", "opt_total_starts"),
    ):
        assert conv_key in res.surrogate_summary
        assert tot_key in res.surrogate_summary
        conv = res.surrogate_summary[conv_key]
        tot = res.surrogate_summary[tot_key]
        assert tot >= 1
        assert 0 <= conv <= tot

    # Build a small noiseless 2-producer, 2-injector CRMP dataset.
    t_len = 30
    dt_vec = np.full(t_len, 10.0, dtype=np.float64)
    rng = np.random.default_rng(7)
    i_mat = rng.uniform(30.0, 120.0, size=(t_len, 2))
    tau_true = np.array([60.0, 80.0], dtype=np.float64)
    f_true = np.array([[0.7, 0.2], [0.2, 0.7]], dtype=np.float64)
    q0_true = np.array([70.0, 75.0], dtype=np.float64)
    q_mat = np.zeros((t_len, 2), dtype=np.float64)
    for pj in range(2):
        e_v, b_m = _crmp_bases(dt_vec, i_mat, float(tau_true[pj]))
        q_mat[:, pj] = q0_true[pj] * e_v + b_m @ f_true[pj]
    valid_mask = np.ones((t_len, 2), dtype=bool)
    w_step = np.ones(t_len, dtype=np.float64)
    q_scales = np.median(q_mat, axis=0)

    # First candidate is infeasible (column sum = 1.9 > 1.0) with fake low res.fun and success=False.
    x_infeas = np.concatenate([tau_true / 100.0, q0_true / q_scales, np.array([0.95, 0.95, 0.95, 0.95])])
    # Second candidate is exact feasible optimum with fake high res.fun and success=True.
    x_feas = np.concatenate([tau_true / 100.0, q0_true / q_scales, f_true.ravel()])
    mock_results = iter(
        [
            OptimizeResult(x=x_infeas, fun=-1e9, success=False, status=8, message="mock infeasible fail"),
            OptimizeResult(x=x_feas, fun=1e9, success=True, status=0, message="mock feasible ok"),
        ]
    )
    monkeypatch.setattr(opt_mod, "minimize", lambda *args, **kwargs: next(mock_results))
    diag: dict = {}
    tau_out, q0_out, f_out = WaterfloodSurrogateEnsemble._fit_crmp_coupled(
        dt_vec,
        i_mat,
        q_mat,
        valid_mask,
        w_step,
        q_scales,
        l2_f_reg=0.0,
        init_tau=None,
        init_q0=None,
        init_f=f_true,
        is_point=True,
        diag=diag,
    )
    np.testing.assert_allclose(f_out, f_true, atol=1e-9)
    np.testing.assert_allclose(tau_out, tau_true, atol=1e-9)
    np.testing.assert_allclose(q0_out, q0_true, atol=1e-9)
    assert diag["crmp_converged"] == 1
    assert diag["crmp_total"] == 1

    # When the winning candidate has success=False, a UserWarning must be emitted.
    monkeypatch.setattr(
        opt_mod,
        "minimize",
        lambda *args, **kwargs: OptimizeResult(
            x=x_feas, fun=0.0, success=False, status=9, message="mock non-converged winner"
        ),
    )
    diag_warn: dict = {}
    with pytest.warns(UserWarning, match="did not report convergence"):
        WaterfloodSurrogateEnsemble._fit_crmp_coupled(
            dt_vec,
            i_mat,
            q_mat,
            valid_mask,
            w_step,
            q_scales,
            l2_f_reg=0.0,
            init_tau=tau_true,
            init_q0=q0_true,
            init_f=f_true,
            is_point=False,
            diag=diag_warn,
        )
    assert diag_warn["crmp_converged"] == 0
    assert diag_warn["crmp_total"] == 1


def test_b08_max_ramp_block0_and_zero_surrogate_mutation() -> None:
    obs_df, inj_df, _sched, _conn = _make_asymmetric_toy_twin()
    fit_cfg = OptimizationConfig(
        horizon_days=360,
        step_days=10.0,
        n_bootstrap=4,
        seed=2026,
        water_cost_ratio=0.0,
        fractional_flow_model="gentil_wor",
    )
    surrogate = WaterfloodSurrogateEnsemble().fit(obs_df, inj_df, cutoff=1080, config=fit_cfg)

    for k_blocks in (1, 2):
        cfg = OptimizationConfig(
            horizon_days=360,
            step_days=10.0,
            n_control_blocks=k_blocks,
            inj_min_sm3d=40.0,
            inj_max_sm3d=120.0,
            total_inj_cap_sm3d=160.0,
            max_ramp_sm3d=5.0,
            water_cost_ratio=0.25,
            fractional_flow_model="koval",
            n_bootstrap=4,
            seed=2026,
        )
        res = optimize_waterflood_allocation(obs_df, inj_df, cutoff=1080, config=cfg, surrogate=surrogate)
        rates = res.optimal_schedule_df[list(res.injectors)].to_numpy(dtype=np.float64)
        frozen = np.array([res.frozen_rates_sm3d[w] for w in res.injectors], dtype=np.float64)
        assert np.all(np.abs(rates[0] - frozen) <= 5.0 + 1e-6)
        if k_blocks == 2:
            assert np.all(np.abs(rates[1] - rates[0]) <= 5.0 + 1e-6)

    assert surrogate.water_cost_ratio == 0.0
    assert surrogate.fractional_flow_model == "gentil_wor"


# ---------------------------------------------------------------------------
# Per-Injector Bounds, Validation Errors & FieldDataset Auto-Cutoff Tests
# ---------------------------------------------------------------------------


def test_optimize_per_injector_bounds_and_validation_errors() -> None:
    obs_df, inj_df, _sched, _conn = _make_asymmetric_toy_twin()

    # Unfitted surrogate rejected
    with pytest.raises(ValueError, match="not fitted"):
        optimize_waterflood_allocation(obs_df, inj_df, cutoff=1080, surrogate=WaterfloodSurrogateEnsemble())

    # Infeasible capacity: sum(inj_min) > total_inj_cap_sm3d
    cfg_min_infeas = OptimizationConfig(
        horizon_days=360,
        step_days=10.0,
        inj_min_sm3d=60.0,
        inj_max_sm3d=120.0,
        total_inj_cap_sm3d=100.0,
        n_bootstrap=3,
        seed=42,
    )
    with pytest.raises(ValueError, match="Infeasible"):
        optimize_waterflood_allocation(obs_df, inj_df, cutoff=1080, config=cfg_min_infeas)

    # Infeasible equality capacity: sum(inj_max) < total_inj_cap_sm3d
    cfg_max_infeas = OptimizationConfig(
        horizon_days=360,
        step_days=10.0,
        inj_min_sm3d=40.0,
        inj_max_sm3d=70.0,
        total_inj_cap_sm3d=160.0,
        equality_total_inj=True,
        n_bootstrap=3,
        seed=42,
    )
    with pytest.raises(ValueError, match="Infeasible equality"):
        optimize_waterflood_allocation(obs_df, inj_df, cutoff=1080, config=cfg_max_infeas)

    # Per-injector inj_bounds overrides global inj_min_sm3d / inj_max_sm3d on both ends
    cfg_bounds = OptimizationConfig(
        horizon_days=360,
        step_days=10.0,
        n_control_blocks=2,
        inj_min_sm3d=40.0,
        inj_max_sm3d=120.0,
        inj_bounds={"I1": (15.0, 35.0), "I2": (105.0, 140.0)},
        total_inj_cap_sm3d=150.0,
        equality_total_inj=True,
        n_bootstrap=4,
        seed=2026,
    )
    res = optimize_waterflood_allocation(obs_df, inj_df, cutoff=1080, config=cfg_bounds)
    sched = res.optimal_schedule_df
    assert len(sched) == 2
    assert (sched["I1"] >= 15.0 - 1e-6).all() and (sched["I1"] <= 35.0 + 1e-6).all()
    assert (sched["I2"] >= 105.0 - 1e-6).all() and (sched["I2"] <= 140.0 + 1e-6).all()
    assert np.allclose(sched["total_inj_sm3d"].to_numpy(dtype=np.float64), 150.0, atol=1e-5)


def test_optimize_field_dataset_auto_cutoff(tmp_path: Path) -> None:
    from volve.adapter import load_field_csv
    from volve.optimize import optimize_field_dataset

    obs_df, inj_df, _sched, _conn = _make_asymmetric_toy_twin()
    p_csv = tmp_path / "fd_prod.csv"
    i_csv = tmp_path / "fd_inj.csv"
    obs_df[["date", "well", "oil_rate_sm3d", "wat_rate_sm3d"]].rename(
        columns={"oil_rate_sm3d": "oil_rate", "wat_rate_sm3d": "water_rate"}
    ).to_csv(p_csv, index=False)
    inj_df[["date", "well", "winj_rate_sm3d"]].rename(columns={"winj_rate_sm3d": "water_inj_rate"}).to_csv(
        i_csv, index=False
    )

    ds = load_field_csv(p_csv, injectors_csv=i_csv)
    u_dates = sorted(pd.Timestamp(d) for d in pd.to_datetime(ds.obs_panel_df["date"]).dropna().unique())
    expected_cutoff = u_dates[int(np.clip(round(0.70 * (len(u_dates) - 1)), 2, len(u_dates) - 1))].strftime("%Y-%m-%d")

    cfg = OptimizationConfig(horizon_days=360, step_days=float(ds.step_days), n_bootstrap=4, seed=2026)
    res = optimize_field_dataset(ds, cutoff_date=None, config=cfg)

    assert res.cutoff_date == expected_cutoff
    assert len(res.optimal_schedule_df) == 1
    assert not res.connectivity_df.empty
    assert len(res.member_outcomes_df) == 4


# ---------------------------------------------------------------------------
# Config Validation, Fit Validation, Unfitted Behavior & Zero Injection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"horizon_days": 0}, "horizon_days"),
        ({"step_days": 0.0}, "step_days"),
        ({"step_days": -5.0}, "step_days"),
        ({"n_control_blocks": 0}, "n_control_blocks"),
        ({"inj_min_sm3d": -1.0}, "inj_min_sm3d"),
        ({"inj_min_sm3d": 50.0, "inj_max_sm3d": 50.0}, "inj_min_sm3d"),
        ({"inj_min_sm3d": 60.0, "inj_max_sm3d": 50.0}, "inj_min_sm3d"),
        ({"total_inj_cap_sm3d": -10.0}, "total_inj_cap_sm3d"),
        ({"max_ramp_sm3d": -1.0}, "max_ramp_sm3d"),
        ({"water_cost_ratio": -0.1}, "water_cost_ratio"),
        ({"risk_aversion": -0.01}, "risk_aversion"),
        ({"risk_aversion": 1.01}, "risk_aversion"),
        ({"cvar_alpha": 0.0}, "cvar_alpha"),
        ({"cvar_alpha": 1.5}, "cvar_alpha"),
        ({"n_bootstrap": 0}, "n_bootstrap"),
        ({"l2_f_reg": -1e-4}, "l2_f_reg"),
    ],
)
def test_optimization_config_validation_rejects_invalid_fields(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        OptimizationConfig(**kwargs)  # type: ignore[arg-type]


def test_surrogate_fit_and_unfitted_validation() -> None:
    obs_df, inj_df, _sched, _conn = _make_asymmetric_toy_twin()

    # Unfitted simulate_schedule raises RuntimeError
    unfitted = WaterfloodSurrogateEnsemble()
    with pytest.raises(RuntimeError, match="must be fitted"):
        unfitted.simulate_schedule(np.zeros((1, 2)), np.array([10.0]))

    # Empty obs / inj rejected
    with pytest.raises(ValueError, match="obs_panel_df is empty"):
        WaterfloodSurrogateEnsemble().fit(obs_df.iloc[:0], inj_df, cutoff=1080)
    with pytest.raises(ValueError, match="inj_panel_df is empty"):
        WaterfloodSurrogateEnsemble().fit(obs_df, inj_df.iloc[:0], cutoff=1080)

    # Zero pre-cutoff rows (numeric and string cutoffs)
    with pytest.raises(ValueError, match="Zero producer rows"):
        WaterfloodSurrogateEnsemble().fit(obs_df, inj_df, cutoff=-10)
    with pytest.raises(ValueError, match="Zero injector rows"):
        WaterfloodSurrogateEnsemble().fit(obs_df, inj_df.loc[inj_df["days"] > 1080], cutoff=1080)
    with pytest.raises(ValueError, match="Zero producer rows"):
        WaterfloodSurrogateEnsemble().fit(obs_df, inj_df, cutoff="1990-01-01")
    cut_str = pd.Timestamp(obs_df.loc[obs_df["days"] == 1080, "date"].iloc[0]).strftime("%Y-%m-%d")
    with pytest.raises(ValueError, match="Zero injector rows"):
        WaterfloodSurrogateEnsemble().fit(obs_df, inj_df.loc[inj_df["days"] > 1080], cutoff=cut_str)

    # Fewer than 4 pre-cutoff steps rejected
    obs_short = obs_df.loc[obs_df["days"] <= 30].copy()
    inj_short = inj_df.loc[inj_df["days"] <= 30].copy()
    with pytest.raises(ValueError, match="At least 4 pre-cutoff time steps"):
        WaterfloodSurrogateEnsemble().fit(obs_short, inj_short, cutoff=30)

    # Fitted simulate_schedule input checks
    cfg = OptimizationConfig(horizon_days=120, step_days=10.0, n_bootstrap=2, seed=42)
    ens = WaterfloodSurrogateEnsemble().fit(obs_df, inj_df, cutoff=1080, config=cfg)
    with pytest.raises(ValueError, match="fractional_flow_model"):
        ens.simulate_schedule(np.full((2, 2), 80.0), np.array([10.0, 10.0]), fractional_flow_model="bad")
    with pytest.raises(ValueError, match="Expected inj_rates_matrix shape"):
        ens.simulate_schedule(np.full((2, 3), 80.0), np.array([10.0, 10.0]))
    with pytest.raises(ValueError, match="Step count mismatch"):
        ens.simulate_schedule(np.full((2, 2), 80.0), np.array([10.0]))

    # Invalid per-injector inj_bounds rejected
    bad_bounds_cfg = OptimizationConfig(
        horizon_days=120,
        step_days=10.0,
        n_bootstrap=2,
        inj_bounds={"I1": (90.0, 50.0)},
    )
    with pytest.raises(ValueError, match="Invalid inj_bounds"):
        optimize_waterflood_allocation(obs_df, inj_df, cutoff=1080, config=bad_bounds_cfg, surrogate=ens)

    # optimize_field_dataset rejects FieldDataset without injectors
    from types import SimpleNamespace

    from volve.optimize import optimize_field_dataset

    no_inj_ds = SimpleNamespace(has_injectors=False, inj_panel_df=pd.DataFrame())
    with pytest.raises(ValueError, match="no positive injector data"):
        optimize_field_dataset(no_inj_ds)


def test_zero_injection_history_and_schedule() -> None:
    obs_df, inj_df, _sched, _conn = _make_asymmetric_toy_twin()
    inj_zero = inj_df.copy()
    inj_zero["winj_rate_sm3d"] = 0.0

    cfg = OptimizationConfig(
        horizon_days=120,
        step_days=10.0,
        inj_min_sm3d=0.0,
        inj_max_sm3d=100.0,
        total_inj_cap_sm3d=0.0,
        n_bootstrap=3,
        seed=42,
    )
    ens = WaterfloodSurrogateEnsemble().fit(obs_df, inj_zero, cutoff=1080, config=cfg)
    assert ens.is_fitted
    assert all(v == 0.0 for v in ens.frozen_inj_rates.values())
    # When cumulative allocated injection is zero, Koval falls back to produced-liquid throughput
    assert not np.any(ens._use_alloc)

    dt_steps = np.full(6, 10.0, dtype=np.float64)
    zero_mat = np.zeros((6, len(ens.injectors)), dtype=np.float64)
    for ff_mode in ("gentil_wor", "koval"):
        sim = ens.simulate_schedule(zero_mat, dt_steps, fractional_flow_model=ff_mode)
        assert np.all(np.isfinite(sim["cum_oil_ksm3"])) and np.all(sim["cum_oil_ksm3"] >= 0.0)
        assert np.all(np.isfinite(sim["cum_wat_ksm3"])) and np.all(sim["cum_wat_ksm3"] >= 0.0)
        liq_traj = sim["oil_traj"] + sim["wat_traj"]
        # With zero injection drive, total liquid rate must monotonically decline by CRMP decay
        assert np.all(np.diff(liq_traj, axis=1) <= 1e-10)

    res = optimize_waterflood_allocation(obs_df, inj_zero, cutoff=1080, config=cfg, surrogate=ens)
    rates = res.optimal_schedule_df[list(res.injectors)].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(rates, 0.0, atol=1e-10)
    assert np.isfinite(res.surrogate_summary["optimized_oil_mean_ksm3"])
    assert np.isfinite(res.surrogate_summary["delta_oil_pct"])
