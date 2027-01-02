"""Deterministic CI-safe causality and leakage-guard tests for ``cv_folds`` and ``calendar_mc``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from volve import cv_ablations
from volve.calendar_mc import evaluate_blind_rolling_calendar_mc
from volve.config import PathsConfig, PipelineConfig
from volve.cv_folds import (
    _build_cv_folds,
    _fit_per_fold_physics_models,
    _fold_well_columns,
    _make_fold_count_summary,
    _run_cv_model_family,
    _run_cv_neural_variant,
    build_pre_cutoff_calendar_oof_df,
    build_pre_cutoff_uptime_history_df,
)
from volve.data import build_field_water_injection, prepare_producer_daily
from volve.features import HorizonDataset, build_horizon_dataset
from volve.metrics import _preds_to_df
from volve.physics import build_per_injector_daily, get_injector_wells


def _make_synthetic_volve_raw(seed: int = 42) -> pd.DataFrame:
    """Create a deterministic synthetic Volve raw frame spanning 2013-01-01..2016-06-30."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2013-01-01", "2016-06-30", freq="D")
    n = len(dates)
    t = np.arange(n, dtype=np.float64)
    rows = []

    def _add_producer(name: str, q0: float, decline: float, wc0: float) -> None:
        is_act = np.ones(n, dtype=bool)
        off_idx = rng.choice(n, size=max(1, int(0.04 * n)), replace=False)
        is_act[off_idx] = False
        oil = np.clip(q0 * np.exp(-decline * t) + rng.normal(0.0, q0 * 0.03, size=n), 50.0, None)
        wc = np.clip(wc0 + 0.00025 * t + rng.normal(0.0, 0.015, size=n), 0.02, 0.95)
        wat = oil / (1.0 - wc) - oil
        pdg = 280.0 - 0.03 * t + rng.normal(0.0, 1.5, size=n)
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

    _add_producer("SYN-F-11", q0=1500.0, decline=0.0007, wc0=0.20)
    _add_producer("SYN-F-12", q0=1100.0, decline=0.0005, wc0=0.45)
    _add_producer("SYN-F-1 C", q0=650.0, decline=0.0008, wc0=0.35)
    rows.append(
        pd.DataFrame(
            {
                "DATEPRD": dates,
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
                "BORE_WI_VOL": 3000.0 + rng.normal(0.0, 200.0, size=n),
            }
        )
    )
    return pd.concat(rows, ignore_index=True)


def _clone_dataset(ds: HorizonDataset) -> HorizonDataset:
    return HorizonDataset(
        X_seq_raw=ds.X_seq_raw.copy(),
        static_raw=ds.static_raw.copy(),
        X_tab=ds.X_tab.copy(deep=True),
        meta=ds.meta.copy(deep=True),
        seq_feature_names=list(ds.seq_feature_names),
        binary_seq_indices=list(ds.binary_seq_indices),
        static_feature_names=list(ds.static_feature_names),
        scale_static_indices=list(ds.scale_static_indices),
        horizon_days=ds.horizon_days,
        feature_set=ds.feature_set,
        well_names=list(ds.well_names),
    )


def _make_calendar_mc_fixtures(
    seed: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build strictly pre-cutoff OOF uptime/rate frames and blind-test calendar predictions."""
    rng = np.random.default_rng(seed)
    wells = ("SYN-F-11", "SYN-F-12", "SYN-F-1 C")
    oof_dates = pd.date_range("2015-03-01", "2015-05-31", freq="D")
    blind_dates = pd.date_range("2015-06-01", "2015-09-30", freq="D")

    oof_up_rows = []
    oof_rt_rows = []
    cal_rows = []
    for wi, w in enumerate(wells):
        base_oil = 1200.0 - 250.0 * wi
        for d in oof_dates:
            u = float(np.clip(0.92 + rng.normal(0.0, 0.08), 0.0, 1.0))
            u_hat = 0.92
            p50 = base_oil
            act = float(max(base_oil * (1.0 + rng.normal(0.0, 0.08)), 50.0))
            oof_up_rows.append(
                {
                    "well": w,
                    "target_date": d,
                    "uptime_frac": u,
                    "is_active_target": 1.0 if u > 0.0 else 0.0,
                    "selected_uptime_hat": u_hat,
                    "trailing_uptime_30d": u_hat,
                    "trailing_uptime_60d": u_hat,
                }
            )
            oof_rt_rows.append(
                {
                    "well": w,
                    "target_date": d,
                    "oil_actual": act,
                    "oil_P90_low": p50 * 0.85,
                    "oil_P50_mid": p50,
                    "oil_P10_high": p50 * 1.15,
                    "regime": "Continuous",
                }
            )
        for d in blind_dates:
            u_act = float(np.clip(0.90 + rng.normal(0.0, 0.08), 0.0, 1.0))
            r_act = float(max(base_oil * (1.0 + rng.normal(0.0, 0.08)), 50.0))
            cal_rows.append(
                {
                    "well": w,
                    "target_date": d,
                    "selected_uptime_hat": 0.90,
                    "stage2_oil_24h_hat": base_oil,
                    "stage2_oil_P90_cal": base_oil * 0.85,
                    "stage2_oil_P10_cal": base_oil * 1.15,
                    "booked_oil_actual": u_act * r_act,
                    "regime": "Continuous",
                }
            )
    return pd.DataFrame(oof_up_rows), pd.DataFrame(oof_rt_rows), pd.DataFrame(cal_rows)


# ---------------------------------------------------------------------------
# cv_folds: Cutoff Boundaries & Future-Perturbation Invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("expected_mode", ["cv_convex", "fixed"])
def test_pre_cutoff_cv_exports_selected_stack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expected_mode: str
) -> None:
    raw = _make_synthetic_volve_raw()
    prod = prepare_producer_daily(raw)
    wi = build_field_water_injection(raw)
    cfg = PipelineConfig(paths=PathsConfig(root=tmp_path))
    cfg.model.device = "cpu"
    cutoff = pd.Timestamp(cfg.splits.test_cutoff)
    fitted_dates: list[tuple[str, pd.Timestamp, pd.DatetimeIndex]] = []
    fit_weights = cv_ablations.fit_convex_blend_weights

    def capture_fit(predictions, actual, **kwargs):
        fitted_dates.append(
            (kwargs["target"], pd.Timestamp(kwargs["cutoff_date"]), pd.DatetimeIndex(kwargs["oof_dates"]))
        )
        fit = fit_weights(predictions, actual, **kwargs)
        if expected_mode == "cv_convex" and kwargs["target"] == "oil" and pd.Timestamp(kwargs["cutoff_date"]) == cutoff:
            # Exercise an oil projection that would route the legacy model to GBR alone.
            fit["weights"] = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
        return fit

    def controlled_oof(ds, folds, cfg, device, target_mode, model_type, **kwargs):
        assert ds.meta["target_date"].max() < cutoff
        # GBR leads on oil and TCN leads on WC. The three legacy scalar weights
        # cannot independently target the best family for each outcome.
        oil_mid, wc_mid = {"gru": (155.0, 0.64), "gbr": (100.0, 0.72), "tcn": (143.0, 0.4)}[model_type]
        if model_type == "gbr" and expected_mode == "fixed":
            wc_mid = 0.4
        folds_out = []
        for fold in folds:
            meta = (
                ds.meta.loc[fold["val_m"]]
                .reset_index(drop=True)
                .assign(oil_actual=100.0, wc_actual=0.4, anchor_oil=140.0, last_oil=140.0, anchor_wc=0.65, last_wc=0.65)
            )
            oil = oil_mid + np.array([-10.0, 0.0, 10.0])
            oil_raw = np.log(oil / 140.0) if target_mode == "median_log" else np.log1p(oil) - np.log1p(140.0)
            wc_raw = wc_mid - 0.65 + np.array([-0.035, 0.0, 0.035])
            pred = np.broadcast_to(np.stack((oil_raw, wc_raw)), (len(meta), 2, 3))
            regimes = pd.Series("Continuous", index=meta.index)
            folds_out.append(
                {
                    "df": _preds_to_df(meta, regimes, pred, target_mode=target_mode),
                    "meta_va": meta,
                    "reg_va": regimes,
                    "pred_q_raw": pred,
                    "val_start": fold["val_start"],
                }
            )
        return folds_out

    monkeypatch.setattr(cv_ablations, "_run_cv_model_family", controlled_oof)
    monkeypatch.setattr(cv_ablations, "fit_convex_blend_weights", capture_fit)
    selected = cv_ablations.run_pre_cutoff_cv(prod, wi, cfg)
    assert selected["stacking_mode"] == expected_mode
    assert selected == json.loads((cfg.paths.tables_dir / "selected_config.json").read_text(encoding="utf-8"))
    if expected_mode == "fixed":
        assert selected["model_label"] == "gbr_only"
        assert selected["model_family"] == "gbr"
        assert selected["blend_candidates"] == ["Q-HistGBR"]
        assert selected["blend_oil_weights"] == selected["blend_wc_weights"] == [1.0]
        return

    assert selected["model_label"] == "blend_convex_cv"
    assert selected["model_family"] == "blend_all"
    assert selected["blend_gbr_weight"] == 1.0
    assert selected["blend_gru_weight"] < 0.5
    for key, strongest in (("blend_oil_weights", "Q-HistGBR"), ("blend_wc_weights", "Q-TCN")):
        weights = np.asarray(selected[key])
        assert weights.sum() == pytest.approx(1.0)
        assert selected["blend_candidates"][weights.argmax()] == strongest

    assert len(fitted_dates) == 8
    starts = [pd.Timestamp(date) for date in cfg.splits.cv_val_starts]
    for i, before in enumerate([*starts, cutoff]):
        for target, fit_before, dates in fitted_dates[2 * i : 2 * i + 2]:
            assert target in ("oil", "wc")
            assert fit_before == before
            assert (dates < before).all()
            assert [(dates >= start).any() for start in starts] == [j < i for j in range(len(starts))]

    score_path = cfg.paths.tables_dir / "cv_experiments.csv"
    scores = pd.read_csv(score_path)
    exp3 = scores.loc[scores["experiment"] == "Exp3_ModelBlend"]
    assert len(exp3) == 9
    convex = exp3.loc[exp3["variant"] == "blend_convex_cv"].iloc[0]
    assert convex["oof_rows"] == len(fitted_dates[-1][2])

    perturbed = prod.copy()
    perturbed.loc[perturbed["DATEPRD"] >= cutoff, ["oil_24h", "wat_24h", "water_cut"]] = [1e6, 9.9e7, 0.99]
    wi_after = wi.copy()
    wi_after.loc[wi_after.index >= cutoff] = 1e8
    assert selected == cv_ablations.run_pre_cutoff_cv(perturbed, wi_after, cfg)
    pd.testing.assert_frame_equal(scores, pd.read_csv(score_path))


def test_build_cv_folds_exact_boundaries_and_summary() -> None:
    raw = _make_synthetic_volve_raw(seed=11)
    wi = build_field_water_injection(raw)
    prod = prepare_producer_daily(raw)
    ds = build_horizon_dataset(prod, wi, horizon_days=30, feature_set="v1_baseline")
    cfg = PipelineConfig()
    cfg.splits.test_cutoff = "2015-06-01"
    cutoff_ts = pd.Timestamp(cfg.splits.test_cutoff)

    folds = _build_cv_folds(ds, cfg)
    assert len(folds) == len(cfg.splits.cv_val_starts)
    td = pd.to_datetime(ds.meta["target_date"])

    for f in folds:
        vs = pd.Timestamp(f["val_start"])
        ve = pd.Timestamp(f["val_end"])
        es = pd.Timestamp(f["es_start"])
        expected_es_days = 45 if f["fold"] == 1 else 60
        assert es == vs - pd.Timedelta(days=expected_es_days)

        outer_tr = f["outer_tr"]
        inner_tr = f["inner_tr"]
        inner_es = f["inner_es"]
        val_m = f["val_m"]

        assert outer_tr.any() and inner_tr.any() and inner_es.any() and val_m.any()
        assert np.array_equal(inner_tr | inner_es, outer_tr)
        assert not (inner_tr & inner_es).any()
        assert not (outer_tr & val_m).any()

        assert td[outer_tr].max() < vs
        assert td[inner_tr].max() < es
        assert td[inner_es].min() >= es and td[inner_es].max() < vs
        assert td[val_m].min() >= vs and td[val_m].max() < ve
        assert td[val_m].max() < cutoff_ts

    summary_df, compact = _make_fold_count_summary(ds, folds)
    assert len(summary_df) == len(folds) * ds.meta["well"].nunique()
    assert (summary_df["train_rows"] > 0).all()
    assert (summary_df["val_rows"] > 0).all()
    assert "F1[" in compact
    col_map = _fold_well_columns(summary_df)
    assert col_map and all(v > 0 for v in col_map.values())

    # If test_cutoff sits inside a validation fold, _build_cv_folds must raise AssertionError.
    cfg_bad = PipelineConfig()
    cfg_bad.splits.test_cutoff = "2015-05-01"
    with pytest.raises(AssertionError):
        _build_cv_folds(ds, cfg_bad)


def test_cv_folds_gbr_future_perturbation_invariance() -> None:
    raw = _make_synthetic_volve_raw(seed=17)
    wi = build_field_water_injection(raw)
    prod = prepare_producer_daily(raw)
    ds_clean = build_horizon_dataset(prod, wi, horizon_days=30, feature_set="v1_baseline")
    cfg = PipelineConfig()
    cfg.splits.test_cutoff = "2015-06-01"
    cutoff_ts = pd.Timestamp(cfg.splits.test_cutoff)
    folds = _build_cv_folds(ds_clean, cfg)

    # Perturb every feature and target strictly on rows with target_date >= test_cutoff.
    ds_pert = _clone_dataset(ds_clean)
    post_m = (pd.to_datetime(ds_pert.meta["target_date"]) >= cutoff_ts).to_numpy()
    assert post_m.sum() > 100
    ds_pert.X_seq_raw[post_m] = ds_pert.X_seq_raw[post_m] * 50.0 + 999.0
    ds_pert.static_raw[post_m] = ds_pert.static_raw[post_m] * 50.0 - 500.0
    num_cols = ds_pert.X_tab.select_dtypes(include=[np.number]).columns
    ds_pert.X_tab.loc[post_m, num_cols] = ds_pert.X_tab.loc[post_m, num_cols] * 50.0 + 999.0
    ds_pert.meta.loc[post_m, ["oil_actual", "wc_actual", "anchor_oil"]] *= 10.0

    res_clean = _run_cv_model_family(
        ds_clean, folds, cfg, torch.device("cpu"), target_mode="median_log", model_type="gbr", seeds=(42,)
    )
    res_pert = _run_cv_model_family(
        ds_pert, folds, cfg, torch.device("cpu"), target_mode="median_log", model_type="gbr", seeds=(42,)
    )
    assert len(res_clean) == len(folds)
    for rc, rp in zip(res_clean, res_pert, strict=True):
        assert len(rc["df"]) > 0
        assert pd.to_datetime(rc["df"]["target_date"]).max() < cutoff_ts
        np.testing.assert_allclose(rc["pred_q_raw"], rp["pred_q_raw"], rtol=0.0, atol=0.0)
        pd.testing.assert_frame_equal(rc["df"], rp["df"], rtol=0.0, atol=0.0)

    # Stronger per-fold check: perturbing targets at target_date >= fold_1 val_start
    # must leave fold 1 predictions identical.
    f0 = folds[:1]
    vs0 = pd.Timestamp(f0[0]["val_start"])
    ds_f0_pert = _clone_dataset(ds_clean)
    val_and_after = (pd.to_datetime(ds_f0_pert.meta["target_date"]) >= vs0).to_numpy()
    assert val_and_after.sum() > 50
    ds_f0_pert.meta.loc[val_and_after, ["oil_actual", "wc_actual"]] *= 12.0

    out_c = _run_cv_neural_variant(
        ds_clean, f0, cfg, torch.device("cpu"), target_mode="median_log", model_type="gbr", seeds=(42,)
    )
    out_p = _run_cv_neural_variant(
        ds_f0_pert, f0, cfg, torch.device("cpu"), target_mode="median_log", model_type="gbr", seeds=(42,)
    )
    assert len(out_c[0]["pred_q_raw"]) > 0
    np.testing.assert_allclose(out_c[0]["pred_q_raw"], out_p[0]["pred_q_raw"], rtol=0.0, atol=0.0)


def test_fit_per_fold_physics_models_future_perturbation_invariance() -> None:
    raw = _make_synthetic_volve_raw(seed=23)
    wi_field = build_field_water_injection(raw)
    inj_daily = build_per_injector_daily(raw)
    inj_wells = get_injector_wells(inj_daily)
    assert len(inj_wells) > 0
    wi_cols = [c for c in inj_daily.columns if str(c).startswith(("wi::", "wi_7d::", "wi_30d::", "wi_60d::"))]
    assert len(wi_cols) >= len(inj_wells)

    prod = prepare_producer_daily(raw)
    ds = build_horizon_dataset(prod, wi_field, horizon_days=30, feature_set="v1_baseline")
    cfg = PipelineConfig()
    cfg.splits.test_cutoff = "2015-06-01"
    folds = _build_cv_folds(ds, cfg)
    cutoff_ts = pd.Timestamp(cfg.splits.test_cutoff)

    prod_pert = prod.copy()
    m_p = pd.to_datetime(prod_pert["DATEPRD"]) >= cutoff_ts
    assert m_p.sum() > 100
    for col in ("oil_24h", "wat_24h", "liq_24h", "BORE_OIL_VOL", "BORE_WAT_VOL"):
        if col in prod_pert.columns:
            prod_pert.loc[m_p, col] = prod_pert.loc[m_p, col] * 15.0 + 500.0
    assert not prod_pert.loc[m_p, ["oil_24h", "wat_24h"]].equals(prod.loc[m_p, ["oil_24h", "wat_24h"]])

    inj_pert = inj_daily.copy()
    m_i = pd.to_datetime(inj_pert.index) >= cutoff_ts
    assert m_i.sum() > 100
    inj_pert.loc[m_i, wi_cols] = inj_pert.loc[m_i, wi_cols] * 15.0 + 500.0
    assert not inj_pert.loc[m_i, wi_cols].equals(inj_daily.loc[m_i, wi_cols])
    assert inj_pert.loc[~m_i, wi_cols].equals(inj_daily.loc[~m_i, wi_cols])

    fm_clean = _fit_per_fold_physics_models(prod, inj_daily, folds)
    fm_pert = _fit_per_fold_physics_models(prod_pert, inj_pert, folds)
    assert len(fm_clean) == len(folds)

    total_fw_compared = 0
    total_fw_positive = 0
    expected_inj_keys = set(inj_wells)
    for f, (c_clean, k_clean), (c_pert, k_pert) in zip(folds, fm_clean, fm_pert, strict=True):
        vs_ts = pd.Timestamp(f["val_start"])
        assert pd.Timestamp(c_clean.fit_cutoff) <= vs_ts
        assert pd.Timestamp(k_clean.fit_cutoff) <= vs_ts
        assert c_clean.injector_wells == inj_wells
        assert c_pert.injector_wells == inj_wells
        assert set(c_clean.producer_params.keys()) == set(c_pert.producer_params.keys())
        assert len(c_clean.producer_params) > 0
        for p_name, pc in c_clean.producer_params.items():
            pp = c_pert.producer_params[p_name]
            assert pc.tau_days == pytest.approx(pp.tau_days, rel=1e-10, abs=1e-10)
            assert pc.q0 == pytest.approx(pp.q0, rel=1e-10, abs=1e-10)
            assert pc.J_bhp == pytest.approx(pp.J_bhp, rel=1e-10, abs=1e-10)
            assert len(pc.f_weights) > 0
            assert set(pc.f_weights.keys()) == expected_inj_keys
            assert set(pp.f_weights.keys()) == expected_inj_keys
            for iw, fw_c in pc.f_weights.items():
                assert fw_c == pytest.approx(pp.f_weights[iw], rel=1e-10, abs=1e-10)
                total_fw_compared += 1
                if fw_c > 0.0:
                    total_fw_positive += 1
        assert len(k_clean.producer_params) > 0
        for p_name, kc in k_clean.producer_params.items():
            kp = k_pert.producer_params[p_name]
            assert kc.K_val == pytest.approx(kp.K_val, rel=1e-10, abs=1e-10)
            assert kc.V_p == pytest.approx(kp.V_p, rel=1e-10, abs=1e-10)

    assert total_fw_compared == len(folds) * 3 * len(inj_wells)
    assert total_fw_positive > 0


def test_pre_cutoff_uptime_and_calendar_oof_builders_causality() -> None:
    cutoff = "2015-06-01"
    cutoff_ts = pd.Timestamp(cutoff)
    dates = pd.date_range("2015-05-01", "2015-06-15", freq="D")

    um_rows = []
    rt_rows = []
    for i, d in enumerate(dates):
        um_rows.append(
            {
                "well": "SYN-F-11",
                "target_date": d,
                "uptime_frac": 0.9,
                "trailing_uptime_30d": 0.85,
                "trailing_uptime_60d": 0.92,
                "anchor_oil_ff": 500.0,
            }
        )
        if i % 3 != 0:
            rt_rows.append(
                {
                    "well": "SYN-F-11",
                    "target_date": d,
                    "oil_P50_mid": 600.0 + i,
                    "oil_P90_cal": 500.0,
                    "oil_P10_cal": 700.0,
                    "regime": "Continuous",
                }
            )
    um = pd.DataFrame(um_rows)
    rt = pd.DataFrame(rt_rows)

    um_pert = um.copy()
    rt_pert = rt.copy()
    um_pert.loc[um_pert["target_date"] >= cutoff_ts, ["uptime_frac", "trailing_uptime_30d", "trailing_uptime_60d"]] = (
        99.0
    )
    rt_pert.loc[rt_pert["target_date"] >= cutoff_ts, ["oil_P50_mid", "oil_P90_cal", "oil_P10_cal"]] = 1e7

    h_clean_60 = build_pre_cutoff_uptime_history_df(um, cutoff, selected_uptime_mode="naive_trailing_60d")
    h_pert_60 = build_pre_cutoff_uptime_history_df(um_pert, cutoff, selected_uptime_mode="naive_trailing_60d")
    assert not h_clean_60.empty
    assert h_clean_60["target_date"].max() < cutoff_ts
    assert np.allclose(h_clean_60["selected_uptime_hat"], 0.92)
    pd.testing.assert_frame_equal(h_clean_60, h_pert_60)

    h_30 = build_pre_cutoff_uptime_history_df(um, cutoff, selected_uptime_mode="naive_trailing_30d")
    assert np.allclose(h_30["selected_uptime_hat"], 0.85)

    # All post-cutoff -> empty DataFrames
    post_only = um.loc[um["target_date"] >= cutoff_ts].copy()
    assert build_pre_cutoff_uptime_history_df(post_only, cutoff).empty
    assert build_pre_cutoff_calendar_oof_df(post_only, rt, cutoff).empty

    c_clean = build_pre_cutoff_calendar_oof_df(um, rt, cutoff, selected_uptime_mode="naive_trailing_60d")
    c_pert = build_pre_cutoff_calendar_oof_df(um_pert, rt_pert, cutoff, selected_uptime_mode="naive_trailing_60d")
    assert not c_clean.empty
    assert c_clean["target_date"].max() < cutoff_ts
    pd.testing.assert_frame_equal(c_clean, c_pert)
    # First day (i=0) is missing from rt -> must fall back to anchor_oil_ff (500.0), never bfill from day 1 (601.0).
    assert c_clean.loc[c_clean["target_date"] == pd.Timestamp("2015-05-01"), "stage2_oil_24h_hat"].iloc[0] == (
        pytest.approx(500.0)
    )


# ---------------------------------------------------------------------------
# calendar_mc.evaluate_blind_rolling_calendar_mc: Leakage Guards & Valid Case
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("leak_date_str", ["2015-06-01", "2015-06-15"])
def test_evaluate_blind_rolling_calendar_mc_rejects_uptime_leakage(leak_date_str: str) -> None:
    oof_up, oof_rt, cal_pred = _make_calendar_mc_fixtures()
    extra_up = oof_up.iloc[:1].copy()
    extra_up["target_date"] = pd.Timestamp(leak_date_str)
    leaked_up = pd.concat([oof_up, extra_up], ignore_index=True)

    with pytest.raises(ValueError, match="Post-cutoff uptime leakage"):
        evaluate_blind_rolling_calendar_mc(cal_pred, oof_rt, leaked_up, window_days=(30,), n_sims=50, seed=42)


@pytest.mark.parametrize("leak_date_str", ["2015-06-01", "2015-06-15"])
def test_evaluate_blind_rolling_calendar_mc_rejects_rate_leakage(leak_date_str: str) -> None:
    oof_up, oof_rt, cal_pred = _make_calendar_mc_fixtures()
    extra_rt = oof_rt.iloc[:1].copy()
    extra_rt["target_date"] = pd.Timestamp(leak_date_str)
    leaked_rt = pd.concat([oof_rt, extra_rt], ignore_index=True)

    with pytest.raises(ValueError, match="Post-cutoff rate residual leakage"):
        evaluate_blind_rolling_calendar_mc(cal_pred, leaked_rt, oof_up, window_days=(30,), n_sims=50, seed=42)


def test_evaluate_blind_rolling_calendar_mc_valid_case_and_determinism() -> None:
    oof_up, oof_rt, cal_pred = _make_calendar_mc_fixtures()
    # Exact boundary: max OOF date is exactly blind_min - 1 day.
    blind_min = pd.to_datetime(cal_pred["target_date"]).min()
    assert pd.to_datetime(oof_up["target_date"]).max() == blind_min - pd.Timedelta(days=1)
    assert pd.to_datetime(oof_rt["target_date"]).max() == blind_min - pd.Timedelta(days=1)

    res1 = evaluate_blind_rolling_calendar_mc(
        cal_pred,
        oof_rt,
        oof_up,
        window_days=(30, 90),
        step_days=15,
        n_sims=100,
        seed=42,
        uptime_methods=("markov_turnaround", "moving_block_uptime"),
        rate_method="gaussian_ar1_bias",
        block_days=14,
        alpha=0.20,
    )
    res2 = evaluate_blind_rolling_calendar_mc(
        cal_pred,
        oof_rt,
        oof_up,
        window_days=(30, 90),
        step_days=15,
        n_sims=100,
        seed=42,
        uptime_methods=("markov_turnaround", "moving_block_uptime"),
        rate_method="gaussian_ar1_bias",
        block_days=14,
        alpha=0.20,
    )

    expected_cols = {
        "Uptime Method",
        "Rate Method",
        "Window (days)",
        "N Windows",
        "MC Cov 80 (%)",
        "MC Mean Width (kSm3)",
        "MC Winkler (kSm3)",
        "Mean P50 Drift (%)",
        "Target Cov (%)",
    }
    assert set(res1.columns) == expected_cols
    assert len(res1) == 4  # 2 uptime methods x 2 window sizes
    assert (res1["N Windows"] >= 1).all()
    assert np.allclose(res1["Target Cov (%)"], 80.0)
    assert ((res1["MC Cov 80 (%)"] >= 0.0) & (res1["MC Cov 80 (%)"] <= 100.0)).all()
    assert (res1["MC Mean Width (kSm3)"] >= 0.0).all()
    assert (res1["MC Winkler (kSm3)"] >= res1["MC Mean Width (kSm3)"] - 1e-12).all()
    assert np.isfinite(res1["Mean P50 Drift (%)"]).all()
    pd.testing.assert_frame_equal(res1, res2)
