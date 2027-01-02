"""Model architecture, pinball loss, target round-trip, and checkpoint reload parity tests."""

from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from volve import models
from volve.config import ModelConfig
from volve.features import (
    HorizonDataset,
    PreCutoffScaler,
    build_target_feature_slices,
    invert_predictions,
    make_targets,
    slice_features_for_target,
)
from volve.models import (
    MultiWellGRU,
    PooledQuantileHistGBR,
    QuantileMultiWellGRU,
    QuantileMultiWellTCN,
    RollingCausalDCABaseline,
    SingleTargetQuantileGRU,
    SingleTargetQuantileTCN,
    blend_quantile_predictions,
    fit_convex_blend_weights,
    load_torch_checkpoint,
    pinball_loss,
    predict_torch_model,
    save_torch_checkpoint,
    stack_quantile_predictions,
    train_torch_model,
)


def _synth_dataset(n: int = 160, seq_len: int = 30, n_seq: int = 15, n_stat: int = 6):
    rng = np.random.default_rng(42)
    X_seq = rng.normal(0.0, 1.0, size=(n, seq_len, n_seq)).astype(np.float32)
    X_seq[:, :, 13] = (rng.uniform(size=(n, seq_len)) > 0.1).astype(np.float32)
    X_seq[:, :, 14] = (rng.uniform(size=(n, seq_len)) > 0.8).astype(np.float32)
    static_raw = rng.normal(0.0, 1.0, size=(n, n_stat)).astype(np.float32)
    wells = rng.choice(["15/9-F-11", "15/9-F-12"], size=n)
    dates = pd.date_range("2014-01-01", periods=n, freq="D")
    meta = pd.DataFrame(
        {
            "well": wells,
            "target_date": dates,
            "win_end_date": dates - pd.Timedelta(days=30),
            "lag_date": dates - pd.Timedelta(days=30),
            "oil_actual": np.clip(1000.0 + rng.normal(0, 150, size=n), 10.0, None),
            "wc_actual": np.clip(0.4 + rng.normal(0, 0.08, size=n), 0.0, 1.0),
            "anchor_oil": np.clip(1000.0 + rng.normal(0, 50, size=n), 10.0, None),
            "anchor_wc": np.clip(0.4 + rng.normal(0, 0.03, size=n), 0.0, 1.0),
            "last_oil": np.clip(1000.0 + rng.normal(0, 70, size=n), 10.0, None),
            "last_wc": np.clip(0.4 + rng.normal(0, 0.04, size=n), 0.0, 1.0),
            "shut_in_30d_lag": rng.uniform(0.0, 0.3, size=n),
        }
    )
    X_tab = pd.DataFrame(rng.normal(0.0, 1.0, size=(n, 5)), columns=[f"f{i}" for i in range(5)])
    X_tab["well_id"] = np.where(wells == "15/9-F-11", 0, 1)
    return HorizonDataset(
        X_seq_raw=X_seq,
        static_raw=static_raw,
        X_tab=X_tab,
        meta=meta,
        seq_feature_names=[f"s{i}" for i in range(n_seq)],
        binary_seq_indices=[13, 14],
        static_feature_names=[f"st{i}" for i in range(n_stat)],
        scale_static_indices=[0, 4, 5],
        horizon_days=30,
        feature_set="v1_baseline",
        well_names=["15/9-F-11", "15/9-F-12"],
    )


@pytest.mark.parametrize("target_mode", ["median_log", "median_log1p", "last_log1p"])
def test_target_transform_roundtrip(target_mode):
    ds = _synth_dataset(n=40)
    # Keep actual values inside clip bounds so round-trip is exact
    ds.meta["oil_actual"] = ds.meta["anchor_oil"] * 1.15
    ds.meta["last_oil"] = ds.meta["anchor_oil"] * 1.02
    ds.meta["wc_actual"] = np.clip(ds.meta["anchor_wc"] + 0.05, 0.0, 1.0)
    ds.meta["last_wc"] = np.clip(ds.meta["anchor_wc"] + 0.01, 0.0, 1.0)

    Y = make_targets(ds.meta, target_mode=target_mode)
    oil_rec, wc_rec = invert_predictions(Y, ds.meta, target_mode=target_mode)
    np.testing.assert_allclose(oil_rec, ds.meta["oil_actual"].to_numpy(), rtol=1e-4, atol=1e-3)
    np.testing.assert_allclose(wc_rec, ds.meta["wc_actual"].to_numpy(), rtol=1e-4, atol=1e-4)


def test_torch_models_and_pinball_loss():
    torch.manual_seed(0)
    x = torch.randn(16, 30, 15)
    s = torch.randn(16, 8)
    y = torch.randn(16, 2)
    q = torch.tensor([0.10, 0.50, 0.90])

    pt_gru = MultiWellGRU(15, 8)
    out_pt = pt_gru(x, s)
    assert out_pt.shape == (16, 2)

    for cls in (QuantileMultiWellGRU, QuantileMultiWellTCN):
        m = cls(15, 8)
        out = m(x, s)
        assert out.shape == (16, 2, 3)
        loss = pinball_loss(out[:, 0, :], y[:, 0], q).mean()
        assert torch.isfinite(loss) and loss.item() >= 0.0
        loss.backward()


def test_quantile_histgbr_non_crossing():
    ds = _synth_dataset(n=150)
    Y = make_targets(ds.meta, "median_log")
    gbr = PooledQuantileHistGBR(max_iter=20, min_samples_leaf=10, random_state=42)
    gbr.fit(ds.X_tab, Y)
    preds = gbr.predict(ds.X_tab)
    assert preds.shape == (150, 2, 3)
    assert (preds[:, :, 0] <= preds[:, :, 1]).all()
    assert (preds[:, :, 1] <= preds[:, :, 2]).all()

    blended = blend_quantile_predictions([preds, preds * 0.9], [0.7, 0.3])
    assert (blended[:, :, 0] <= blended[:, :, 1]).all()
    assert (blended[:, :, 1] <= blended[:, :, 2]).all()


@pytest.mark.parametrize(("target", "actual"), [("oil", 100.0), ("wc", 0.4)])
def test_convex_blend_recovers_dominant_candidate(target, actual):
    y = np.full(400, actual)
    candidates = [y * 1.25, np.column_stack((y * 0.95, y, y * 1.05)), y * 1.5]
    wells = ["a"] * 300 + ["b"] * 100
    fit = fit_convex_blend_weights(candidates, y, wells, target=target)
    weights = fit["weights"]
    assert (weights >= 0.0).all()
    assert weights.sum() == pytest.approx(1.0)
    assert weights[1] > 0.95
    assert fit["n_eff"] == 400
    assert np.isfinite(fit["objective"])
    np.testing.assert_array_equal(weights, fit_convex_blend_weights(candidates, y, wells, target=target)["weights"])


def test_convex_blend_prior_shrinkage_and_finite_rows():
    names = ["Q-GRU", "Rolling-DCA", "Q-HistGBR"]
    y = np.full(400, 0.4)
    candidates = [y.copy(), y + 0.02, y + 0.02]
    wells = ["a"] * len(y)
    args = {"target": "wc", "candidate_names": names, "prior_weights": [1, 2, 2]}
    small = fit_convex_blend_weights([p[:20] for p in candidates], y[:20], wells[:20], **args)
    large = fit_convex_blend_weights(candidates, y, wells, **args)
    assert small["lambda_eff"] == pytest.approx(0.15)
    assert large["lambda_eff"] == pytest.approx(0.015 * 300 / 400)
    assert small["weights"][0] < large["weights"][0]
    for step_days, n_rows, prior in [
        (1.0, 20, [0.2, 0.4, 0.4]),
        (10.0, 400, [0.2, 0.4, 0.4]),
        (1.0, 400, [1.0 / 3] * 3),
    ]:
        fit = fit_convex_blend_weights(
            [p[:n_rows] for p in candidates], y[:n_rows], wells[:n_rows], candidate_names=names, step_days=step_days
        )
        np.testing.assert_allclose(fit["prior_weights"], prior)

    fit = fit_convex_blend_weights([np.zeros(3), np.array([0.0, np.inf, 1.0])], np.zeros(3), ["a"] * 3)
    assert fit["n_eff"] == 2
    assert np.isfinite(fit["objective"])
    assert fit["weights"][0] > fit["weights"][1]
    singleton = fit_convex_blend_weights([np.array([np.nan])], np.zeros(1), ["a"])
    assert singleton["n_eff"] == 0
    np.testing.assert_array_equal(singleton["weights"], [1.0])


@pytest.mark.parametrize(
    ("iterate", "expected"),
    [
        ([2.0, -0.1], [1.0, 0.0]),
        ([0.0, 1.0], [0.5, 0.5]),
        ([0.5, 0.5], [0.5, 0.5]),
        ([np.inf, 0.0], [0.5, 0.5]),
        ([-0.1, -0.1], [0.5, 0.5]),
    ],
)
def test_convex_blend_uses_improving_slsqp_iterate_even_on_non_success(monkeypatch, iterate, expected):
    def stopped_optimizer(*args, **kwargs):
        assert kwargs["method"] == "SLSQP"
        return SimpleNamespace(success=False, x=np.asarray(iterate))

    monkeypatch.setattr(models, "minimize", stopped_optimizer)
    y = np.full(40, 100.0)
    fit = fit_convex_blend_weights([y, y * 2.0], y, ["a"] * len(y))
    np.testing.assert_array_equal(fit["weights"], expected)


def test_convex_blend_single_candidate_drops_late_and_invalid_dates_in_non_strict_mode():
    actual = np.array([100.0, 80.0, 1.0, 1.0])
    pred = np.array([110.0, 100.0, 1e6, 1e6])
    fit = fit_convex_blend_weights(
        [pred],
        actual,
        ["a"] * 4,
        oof_dates=["2015-05-30", "2015-05-31", "2015-06-01", None],
        cutoff_date="2015-06-01",
        strict=False,
    )
    expected = fit_convex_blend_weights([pred[:2]], actual[:2], ["a"] * 2)
    np.testing.assert_array_equal(fit["weights"], [1.0])
    assert fit["n_eff"] == 2
    assert fit["objective"] == pytest.approx(expected["objective"])
    assert fit["objective"] > 0.0


def test_stack_point_candidates_keep_asymmetric_quantile_spreads():
    oil = [np.array([[140.0, 80.0, 100.0]]), np.array([[95.0, 105.0, 115.0]]), np.array([200.0])]
    wc = [np.array([[0.2, 0.4, 0.5]]), np.array([[0.3, 0.4, 0.5]]), np.array([0.95])]
    names = ["Q-GRU", "Q-HistGBR", "Last-Median"]
    stacked = stack_quantile_predictions(oil, wc, [0.1, 0.3, 0.6], [0.2, 0.0, 0.8], candidate_names=names)
    np.testing.assert_allclose(stacked[0, 0], [149.0, 161.5, 179.0])
    np.testing.assert_allclose(stacked[0, 1], [0.64, 0.84, 0.94])
    only_point = stack_quantile_predictions(oil, wc, [0, 0, 1], [0, 0, 1], candidate_names=names)
    np.testing.assert_allclose(only_point[0, 0], [185.0, 200.0, 225.0])
    np.testing.assert_allclose(only_point[0, 1], [0.8, 0.95, 1.0])
    fallback = stack_quantile_predictions(oil[2:], wc[2:], [1], [1])
    np.testing.assert_allclose(fallback, [[[180.0, 200.0, 220.0], [0.9, 0.95, 1.0]]])
    named_point = stack_quantile_predictions(
        [np.array([[200.0, 300.0, 100.0]])],
        [np.array([[0.95, 0.99, 0.6]])],
        [1],
        [1],
        candidate_names=["Rolling-DCA"],
    )
    np.testing.assert_allclose(named_point, fallback)
    assert (np.diff(stacked, axis=-1) >= 0.0).all()


def test_checkpoint_and_scaler_reload_parity(tmp_path):
    ds = _synth_dataset(n=120)
    tr_m = np.arange(len(ds.meta)) < 90
    va_m = ~tr_m
    scaler = PreCutoffScaler().fit(ds, fit_mask=tr_m)
    scaler_path = tmp_path / "scaler.pkl"
    scaler.save(scaler_path)
    scaler_re = PreCutoffScaler.load(scaler_path)

    X_seq, st_all, w_all, _ = scaler.transform(ds)
    X_seq2, st_all2, w_all2, _ = scaler_re.transform(ds)
    np.testing.assert_array_equal(X_seq, X_seq2)
    np.testing.assert_array_equal(st_all, st_all2)
    np.testing.assert_array_equal(w_all, w_all2)

    Y = make_targets(ds.meta, "median_log")
    cfg = ModelConfig(max_epochs=2, batch_size=32, use_amp=False)
    device = torch.device("cpu")
    torch.manual_seed(0)
    m = QuantileMultiWellGRU(X_seq.shape[2], st_all.shape[1], hidden=16)
    m, _ = train_torch_model(
        m,
        X_seq[tr_m],
        st_all[tr_m],
        Y[tr_m],
        w_all[tr_m],
        X_seq[va_m],
        st_all[va_m],
        Y[va_m],
        cfg,
        device=device,
        is_quantile=True,
        seed=42,
    )
    p1, _ = predict_torch_model(m, X_seq[va_m], st_all[va_m], device)
    ckpt_path = tmp_path / "model.pt"
    save_torch_checkpoint(m, ckpt_path)
    m2, _ = load_torch_checkpoint(ckpt_path, device)
    p2, _ = predict_torch_model(m2, X_seq[va_m], st_all[va_m], device)
    np.testing.assert_allclose(p1, p2, rtol=1e-6, atol=1e-6)


def test_rolling_causal_dca_no_future_leakage():
    """Mutating production data strictly after t0 must not affect DCA predictions with win_end_date <= t0."""
    dates = pd.date_range("2014-01-01", periods=300, freq="D")
    t = np.arange(300, dtype=np.float64)
    prod = pd.DataFrame(
        {
            "NPD_WELL_BORE_NAME": "SYN-F-11",
            "DATEPRD": dates,
            "is_active": 1.0,
            "oil_24h": 1200.0 * np.exp(-0.002 * t),
        }
    )
    t0 = pd.Timestamp("2014-07-15")
    prod_mut = prod.copy()
    prod_mut.loc[prod_mut["DATEPRD"] > t0, "oil_24h"] = 99999.0

    target_dates = pd.date_range("2014-02-05", periods=220, freq="D")
    meta = pd.DataFrame(
        {
            "well": "SYN-F-11",
            "target_date": target_dates,
            "win_end_date": target_dates - pd.Timedelta(days=30),
            "lag_date": target_dates - pd.Timedelta(days=30),
            "anchor_oil": 950.0,
        }
    )
    # Add short-history well fallback row
    meta_short = pd.DataFrame(
        {
            "well": "SHORT-WELL",
            "target_date": [pd.Timestamp("2014-06-01")],
            "win_end_date": [pd.Timestamp("2014-05-02")],
            "lag_date": [pd.Timestamp("2014-05-02")],
            "anchor_oil": [500.0],
        }
    )

    m1 = RollingCausalDCABaseline(window_active_days=180, mode="hyperbolic").fit(prod)
    m2 = RollingCausalDCABaseline(window_active_days=180, mode="hyperbolic").fit(prod_mut)
    p1 = m1.predict(meta)
    p2 = m2.predict(meta)

    safe_mask = (meta["win_end_date"] <= t0).to_numpy()
    assert safe_mask.sum() > 100
    np.testing.assert_array_equal(p1[safe_mask], p2[safe_mask])
    assert (p1 >= 0.0).all()
    assert (p1 <= 950.0 + 1e-6).all()
    assert np.isclose(m1.predict(meta_short)[0], 500.0)


@pytest.mark.parametrize("cuda_available", [False, True])
@pytest.mark.parametrize("raise_in_scope", [False, True])
def test_deterministic_torch_algorithms_restores_state(monkeypatch, cuda_available, raise_in_scope):
    def state():
        return (
            torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.backends.cudnn.deterministic,
            torch.backends.cudnn.benchmark,
        )

    def check_scope():
        with models._deterministic_torch_algorithms():
            assert state() == (True, cuda_available, True, False)
            assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
            if raise_in_scope:
                raise RuntimeError("training failed")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    enabled, warn_only, cudnn_deterministic, cudnn_benchmark = state()
    try:
        torch.use_deterministic_algorithms(raise_in_scope, warn_only=not cuda_available)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
        before = state()
        if raise_in_scope:
            with pytest.raises(RuntimeError, match="training failed"):
                check_scope()
        else:
            check_scope()
        assert state() == before
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
        torch.backends.cudnn.deterministic = cudnn_deterministic
        torch.backends.cudnn.benchmark = cudnn_benchmark


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_deterministic_torch_algorithms_cuda_after_eager_matmul():
    # Start with a fresh cuBLAS handle and no workspace configuration from earlier tests.
    env = os.environ.copy()
    env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    script = """
import torch
from torch import nn
from volve.models import _deterministic_torch_algorithms

matrix = torch.ones(16, 16, device="cuda")
assert (matrix @ matrix)[0, 0].item() == 16.0
with _deterministic_torch_algorithms():
    assert torch.is_deterministic_algorithms_warn_only_enabled()
    conv = nn.Conv1d(3, 4, 3, padding=1).cuda()
    linear = nn.Linear(4, 5).cuda()
    gru = nn.GRU(5, 6, batch_first=True).cuda()
    x = torch.randn(2, 3, 8, device="cuda")
    y, _ = gru(linear(conv(x).transpose(1, 2)))
    y.square().mean().backward()
    for module in (conv, linear, gru):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
torch.cuda.synchronize()
"""
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_predict_torch_model_restores_cudnn_deterministic():
    """Verify Conv1d inference restores prior torch.backends.cudnn.deterministic setting."""
    prev = torch.backends.cudnn.deterministic
    try:
        torch.backends.cudnn.deterministic = True
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(0)
        m = QuantileMultiWellTCN(15, 8, hidden=16)
        x = np.random.default_rng(0).normal(size=(8, 30, 15)).astype(np.float32)
        s = np.random.default_rng(1).normal(size=(8, 8)).astype(np.float32)
        preds, ms = predict_torch_model(m, x, s, device)
        assert preds.shape == (8, 2, 3) and ms >= 0.0
        assert torch.backends.cudnn.deterministic is True
    finally:
        torch.backends.cudnn.deterministic = prev


@pytest.mark.parametrize("cls", [SingleTargetQuantileGRU, SingleTargetQuantileTCN])
@pytest.mark.parametrize("monotonic", [False, True])
def test_single_target_models_shapes_and_monotonic_non_crossing(cls, monotonic):
    """Verify (B, 3) shapes, pinball gradients, and strict forward-pass non-crossing before sorting."""
    torch.manual_seed(0)
    m = cls(15, 8, hidden=16, n_q=3, monotonic_quantiles=monotonic)
    # Force large random weights to stress-test non-crossing head directly from forward()
    if monotonic:
        with torch.no_grad():
            for p in m.parameters():
                p.mul_(5.0)
    x = torch.randn(24, 30, 15)
    s = torch.randn(24, 8)
    y = torch.randn(24)
    q = torch.tensor([0.10, 0.50, 0.90])

    out = m(x, s)
    assert out.shape == (24, 3)
    if monotonic:
        assert (out[:, 0] <= out[:, 1]).all(), "p90 > p50 directly from forward()!"
        assert (out[:, 1] <= out[:, 2]).all(), "p50 > p10 directly from forward()!"

    loss = pinball_loss(out, y, q).mean()
    assert torch.isfinite(loss) and loss.item() >= 0.0
    loss.backward()


@pytest.mark.parametrize("cls", [SingleTargetQuantileGRU, SingleTargetQuantileTCN])
def test_single_target_train_and_checkpoint_reload_parity(tmp_path, cls):
    ds = _synth_dataset(n=120)
    tr_m = np.arange(len(ds.meta)) < 90
    va_m = ~tr_m
    scaler = PreCutoffScaler().fit(ds, fit_mask=tr_m)
    X_seq, st_all, w_all, _ = scaler.transform(ds)
    Y = make_targets(ds.meta, "median_log")

    cfg = ModelConfig(max_epochs=2, batch_size=32, use_amp=False)
    device = torch.device("cpu")
    torch.manual_seed(0)
    m = cls(X_seq.shape[2], st_all.shape[1], hidden=16, n_q=3, monotonic_quantiles=True)
    m, _ = train_torch_model(
        m,
        X_seq[tr_m],
        st_all[tr_m],
        Y[tr_m, 0],
        w_all[tr_m],
        X_seq[va_m],
        st_all[va_m],
        Y[va_m, 0],
        cfg,
        device=device,
        is_quantile=True,
        seed=42,
    )
    p1, _ = predict_torch_model(m, X_seq[va_m], st_all[va_m], device)
    assert p1.shape == (int(va_m.sum()), 3)
    assert (p1[:, 0] <= p1[:, 1]).all() and (p1[:, 1] <= p1[:, 2]).all()

    ckpt = tmp_path / f"{cls.__name__}.pt"
    save_torch_checkpoint(m, ckpt)
    m2, _ = load_torch_checkpoint(ckpt, device)
    assert m2.monotonic_quantiles is True
    p2, _ = predict_torch_model(m2, X_seq[va_m], st_all[va_m], device)
    np.testing.assert_allclose(p1, p2, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("preset", ["none", "prune_light", "prune_moderate", "prune_aggressive"])
def test_target_feature_pruning_slices_and_gbr_compat(preset):
    from volve.features import V1_SEQ_NAMES, V1_STATIC_NAMES, V1_TAB_COLS

    n_wells = 3
    tab_cols = list(V1_TAB_COLS) + ["well_id"]
    slices = build_target_feature_slices(
        list(V1_SEQ_NAMES), list(V1_STATIC_NAMES), n_wells_oh=n_wells, tab_cols=tab_cols, pruning_preset=preset
    )
    for t in ("oil", "wc"):
        sl = slices[t]
        # Leading well one-hot columns are ALWAYS preserved
        assert sl.static_idx[:n_wells] == [0, 1, 2]
        assert "well_id" in sl.tab_cols

    if preset != "none":
        assert "wc_ff" not in slices["oil"].seq_names
        assert "anchor_wc" not in slices["oil"].tab_cols
        assert "whp_ff" not in slices["wc"].seq_names
        assert "choke" not in slices["wc"].tab_cols

    rng = np.random.default_rng(7)
    n = 100
    X_seq = rng.normal(size=(n, 30, len(V1_SEQ_NAMES))).astype(np.float32)
    stat_all = rng.normal(size=(n, n_wells + len(V1_STATIC_NAMES))).astype(np.float32)
    X_tab = pd.DataFrame(rng.normal(size=(n, len(V1_TAB_COLS))), columns=V1_TAB_COLS)
    X_tab["well_id"] = rng.integers(0, n_wells, size=n)
    Y = rng.normal(size=(n, 2)).astype(np.float32)

    xs_o, st_o, _ = slice_features_for_target(X_seq, stat_all, X_tab, slices["oil"])
    assert xs_o.shape == (n, 30, len(slices["oil"].seq_idx))
    assert st_o.shape == (n, len(slices["oil"].static_idx))

    gbr = PooledQuantileHistGBR(max_iter=15, min_samples_leaf=10, random_state=42)
    gbr.fit(X_tab, Y, oil_feature_cols=slices["oil"].tab_cols, wc_feature_cols=slices["wc"].tab_cols)
    preds = gbr.predict(X_tab)
    assert preds.shape == (n, 2, 3)
    assert (preds[:, :, 0] <= preds[:, :, 1]).all() and (preds[:, :, 1] <= preds[:, :, 2]).all()


def test_rolling_dca_cache_roundtrip_and_invalidation(tmp_path):
    dates = pd.date_range("2014-01-01", periods=180, freq="D")
    t = np.arange(180, dtype=np.float64)
    prod = pd.DataFrame(
        {
            "NPD_WELL_BORE_NAME": "SYN-F-11",
            "DATEPRD": dates,
            "is_active": 1.0,
            "oil_24h": 1000.0 * np.exp(-0.002 * t),
        }
    )
    td = pd.date_range("2014-03-01", periods=60, freq="D")
    meta = pd.DataFrame(
        {
            "well": "SYN-F-11",
            "target_date": td,
            "win_end_date": td - pd.Timedelta(days=30),
            "lag_date": td - pd.Timedelta(days=30),
            "anchor_oil": 900.0,
        }
    )
    cache_path = tmp_path / "rolling_dca_cache.pkl"
    dca = RollingCausalDCABaseline(window_active_days=120, mode="hyperbolic")
    p1 = dca.predict_cached(prod, meta, cache_path=cache_path)
    assert cache_path.exists()

    # Cache hit returns bit-for-bit identical output even without fitting
    dca2 = RollingCausalDCABaseline(window_active_days=120, mode="hyperbolic")
    p2 = dca2.predict_cached(prod, meta, cache_path=cache_path)
    np.testing.assert_array_equal(p1, p2)

    # Mutating anchor_oil invalidates cache and recomputes
    meta_mod = meta.copy()
    meta_mod["anchor_oil"] = 1200.0
    p3 = dca2.predict_cached(prod, meta_mod, cache_path=cache_path)
    assert np.all(p3 > p1)


def test_predict_torch_model_restores_cudnn_deterministic_on_exception(monkeypatch):
    """CPU-safe monkeypatched test proving cudnn.deterministic stays True during Conv1d inference even on error."""
    seen_flags = []

    class _ExplodingConv(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv1d(15, 4, kernel_size=1)

        def forward(self, x_seq, x_stat):
            seen_flags.append(torch.backends.cudnn.deterministic)
            raise RuntimeError("boom during forward")

    # Monkeypatch device type check via a mock cuda availability + tensor .to() bypass on CPU
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    class _FakeCudaDevice:
        type = "cuda"

    orig_to = torch.Tensor.to
    orig_mod_to = torch.nn.Module.to
    monkeypatch.setattr(torch.Tensor, "to", lambda self, *args, **kwargs: self)
    monkeypatch.setattr(torch.nn.Module, "to", lambda self, *args, **kwargs: self)

    prev = torch.backends.cudnn.deterministic
    try:
        torch.backends.cudnn.deterministic = True
        x = np.zeros((4, 30, 15), dtype=np.float32)
        s = np.zeros((4, 8), dtype=np.float32)
        with pytest.raises(RuntimeError, match="boom during forward"):
            predict_torch_model(_ExplodingConv(), x, s, _FakeCudaDevice())  # type: ignore[arg-type]
        assert seen_flags == [True]
        assert torch.backends.cudnn.deterministic is True
    finally:
        torch.backends.cudnn.deterministic = prev
        monkeypatch.setattr(torch.Tensor, "to", orig_to)
        monkeypatch.setattr(torch.nn.Module, "to", orig_mod_to)


def test_rolling_dca_lag_date_cache_invalidation_t_end_and_prod_df_mutation(tmp_path):
    """Verify lag_date hashing, t_end consistency (+ NaT fallback), prod_df invalidation, and corrupt-cache warning."""
    dates = pd.date_range("2014-01-01", periods=180, freq="D")
    t = np.arange(180, dtype=np.float64)
    prod = pd.DataFrame(
        {
            "NPD_WELL_BORE_NAME": "SYN-F-11",
            "DATEPRD": dates,
            "is_active": 1.0,
            "oil_24h": 1500.0 * (1.0 + 0.5 * 0.01 * t) ** (-1.0 / 0.5),
        }
    )
    td = pd.date_range("2014-03-15", periods=40, freq="D")
    meta_lag_a = pd.DataFrame(
        {
            "well": "SYN-F-11",
            "target_date": td,
            "win_end_date": td - pd.Timedelta(days=30),
            "lag_date": td - pd.Timedelta(days=30),
            "anchor_oil": 900.0,
        }
    )
    meta_lag_b = meta_lag_a.copy()
    meta_lag_b["lag_date"] = td - pd.Timedelta(days=38)

    dca = RollingCausalDCABaseline(window_active_days=120, mode="hyperbolic", anchor_mode="lag_date")
    fp_a = dca._dca_fingerprint(prod, meta_lag_a)
    fp_b = dca._dca_fingerprint(prod, meta_lag_b)
    assert fp_a != fp_b, "lag_date shift must change SHA-256 fingerprint!"

    cache_path = tmp_path / "dca_lag_cache.pkl"
    pa = dca.predict_cached(prod, meta_lag_a, cache_path=cache_path)
    pb = dca.predict_cached(prod, meta_lag_b, cache_path=cache_path)
    assert not np.allclose(pa, pb)
    assert np.all(pb < pa)

    # Check shifted-hyperbolic t_end consistency vs. manual reference on row 0 of meta_lag_b
    dca.fit(prod)
    row0 = meta_lag_b.iloc[0]
    k = int(np.searchsorted(dca.well_history["SYN-F-11"][0], np.datetime64(row0["win_end_date"]), side="right"))
    s0 = max(0, k - 120)
    d_sub = dca.well_history["SYN-F-11"][0][s0:k]
    y_sub = dca.well_history["SYN-F-11"][1][s0:k]
    t_sub = ((d_sub - d_sub[0]) / np.timedelta64(1, "D")).astype(np.float64)
    best_b, best_di = dca._fit_window(t_sub, np.log(np.clip(y_sub, 1.0, None)))
    t_end_lag = float((np.datetime64(row0["lag_date"]) - d_sub[0]) / np.timedelta64(1, "D"))
    dt_lag = float((row0["target_date"] - row0["lag_date"]).days)
    if best_b > 0.0:
        d_end = best_di / (1.0 + best_b * best_di * t_end_lag)
        exp_q = 900.0 * (1.0 + best_b * d_end * dt_lag) ** (-1.0 / best_b)
    else:
        exp_q = 900.0 * np.exp(-best_di * dt_lag)
    assert pb[0] == pytest.approx(exp_q, abs=1e-9)

    # NaT lag_date falls back cleanly to win_end_date
    meta_nat = meta_lag_a.iloc[[0]].copy()
    meta_nat["lag_date"] = pd.NaT
    p_nat = dca.predict(meta_nat)
    assert np.isfinite(p_nat[0]) and p_nat[0] == pytest.approx(pa[0], abs=1e-9)

    # Mutating prod_df invalidates BOTH on-disk cache AND in-memory well_history
    prod_mut = prod.copy()
    prod_mut["oil_24h"] = 1500.0 * np.exp(-0.012 * t)
    p_mut = dca.predict_cached(prod_mut, meta_lag_a, cache_path=cache_path)
    assert not np.allclose(p_mut, pa)
    # Subsequent direct predict() uses the newly fitted prod_mut history
    p_mut_direct = dca.predict(meta_lag_a)
    np.testing.assert_allclose(p_mut_direct, p_mut, atol=1e-12)

    # Corrupted cache file emits UserWarning and recomputes cleanly
    cache_path.write_bytes(b"not a valid pickle")
    with pytest.warns(UserWarning, match="Failed to load RollingCausalDCABaseline cache"):
        p_rec = dca.predict_cached(prod_mut, meta_lag_a, cache_path=cache_path)
    np.testing.assert_allclose(p_rec, p_mut, atol=1e-12)


def test_feature_group_map_includes_anchor_oil_and_gap():
    """Confirm anchor_oil/log_anchor_oil and gap_norm/gap_days map to canonical feature groups."""
    from volve.config import get_feature_groups

    groups = get_feature_groups(
        seq_names=["on_hrs"],
        static_names=["log_anchor_oil", "anchor_oil", "gap_norm", "gap_days"],
        n_wells_oh=2,
        tab_names=["anchor_oil", "log_anchor_oil", "gap_norm", "gap_days"],
    )
    assert groups["Rate & On-Stream"]["stat"] == [2, 3]
    assert set(groups["Rate & On-Stream"]["tab"]) == {"anchor_oil", "log_anchor_oil"}
    assert groups["Cyclic Shut-In/Restart"]["stat"] == [4, 5]
    assert set(groups["Cyclic Shut-In/Restart"]["tab"]) == {"gap_norm", "gap_days"}


def test_koval_residual_wc_target_mode_roundtrip_and_clamping():
    """Verify wc_target_mode='koval_residual' round-trip (2D & 3D), [0, 1] clamping, and NaN fallback."""
    meta = pd.DataFrame(
        {
            "oil_actual": [500.0, 800.0, 100.0, 600.0],
            "wc_actual": [0.45, 0.80, 0.02, 0.99],
            "anchor_oil": [520.0, 750.0, 120.0, 580.0],
            "anchor_wc": [0.30, 0.60, 0.10, 0.85],
            "last_oil": [510.0, 760.0, 115.0, 590.0],
            "last_wc": [0.31, 0.61, 0.11, 0.84],
            "koval_wc_pred": [0.40, 0.70, np.nan, 0.95],
        }
    )
    y = make_targets(meta, target_mode="median_log1p", wc_target_mode="koval_residual")
    assert y.shape == (4, 2)
    # Row 0: 0.45 - 0.40 = 0.05; Row 2 falls back to anchor_wc=0.10: 0.02 - 0.10 = -0.08
    np.testing.assert_allclose(y[:, 1], [0.05, 0.10, -0.08, 0.04], atol=1e-6)

    # 2D round-trip
    oil_2d, wc_2d = invert_predictions(y, meta, target_mode="median_log1p", wc_target_mode="koval_residual")
    np.testing.assert_allclose(oil_2d, meta["oil_actual"].to_numpy(), atol=1e-4)
    np.testing.assert_allclose(wc_2d, meta["wc_actual"].to_numpy(), atol=1e-6)

    # 3D quantile array round-trip & [0, 1] clamping
    pred_3d = np.stack([y - np.array([0.1, 0.6]), y, y + np.array([0.1, 0.6])], axis=-1)
    oil_3d, wc_3d = invert_predictions(pred_3d, meta, target_mode="median_log1p", wc_target_mode="koval_residual")
    assert oil_3d.shape == (4, 3) and wc_3d.shape == (4, 3)
    np.testing.assert_allclose(wc_3d[:, 1], meta["wc_actual"].to_numpy(), atol=1e-6)
    assert (wc_3d >= 0.0).all() and (wc_3d <= 1.0).all()

    # Unknown wc_target_mode raises ValueError
    with pytest.raises(ValueError, match="Unsupported wc_target_mode"):
        make_targets(meta, target_mode="median_log1p", wc_target_mode="invalid_mode")


@pytest.mark.parametrize(
    "cls,is_single",
    [
        (QuantileMultiWellGRU, False),
        (QuantileMultiWellTCN, False),
        (SingleTargetQuantileGRU, True),
        (SingleTargetQuantileTCN, True),
    ],
)
def test_bounded_wc_residual_head_ood_monotonic_and_checkpoint_roundtrip(tmp_path, cls, is_single):
    """Extreme 10x OOD shocks must respect |d_wc| <= 0.15, non-crossing quantiles, and checkpoint reload parity."""
    bound = 0.15
    torch.manual_seed(0)
    kwargs = dict(hidden=16, n_q=3, wc_residual_bound=bound)
    if is_single:
        kwargs["monotonic_quantiles"] = True
    m = cls(15, 8, **kwargs)
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(5.0)
    m.eval()

    rng = np.random.default_rng(7)
    x_ood = rng.normal(0.0, 10.0, size=(32, 30, 15)).astype(np.float32)
    s_ood = rng.normal(0.0, 10.0, size=(32, 8)).astype(np.float32)
    with torch.no_grad():
        out = m(torch.from_numpy(x_ood), torch.from_numpy(s_ood)).numpy()

    meta = pd.DataFrame(
        {
            "oil_actual": np.full(32, 1000.0),
            "wc_actual": np.clip(rng.uniform(0.0, 1.0, size=32), 0.0, 1.0),
            "anchor_oil": np.full(32, 1000.0),
            "anchor_wc": np.full(32, 0.50),
            "last_oil": np.full(32, 1000.0),
            "last_wc": np.full(32, 0.50),
            "koval_wc_pred": rng.uniform(0.10, 0.90, size=32),
        }
    )

    if is_single:
        assert out.shape == (32, 3)
        assert np.all(np.abs(out) <= bound + 1e-6)
        assert np.all(out[:, 0] <= out[:, 1] + 1e-6)
        assert np.all(out[:, 1] <= out[:, 2] + 1e-6)
        pred_3d = np.stack([np.zeros((32, 3), dtype=np.float32), out], axis=1)
    else:
        assert out.shape == (32, 2, 3)
        assert np.all(np.abs(out[:, 1, :]) <= bound + 1e-6)
        pred_3d = np.sort(out, axis=-1)

    _, wc_pred = invert_predictions(
        pred_3d,
        meta,
        target_mode="median_log1p",
        wc_target_mode="koval_residual_bounded",
        wc_residual_bound=bound,
    )
    kp = meta["koval_wc_pred"].to_numpy()[:, None]
    assert np.all((wc_pred >= 0.0) & (wc_pred <= 1.0))
    assert np.all(np.abs(wc_pred - kp) <= bound + 1e-6)
    assert np.all(wc_pred[:, 0] <= wc_pred[:, 1] + 1e-6)
    assert np.all(wc_pred[:, 1] <= wc_pred[:, 2] + 1e-6)

    # Exact checkpoint round-trip preserves wc_residual_bound
    ckpt = tmp_path / f"{cls.__name__}_bounded.pt"
    save_torch_checkpoint(m, ckpt)
    m2, _ = load_torch_checkpoint(ckpt, torch.device("cpu"))
    assert m2.wc_residual_bound == pytest.approx(bound)
    with torch.no_grad():
        out2 = m2(torch.from_numpy(x_ood), torch.from_numpy(s_ood)).numpy()
    np.testing.assert_allclose(out, out2, rtol=1e-6, atol=1e-6)

    # make_targets clips bounded residuals and blend_quantile_predictions handles target-specific weights
    y_bnd = make_targets(
        meta,
        target_mode="median_log1p",
        wc_target_mode="koval_residual_bounded",
        wc_residual_bound=bound,
    )
    assert np.all(np.abs(y_bnd[:, 1]) <= bound + 1e-6)

    a = np.zeros((4, 2, 3), dtype=np.float32)
    b = np.ones((4, 2, 3), dtype=np.float32)
    c = np.full((4, 2, 3), 2.0, dtype=np.float32)
    bl = blend_quantile_predictions([a, b, c], [0.50, 0.25, 0.25], wc_weights=[0.25, 0.25, 0.50])
    np.testing.assert_allclose(bl[:, 0, :], 0.75, atol=1e-6)
    np.testing.assert_allclose(bl[:, 1, :], 1.25, atol=1e-6)


@pytest.mark.parametrize("family", ["gru", "tcn"])
def test_pre_instantiation_seeding_resume_invariance(tmp_path, family):
    """Training seeds (42, 43) cold must produce bit-for-bit identical seed 43 as resuming seed 42."""
    import shutil

    from volve.cli import _train_or_resume_torch
    from volve.config import PipelineConfig

    ds = _synth_dataset(n=100)
    tr_m = np.arange(len(ds.meta)) < 75
    va_m = ~tr_m
    scaler = PreCutoffScaler().fit(ds, fit_mask=tr_m)
    X_seq, st_all, w_all, _ = scaler.transform(ds)
    Y = make_targets(ds.meta, "median_log1p")

    cfg = PipelineConfig()
    cfg.model.max_epochs = 2
    cfg.model.batch_size = 32
    cfg.model.use_amp = False
    device = torch.device("cpu")
    exp_meta = {"family": family}

    def _builder():
        if family == "gru":
            return QuantileMultiWellGRU(X_seq.shape[2], st_all.shape[1], hidden=16)
        return QuantileMultiWellTCN(X_seq.shape[2], st_all.shape[1], hidden=16)

    cold_dir = tmp_path / f"cold_{family}"
    cold_dir.mkdir()
    res_dir = tmp_path / f"resume_{family}"
    res_dir.mkdir()

    # Cold run: train seed 42 then seed 43 in the same process
    cfg.paths.models_dir = cold_dir
    _train_or_resume_torch(
        cold_dir / f"{family}_seed42.pt",
        _builder,
        X_seq[tr_m],
        st_all[tr_m],
        Y[tr_m],
        w_all[tr_m],
        X_seq[va_m],
        st_all[va_m],
        Y[va_m],
        cfg,
        device,
        42,
        exp_meta,
        resume=False,
        sync_dir=None,
        is_conv=(family == "tcn"),
    )
    m43_cold, _, _ = _train_or_resume_torch(
        cold_dir / f"{family}_seed43.pt",
        _builder,
        X_seq[tr_m],
        st_all[tr_m],
        Y[tr_m],
        w_all[tr_m],
        X_seq[va_m],
        st_all[va_m],
        Y[va_m],
        cfg,
        device,
        43,
        exp_meta,
        resume=False,
        sync_dir=None,
        is_conv=(family == "tcn"),
    )

    # Resume run: copy seed 42 checkpoint, resume seed 42, train only seed 43
    shutil.copy2(cold_dir / f"{family}_seed42.pt", res_dir / f"{family}_seed42.pt")
    cfg.paths.models_dir = res_dir
    _, _, resumed42 = _train_or_resume_torch(
        res_dir / f"{family}_seed42.pt",
        _builder,
        X_seq[tr_m],
        st_all[tr_m],
        Y[tr_m],
        w_all[tr_m],
        X_seq[va_m],
        st_all[va_m],
        Y[va_m],
        cfg,
        device,
        42,
        exp_meta,
        resume=True,
        sync_dir=None,
        is_conv=(family == "tcn"),
    )
    assert resumed42 is True
    m43_res, _, resumed43 = _train_or_resume_torch(
        res_dir / f"{family}_seed43.pt",
        _builder,
        X_seq[tr_m],
        st_all[tr_m],
        Y[tr_m],
        w_all[tr_m],
        X_seq[va_m],
        st_all[va_m],
        Y[va_m],
        cfg,
        device,
        43,
        exp_meta,
        resume=True,
        sync_dir=None,
        is_conv=(family == "tcn"),
    )
    assert resumed43 is False

    for k in m43_cold.state_dict():
        assert torch.equal(m43_cold.state_dict()[k], m43_res.state_dict()[k]), f"Weight mismatch at {k}"
    p_cold, _ = predict_torch_model(m43_cold, X_seq[va_m], st_all[va_m], device)
    p_res, _ = predict_torch_model(m43_res, X_seq[va_m], st_all[va_m], device)
    np.testing.assert_array_equal(p_cold, p_res)


def test_tcn_seq_len_1_singleton_trailing_batch_no_batchnorm_crash():
    rng = np.random.default_rng(11)
    cfg = ModelConfig(max_epochs=1, batch_size=8, use_amp=False)
    n_tr = cfg.batch_size + 1  # triggers trailing batch of size 1
    n_va = 4
    X_tr = rng.normal(size=(n_tr, 1, 5)).astype(np.float32)
    s_tr = rng.normal(size=(n_tr, 3)).astype(np.float32)
    y_tr = rng.normal(size=(n_tr, 2)).astype(np.float32)
    w_tr = np.ones(n_tr, dtype=np.float32)
    X_va = rng.normal(size=(n_va, 1, 5)).astype(np.float32)
    s_va = rng.normal(size=(n_va, 3)).astype(np.float32)
    y_va = rng.normal(size=(n_va, 2)).astype(np.float32)

    torch.manual_seed(0)
    m = QuantileMultiWellTCN(n_seq_feats=5, n_static_feats=3, hidden=8)
    _, info = train_torch_model(
        m,
        X_tr,
        s_tr,
        y_tr,
        w_tr,
        X_va,
        s_va,
        y_va,
        cfg,
        device=torch.device("cpu"),
        is_quantile=True,
        seed=42,
    )
    assert np.isfinite(info["best_val_loss"])


@pytest.mark.parametrize(
    "cls,expected_shape",
    [
        (QuantileMultiWellGRU, (0, 2, 3)),
        (QuantileMultiWellTCN, (0, 2, 3)),
        (SingleTargetQuantileGRU, (0, 3)),
        (SingleTargetQuantileTCN, (0, 3)),
        (MultiWellGRU, (0, 2)),
    ],
)
def test_predict_torch_model_empty_inputs(cls, expected_shape):
    m = cls(5, 3, hidden=8)
    x_empty = np.empty((0, 4, 5), dtype=np.float32)
    s_empty = np.empty((0, 3), dtype=np.float32)
    preds, ms = predict_torch_model(m, x_empty, s_empty, torch.device("cpu"))
    assert preds.shape == expected_shape
    assert preds.dtype == np.float32
    assert ms == 0.0


def test_norne_open_loop_type_hints_resolve():
    import inspect
    import typing

    import volve.norne_open_loop as norne_open_loop

    checked = 0
    for _name, obj in inspect.getmembers(norne_open_loop, inspect.isfunction):
        if obj.__module__ != norne_open_loop.__name__:
            continue
        ann = getattr(obj, "__annotations__", {})
        if any("dt.date" in str(v) for v in ann.values()):
            hints = typing.get_type_hints(obj)
            assert hints
            checked += 1
    for _cname, cls in inspect.getmembers(norne_open_loop, inspect.isclass):
        if cls.__module__ != norne_open_loop.__name__:
            continue
        for _mname, meth in inspect.getmembers(cls, inspect.isfunction):
            ann = getattr(meth, "__annotations__", {})
            if any("dt.date" in str(v) for v in ann.values()):
                hints = typing.get_type_hints(meth)
                assert hints
                checked += 1
    assert checked >= 4


def test_run_cv_model_family_wc_residual_bound():
    import inspect

    from volve import cv
    from volve.config import PipelineConfig

    sig = inspect.signature(cv._run_cv_model_family)
    assert "wc_residual_bound" in sig.parameters
    assert sig.parameters["wc_residual_bound"].default is None

    ds = _synth_dataset(n=120)
    ds.meta["koval_wc_pred"] = np.clip(0.45 + 0.02 * np.sin(np.arange(len(ds.meta))), 0.1, 0.9)
    tr_m = np.arange(len(ds.meta)) < 90
    va_m = ~tr_m
    fold = {
        "fold": 1,
        "val_start": ds.meta.loc[va_m, "target_date"].min().strftime("%Y-%m-%d"),
        "val_end": (ds.meta.loc[va_m, "target_date"].max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        "es_start": ds.meta.loc[tr_m, "target_date"].iloc[60].strftime("%Y-%m-%d"),
        "outer_tr": tr_m,
        "inner_tr": tr_m,
        "inner_es": tr_m,
        "val_m": va_m,
    }
    cfg = PipelineConfig()
    bound = 0.10
    res = cv._run_cv_model_family(
        ds,
        [fold],
        cfg,
        torch.device("cpu"),
        target_mode="median_log1p",
        model_type="gbr",
        wc_target_mode="koval_residual_bounded",
        wc_residual_bound=bound,
    )
    assert len(res) == 1
    wc_diff = np.abs(
        res[0]["df"]["wc_P50_mid"].to_numpy(dtype=np.float64)
        - res[0]["meta_va"]["koval_wc_pred"].to_numpy(dtype=np.float64)
    )
    assert np.all(wc_diff <= bound + 1e-6)


def test_wc_residual_bound_and_wc_blend_weights_forwarding(monkeypatch, tmp_path):
    import inspect

    from volve import backtest, cv
    from volve.config import PipelineConfig

    assert "wc_residual_bound" in inspect.signature(cv.run_blend_permutation_importance).parameters
    assert "wc_residual_bound" in inspect.signature(cv.run_permutation_importance).parameters

    ds = _synth_dataset(n=120)
    ds.meta["target_date"] = pd.date_range("2014-01-01", periods=120, freq="D")
    ds.meta["win_end_date"] = ds.meta["target_date"] - pd.Timedelta(days=90)
    ds.meta["lag_date"] = ds.meta["target_date"] - pd.Timedelta(days=90)
    ds.meta["koval_wc_pred"] = 0.45

    cfg = PipelineConfig()
    cfg.paths.models_dir = tmp_path / "models"
    cfg.paths.tables_dir = tmp_path / "tables"
    cfg.paths.figures_dir = tmp_path / "figures"
    cfg.features.horizon_days = 90
    cfg.features.feature_set = "v1_baseline"
    cfg.model.decoupled_targets = False
    cfg.model.blend_gru_weight = 0.5
    cfg.model.blend_tcn_weight = 0.3
    cfg.model.blend_gbr_weight = 0.2
    cfg.model.h90_feature_set = "v1_baseline"
    cfg.model.h90_wc_blend_weights = (0.1, 0.2, 0.7)

    captured_wc_weights = []
    orig_blend = backtest.blend_quantile_predictions

    def _spy_blend(preds_list, weights, wc_weights=None):
        captured_wc_weights.append(None if wc_weights is None else tuple(wc_weights))
        return orig_blend(preds_list, weights, wc_weights=wc_weights)

    class _DummyGBR:
        def __init__(self, *args, **kwargs):
            pass

        def fit(self, X, Y, **kwargs):
            return self

        def predict(self, X):
            return np.zeros((len(X), 2, 3), dtype=np.float32)

    monkeypatch.setattr(backtest, "build_horizon_dataset", lambda *a, **kw: ds)
    monkeypatch.setattr(backtest, "train_torch_model", lambda m, *a, **kw: (m, {"best_val_loss": 0.0}))
    monkeypatch.setattr(
        backtest,
        "predict_torch_model",
        lambda m, x, s, d, **kw: (np.zeros((len(x), 2, 3), dtype=np.float32), 0.0),
    )
    monkeypatch.setattr(backtest, "PooledQuantileHistGBR", _DummyGBR)
    monkeypatch.setattr(backtest, "blend_quantile_predictions", _spy_blend)

    backtest.run_multi_origin_backtest(
        prod_all=pd.DataFrame(),
        field_wi_df=pd.DataFrame(),
        inj_df=None,
        cfg=cfg,
        smoke=True,
        origins=[("2014-04-01", "2014-04-20", False)],
    )
    assert captured_wc_weights, "Expected blend_quantile_predictions to be called"
    assert all(w == (0.1, 0.2, 0.7) for w in captured_wc_weights)


def test_has_causal_allocated_injection_no_post_cutoff_fallthrough():
    from volve.physics import _has_causal_allocated_injection

    post_only = pd.Series([50.0, 120.0], index=pd.to_datetime(["2020-06-05", "2020-06-06"]))
    assert _has_causal_allocated_injection(post_only, fit_cutoff="2020-06-01") is False
    assert _has_causal_allocated_injection(post_only, fit_cutoff="") is True


def test_precutoff_scaler_inf_safety_and_atomic_save(tmp_path):
    ds = _synth_dataset(n=40)
    ds.X_seq_raw[0, 0, 0] = np.inf
    ds.X_seq_raw[1, 0, 0] = -np.inf
    ds.static_raw[0, 0] = np.inf
    ds.static_raw[1, 0] = -np.inf

    tr_m = np.ones(len(ds.meta), dtype=bool)
    scaler = PreCutoffScaler().fit(ds, fit_mask=tr_m)
    assert np.isfinite(scaler.seq_mean).all()
    assert np.isfinite(scaler.seq_std).all()
    assert np.isfinite(scaler.static_mean).all()
    assert np.isfinite(scaler.static_std).all()

    X_seq, st_all, _, _ = scaler.transform(ds)
    assert np.isfinite(X_seq).all()
    assert np.isfinite(st_all).all()

    out = tmp_path / "nested" / "scaler.pkl"
    scaler.save(out)
    assert out.exists()
    assert not list(out.parent.glob("*.tmp"))


def test_atomic_savefig_and_atomic_model_saves(tmp_path):
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    from volve.io_utils import atomic_savefig

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    img_path = tmp_path / "figs" / "chart.png"
    atomic_savefig(fig, img_path, dpi=80)
    plt.close(fig)
    assert img_path.exists() and img_path.stat().st_size > 0
    assert not list(img_path.parent.glob("*.tmp*"))

    # Atomic torch checkpoint + GBR save into nested dirs
    m = MultiWellGRU(5, 3, hidden=8)
    ckpt = tmp_path / "ckpts" / "gru.pt"
    save_torch_checkpoint(m, ckpt)
    assert ckpt.exists() and not list(ckpt.parent.glob("*.tmp"))

    ds = _synth_dataset(n=60)
    Y = make_targets(ds.meta, "median_log")
    gbr = PooledQuantileHistGBR(max_iter=5, min_samples_leaf=5, random_state=42).fit(ds.X_tab, Y)
    gbr_path = tmp_path / "gbr" / "model.pkl"
    gbr.save(gbr_path)
    assert gbr_path.exists() and not list(gbr_path.parent.glob("*.tmp"))


def test_blend_quantile_predictions_rejects_nonpositive_weights():
    a = np.ones((4, 2, 3), dtype=np.float32)
    b = np.ones((4, 2, 3), dtype=np.float32) * 2.0
    with pytest.raises(ValueError, match="weights"):
        blend_quantile_predictions([a, b], [0.0, 0.0])
    with pytest.raises(ValueError, match="weights"):
        blend_quantile_predictions([a, b], [-1.0, 0.5])
    with pytest.raises(ValueError, match="wc_weights"):
        blend_quantile_predictions([a, b], [0.5, 0.5], wc_weights=[0.0, 0.0])


def test_train_torch_model_guards_nonfinite_val_loss():
    class _NanValModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(3, 2 * 3)

        def forward(self, x_seq, x_stat):
            out = self.lin(x_stat).view(-1, 2, 3)
            if not self.training:
                return out * float("nan")
            return out

    rng = np.random.default_rng(0)
    X = rng.normal(size=(16, 4, 5)).astype(np.float32)
    S = rng.normal(size=(16, 3)).astype(np.float32)
    Y = rng.normal(size=(16, 2)).astype(np.float32)
    W = np.ones(16, dtype=np.float32)
    cfg = ModelConfig(max_epochs=5, batch_size=8, use_amp=False, early_stop_patience=2)
    _, info = train_torch_model(
        _NanValModel(), X, S, Y, W, X[:4], S[:4], Y[:4], cfg, device=torch.device("cpu"), is_quantile=True, seed=42
    )
    assert info["best_epoch"] == 0
    assert info["best_val_loss"] == float("inf")


def test_peak_anchored_arps_deduplicates_dates():
    from volve.models import PeakAnchoredArpsBaseline

    dates = pd.date_range("2020-01-01", periods=60, freq="D")
    prod = pd.DataFrame(
        {
            "NPD_WELL_BORE_NAME": "W1",
            "DATEPRD": dates,
            "oil_24h": 500.0 * np.exp(-0.005 * np.arange(60)),
        }
    )
    prod_dup = pd.concat([prod, prod.iloc[:10]], ignore_index=True)
    m_clean = PeakAnchoredArpsBaseline().fit(prod, cutoff_date="2020-04-01")
    m_dup = PeakAnchoredArpsBaseline().fit(prod_dup, cutoff_date="2020-04-01")
    assert m_clean.params["W1"][0] == m_dup.params["W1"][0]
    assert m_clean.params["W1"][1] == pytest.approx(m_dup.params["W1"][1], rel=1e-10)
    assert m_clean.params["W1"][2] == pytest.approx(m_dup.params["W1"][2], rel=1e-10)
