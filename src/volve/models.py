"""Forecasting model zoo: MultiWellGRU, QuantileGRU, QuantileTCN, QuantileHistGBR, Arps, Blender."""

from __future__ import annotations

import contextlib
import hashlib
import os
import tempfile
import time
import warnings
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from torch.utils.data import DataLoader, TensorDataset

from volve.config import ModelConfig, seed_everything
from volve.io_utils import atomic_save_joblib


def pinball_loss(
    pred_q: torch.Tensor,
    target: torch.Tensor,
    q_tensor: torch.Tensor,
) -> torch.Tensor:
    """Compute pinball loss strictly in float32 for numerical stability under AMP."""
    pq = pred_q.float()
    tgt = target.float().unsqueeze(-1)
    qt = q_tensor.float()
    err = tgt - pq
    return torch.maximum(qt * err, (qt - 1.0) * err).mean(dim=-1)


class MultiWellGRU(nn.Module):
    """2-layer sequence GRU with static well/anchor conditioning for point forecasts."""

    def __init__(
        self,
        n_seq_feats: int,
        n_static_feats: int,
        hidden: int = 64,
        num_layers: int = 2,
        gru_dropout: float = 0.2,
        head_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.init_kwargs = dict(
            n_seq_feats=n_seq_feats,
            n_static_feats=n_static_feats,
            hidden=hidden,
            num_layers=num_layers,
            gru_dropout=gru_dropout,
            head_dropout=head_dropout,
        )
        self.gru = nn.GRU(
            n_seq_feats,
            hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden + n_static_feats, 32),
            nn.SiLU(),
            nn.Dropout(head_dropout),
            nn.Linear(32, 2),
        )

    def forward(self, x_seq: torch.Tensor, x_stat: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x_seq)
        h = torch.cat([out[:, -1, :], x_stat], dim=-1)
        return self.head(h)


def _validate_wc_residual_bound(wc_residual_bound: float | None) -> float | None:
    if wc_residual_bound is None:
        return None
    val = float(wc_residual_bound)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"wc_residual_bound must be a finite positive number, got {wc_residual_bound!r}.")
    return val


class QuantileMultiWellGRU(nn.Module):
    """2-layer sequence GRU outputting (B, 2, n_q) quantiles for oil & water cut."""

    def __init__(
        self,
        n_seq_feats: int,
        n_static_feats: int,
        hidden: int = 64,
        num_layers: int = 2,
        n_q: int = 3,
        gru_dropout: float = 0.2,
        head_dropout: float = 0.15,
        wc_residual_bound: float | None = None,
    ) -> None:
        super().__init__()
        self.n_q = n_q
        self.wc_residual_bound = _validate_wc_residual_bound(wc_residual_bound)
        self.init_kwargs = dict(
            n_seq_feats=n_seq_feats,
            n_static_feats=n_static_feats,
            hidden=hidden,
            num_layers=num_layers,
            n_q=n_q,
            gru_dropout=gru_dropout,
            head_dropout=head_dropout,
            wc_residual_bound=self.wc_residual_bound,
        )
        self.gru = nn.GRU(
            n_seq_feats,
            hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden + n_static_feats, 32),
            nn.SiLU(),
            nn.Dropout(head_dropout),
            nn.Linear(32, 2 * n_q),
        )

    def forward(self, x_seq: torch.Tensor, x_stat: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x_seq)
        h = torch.cat([out[:, -1, :], x_stat], dim=-1)
        raw = self.head(h).view(-1, 2, self.n_q)
        if self.wc_residual_bound is not None:
            oil_out = raw[:, 0, :]
            wc_out = self.wc_residual_bound * torch.tanh(raw[:, 1, :])
            return torch.stack([oil_out, wc_out], dim=1)
        return raw


class _CausalResidualBlock(nn.Module):
    """Dilated strictly-causal 1D convolution block (left padding only)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.drop = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, (self.pad, 0))
        h = self.drop(F.silu(self.bn1(self.conv1(h))))
        h = F.pad(h, (self.pad, 0))
        h = self.drop(F.silu(self.bn2(self.conv2(h))))
        return F.silu(h + self.downsample(x))


class QuantileMultiWellTCN(nn.Module):
    """Lightweight dilated causal 1D-CNN / TCN outputting (B, 2, n_q) quantiles."""

    def __init__(
        self,
        n_seq_feats: int,
        n_static_feats: int,
        hidden: int = 48,
        dilations: tuple[int, ...] = (1, 2, 4),
        kernel_size: int = 3,
        n_q: int = 3,
        dropout: float = 0.2,
        head_dropout: float = 0.15,
        wc_residual_bound: float | None = None,
    ) -> None:
        super().__init__()
        self.n_q = n_q
        self.wc_residual_bound = _validate_wc_residual_bound(wc_residual_bound)
        self.init_kwargs = dict(
            n_seq_feats=n_seq_feats,
            n_static_feats=n_static_feats,
            hidden=hidden,
            dilations=dilations,
            kernel_size=kernel_size,
            n_q=n_q,
            dropout=dropout,
            head_dropout=head_dropout,
            wc_residual_bound=self.wc_residual_bound,
        )
        blocks = []
        in_ch = n_seq_feats
        for d in dilations:
            blocks.append(_CausalResidualBlock(in_ch, hidden, kernel_size, d, dropout))
            in_ch = hidden
        self.network = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Linear(hidden + n_static_feats, 32),
            nn.SiLU(),
            nn.Dropout(head_dropout),
            nn.Linear(32, 2 * n_q),
        )

    def forward(self, x_seq: torch.Tensor, x_stat: torch.Tensor) -> torch.Tensor:
        # (B, T, C) -> (B, C, T)
        z = self.network(x_seq.transpose(1, 2))
        h = torch.cat([z[:, :, -1], x_stat], dim=-1)
        raw = self.head(h).view(-1, 2, self.n_q)
        if self.wc_residual_bound is not None:
            oil_out = raw[:, 0, :]
            wc_out = self.wc_residual_bound * torch.tanh(raw[:, 1, :])
            return torch.stack([oil_out, wc_out], dim=1)
        return raw


def _apply_monotonic_quantiles(raw_q: torch.Tensor) -> torch.Tensor:
    """Parameterize (p50 - softplus(d_lo), p50, p50 + softplus(d_hi)) so quantiles never cross."""
    if raw_q.shape[-1] != 3:
        raise ValueError(f"monotonic_quantiles requires n_q=3, got {raw_q.shape[-1]}")
    d_lo, p50, d_hi = raw_q[..., 0], raw_q[..., 1], raw_q[..., 2]
    p90 = p50 - F.softplus(d_lo)
    p10 = p50 + F.softplus(d_hi)
    return torch.stack([p90, p50, p10], dim=-1)


class SingleTargetQuantileGRU(nn.Module):
    """2-layer sequence GRU outputting (B, n_q) quantiles for a single target (oil or water cut)."""

    def __init__(
        self,
        n_seq_feats: int,
        n_static_feats: int,
        hidden: int = 64,
        num_layers: int = 2,
        n_q: int = 3,
        gru_dropout: float = 0.2,
        head_dropout: float = 0.15,
        monotonic_quantiles: bool = False,
        wc_residual_bound: float | None = None,
    ) -> None:
        super().__init__()
        if monotonic_quantiles and n_q != 3:
            raise ValueError(f"monotonic_quantiles requires n_q=3, got {n_q}")
        self.n_q = n_q
        self.monotonic_quantiles = bool(monotonic_quantiles)
        self.wc_residual_bound = _validate_wc_residual_bound(wc_residual_bound)
        self.init_kwargs = dict(
            n_seq_feats=n_seq_feats,
            n_static_feats=n_static_feats,
            hidden=hidden,
            num_layers=num_layers,
            n_q=n_q,
            gru_dropout=gru_dropout,
            head_dropout=head_dropout,
            monotonic_quantiles=self.monotonic_quantiles,
            wc_residual_bound=self.wc_residual_bound,
        )
        self.gru = nn.GRU(
            n_seq_feats,
            hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden + n_static_feats, 32),
            nn.SiLU(),
            nn.Dropout(head_dropout),
            nn.Linear(32, n_q),
        )

    def forward(self, x_seq: torch.Tensor, x_stat: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x_seq)
        h = torch.cat([out[:, -1, :], x_stat], dim=-1)
        raw = self.head(h)
        if self.monotonic_quantiles:
            raw = _apply_monotonic_quantiles(raw)
        if self.wc_residual_bound is not None:
            raw = self.wc_residual_bound * torch.tanh(raw)
        return raw


class SingleTargetQuantileTCN(nn.Module):
    """Lightweight dilated causal 1D-CNN / TCN outputting (B, n_q) quantiles for a single target."""

    def __init__(
        self,
        n_seq_feats: int,
        n_static_feats: int,
        hidden: int = 48,
        dilations: tuple[int, ...] = (1, 2, 4),
        kernel_size: int = 3,
        n_q: int = 3,
        dropout: float = 0.2,
        head_dropout: float = 0.15,
        monotonic_quantiles: bool = False,
        wc_residual_bound: float | None = None,
    ) -> None:
        super().__init__()
        if monotonic_quantiles and n_q != 3:
            raise ValueError(f"monotonic_quantiles requires n_q=3, got {n_q}")
        self.n_q = n_q
        self.monotonic_quantiles = bool(monotonic_quantiles)
        self.wc_residual_bound = _validate_wc_residual_bound(wc_residual_bound)
        self.init_kwargs = dict(
            n_seq_feats=n_seq_feats,
            n_static_feats=n_static_feats,
            hidden=hidden,
            dilations=dilations,
            kernel_size=kernel_size,
            n_q=n_q,
            dropout=dropout,
            head_dropout=head_dropout,
            monotonic_quantiles=self.monotonic_quantiles,
            wc_residual_bound=self.wc_residual_bound,
        )
        blocks = []
        in_ch = n_seq_feats
        for d in dilations:
            blocks.append(_CausalResidualBlock(in_ch, hidden, kernel_size, d, dropout))
            in_ch = hidden
        self.network = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Linear(hidden + n_static_feats, 32),
            nn.SiLU(),
            nn.Dropout(head_dropout),
            nn.Linear(32, n_q),
        )

    def forward(self, x_seq: torch.Tensor, x_stat: torch.Tensor) -> torch.Tensor:
        z = self.network(x_seq.transpose(1, 2))
        h = torch.cat([z[:, :, -1], x_stat], dim=-1)
        raw = self.head(h)
        if self.monotonic_quantiles:
            raw = _apply_monotonic_quantiles(raw)
        if self.wc_residual_bound is not None:
            raw = self.wc_residual_bound * torch.tanh(raw)
        return raw


MODEL_REGISTRY = {
    "MultiWellGRU": MultiWellGRU,
    "QuantileMultiWellGRU": QuantileMultiWellGRU,
    "QuantileMultiWellTCN": QuantileMultiWellTCN,
    "SingleTargetQuantileGRU": SingleTargetQuantileGRU,
    "SingleTargetQuantileTCN": SingleTargetQuantileTCN,
}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@contextlib.contextmanager
def _deterministic_torch_algorithms() -> Iterator[None]:
    """Use reproducible kernels when model predictions feed an OOF weight fit."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    cudnn_deterministic = torch.backends.cudnn.deterministic
    cudnn_benchmark = torch.backends.cudnn.benchmark
    try:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=torch.cuda.is_available())
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
        torch.backends.cudnn.deterministic = cudnn_deterministic
        torch.backends.cudnn.benchmark = cudnn_benchmark


def train_torch_model(
    model: nn.Module,
    X_tr: np.ndarray,
    stat_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: np.ndarray,
    stat_va: np.ndarray,
    y_va: np.ndarray,
    cfg: ModelConfig,
    device: torch.device,
    is_quantile: bool = True,
    seed: int = 42,
    max_epochs: int | None = None,
    early_stop_patience: int | None = None,
    lr_patience: int | None = None,
    wc_physics_reg_weight: float = 0.0,
    wc_physics_drop_tol: float = 0.05,
    target_kind: str = "joint",
) -> tuple[nn.Module, dict[str, Any]]:
    """Train a PyTorch sequence model with GPU-resident batching (or pinned DataLoader), optional AMP, and early stopping."""
    is_conv = any(isinstance(mod, nn.Conv1d) for mod in model.modules())
    epochs = max_epochs if max_epochs is not None else cfg.max_epochs
    es_pat = early_stop_patience if early_stop_patience is not None else cfg.early_stop_patience
    lr_pat = lr_patience if lr_patience is not None else cfg.lr_patience

    use_cuda = device.type == "cuda"
    use_amp = bool(cfg.use_amp and use_cuda)
    use_gpu_cache = bool(use_cuda and cfg.use_gpu_cache)

    single_target = (y_tr.ndim == 1) or (y_tr.ndim == 2 and y_tr.shape[1] == 1)
    y_tr_arr = np.ascontiguousarray(y_tr.reshape(-1) if single_target else y_tr, dtype=np.float32)
    y_va_arr = np.ascontiguousarray(y_va.reshape(-1) if single_target else y_va, dtype=np.float32)

    x_tr_t = torch.from_numpy(np.ascontiguousarray(X_tr, dtype=np.float32))
    s_tr_t = torch.from_numpy(np.ascontiguousarray(stat_tr, dtype=np.float32))
    y_tr_t = torch.from_numpy(y_tr_arr)
    w_tr_t = torch.from_numpy(np.ascontiguousarray(w_tr, dtype=np.float32))

    if use_gpu_cache:
        x_tr_g = x_tr_t.to(device)
        s_tr_g = s_tr_t.to(device)
        y_tr_g = y_tr_t.to(device)
        w_tr_g = w_tr_t.to(device)
        n_tr = len(x_tr_g)
        gpu_gen = torch.Generator(device=device).manual_seed(seed)
        train_loader = None
    else:
        train_ds = TensorDataset(x_tr_t, s_tr_t, y_tr_t, w_tr_t)
        gen = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            pin_memory=use_cuda,
            num_workers=0,
            generator=gen,
        )

    va_seq_t = torch.from_numpy(np.ascontiguousarray(X_va, dtype=np.float32)).to(device)
    va_stat_t = torch.from_numpy(np.ascontiguousarray(stat_va, dtype=np.float32)).to(device)
    va_y_t = torch.from_numpy(y_va_arr).to(device)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if is_quantile:
        q_t = torch.tensor(cfg.quantiles, device=device, dtype=torch.float32)
        wc_w = cfg.wc_loss_weight
    else:
        loss_oil_fn = nn.SmoothL1Loss(reduction="none", beta=0.15)
        loss_wc_fn = nn.SmoothL1Loss(reduction="none", beta=0.05)
        wc_w = cfg.point_wc_loss_weight

    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_ep = 0
    bad_epochs = 0

    cudnn_deterministic = torch.backends.cudnn.deterministic
    try:
        seed_everything(seed, deterministic=not is_conv or torch.are_deterministic_algorithms_enabled())
        model = model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=lr_pat, factor=0.5)
        t0 = time.perf_counter()
        for ep in range(1, epochs + 1):
            model.train()
            if use_gpu_cache:
                perm = torch.randperm(n_tr, generator=gpu_gen, device=device)
                batch_iter = (
                    (
                        x_tr_g[perm[i : i + cfg.batch_size]],
                        s_tr_g[perm[i : i + cfg.batch_size]],
                        y_tr_g[perm[i : i + cfg.batch_size]],
                        w_tr_g[perm[i : i + cfg.batch_size]],
                    )
                    for i in range(0, n_tr, cfg.batch_size)
                )
            else:
                batch_iter = train_loader  # type: ignore[assignment]

            for bx, bs, by, bw in batch_iter:
                if is_conv and bx.shape[0] == 1 and bx.shape[1] == 1:
                    continue
                if not use_gpu_cache:
                    bx = bx.to(device, non_blocking=use_cuda)
                    bs = bs.to(device, non_blocking=use_cuda)
                    by = by.to(device, non_blocking=use_cuda)
                    bw = bw.to(device, non_blocking=use_cuda)
                opt.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred = model(bx, bs)
                # Compute loss strictly in FP32 so pinball gradients never underflow
                if is_quantile and single_target:
                    loss = (bw.float() * pinball_loss(pred, by, q_t)).mean()
                elif not is_quantile and single_target:
                    loss = (bw.float() * loss_oil_fn(pred.float().squeeze(-1), by.float())).mean()
                elif is_quantile:
                    lo = pinball_loss(pred[:, 0, :], by[:, 0], q_t)
                    lw = pinball_loss(pred[:, 1, :], by[:, 1], q_t)
                    loss = (bw.float() * (lo + wc_w * lw)).mean()
                else:
                    pf = pred.float()
                    byf = by.float()
                    lo = loss_oil_fn(pf[:, 0], byf[:, 0])
                    lw = loss_wc_fn(pf[:, 1], byf[:, 1])
                    loss = (bw.float() * (lo + wc_w * lw)).mean()

                # Optional soft physics regularization penalizing extreme unphysical WC drops
                if wc_physics_reg_weight > 0.0:
                    if single_target and target_kind == "wc":
                        wc_mid = pred[:, 1].float() if is_quantile else pred.float().squeeze(-1)
                        loss = (
                            loss
                            + float(wc_physics_reg_weight) * F.relu(-wc_mid - float(wc_physics_drop_tol)).pow(2).mean()
                        )
                    elif (not single_target) and target_kind == "joint":
                        wc_mid = pred[:, 1, 1].float() if is_quantile else pred[:, 1].float()
                        loss = (
                            loss
                            + float(wc_physics_reg_weight) * F.relu(-wc_mid - float(wc_physics_drop_tol)).pow(2).mean()
                        )

                if use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                    opt.step()

            model.eval()
            with torch.no_grad():
                with torch.amp.autocast("cuda", enabled=use_amp):
                    vp = model(va_seq_t, va_stat_t)
                if is_quantile and single_target:
                    vloss = pinball_loss(vp, va_y_t, q_t).mean().item()
                elif not is_quantile and single_target:
                    vloss = loss_oil_fn(vp.float().squeeze(-1), va_y_t.float()).mean().item()
                elif is_quantile:
                    vloss = (
                        (
                            pinball_loss(vp[:, 0, :], va_y_t[:, 0], q_t)
                            + wc_w * pinball_loss(vp[:, 1, :], va_y_t[:, 1], q_t)
                        )
                        .mean()
                        .item()
                    )
                else:
                    vpf = vp.float()
                    vloss = (
                        (loss_oil_fn(vpf[:, 0], va_y_t[:, 0]) + wc_w * loss_wc_fn(vpf[:, 1], va_y_t[:, 1]))
                        .mean()
                        .item()
                    )

            if not np.isfinite(vloss):
                bad_epochs += 1
                if bad_epochs >= es_pat:
                    break
                continue
            sched.step(vloss)
            if vloss < best_val:
                best_val = vloss
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= es_pat:
                    break
    finally:
        torch.backends.cudnn.deterministic = cudnn_deterministic

    train_sec = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    info = {
        "seed": seed,
        "best_epoch": best_ep,
        "best_val_loss": float(best_val),
        "train_sec": float(train_sec),
        "n_params": count_parameters(model),
        "amp": use_amp,
        "gpu_cache": use_gpu_cache,
    }
    return model, info


def predict_torch_model(
    model: nn.Module,
    X_seq: np.ndarray,
    static_all: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> tuple[np.ndarray, float]:
    """Run batched inference and return (predictions_np, latency_ms)."""
    model = model.to(device)
    model.eval()
    if len(X_seq) == 0:
        if isinstance(model, (QuantileMultiWellGRU, QuantileMultiWellTCN)):
            empty = np.empty((0, 2, int(model.n_q)), dtype=np.float32)
        elif isinstance(model, (SingleTargetQuantileGRU, SingleTargetQuantileTCN)):
            empty = np.empty((0, int(model.n_q)), dtype=np.float32)
        elif isinstance(model, MultiWellGRU):
            empty = np.empty((0, 2), dtype=np.float32)
        else:
            with torch.no_grad():
                dx = torch.zeros((1, *X_seq.shape[1:]), dtype=torch.float32, device=device)
                ds = torch.zeros((1, *static_all.shape[1:]), dtype=torch.float32, device=device)
                dout = model(dx, ds)
            empty = np.empty((0, *dout.shape[1:]), dtype=np.float32)
        return empty, 0.0
    preds = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(X_seq), batch_size):
            bx = torch.from_numpy(np.ascontiguousarray(X_seq[i : i + batch_size], dtype=np.float32)).to(device)
            bs = torch.from_numpy(np.ascontiguousarray(static_all[i : i + batch_size], dtype=np.float32)).to(device)
            preds.append(model(bx, bs).float().cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return np.concatenate(preds, axis=0), latency_ms


def save_torch_checkpoint(
    model: nn.Module,
    path: Path | str,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save PyTorch checkpoint atomically with class name, constructor kwargs, and metadata."""
    payload = {
        "arch": model.__class__.__name__,
        "init_kwargs": getattr(model, "init_kwargs", {}),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "metadata": metadata or {},
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=p.parent,
            prefix=f".{p.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
        torch.save(payload, tmp_path)
        os.replace(tmp_path, p)
    except BaseException:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        raise


def load_torch_checkpoint(
    path: Path | str,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Reload PyTorch model checkpoint saved by save_torch_checkpoint."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    cls = MODEL_REGISTRY[payload["arch"]]
    model = cls(**payload["init_kwargs"])
    model.load_state_dict(payload["state_dict"])
    model = model.to(device)
    model.eval()
    return model, payload.get("metadata", {})


class PooledQuantileHistGBR:
    """Pooled HistGradientBoostingRegressor quantile ensemble (P90 / P50 / P10) for oil & WC."""

    def __init__(
        self,
        quantiles: Sequence[float] = (0.10, 0.50, 0.90),
        max_depth: int = 4,
        learning_rate: float = 0.05,
        max_iter: int = 200,
        min_samples_leaf: int = 25,
        random_state: int = 42,
    ) -> None:
        self.quantiles = tuple(quantiles)
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.models_oil: list[HistGradientBoostingRegressor] = []
        self.models_wc: list[HistGradientBoostingRegressor] = []
        self.feature_cols: list[str] = []
        self.oil_feature_cols: list[str] = []
        self.wc_feature_cols: list[str] = []
        self.train_sec: float = 0.0

    def fit(
        self,
        X_tab: pd.DataFrame,
        Y: np.ndarray,
        sample_weight: np.ndarray | None = None,
        oil_feature_cols: Sequence[str] | None = None,
        wc_feature_cols: Sequence[str] | None = None,
    ) -> PooledQuantileHistGBR:
        self.feature_cols = list(X_tab.columns)
        self.oil_feature_cols = list(oil_feature_cols) if oil_feature_cols is not None else list(X_tab.columns)
        self.wc_feature_cols = list(wc_feature_cols) if wc_feature_cols is not None else list(X_tab.columns)
        cat_cols_oil = ["well_id"] if "well_id" in self.oil_feature_cols else None
        cat_cols_wc = ["well_id"] if "well_id" in self.wc_feature_cols else None
        X_oil = X_tab[self.oil_feature_cols]
        X_wc = X_tab[self.wc_feature_cols]
        self.models_oil = []
        self.models_wc = []
        t0 = time.perf_counter()
        for q in self.quantiles:
            mo = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                max_iter=self.max_iter,
                min_samples_leaf=self.min_samples_leaf,
                categorical_features=cat_cols_oil,
                random_state=self.random_state,
            )
            mo.fit(X_oil, Y[:, 0], sample_weight=sample_weight)
            self.models_oil.append(mo)

            mw = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                max_iter=self.max_iter,
                min_samples_leaf=self.min_samples_leaf,
                categorical_features=cat_cols_wc,
                random_state=self.random_state,
            )
            mw.fit(X_wc, Y[:, 1], sample_weight=sample_weight)
            self.models_wc.append(mw)
        self.train_sec = time.perf_counter() - t0
        return self

    def predict(self, X_tab: pd.DataFrame) -> np.ndarray:
        oil_cols = getattr(self, "oil_feature_cols", None) or self.feature_cols
        wc_cols = getattr(self, "wc_feature_cols", None) or self.feature_cols
        X_oil = X_tab[oil_cols]
        X_wc = X_tab[wc_cols]
        oil_q = np.stack([m.predict(X_oil) for m in self.models_oil], axis=-1)
        wc_q = np.stack([m.predict(X_wc) for m in self.models_wc], axis=-1)
        preds = np.stack([oil_q, wc_q], axis=1).astype(np.float32)
        return np.sort(preds, axis=-1)

    def predict_timed(self, X_tab: pd.DataFrame) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        preds = self.predict(X_tab)
        return preds, (time.perf_counter() - t0) * 1000.0

    def save(self, path: Path | str) -> None:
        atomic_save_joblib(self, path)

    @staticmethod
    def load(path: Path | str) -> PooledQuantileHistGBR:
        return joblib.load(Path(path))


class PeakAnchoredArpsBaseline:
    """Strictly causal per-well peak-anchored exponential Arps decline baseline."""

    def __init__(self) -> None:
        self.params: dict[str, tuple[pd.Timestamp, float, float]] = {}

    def fit(self, prod_df: pd.DataFrame, cutoff_date: str) -> PeakAnchoredArpsBaseline:
        cutoff_ts = pd.Timestamp(cutoff_date)
        self.params = {}
        act = prod_df[(prod_df["DATEPRD"] < cutoff_ts) & (prod_df["oil_24h"].notna()) & (prod_df["oil_24h"] > 0)].copy()
        for well, grp in act.groupby("NPD_WELL_BORE_NAME"):
            w = grp.drop_duplicates("DATEPRD").sort_values("DATEPRD").reset_index(drop=True)
            if len(w) < 30:
                self.params[well] = (w["DATEPRD"].iloc[-1], float(w["oil_24h"].median()), 0.0)
                continue
            smooth = w["oil_24h"].rolling(30, min_periods=5, center=True).mean()
            peak_idx = int(smooth.idxmax())
            d_fit = w.loc[peak_idx:]
            if len(d_fit) < 30:
                d_fit = w
            t0 = d_fit["DATEPRD"].iloc[0]
            t_days = (d_fit["DATEPRD"] - t0).dt.days.to_numpy(dtype=np.float64)
            y_log = np.log(d_fit["oil_24h"].clip(lower=1.0).to_numpy(dtype=np.float64))
            slope, intercept = np.polyfit(t_days, y_log, 1)
            D = float(max(0.0, -slope))
            qi = float(np.exp(intercept))
            self.params[well] = (t0, qi, D)
        return self

    def predict(self, meta_df: pd.DataFrame) -> np.ndarray:
        out = np.zeros(len(meta_df), dtype=np.float64)
        for i, row in enumerate(meta_df.itertuples(index=False)):
            t0, qi, D = self.params[row.well]
            t_days = float((pd.Timestamp(row.target_date) - t0).days)
            out[i] = max(0.0, qi * np.exp(-D * max(t_days, 0.0)))
        return out


class RollingCausalDCABaseline:
    """Strictly causal rolling-window Arps decline baseline anchored at t - H.

    For each prediction row (well, target_date), fits decline parameters using ONLY active
    production days with `DATEPRD <= win_end_date` (last `window_active_days` active days),
    then extrapolates from `anchor_oil` over `target_date - win_end_date` (or `lag_date`).
    """

    def __init__(
        self,
        window_active_days: int = 365,
        min_fit_days: int = 10,
        mode: str = "hyperbolic",
        b_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0),
        d_max: float = 0.015,
        anchor_mode: str = "win_end",
    ) -> None:
        if mode not in {"exponential", "hyperbolic"}:
            raise ValueError(f"Unsupported mode: {mode}. Use 'exponential' or 'hyperbolic'.")
        if anchor_mode not in {"win_end", "lag_date"}:
            raise ValueError(f"Unsupported anchor_mode: {anchor_mode}. Use 'win_end' or 'lag_date'.")
        self.window_active_days = int(window_active_days)
        self.min_fit_days = int(min_fit_days)
        self.mode = mode
        self.b_grid = tuple(float(b) for b in b_grid)
        self.d_max = float(d_max)
        self.anchor_mode = anchor_mode
        self.well_history: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._prod_fingerprint: str | None = None

    def _prod_df_fingerprint(
        self,
        prod_df: pd.DataFrame,
        max_date: pd.Timestamp | None = None,
    ) -> str:
        """SHA-256 fingerprint over active production rows (optionally bounded by ``max_date``)."""
        h = hashlib.sha256()
        mask = np.isfinite(prod_df["oil_24h"]) & (prod_df["oil_24h"] > 0)
        if "is_active" in prod_df.columns:
            mask = mask & (prod_df["is_active"] == 1.0)
        act = prod_df.loc[mask].copy()
        if len(act) > 0:
            act["DATEPRD"] = pd.to_datetime(act["DATEPRD"])
            if max_date is not None:
                act = act[act["DATEPRD"] <= max_date]
            if len(act) > 0:
                act = act.sort_values(["NPD_WELL_BORE_NAME", "DATEPRD"])
                ad_days = (act["DATEPRD"] - pd.Timestamp("1970-01-01")).dt.days.to_numpy(dtype=np.int64)
                ao = np.round(act["oil_24h"].to_numpy(dtype=np.float64), 6)
                h.update(f"p={len(act)}".encode())
                h.update("|".join(act["NPD_WELL_BORE_NAME"].astype(str).tolist()).encode("utf-8"))
                h.update(ad_days.tobytes())
                h.update(ao.tobytes())
        return h.hexdigest()

    def fit(self, prod_df: pd.DataFrame) -> RollingCausalDCABaseline:
        """Store sorted active-day histories per well (zero fitting across future dates)."""
        mask = np.isfinite(prod_df["oil_24h"]) & (prod_df["oil_24h"] > 0)
        if "is_active" in prod_df.columns:
            mask = mask & (prod_df["is_active"] == 1.0)
        act = prod_df.loc[mask].copy()
        act["DATEPRD"] = pd.to_datetime(act["DATEPRD"])
        self.well_history = {}
        for well, grp in act.groupby("NPD_WELL_BORE_NAME"):
            w = grp.drop_duplicates("DATEPRD").sort_values("DATEPRD")
            self.well_history[str(well)] = (
                w["DATEPRD"].to_numpy(),
                w["oil_24h"].to_numpy(dtype=np.float64),
            )
        self._prod_fingerprint = self._prod_df_fingerprint(prod_df)
        return self

    def _fit_window(self, t_days: np.ndarray, log_y: np.ndarray) -> tuple[float, float]:
        """Return (best_b, best_Di) minimizing log-space MSE on the causal active window."""
        slope, _ = np.polyfit(t_days, log_y, 1)
        d_exp = float(np.clip(-slope, 0.0, self.d_max))
        if self.mode == "exponential":
            return 0.0, d_exp

        di_upper = self.d_max * 2.0
        coarse_grid = np.concatenate([[0.0], np.geomspace(1e-5, di_upper, 60)])
        best_b = 0.0
        best_di = d_exp
        exp_term = d_exp * t_days
        exp_lq0 = float(np.mean(log_y + exp_term))
        best_mse = float(np.mean((log_y - (exp_lq0 - exp_term)) ** 2))

        for b in self.b_grid:
            if b <= 0.0:
                continue
            inv_b = 1.0 / b
            term = inv_b * np.log1p(b * coarse_grid[:, None] * t_days[None, :])
            lq0 = np.mean(log_y[None, :] + term, axis=1, keepdims=True)
            mse_arr = np.mean((log_y[None, :] - (lq0 - term)) ** 2, axis=1)
            idx_best = int(np.argmin(mse_arr))
            di_lo = coarse_grid[max(0, idx_best - 1)]
            di_hi = coarse_grid[min(len(coarse_grid) - 1, idx_best + 1)]
            fine_grid = np.linspace(di_lo, di_hi, 25)
            term_f = inv_b * np.log1p(b * fine_grid[:, None] * t_days[None, :])
            lq0_f = np.mean(log_y[None, :] + term_f, axis=1, keepdims=True)
            mse_f = np.mean((log_y[None, :] - (lq0_f - term_f)) ** 2, axis=1)
            idx_f = int(np.argmin(mse_f))
            if float(mse_f[idx_f]) < best_mse:
                best_mse = float(mse_f[idx_f])
                best_b = b
                best_di = float(fine_grid[idx_f])
        return best_b, best_di

    def predict(self, meta_df: pd.DataFrame) -> np.ndarray:
        """Predict strictly causally using only active days with DATEPRD <= win_end_date."""
        out = np.zeros(len(meta_df), dtype=np.float64)
        has_win_end = "win_end_date" in meta_df.columns
        has_lag_date = "lag_date" in meta_df.columns
        for i, row in enumerate(meta_df.itertuples(index=False)):
            q_anchor = max(0.0, float(row.anchor_oil))
            td_ts = pd.Timestamp(row.target_date)
            if has_win_end:
                we_ts = pd.Timestamp(row.win_end_date)
            elif has_lag_date:
                we_ts = pd.Timestamp(row.lag_date)
            else:
                raise ValueError("meta_df must include 'win_end_date' or 'lag_date' for causal DCA.")
            assert we_ts < td_ts, f"Causal DCA violation: win_end_date ({we_ts}) >= target_date ({td_ts})"

            hist = self.well_history.get(str(row.well))
            if hist is None:
                out[i] = q_anchor
                continue
            dates, oils = hist
            we_np = np.datetime64(we_ts)
            k = int(np.searchsorted(dates, we_np, side="right"))
            if k < self.min_fit_days:
                out[i] = q_anchor
                continue
            s0 = max(0, k - self.window_active_days)
            d_sub = dates[s0:k]
            y_sub = oils[s0:k]
            t_days = ((d_sub - d_sub[0]) / np.timedelta64(1, "D")).astype(np.float64)
            if len(t_days) < self.min_fit_days or (t_days[-1] - t_days[0]) < 7.0:
                out[i] = q_anchor
                continue

            log_y = np.log(np.clip(y_sub, 1.0, None))
            best_b, best_di = self._fit_window(t_days, log_y)

            if self.anchor_mode == "lag_date" and has_lag_date:
                lg_raw = pd.Timestamp(row.lag_date)
                ref_ts = lg_raw if pd.notna(lg_raw) else we_ts
            else:
                ref_ts = we_ts
            dt = max(0.0, (td_ts - ref_ts) / pd.Timedelta(days=1))

            if best_b <= 0.0:
                out[i] = max(0.0, q_anchor * float(np.exp(-best_di * dt)))
            else:
                ref_np = np.datetime64(ref_ts)
                t_end = max(0.0, float((ref_np - d_sub[0]) / np.timedelta64(1, "D")))
                d_end = best_di / (1.0 + best_b * best_di * t_end)
                out[i] = max(0.0, q_anchor * float((1.0 + best_b * d_end * dt) ** (-1.0 / best_b)))
        return out

    def _dca_fingerprint(self, prod_df: pd.DataFrame, meta_df: pd.DataFrame) -> str:
        """SHA-256 fingerprint over DCA params, target rows (incl. lag_date), and causal active history."""
        h = hashlib.sha256()
        params_str = (
            f"w={self.window_active_days}|min={self.min_fit_days}|mode={self.mode}|"
            f"b={self.b_grid}|dmax={self.d_max}|anc={self.anchor_mode}|n={len(meta_df)}"
        )
        h.update(params_str.encode("utf-8"))
        if len(meta_df) > 0:
            td_days = (pd.to_datetime(meta_df["target_date"]) - pd.Timestamp("1970-01-01")).dt.days.to_numpy(
                dtype=np.int64
            )
            we_col = "win_end_date" if "win_end_date" in meta_df.columns else "lag_date"
            we_ts = pd.to_datetime(meta_df[we_col])
            we_days = (we_ts - pd.Timestamp("1970-01-01")).dt.days.to_numpy(dtype=np.int64)
            anc = np.round(meta_df["anchor_oil"].to_numpy(dtype=np.float64), 6)
            wells_str = "|".join(meta_df["well"].astype(str).tolist())
            h.update(wells_str.encode("utf-8"))
            h.update(td_days.tobytes())
            h.update(we_days.tobytes())
            if "lag_date" in meta_df.columns:
                lg_ts = pd.to_datetime(meta_df["lag_date"])
                lg_days = (lg_ts - pd.Timestamp("1970-01-01")).dt.days.fillna(-999999999).to_numpy(dtype=np.int64)
                h.update(b"|lag|")
                h.update(lg_days.tobytes())
            h.update(anc.tobytes())
            max_we = we_ts.max()
        else:
            max_we = pd.Timestamp.min

        h.update(b"|prod|")
        h.update(self._prod_df_fingerprint(prod_df, max_date=max_we).encode("utf-8"))
        return h.hexdigest()

    def predict_cached(
        self,
        prod_df: pd.DataFrame,
        meta_df: pd.DataFrame,
        cache_path: Path | str | None = None,
    ) -> np.ndarray:
        """Predict with atomic joblib caching keyed by SHA-256 fingerprint of params & inputs."""
        prod_fp = self._prod_df_fingerprint(prod_df)
        fp = self._dca_fingerprint(prod_df, meta_df)
        if cache_path is not None:
            cp = Path(cache_path)
            if cp.exists():
                try:
                    payload = joblib.load(cp)
                    if (
                        isinstance(payload, dict)
                        and payload.get("fingerprint") == fp
                        and len(payload.get("preds", ())) == len(meta_df)
                    ):
                        if self._prod_fingerprint != prod_fp:
                            self.well_history = {}
                            self._prod_fingerprint = None
                        return np.asarray(payload["preds"], dtype=np.float64)
                except (OSError, ValueError, KeyError, EOFError) as exc:
                    warnings.warn(
                        f"Failed to load RollingCausalDCABaseline cache from {cp}: "
                        f"{type(exc).__name__}: {exc}. Recomputing.",
                        UserWarning,
                        stacklevel=2,
                    )
        if not self.well_history or self._prod_fingerprint != prod_fp:
            self.fit(prod_df)
        preds = self.predict(meta_df)
        if cache_path is not None:
            atomic_save_joblib(
                {
                    "fingerprint": fp,
                    "params": {
                        "window_active_days": self.window_active_days,
                        "min_fit_days": self.min_fit_days,
                        "mode": self.mode,
                        "b_grid": self.b_grid,
                        "d_max": self.d_max,
                        "anchor_mode": self.anchor_mode,
                    },
                    "preds": preds,
                    "well_history": self.well_history,
                },
                cache_path,
            )
        return preds


def blend_quantile_predictions(
    preds_list: Sequence[np.ndarray],
    weights: Sequence[float],
    wc_weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Convex combination of (N, 2, Q) quantile predictions with non-crossing sort.

    When ``wc_weights`` is supplied, ``weights`` blends target 0 (oil) and ``wc_weights``
    blends target 1 (water cut) independently.
    """
    w_oil = np.asarray(weights, dtype=np.float64)
    w_oil_sum = float(w_oil.sum())
    if not np.isfinite(w_oil_sum) or w_oil_sum <= 0.0:
        raise ValueError(f"weights must have a finite positive sum, got {w_oil_sum!r}.")
    w_oil = w_oil / w_oil_sum
    if wc_weights is None:
        blended = np.zeros_like(preds_list[0], dtype=np.float64)
        for arr, wi in zip(preds_list, w_oil, strict=True):
            if wi > 0:
                blended += wi * np.asarray(arr, dtype=np.float64)
    else:
        w_wc = np.asarray(wc_weights, dtype=np.float64)
        w_wc_sum = float(w_wc.sum())
        if not np.isfinite(w_wc_sum) or w_wc_sum <= 0.0:
            raise ValueError(f"wc_weights must have a finite positive sum, got {w_wc_sum!r}.")
        w_wc = w_wc / w_wc_sum
        if len(w_wc) != len(preds_list):
            raise ValueError(f"wc_weights length ({len(w_wc)}) must match preds_list ({len(preds_list)}).")
        blended = np.zeros_like(preds_list[0], dtype=np.float64)
        for arr, wo, ww in zip(preds_list, w_oil, w_wc, strict=True):
            a = np.asarray(arr, dtype=np.float64)
            if wo > 0:
                blended[:, 0, :] += wo * a[:, 0, :]
            if ww > 0:
                blended[:, 1, :] += ww * a[:, 1, :]
    return np.sort(blended, axis=-1).astype(np.float32)


_POINT_BLEND_CANDIDATES = {"Last-Median", "Rolling-DCA"}


def _blend_inputs(
    predictions: Sequence[np.ndarray], candidate_names: Sequence[str] | None
) -> tuple[list[np.ndarray], tuple[str, ...]]:
    arrays = [np.asarray(pred, dtype=np.float64) for pred in predictions]
    names = (
        tuple(candidate_names) if candidate_names is not None else tuple(f"candidate_{i}" for i in range(len(arrays)))
    )
    if not arrays or len(names) != len(arrays) or len(set(names)) != len(names):
        raise ValueError("Provide at least one candidate and a unique name for each candidate.")
    if any(a.ndim != 1 and (a.ndim != 2 or a.shape[1] != 3) for a in arrays):
        raise ValueError("Candidate predictions must have shape (N,) or (N, 3).")
    if any(len(a) != len(arrays[0]) for a in arrays):
        raise ValueError("All candidates must have the same number of rows.")
    return arrays, names


def _simplex_weights(weights: Sequence[float], n_candidates: int) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (n_candidates,) or not np.isfinite(w).all() or np.any(w < 0.0) or not np.isfinite(w.sum()):
        raise ValueError("Weights must be finite, nonnegative, and match the number of candidates.")
    total = w.sum()
    if total <= 0.0:
        raise ValueError("Weights must have a positive sum.")
    return w / total


def fit_convex_blend_weights(
    predictions: Sequence[np.ndarray],
    y_true: np.ndarray,
    wells: Sequence[str],
    *,
    target: str = "oil",
    candidate_names: Sequence[str] | None = None,
    prior_weights: Sequence[float] | None = None,
    step_days: float = 1.0,
    oof_dates: Sequence[Any] | None = None,
    cutoff_date: str | pd.Timestamp | None = None,
    strict: bool = True,
    pinball_weight: float = 0.25,
    l2_prior: float = 0.015,
) -> dict[str, Any]:
    """Fit simplex weights with equal-well point and quantile losses.

    Oil residuals are scaled by each well's mean absolute actual, with the field's
    mean absolute actual as the scale for zero-oil wells. WC uses its unit range.
    Point candidates contribute their P50 at each quantile during fitting. With a
    cutoff, strict mode rejects invalid or late dates and non-strict mode drops them.
    """
    arrays, names = _blend_inputs(predictions, candidate_names)
    n_rows = len(arrays[0])
    y = np.asarray(y_true, dtype=np.float64)
    well_ids = np.asarray(wells)
    if y.shape != (n_rows,) or well_ids.shape != (n_rows,):
        raise ValueError("y_true and wells must be one-dimensional and match prediction rows.")
    if target not in {"oil", "wc"}:
        raise ValueError("target must be 'oil' or 'wc'.")
    if not np.isfinite(pinball_weight) or pinball_weight < 0.0 or not np.isfinite(l2_prior) or l2_prior < 0.0:
        raise ValueError("pinball_weight and l2_prior must be finite and nonnegative.")

    valid = np.isfinite(y) & pd.notna(well_ids)
    if oof_dates is not None:
        dates = pd.to_datetime(oof_dates, utc=True, format="mixed", errors="coerce")
        if len(dates) != n_rows:
            raise ValueError("oof_dates must match prediction rows.")
    if cutoff_date is not None:
        if oof_dates is None:
            raise ValueError("oof_dates are required when cutoff_date is supplied.")
        cutoff = pd.to_datetime(cutoff_date, utc=True)
        before_cutoff = np.asarray(dates < cutoff)
        if pd.isna(cutoff) or (strict and not before_cutoff.all()):
            raise ValueError("All oof_dates must be valid and strictly before cutoff_date.")
        valid &= before_cutoff

    quantiles = [np.repeat(a[:, None], 3, axis=1) if a.ndim == 1 else np.sort(a, axis=1) for a in arrays]
    pred = np.stack(quantiles, axis=-1)
    valid &= np.isfinite(pred).all(axis=(1, 2))
    y, pred = y[valid], pred[valid]
    n_eff = len(y)
    lambda_eff = l2_prior * (300.0 / max(n_eff, 30.0))
    if prior_weights is None:
        tilted = step_days > 5.0 or n_eff < 300
        prior_weights = [2.0 if tilted and name in {"Rolling-DCA", "Q-HistGBR"} else 1.0 for name in names]
    w0 = _simplex_weights(prior_weights, len(names))

    objective = 0.0
    weights = w0
    if n_eff:
        well_codes, well_names = pd.factorize(well_ids[valid])
        counts = np.bincount(well_codes)
        row_weights = 1.0 / (counts[well_codes] * len(well_names))
        if target == "oil":
            oil_mean = np.bincount(well_codes, weights=np.abs(y)) / counts
            field_mean = float(np.mean(np.abs(y)))
            scale = np.where(oil_mean > 0.0, oil_mean, field_mean if field_mean > 0.0 else 1.0)[well_codes]
        else:
            scale = np.ones(n_eff)
        residuals = (y[:, None, None] - pred) / scale[:, None, None]
        levels = np.array([0.1, 0.5, 0.9])
        huber_width = 1e-3

        def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
            err = np.einsum("nqm,m->nq", residuals, w)
            abs_err = np.abs(err)
            slope = np.where(err >= 0.0, levels, 1.0 - levels)
            loss_weights = (pinball_weight / 3.0) * slope
            loss_weights[:, 1] += 1.0
            loss_weights *= row_weights[:, None]
            clipped_err = np.minimum(abs_err, huber_width)
            huber = abs_err - clipped_err + 0.5 * clipped_err**2 / huber_width
            diff = w - w0
            value = np.sum(loss_weights * huber) + lambda_eff * np.dot(diff, diff)
            grad = np.einsum("nq,nqm->m", loss_weights * np.clip(err / huber_width, -1.0, 1.0), residuals)
            return float(value), grad + 2.0 * lambda_eff * diff

        objective, _ = loss(w0)
        if len(names) > 1:
            opt = minimize(
                loss,
                w0,
                jac=True,
                method="SLSQP",
                bounds=[(0.0, 1.0)] * len(names),
                constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones_like(w)},
                options={"ftol": 1e-10, "maxiter": 200},
            )
            clipped = np.clip(opt.x, 0.0, 1.0)
            if np.isfinite(opt.x).all() and clipped.sum() > 0.0:
                fitted = clipped / clipped.sum()
                fitted_loss, _ = loss(fitted)
                if fitted_loss < objective:
                    weights, objective = fitted, fitted_loss
    return {
        "weights": weights,
        "candidate_names": names,
        "objective": objective,
        "n_eff": n_eff,
        "lambda_eff": lambda_eff,
        "prior_weights": w0,
    }


def stack_quantile_predictions(
    oil_predictions: Sequence[np.ndarray],
    wc_predictions: Sequence[np.ndarray],
    oil_weights: Sequence[float],
    wc_weights: Sequence[float],
    *,
    candidate_names: Sequence[str] | None = None,
) -> np.ndarray:
    """Stack oil and WC in physical units, returning ordered quantiles of shape (N, 2, 3).

    Point candidates borrow row-specific lower and upper half-widths from the
    probabilistic candidates. If their weights are all zero, use their mean widths.
    With point candidates alone, use 10% of the oil P50 and 0.05 WC on each side.
    """
    oil, names = _blend_inputs(oil_predictions, candidate_names)
    wc, _ = _blend_inputs(wc_predictions, names)
    if len(oil[0]) != len(wc[0]):
        raise ValueError("Oil and WC predictions must have the same number of rows.")

    def blend(arrays: list[np.ndarray], weights: Sequence[float], is_oil: bool) -> np.ndarray:
        w = _simplex_weights(weights, len(names))
        probabilistic = [
            i
            for i, (a, name) in enumerate(zip(arrays, names, strict=True))
            if a.ndim == 2 and name not in _POINT_BLEND_CANDIDATES
        ]
        sorted_q = {i: np.sort(arrays[i], axis=1) for i in probabilistic}
        active_prob = [i for i in probabilistic if w[i] > 0.0]
        point_indices = [i for i in np.flatnonzero(w > 0.0) if i not in sorted_q]
        blended = np.zeros((len(arrays[0]), 3))
        for i in active_prob:
            blended += w[i] * sorted_q[i]
        if point_indices and probabilistic:
            width_indices = active_prob or probabilistic
            widths = np.average(
                [np.diff(sorted_q[i], axis=1) for i in width_indices],
                axis=0,
                weights=w[active_prob] if active_prob else None,
            )
        for i in point_indices:
            mid = arrays[i] if arrays[i].ndim == 1 else np.sort(arrays[i], axis=-1)[:, 1]
            if probabilistic:
                lower, upper = widths.T
            else:
                lower = upper = 0.10 * np.maximum(mid, 0.0) if is_oil else 0.05
            blended += w[i] * np.column_stack((mid - lower, mid, mid + upper))
        return np.sort(np.clip(blended, 0.0, None if is_oil else 1.0), axis=1)

    return np.stack((blend(oil, oil_weights, True), blend(wc, wc_weights, False)), axis=1)
