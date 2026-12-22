"""Forecasting model zoo: MultiWellGRU, QuantileGRU, QuantileTCN, QuantileHistGBR, Arps, Blender."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingRegressor
from torch.utils.data import DataLoader, TensorDataset

from volve.config import ModelConfig, seed_everything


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
    ) -> None:
        super().__init__()
        self.n_q = n_q
        self.init_kwargs = dict(
            n_seq_feats=n_seq_feats,
            n_static_feats=n_static_feats,
            hidden=hidden,
            num_layers=num_layers,
            n_q=n_q,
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
            nn.Linear(32, 2 * n_q),
        )

    def forward(self, x_seq: torch.Tensor, x_stat: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x_seq)
        h = torch.cat([out[:, -1, :], x_stat], dim=-1)
        return self.head(h).view(-1, 2, self.n_q)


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
        dilations: Tuple[int, ...] = (1, 2, 4),
        kernel_size: int = 3,
        n_q: int = 3,
        dropout: float = 0.2,
        head_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.n_q = n_q
        self.init_kwargs = dict(
            n_seq_feats=n_seq_feats,
            n_static_feats=n_static_feats,
            hidden=hidden,
            dilations=dilations,
            kernel_size=kernel_size,
            n_q=n_q,
            dropout=dropout,
            head_dropout=head_dropout,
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
        return self.head(h).view(-1, 2, self.n_q)


MODEL_REGISTRY = {
    "MultiWellGRU": MultiWellGRU,
    "QuantileMultiWellGRU": QuantileMultiWellGRU,
    "QuantileMultiWellTCN": QuantileMultiWellTCN,
}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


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
    max_epochs: Optional[int] = None,
    early_stop_patience: Optional[int] = None,
    lr_patience: Optional[int] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Train a PyTorch sequence model with GPU-resident batching (or pinned DataLoader), optional AMP, and early stopping."""
    is_conv = any(isinstance(mod, nn.Conv1d) for mod in model.modules())
    seed_everything(seed, deterministic=not is_conv)
    model = model.to(device)
    epochs = max_epochs if max_epochs is not None else cfg.max_epochs
    es_pat = early_stop_patience if early_stop_patience is not None else cfg.early_stop_patience
    lr_pat = lr_patience if lr_patience is not None else cfg.lr_patience

    use_cuda = device.type == "cuda"
    use_amp = bool(cfg.use_amp and use_cuda)
    use_gpu_cache = bool(use_cuda and cfg.use_gpu_cache)

    x_tr_t = torch.from_numpy(np.ascontiguousarray(X_tr, dtype=np.float32))
    s_tr_t = torch.from_numpy(np.ascontiguousarray(stat_tr, dtype=np.float32))
    y_tr_t = torch.from_numpy(np.ascontiguousarray(y_tr, dtype=np.float32))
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
    va_y_t = torch.from_numpy(np.ascontiguousarray(y_va, dtype=np.float32)).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=lr_pat, factor=0.5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if is_quantile:
        q_t = torch.tensor(cfg.quantiles, device=device, dtype=torch.float32)
        wc_w = cfg.wc_loss_weight
    else:
        loss_oil_fn = nn.SmoothL1Loss(reduction="none", beta=0.15)
        loss_wc_fn = nn.SmoothL1Loss(reduction="none", beta=0.05)
        wc_w = cfg.point_wc_loss_weight

    best_val = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_ep = 0
    bad_epochs = 0

    t0 = time.perf_counter()
    try:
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
                if not use_gpu_cache:
                    bx = bx.to(device, non_blocking=use_cuda)
                    bs = bs.to(device, non_blocking=use_cuda)
                    by = by.to(device, non_blocking=use_cuda)
                    bw = bw.to(device, non_blocking=use_cuda)
                opt.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    pred = model(bx, bs)
                # Compute loss strictly in FP32 so pinball gradients never underflow
                if is_quantile:
                    lo = pinball_loss(pred[:, 0, :], by[:, 0], q_t)
                    lw = pinball_loss(pred[:, 1, :], by[:, 1], q_t)
                else:
                    pf = pred.float()
                    byf = by.float()
                    lo = loss_oil_fn(pf[:, 0], byf[:, 0])
                    lw = loss_wc_fn(pf[:, 1], byf[:, 1])
                loss = (bw.float() * (lo + wc_w * lw)).mean()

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
                if is_quantile:
                    vloss = (
                        pinball_loss(vp[:, 0, :], va_y_t[:, 0], q_t)
                        + wc_w * pinball_loss(vp[:, 1, :], va_y_t[:, 1], q_t)
                    ).mean().item()
                else:
                    vpf = vp.float()
                    vloss = (
                        loss_oil_fn(vpf[:, 0], va_y_t[:, 0])
                        + wc_w * loss_wc_fn(vpf[:, 1], va_y_t[:, 1])
                    ).mean().item()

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
        if is_conv and torch.cuda.is_available():
            torch.backends.cudnn.deterministic = True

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
) -> Tuple[np.ndarray, float]:
    """Run batched inference and return (predictions_np, latency_ms)."""
    model = model.to(device)
    model.eval()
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
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Save PyTorch checkpoint with class name, constructor kwargs, and metadata."""
    payload = {
        "arch": model.__class__.__name__,
        "init_kwargs": getattr(model, "init_kwargs", {}),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "metadata": metadata or {},
    }
    torch.save(payload, Path(path))


def load_torch_checkpoint(
    path: Path | str,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, Any]]:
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
        self.models_oil: List[HistGradientBoostingRegressor] = []
        self.models_wc: List[HistGradientBoostingRegressor] = []
        self.feature_cols: List[str] = []
        self.train_sec: float = 0.0

    def fit(
        self,
        X_tab: pd.DataFrame,
        Y: np.ndarray,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "PooledQuantileHistGBR":
        self.feature_cols = list(X_tab.columns)
        cat_cols = ["well_id"] if "well_id" in self.feature_cols else None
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
                categorical_features=cat_cols,
                random_state=self.random_state,
            )
            mo.fit(X_tab, Y[:, 0], sample_weight=sample_weight)
            self.models_oil.append(mo)

            mw = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                max_iter=self.max_iter,
                min_samples_leaf=self.min_samples_leaf,
                categorical_features=cat_cols,
                random_state=self.random_state,
            )
            mw.fit(X_tab, Y[:, 1], sample_weight=sample_weight)
            self.models_wc.append(mw)
        self.train_sec = time.perf_counter() - t0
        return self

    def predict(self, X_tab: pd.DataFrame) -> np.ndarray:
        X_use = X_tab[self.feature_cols]
        oil_q = np.stack([m.predict(X_use) for m in self.models_oil], axis=-1)
        wc_q = np.stack([m.predict(X_use) for m in self.models_wc], axis=-1)
        preds = np.stack([oil_q, wc_q], axis=1).astype(np.float32)
        return np.sort(preds, axis=-1)

    def predict_timed(self, X_tab: pd.DataFrame) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        preds = self.predict(X_tab)
        return preds, (time.perf_counter() - t0) * 1000.0

    def save(self, path: Path | str) -> None:
        joblib.dump(self, Path(path))

    @staticmethod
    def load(path: Path | str) -> "PooledQuantileHistGBR":
        return joblib.load(Path(path))


class PeakAnchoredArpsBaseline:
    """Strictly causal per-well peak-anchored exponential Arps decline baseline."""

    def __init__(self) -> None:
        self.params: Dict[str, Tuple[pd.Timestamp, float, float]] = {}

    def fit(self, prod_df: pd.DataFrame, cutoff_date: str) -> "PeakAnchoredArpsBaseline":
        cutoff_ts = pd.Timestamp(cutoff_date)
        self.params = {}
        act = prod_df[(prod_df["DATEPRD"] < cutoff_ts) & (prod_df["oil_24h"].notna()) & (prod_df["oil_24h"] > 0)].copy()
        for well, grp in act.groupby("NPD_WELL_BORE_NAME"):
            w = grp.sort_values("DATEPRD").reset_index(drop=True)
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


def blend_quantile_predictions(
    preds_list: Sequence[np.ndarray],
    weights: Sequence[float],
) -> np.ndarray:
    """Convex combination of (N, 2, Q) quantile predictions with non-crossing sort."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    blended = np.zeros_like(preds_list[0], dtype=np.float64)
    for arr, wi in zip(preds_list, w):
        if wi > 0:
            blended += wi * np.asarray(arr, dtype=np.float64)
    return np.sort(blended, axis=-1).astype(np.float32)
