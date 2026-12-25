"""Configuration dataclasses, splits, seeds, and feature-group registry."""

from __future__ import annotations

import os
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


def _default_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass
class PathsConfig:
    root: Path = field(default_factory=_default_root)
    raw_excel: Path = field(init=False)
    models_dir: Path = field(init=False)
    tables_dir: Path = field(init=False)
    figures_dir: Path = field(init=False)

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.raw_excel = self.root / "data" / "raw" / "Volve production data.xlsx"
        self.models_dir = self.root / "models"
        self.tables_dir = self.root / "outputs" / "tables"
        self.figures_dir = self.root / "outputs" / "figures"

    def ensure_dirs(self) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.tables_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)


@dataclass
class SplitConfig:
    cv_val_starts: Tuple[str, ...] = ("2014-09-01", "2014-12-01", "2015-03-01")
    val_window_months: int = 3
    val_start: str = "2015-03-01"
    test_cutoff: str = "2015-06-01"


@dataclass
class FeatureConfig:
    horizon_days: int = 30
    seq_len: int = 30
    lag_tolerance_days: int = 10
    min_on_stream_hrs: float = 6.0
    min_well_samples: int = 100
    excluded_producers: Tuple[str, ...] = ("15/9-F-5",)
    regime_shutin_threshold: float = 0.15
    feature_set: str = "v1_baseline"   # "v1_baseline" | "v2_physics" | "v3_crm_physics"
    target_mode: str = "median_log"    # "median_log" | "median_log1p" | "last_log1p"
    wc_target_mode: str = "anchor_delta"  # "anchor_delta" | "koval_residual" | "koval_residual_bounded"
    wc_residual_bound: Optional[float] = None
    crmp_refine_tau: bool = False
    koval_throughput_mode: str = "produced_liquid"  # "produced_liquid" | "allocated_injection"
    koval_k_ridge: float = 0.0


@dataclass
class ModelConfig:
    ensemble_seeds: Tuple[int, ...] = (42, 43, 44, 45, 46)
    horizon_seeds: Tuple[int, ...] = (42, 43, 44, 45, 46)
    quantiles: Tuple[float, ...] = (0.10, 0.50, 0.90)
    hidden_size: int = 64
    num_layers: int = 2
    gru_dropout: float = 0.2
    head_dropout: float = 0.15
    batch_size: int = 128
    max_epochs: int = 60
    horizon_max_epochs: int = 60
    lr: float = 1.5e-3
    weight_decay: float = 1e-2
    early_stop_patience: int = 12
    horizon_early_stop_patience: int = 12
    lr_patience: int = 5
    horizon_lr_patience: int = 5
    wc_loss_weight: float = 4.0
    point_wc_loss_weight: float = 3.0
    grad_clip: float = 1.0
    use_amp: bool = False
    use_gpu_cache: bool = True
    device: str = "auto"
    model_family: str = "gru"          # "gru" | "gbr" | "tcn" | "blend_gru_gbr" | "blend_all"
    blend_gru_weight: float = 1.0
    blend_tcn_weight: float = 0.0
    blend_gbr_weight: float = 0.0
    decoupled_targets: bool = False
    pruning_preset: str = "none"       # "none" | "prune_light" | "prune_moderate" | "prune_aggressive" | "cv_derived"
    monotonic_quantiles: bool = False
    oil_pruning_preset: Optional[str] = None
    wc_pruning_preset: Optional[str] = None
    cv_pruning_spec: Optional[Dict[str, Any]] = None
    oil_monotonic_quantiles: Optional[bool] = None
    wc_monotonic_quantiles: Optional[bool] = None
    wc_physics_reg_weight: float = 0.0
    wc_physics_drop_tol: float = 0.05
    model_label: str = ""
    # Optional horizon-routed override for H >= 90 (strictly from pre-cutoff cv_ablation_h90.csv)
    h90_config_label: Optional[str] = None
    h90_feature_set: Optional[str] = None
    h90_decoupled_targets: Optional[bool] = None
    h90_oil_pruning_preset: Optional[str] = None
    h90_wc_pruning_preset: Optional[str] = None
    h90_oil_monotonic_quantiles: Optional[bool] = None
    h90_wc_monotonic_quantiles: Optional[bool] = None
    h90_wc_physics_reg_weight: Optional[float] = None
    h90_wc_target_mode: Optional[str] = None
    h90_wc_residual_bound: Optional[float] = None
    h90_wc_blend_weights: Optional[Tuple[float, float, float]] = None
    horizons: Tuple[int, ...] = (7, 30, 90)
    n_perm_repeats: int = 5

    def resolved_oil_pruning(self) -> str:
        return self.oil_pruning_preset or self.pruning_preset

    def resolved_wc_pruning(self) -> str:
        return self.wc_pruning_preset or self.pruning_preset

    def resolved_oil_monotonic(self) -> bool:
        return self.monotonic_quantiles if self.oil_monotonic_quantiles is None else bool(self.oil_monotonic_quantiles)

    def resolved_wc_monotonic(self) -> bool:
        return self.monotonic_quantiles if self.wc_monotonic_quantiles is None else bool(self.wc_monotonic_quantiles)


@dataclass
class CalibrationConfig:
    alpha: float = 0.20
    min_hist: int = 15
    max_hist: int = 60
    use_aci: bool = True
    aci_gamma: float = 0.01
    causal_val_warmup: bool = True
    asymmetric: bool = False
    mc_n_sims: int = 2000
    mc_seed: int = 42
    mc_method: str = "gaussian_ar1"    # "gaussian_ar1" | "gaussian_ar1_bias" | "moving_block"
    calendar_mc_method: str = "moving_block_uptime"  # "markov_turnaround" | "moving_block_uptime"
    mc_block_days: int = 14
    sm3_to_bbl: float = 6.28981077


# Target-specific feature pruning presets based on blend permutation importance.
PRUNING_PRESETS: Dict[str, Dict[str, Dict[str, Tuple[str, ...]]]] = {
    "none": {
        "oil": {"drop_seq": (), "drop_static": (), "drop_tab": ()},
        "wc": {"drop_seq": (), "drop_static": (), "drop_tab": ()},
    },
    "prune_light": {
        # Drops strongest negative importance group per target:
        # Oil: Water Cut Dynamics (-0.25%); WC: Surface & Choke (-0.04 pts)
        "oil": {
            "drop_seq": ("wc_rel", "wc_ff"),
            "drop_static": ("anchor_wc",),
            "drop_tab": ("anchor_wc",),
        },
        "wc": {
            "drop_seq": ("whp_ff", "wht_ff", "chk_ff"),
            "drop_static": (),
            "drop_tab": ("whp", "wht", "choke"),
        },
    },
    "prune_moderate": {
        # Drops top 2 negative importance groups per target:
        # Oil: WC + PDG; WC: Surface/Choke + Cyclic Shut-In/Restart
        "oil": {
            "drop_seq": ("wc_rel", "wc_ff", "pdg_ff", "pdg_miss"),
            "drop_static": ("anchor_wc",),
            "drop_tab": ("anchor_wc", "pdg"),
        },
        "wc": {
            "drop_seq": ("whp_ff", "wht_ff", "chk_ff", "shut_in_30d", "log_dsr", "log_psl"),
            "drop_static": ("shut_in_30d", "log_dsr", "log_psl"),
            "drop_tab": ("whp", "wht", "choke", "shut_in_30d", "days_since_restart", "prev_shutin_len"),
        },
    },
    "prune_aggressive": {
        # Oil: WC + PDG; WC: Surface/Choke + Cyclic + PDG + Field WI
        "oil": {
            "drop_seq": ("wc_rel", "wc_ff", "pdg_ff", "pdg_miss"),
            "drop_static": ("anchor_wc",),
            "drop_tab": ("anchor_wc", "pdg"),
        },
        "wc": {
            "drop_seq": (
                "whp_ff",
                "wht_ff",
                "chk_ff",
                "shut_in_30d",
                "log_dsr",
                "log_psl",
                "pdg_ff",
                "pdg_miss",
                "field_wi_30d",
            ),
            "drop_static": ("shut_in_30d", "log_dsr", "log_psl"),
            "drop_tab": (
                "whp",
                "wht",
                "choke",
                "shut_in_30d",
                "days_since_restart",
                "prev_shutin_len",
                "pdg",
                "field_wi_30d",
                "cum_wi_mm3",
            ),
        },
    },
}


@dataclass
class PipelineConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    splits: SplitConfig = field(default_factory=SplitConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)


def _short_variant_label(label: str) -> str:
    """Strip blend weight prefix like 'blend_gru50_tcn25_gbr25_' for compact table reporting."""
    return re.sub(r"^blend_gru\d+_tcn\d+_gbr\d+_", "", str(label)).strip()


def resolve_horizon_config(cfg: PipelineConfig, horizon_days: int) -> Dict[str, Any]:
    """Resolve model/feature config for a forecast horizon strictly from pre-cutoff selection.

    H >= 90 routes to the pre-cutoff H=90 CV winner (`h90_*` fields) when promoted;
    shorter horizons (`H < 90`, e.g. 7d and 30d) use the promoted H=30 configuration.
    """
    if int(horizon_days) >= 90 and cfg.model.h90_feature_set is not None:
        dec = bool(cfg.model.h90_decoupled_targets) if cfg.model.h90_decoupled_targets is not None else False
        oil_pr = str(cfg.model.h90_oil_pruning_preset or "none") if dec else "none"
        wc_pr = str(cfg.model.h90_wc_pruning_preset or "none") if dec else "none"
        oil_mono = (
            bool(cfg.model.h90_oil_monotonic_quantiles)
            if (dec and cfg.model.h90_oil_monotonic_quantiles is not None)
            else False
        )
        wc_mono = (
            bool(cfg.model.h90_wc_monotonic_quantiles)
            if (dec and cfg.model.h90_wc_monotonic_quantiles is not None)
            else False
        )
        wc_reg = float(cfg.model.h90_wc_physics_reg_weight) if cfg.model.h90_wc_physics_reg_weight is not None else 0.0
        wc_tm = str(cfg.model.h90_wc_target_mode or cfg.features.wc_target_mode)
        wc_bound: Optional[float] = (
            float(cfg.model.h90_wc_residual_bound)
            if cfg.model.h90_wc_residual_bound is not None
            else (0.15 if wc_tm == "koval_residual_bounded" else None)
        )
        wc_bw: Optional[Tuple[float, float, float]] = (
            tuple(float(x) for x in cfg.model.h90_wc_blend_weights)  # type: ignore[assignment]
            if cfg.model.h90_wc_blend_weights is not None
            else None
        )
        cfg_lbl = cfg.model.h90_config_label or (
            "joint_v3_crm_physics" if cfg.model.h90_feature_set == "v3_crm_physics" else "h90_override"
        )
        return {
            "config_label": str(cfg_lbl),
            "feature_set": str(cfg.model.h90_feature_set),
            "decoupled_targets": dec,
            "oil_pruning_preset": oil_pr,
            "wc_pruning_preset": wc_pr,
            "oil_monotonic_quantiles": oil_mono,
            "wc_monotonic_quantiles": wc_mono,
            "wc_physics_reg_weight": wc_reg,
            "wc_physics_drop_tol": float(cfg.model.wc_physics_drop_tol),
            "wc_target_mode": wc_tm,
            "wc_residual_bound": wc_bound,
            "wc_blend_weights": wc_bw,
            "routed": True,
        }

    dec = bool(cfg.model.decoupled_targets)
    oil_pr = cfg.model.resolved_oil_pruning() if dec else "none"
    wc_pr = cfg.model.resolved_wc_pruning() if dec else "none"
    oil_mono = cfg.model.resolved_oil_monotonic() if dec else False
    wc_mono = cfg.model.resolved_wc_monotonic() if dec else False
    wc_bound_def: Optional[float] = (
        float(cfg.features.wc_residual_bound)
        if cfg.features.wc_residual_bound is not None
        else (0.15 if cfg.features.wc_target_mode == "koval_residual_bounded" else None)
    )
    default_lbl = (
        _short_variant_label(cfg.model.model_label)
        if cfg.model.model_label
        else (f"decoupled_{cfg.features.feature_set}" if dec else f"joint_{cfg.features.feature_set}")
    )
    return {
        "config_label": str(default_lbl),
        "feature_set": str(cfg.features.feature_set),
        "decoupled_targets": dec,
        "oil_pruning_preset": oil_pr,
        "wc_pruning_preset": wc_pr,
        "oil_monotonic_quantiles": oil_mono,
        "wc_monotonic_quantiles": wc_mono,
        "wc_physics_reg_weight": float(cfg.model.wc_physics_reg_weight),
        "wc_physics_drop_tol": float(cfg.model.wc_physics_drop_tol),
        "wc_target_mode": str(cfg.features.wc_target_mode),
        "wc_residual_bound": wc_bound_def,
        "wc_blend_weights": None,
        "routed": False,
    }


_GROUP_MAP_SEQ: Dict[str, str] = {
    "on_hrs": "Rate & On-Stream",
    "log_oil_rel": "Rate & On-Stream",
    "is_active": "Rate & On-Stream",
    "wc_rel": "Water Cut Dynamics",
    "wc_ff": "Water Cut Dynamics",
    "cum_wor_log": "Water Cut Dynamics",
    "pdg_ff": "Downhole Pressure (PDG)",
    "pdg_miss": "Downhole Pressure (PDG)",
    "whp_ff": "Surface & Choke",
    "wht_ff": "Surface & Choke",
    "chk_ff": "Surface & Choke",
    "delta_whp_7d": "Surface & Choke",
    "delta_choke_7d": "Surface & Choke",
    "choke_vol_14d": "Surface & Choke",
    "dp_choke_ff": "Surface & Choke",
    "field_wi_30d": "Field Water Injection",
    "log_age_days": "Reservoir Maturity",
    "days_since_peak_log": "Reservoir Maturity",
    "ratio_to_peak_log": "Reservoir Maturity",
    "shut_in_30d": "Cyclic Shut-In/Restart",
    "shut_in_90d": "Cyclic Shut-In/Restart",
    "log_dsr": "Cyclic Shut-In/Restart",
    "log_psl": "Cyclic Shut-In/Restart",
    "restart_transient": "Cyclic Shut-In/Restart",
    "crm_eff_inj": "Reservoir Physics (CRMP+Koval)",
    "crm_vrr_30d": "Reservoir Physics (CRMP+Koval)",
    "crm_log_oil_ratio": "Reservoir Physics (CRMP+Koval)",
    "koval_wc_delta": "Reservoir Physics (CRMP+Koval)",
}

_GROUP_MAP_STATIC: Dict[str, str] = {
    "log_anchor_oil": "Rate & On-Stream",
    "anchor_oil": "Rate & On-Stream",
    "anchor_wc": "Water Cut Dynamics",
    "cum_wor_log": "Water Cut Dynamics",
    "gap_norm": "Cyclic Shut-In/Restart",
    "gap_days": "Cyclic Shut-In/Restart",
    "shut_in_30d": "Cyclic Shut-In/Restart",
    "shut_in_90d": "Cyclic Shut-In/Restart",
    "log_dsr": "Cyclic Shut-In/Restart",
    "log_psl": "Cyclic Shut-In/Restart",
    "restart_transient": "Cyclic Shut-In/Restart",
    "days_since_peak_log": "Reservoir Maturity",
    "ratio_to_peak_log": "Reservoir Maturity",
    "choke_vol_14d": "Surface & Choke",
    "dp_choke_ff": "Surface & Choke",
    "crm_eff_inj": "Reservoir Physics (CRMP+Koval)",
    "crm_vrr_30d": "Reservoir Physics (CRMP+Koval)",
    "crm_log_oil_ratio": "Reservoir Physics (CRMP+Koval)",
    "koval_wc_delta": "Reservoir Physics (CRMP+Koval)",
    "koval_wc_resid": "Reservoir Physics (CRMP+Koval)",
}

_GROUP_MAP_TAB: Dict[str, str] = {
    "anchor_oil": "Rate & On-Stream",
    "log_anchor_oil": "Rate & On-Stream",
    "oil_trend_30d": "Rate & On-Stream",
    "oil_std_30d_rel": "Rate & On-Stream",
    "anchor_wc": "Water Cut Dynamics",
    "cum_wor_log": "Water Cut Dynamics",
    "wc_trend_30d": "Water Cut Dynamics",
    "pdg": "Downhole Pressure (PDG)",
    "choke": "Surface & Choke",
    "whp": "Surface & Choke",
    "wht": "Surface & Choke",
    "delta_whp_7d": "Surface & Choke",
    "delta_choke_7d": "Surface & Choke",
    "choke_vol_14d": "Surface & Choke",
    "dp_choke": "Surface & Choke",
    "whp_std_14d": "Surface & Choke",
    "field_wi_30d": "Field Water Injection",
    "cum_wi_mm3": "Field Water Injection",
    "cum_oil_mm3": "Reservoir Maturity",
    "age_days": "Reservoir Maturity",
    "days_since_peak_log": "Reservoir Maturity",
    "ratio_to_peak_log": "Reservoir Maturity",
    "gap_norm": "Cyclic Shut-In/Restart",
    "gap_days": "Cyclic Shut-In/Restart",
    "shut_in_30d": "Cyclic Shut-In/Restart",
    "days_since_restart": "Cyclic Shut-In/Restart",
    "prev_shutin_len": "Cyclic Shut-In/Restart",
    "shut_in_90d": "Cyclic Shut-In/Restart",
    "restart_transient": "Cyclic Shut-In/Restart",
    "crm_eff_inj": "Reservoir Physics (CRMP+Koval)",
    "crm_vrr_30d": "Reservoir Physics (CRMP+Koval)",
    "crm_log_oil_ratio": "Reservoir Physics (CRMP+Koval)",
    "koval_wc_delta": "Reservoir Physics (CRMP+Koval)",
    "koval_wc_resid": "Reservoir Physics (CRMP+Koval)",
}

_GROUP_DISPLAY_LABELS: Dict[str, str] = {
    "Rate & On-Stream": "Rate & On-Stream\n(oil_rel, hrs, active)",
    "Water Cut Dynamics": "Water Cut Dynamics\n(wc_rel, wc, anchor_wc)",
    "Downhole Pressure (PDG)": "Downhole Pressure\n(PDG, pdg_miss)",
    "Surface & Choke": "Surface & Choke\n(WHP, WHT, Choke)",
    "Field Water Injection": "Field Water Injection\n(field_wi_30d)",
    "Reservoir Maturity": "Reservoir Maturity\n(age, peak depletion)",
    "Cyclic Shut-In/Restart": "Cyclic Shut-In/Restart\n(shut_in, dsr, psl)",
    "Reservoir Physics (CRMP+Koval)": "Reservoir Physics\n(CRMP + Koval)",
}


def get_feature_groups(
    seq_names: List[str],
    static_names: List[str],
    n_wells_oh: int,
    tab_names: Optional[List[str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Build feature-group index mapping dynamically from feature names."""
    groups: Dict[str, Dict[str, Any]] = {
        name: {"seq": [], "stat": [], "tab": [], "label": label}
        for name, label in _GROUP_DISPLAY_LABELS.items()
    }
    for idx, fname in enumerate(seq_names):
        gname = _GROUP_MAP_SEQ.get(fname)
        if gname is not None:
            groups[gname]["seq"].append(idx)
    for idx, fname in enumerate(static_names):
        gname = _GROUP_MAP_STATIC.get(fname)
        if gname is not None:
            groups[gname]["stat"].append(n_wells_oh + idx)
    if tab_names is not None:
        for fname in tab_names:
            gname = _GROUP_MAP_TAB.get(fname)
            if gname is not None:
                groups[gname]["tab"].append(fname)
    return {k: v for k, v in groups.items() if v["seq"] or v["stat"] or v["tab"]}


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Set Python, NumPy, and PyTorch RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = False


def resolve_device(device_str: str = "auto") -> torch.device:
    """Resolve requested compute device ('auto', 'cuda', or 'cpu')."""
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_str == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    return torch.device(device_str)
