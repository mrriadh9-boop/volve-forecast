"""Generic waterflood field CSV adapter and dual-cadence zero-leakage forecaster.

Supports arbitrary daily or multi-day production/injection CSV datasets via flexible
schema aliasing, strict fail-fast validation, automatic physics/feature-set selection,
causal CQR+ACI uncertainty quantification, and correlated Portfolio Monte Carlo bands.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingRegressor

from volve.calibration import (
    MC_LOG_CLIP_HI,
    MC_LOG_CLIP_LO,
    SM3_TO_BBL,
    Z_90,
    _cap_mc_log_scales,
    _clipped_split_lognormal_log_shift,
    _project_psd_corr,
    _project_psd_cov,
    apply_causal_cqr_aci,
    simulate_correlated_cumulative_oil,
)
from volve.config import ModelConfig, resolve_device, seed_everything
from volve.evaluation import (
    _preds_to_df,
    atomic_save_csv,
    atomic_write_json,
    build_calibration_scoreboard,
    build_test_scoreboard,
)
from volve.features import (
    PreCutoffScaler,
    build_horizon_dataset,
    make_targets,
)
from volve.models import (
    PooledQuantileHistGBR,
    QuantileMultiWellGRU,
    QuantileMultiWellTCN,
    SingleTargetQuantileGRU,
    SingleTargetQuantileTCN,
    blend_quantile_predictions,
    pinball_loss,
    predict_torch_model,
    train_torch_model,
)
from volve.physics import CRMPModel, KovalFractionalFlowModel, build_per_injector_daily

__all__ = [
    "FieldSchema",
    "FieldDataset",
    "FieldForecastConfig",
    "FieldForecastResult",
    "load_field_csv",
    "run_field_forecast",
]

# ---------------------------------------------------------------------------
# Case-insensitive column alias registries
# ---------------------------------------------------------------------------

_ALIASES: Dict[str, Tuple[str, ...]] = {
    "date": ("date", "dateprd", "timestamp", "time", "datetime", "prod_date"),
    "well": ("well", "npd_well_bore_name", "well_name", "well_id", "bore_name", "wellbore"),
    "oil": ("oil", "oil_rate", "oil_rate_sm3d", "oil_vol", "bore_oil_vol", "wopr", "q_oil"),
    "water": ("water", "water_rate", "wat_rate_sm3d", "water_vol", "bore_wat_vol", "wwpr", "q_water", "q_wat"),
    "water_cut": ("water_cut", "wc", "wc_frac", "wwct", "wct"),
    "role": ("role", "flow_kind", "well_type", "kind", "type"),
    "water_inj": (
        "water_inj",
        "water_inj_rate",
        "winj_rate_sm3d",
        "water_inj_vol",
        "bore_wi_vol",
        "wwir",
        "q_inj",
        "wi_vol",
        "wi_rate",
    ),
    "on_stream_hrs": ("on_stream_hrs", "on_stream", "uptime_hrs", "hours_on_stream", "stream_hrs"),
    "bhp": ("bhp", "avg_downhole_pressure", "pdg", "wbhp", "downhole_pressure", "bottomhole_pressure"),
    "whp": ("whp", "avg_whp_p", "wellhead_pressure", "tubing_head_pressure", "thp"),
    "wht": ("wht", "avg_wht_p", "wellhead_temperature", "tht"),
    "choke": ("choke", "avg_choke_size_p", "choke_size", "choke_pct"),
    "dp_choke": ("dp_choke", "dp_choke_size", "choke_dp"),
}

_VOLUME_ALIASES = frozenset({
    "oil_vol",
    "bore_oil_vol",
    "water_vol",
    "bore_wat_vol",
    "water_inj_vol",
    "bore_wi_vol",
    "wi_vol",
})

_PROD_ROLES = frozenset({"production", "producer", "prod", "oil", "p"})
_INJ_ROLES = frozenset({"injection", "injector", "inj", "water_injection", "wi", "i"})

_MULTIDAY_TAB_COLS: Tuple[str, ...] = (
    "well_idx",
    "f_oil_cur",
    "f_oil_r3",
    "f_oil_med3",
    "f_oil_r6",
    "f_oil_r12",
    "f_oil_trend",
    "f_wc_cur",
    "f_wc_r3",
    "f_wc_med3",
    "f_wc_r6",
    "f_wc_trend",
    "f_liq_r3",
    "f_inj_cur",
    "f_inj_r3",
    "f_inj_r6",
    "f_log_age",
)

_EMPTY_INJ_PANEL_COLS = ["well", "date", "days", "dt_days", "winj_rate_sm3d"]
_EMPTY_OBS_PANEL_COLS = [
    "well",
    "date",
    "days",
    "dt_days",
    "oil_rate_sm3d",
    "wat_rate_sm3d",
    "liq_rate_sm3d",
    "wc_frac",
    "is_active",
    "on_stream_hrs",
]


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class FieldSchema:
    """Explicit column overrides, alias-resolved schema settings, and data filters."""

    date_col: Optional[str] = None
    well_col: Optional[str] = None
    oil_col: Optional[str] = None
    water_col: Optional[str] = None
    water_cut_col: Optional[str] = None
    role_col: Optional[str] = None
    water_inj_col: Optional[str] = None
    on_stream_hrs_col: Optional[str] = None
    bhp_col: Optional[str] = None
    whp_col: Optional[str] = None
    wht_col: Optional[str] = None
    choke_col: Optional[str] = None
    dp_choke_col: Optional[str] = None
    excluded_producers: Tuple[str, ...] = ()
    anomaly_rows: Tuple[Tuple[str, str], ...] = ()
    min_on_stream_hrs: float = 6.0
    input_basis: str = "auto"  # "auto" | "rate" | "volume"

    def __post_init__(self) -> None:
        if self.input_basis not in {"auto", "rate", "volume"}:
            raise ValueError(
                f"Invalid input_basis={self.input_basis!r}. Expected 'auto', 'rate', or 'volume'."
            )
        if self.min_on_stream_hrs < 0.0:
            raise ValueError(
                f"min_on_stream_hrs must be non-negative, got {self.min_on_stream_hrs!r}."
            )


@dataclass
class FieldDataset:
    """Normalized generic field dataset supporting both daily and multi-day cadences."""

    prod_df: pd.DataFrame
    field_wi_df: pd.DataFrame
    inj_df: pd.DataFrame
    obs_panel_df: pd.DataFrame
    inj_panel_df: pd.DataFrame
    cadence: Literal["daily", "multi_day"]
    step_days: float
    producers: Tuple[str, ...]
    injectors: Tuple[str, ...]
    has_injectors: bool
    has_bhp: bool
    has_surface_sensors: bool
    has_uptime: bool
    schema: FieldSchema


@dataclass
class FieldForecastConfig:
    """Configuration for generic zero-leakage field forecasting and calibration."""

    cutoff_date: Optional[str] = None
    val_start: Optional[str] = None
    horizon_days: int = 30
    seq_len: int = 30
    lag_tolerance_days: int = 10
    min_well_samples: int = 30
    model_family: str = "blend_all"  # "blend_all" | "gbr" | "gru" | "tcn"
    ensemble_seeds: Tuple[int, ...] = (42, 43, 44)
    max_epochs: int = 40
    alpha: float = 0.20
    aci_gamma: float = 0.01
    mc_n_sims: int = 1000
    mc_seed: int = 42
    device: str = "auto"
    smoke: bool = False

    def __post_init__(self) -> None:
        if self.model_family not in {"blend_all", "gbr", "gru", "tcn"}:
            raise ValueError(
                f"Unsupported model_family={self.model_family!r}. "
                "Expected one of ('blend_all', 'gbr', 'gru', 'tcn')."
            )
        if self.horizon_days < 1:
            raise ValueError(f"horizon_days must be >= 1, got {self.horizon_days!r}.")
        if self.seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {self.seq_len!r}.")
        if not (0.0 < self.alpha < 1.0):
            raise ValueError(f"alpha must lie in (0, 1), got {self.alpha!r}.")
        if self.mc_n_sims < 1:
            raise ValueError(f"mc_n_sims must be >= 1, got {self.mc_n_sims!r}.")
        if not self.ensemble_seeds:
            raise ValueError("ensemble_seeds must be non-empty.")


@dataclass
class FieldForecastResult:
    """Forecasting outputs, diagnostics, and optional artifact directory."""

    cadence: str
    step_days: float
    cutoff_date: str
    val_start: str
    horizon_days: int
    feature_set: str
    predictions_df: pd.DataFrame
    scoreboard_df: pd.DataFrame
    calibration_scoreboard_df: pd.DataFrame
    portfolio_mc_df: pd.DataFrame
    crmp_params_df: pd.DataFrame
    koval_params_df: pd.DataFrame
    metadata: Dict[str, Any] = field(default_factory=dict)
    output_dir: Optional[Path] = None


# ---------------------------------------------------------------------------
# Internal Helpers: Timestamp Normalization, Alias Resolution, Validation
# ---------------------------------------------------------------------------


def _as_dt64_ns(values: Any) -> pd.Series:
    """Parse timestamps cleanly to timezone-naive datetime64[ns] across Pandas 2.2 / 3.0."""
    if isinstance(values, pd.Series) and isinstance(values.dtype, pd.DatetimeTZDtype):
        return values.dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[ns]")
    if isinstance(values, pd.Series) and pd.api.types.is_datetime64_any_dtype(values):
        return values.astype("datetime64[ns]")
    s = pd.to_datetime(values, format="mixed", errors="coerce")
    if not isinstance(s, pd.Series):
        s = pd.Series(s)
    if isinstance(s.dtype, pd.DatetimeTZDtype):
        s = s.dt.tz_convert("UTC").dt.tz_localize(None)
    return s.astype("datetime64[ns]")


def _parse_dates_strict(series: pd.Series, label: str) -> pd.Series:
    """Parse dates and raise ValueError on any unparseable non-empty entry."""
    if series.isna().any():
        bad_idx = series.index[series.isna()].tolist()[:5]
        raise ValueError(f"Missing/null date value(s) in {label} at rows {bad_idx}.")
    parsed = _as_dt64_ns(series)
    if parsed.isna().any():
        bad_vals = series.loc[parsed.isna()].astype(str).unique().tolist()[:5]
        raise ValueError(f"Unparseable date value(s) in {label}: {bad_vals}.")
    return parsed


def _resolve_col(
    df: pd.DataFrame,
    canonical: str,
    explicit: Optional[str] = None,
    required: bool = False,
    table_label: str = "CSV",
) -> Optional[str]:
    """Resolve column name via explicit override or safe case-insensitive aliases."""
    cols = list(df.columns)
    lower_map: Dict[str, str] = {}
    for c in cols:
        key = str(c).strip().lower()
        lower_map.setdefault(key, c)

    if explicit is not None:
        if explicit in df.columns:
            return explicit
        key = explicit.strip().lower()
        if key in lower_map:
            return lower_map[key]
        raise ValueError(
            f"Explicit column {explicit!r} for '{canonical}' not found in {table_label}. "
            f"Available columns: {cols}."
        )

    for alias in _ALIASES.get(canonical, (canonical,)):
        if alias in lower_map:
            return lower_map[alias]

    if required:
        raise ValueError(
            f"Required column '{canonical}' (aliases: {_ALIASES.get(canonical, (canonical,))}) "
            f"not found in {table_label}. Available columns: {cols}."
        )
    return None


def _check_non_negative(series: pd.Series, label: str) -> None:
    vals = series.to_numpy(dtype=np.float64)
    neg = np.isfinite(vals) & (vals < 0.0)
    if bool(neg.any()):
        min_val = float(np.nanmin(vals))
        raise ValueError(
            f"Negative value(s) detected in '{label}' (count={int(neg.sum())}, min={min_val:.4g})."
        )


def _check_no_duplicates(wells: pd.Series, dates: pd.Series, label: str) -> None:
    tmp = pd.DataFrame({"well": wells.astype(str).str.strip(), "date": dates})
    dup_mask = tmp.duplicated(["well", "date"], keep=False)
    if bool(dup_mask.any()):
        sample = tmp.loc[dup_mask].head(3).to_dict(orient="records")
        raise ValueError(
            f"Duplicate (well, date) row(s) detected in {label} (count={int(dup_mask.sum())}): {sample}."
        )


def _infer_cadence(wells: pd.Series, dates: pd.Series) -> Tuple[Literal["daily", "multi_day"], float]:
    """Infer sampling cadence from median positive per-well date step in days."""
    tmp = pd.DataFrame({"well": wells.astype(str).str.strip(), "date": dates}).sort_values(["well", "date"])
    diffs: List[np.ndarray] = []
    for _, grp in tmp.groupby("well", sort=False):
        d = grp["date"].to_numpy()
        if len(d) >= 2:
            dt_days = np.diff(d).astype("timedelta64[s]").astype(np.float64) / 86400.0
            pos = dt_days[dt_days > 1e-6]
            if pos.size > 0:
                diffs.append(pos)
    if not diffs:
        return "daily", 1.0
    all_pos = np.concatenate(diffs)
    step_days = float(np.median(all_pos))
    cadence: Literal["daily", "multi_day"] = "daily" if step_days <= 1.5 else "multi_day"
    return cadence, step_days


def _detect_basis(input_basis: str, col_name: Optional[str]) -> str:
    if input_basis in {"rate", "volume"}:
        return input_basis
    if col_name is not None and col_name.strip().lower() in _VOLUME_ALIASES:
        return "volume"
    return "rate"


def _compute_backward_dt_days(dates: pd.Series, fallback_step: float) -> np.ndarray:
    """Compute strictly backward-looking interval lengths (days) within a sorted well history."""
    n = len(dates)
    if n == 0:
        return np.array([], dtype=np.float64)
    dt_arr = np.full(n, float(fallback_step), dtype=np.float64)
    if n > 1:
        d = dates.to_numpy()
        diffs = np.diff(d).astype("timedelta64[s]").astype(np.float64) / 86400.0
        dt_arr[1:] = np.where(diffs > 1e-6, diffs, float(fallback_step))
    return dt_arr


def _read_csv_checked(path: Path | str, label: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{label} CSV not found at {p}.")
    df = pd.read_csv(p)
    df.columns = [str(c).strip() for c in df.columns]
    if df.empty:
        raise ValueError(f"{label} CSV at {p} is empty.")
    return df


def _extract_injector_frame(
    raw_inj: pd.DataFrame,
    schema: FieldSchema,
    table_label: str,
) -> pd.DataFrame:
    """Validate and extract canonical injector rows with columns (DATEPRD, NPD_WELL_BORE_NAME, BORE_WI_VOL, wi_basis)."""
    date_c = _resolve_col(raw_inj, "date", schema.date_col, required=True, table_label=table_label)
    well_c = _resolve_col(raw_inj, "well", schema.well_col, required=True, table_label=table_label)
    inj_c = _resolve_col(raw_inj, "water_inj", schema.water_inj_col, required=True, table_label=table_label)
    assert date_c and well_c and inj_c

    dates = _parse_dates_strict(raw_inj[date_c], f"{table_label}.{date_c}")
    wells = raw_inj[well_c].astype(str).str.strip()
    wi_vals = pd.to_numeric(raw_inj[inj_c], errors="coerce")
    _check_non_negative(wi_vals, f"{table_label}.{inj_c}")
    _check_no_duplicates(wells, dates, table_label)

    basis = _detect_basis(schema.input_basis, inj_c)
    out = pd.DataFrame(
        {
            "DATEPRD": dates,
            "NPD_WELL_BORE_NAME": wells,
            "FLOW_KIND": "injection",
            "BORE_WI_VOL": wi_vals.fillna(0.0).to_numpy(dtype=np.float64),
            "_wi_basis": basis,
        }
    )
    return out.sort_values(["NPD_WELL_BORE_NAME", "DATEPRD"]).reset_index(drop=True)


def _enforce_calibrated_non_crossing(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce strict non-crossing and physical bounds on raw and calibrated quantiles."""
    out = df.copy()
    o_raw = np.sort(
        np.clip(out[["oil_P90_low", "oil_P50_mid", "oil_P10_high"]].to_numpy(dtype=np.float64), 0.0, None),
        axis=1,
    )
    out["oil_P90_low"], out["oil_P50_mid"], out["oil_P10_high"] = o_raw[:, 0], o_raw[:, 1], o_raw[:, 2]

    w_raw = np.sort(
        np.clip(out[["wc_P90_low", "wc_P50_mid", "wc_P10_high"]].to_numpy(dtype=np.float64), 0.0, 1.0),
        axis=1,
    )
    out["wc_P90_low"], out["wc_P50_mid"], out["wc_P10_high"] = w_raw[:, 0], w_raw[:, 1], w_raw[:, 2]

    if "oil_P90_cal" in out.columns and "oil_P10_cal" in out.columns:
        o50 = out["oil_P50_mid"].to_numpy(dtype=np.float64)
        o90 = np.clip(np.minimum(out["oil_P90_cal"].to_numpy(dtype=np.float64), o50), 0.0, None)
        o10 = np.maximum(out["oil_P10_cal"].to_numpy(dtype=np.float64), o50)
        out["oil_P90_cal"], out["oil_P10_cal"] = o90, o10

    if "wc_P90_cal" in out.columns and "wc_P10_cal" in out.columns:
        w50 = out["wc_P50_mid"].to_numpy(dtype=np.float64)
        w90 = np.clip(np.minimum(out["wc_P90_cal"].to_numpy(dtype=np.float64), w50), 0.0, 1.0)
        w10 = np.clip(np.maximum(out["wc_P10_cal"].to_numpy(dtype=np.float64), w50), 0.0, 1.0)
        out["wc_P90_cal"], out["wc_P10_cal"] = w90, w10
    return out


# ---------------------------------------------------------------------------
# Public Loader: load_field_csv
# ---------------------------------------------------------------------------


def load_field_csv(
    producers_csv: Path | str,
    injectors_csv: Optional[Path | str] = None,
    schema: Optional[FieldSchema] = None,
) -> FieldDataset:
    """Load and validate a generic waterflood field CSV dataset (daily or multi-day cadence).

    Accepts either:
      - A single unified long CSV containing both producer and injector rows
        (separated via ``role``/``flow_kind`` column or positive ``water_inj`` rows with zero oil), OR
      - Separate ``producers_csv`` and optional ``injectors_csv`` files.

    Performs zero field-specific well exclusions or anomaly masking unless explicitly
    configured via ``schema``.
    """
    cfg = schema if schema is not None else FieldSchema()
    raw_prod_in = _read_csv_checked(producers_csv, "producers")

    date_c = _resolve_col(raw_prod_in, "date", cfg.date_col, required=True, table_label="producers CSV")
    well_c = _resolve_col(raw_prod_in, "well", cfg.well_col, required=True, table_label="producers CSV")
    oil_c = _resolve_col(raw_prod_in, "oil", cfg.oil_col, required=True, table_label="producers CSV")
    wat_c = _resolve_col(raw_prod_in, "water", cfg.water_col, required=False, table_label="producers CSV")
    wc_c = _resolve_col(raw_prod_in, "water_cut", cfg.water_cut_col, required=False, table_label="producers CSV")
    role_c = _resolve_col(raw_prod_in, "role", cfg.role_col, required=False, table_label="producers CSV")
    wi_c = _resolve_col(raw_prod_in, "water_inj", cfg.water_inj_col, required=False, table_label="producers CSV")
    hrs_c = _resolve_col(raw_prod_in, "on_stream_hrs", cfg.on_stream_hrs_col, required=False, table_label="producers CSV")
    bhp_c = _resolve_col(raw_prod_in, "bhp", cfg.bhp_col, required=False, table_label="producers CSV")
    whp_c = _resolve_col(raw_prod_in, "whp", cfg.whp_col, required=False, table_label="producers CSV")
    wht_c = _resolve_col(raw_prod_in, "wht", cfg.wht_col, required=False, table_label="producers CSV")
    chk_c = _resolve_col(raw_prod_in, "choke", cfg.choke_col, required=False, table_label="producers CSV")
    dp_chk_c = _resolve_col(raw_prod_in, "dp_choke", cfg.dp_choke_col, required=False, table_label="producers CSV")
    assert date_c and well_c and oil_c

    if wat_c is None and wc_c is None:
        raise ValueError(
            "Producers CSV must include either a water rate/volume column "
            f"(aliases: {_ALIASES['water']}) or a water_cut column (aliases: {_ALIASES['water_cut']})."
        )

    # Parse dates, well names, and numeric validations upfront on the input frame.
    dates_all = _parse_dates_strict(raw_prod_in[date_c], f"producers.{date_c}")
    wells_all = raw_prod_in[well_c].astype(str).str.strip()
    oil_all = pd.to_numeric(raw_prod_in[oil_c], errors="coerce")
    _check_non_negative(oil_all, f"producers.{oil_c}")

    wat_all: Optional[pd.Series] = None
    if wat_c is not None:
        wat_all = pd.to_numeric(raw_prod_in[wat_c], errors="coerce")
        _check_non_negative(wat_all, f"producers.{wat_c}")

    wc_all: Optional[pd.Series] = None
    if wc_c is not None:
        wc_all = pd.to_numeric(raw_prod_in[wc_c], errors="coerce")
        wc_vals = wc_all.to_numpy(dtype=np.float64)
        bad_wc = np.isfinite(wc_vals) & ((wc_vals < 0.0) | (wc_vals > 1.0))
        if bool(bad_wc.any()):
            raise ValueError(
                f"Out-of-range water_cut value(s) in '{wc_c}' (expected [0, 1], "
                f"min={float(np.nanmin(wc_vals)):.4g}, max={float(np.nanmax(wc_vals)):.4g})."
            )

    wi_in_all: Optional[pd.Series] = None
    if wi_c is not None:
        wi_in_all = pd.to_numeric(raw_prod_in[wi_c], errors="coerce")
        _check_non_negative(wi_in_all, f"producers.{wi_c}")

    # Partition unified CSV or load separate injectors CSV.
    inj_rows_df: Optional[pd.DataFrame] = None
    if injectors_csv is not None:
        raw_inj_in = _read_csv_checked(injectors_csv, "injectors")
        inj_rows_df = _extract_injector_frame(raw_inj_in, cfg, table_label="injectors CSV")
        if role_c is not None:
            roles_norm = raw_prod_in[role_c].astype(str).str.strip().str.lower()
            prod_mask = roles_norm.isin(_PROD_ROLES)
        else:
            prod_mask = pd.Series(True, index=raw_prod_in.index)
    elif role_c is not None:
        roles_norm = raw_prod_in[role_c].astype(str).str.strip().str.lower()
        unknown = sorted(set(roles_norm.unique()) - _PROD_ROLES - _INJ_ROLES)
        if unknown:
            raise ValueError(
                f"Unrecognized role value(s) in '{role_c}': {unknown}. "
                f"Expected producer roles {sorted(_PROD_ROLES)} or injector roles {sorted(_INJ_ROLES)}."
            )
        prod_mask = roles_norm.isin(_PROD_ROLES)
        inj_mask = roles_norm.isin(_INJ_ROLES)
        if bool(inj_mask.any()) and wi_c is not None:
            inj_dates = dates_all.loc[inj_mask]
            inj_wells = wells_all.loc[inj_mask]
            _check_no_duplicates(inj_wells, inj_dates, "injectors (unified CSV)")
            inj_rows_df = pd.DataFrame(
                {
                    "DATEPRD": inj_dates.to_numpy(),
                    "NPD_WELL_BORE_NAME": inj_wells.to_numpy(),
                    "FLOW_KIND": "injection",
                    "BORE_WI_VOL": wi_in_all.loc[inj_mask].fillna(0.0).to_numpy(dtype=np.float64),  # type: ignore[union-attr]
                    "_wi_basis": _detect_basis(cfg.input_basis, wi_c),
                }
            ).sort_values(["NPD_WELL_BORE_NAME", "DATEPRD"]).reset_index(drop=True)
    elif wi_in_all is not None:
        wi_clean = wi_in_all.fillna(0.0)
        oil_clean = oil_all.fillna(0.0)
        well_max_wi = wi_clean.groupby(wells_all).transform("max")
        well_max_oil = oil_clean.groupby(wells_all).transform("max")
        pure_inj_well = (well_max_wi > 0.0) & (well_max_oil <= 0.0)
        inj_mask = pure_inj_well | ((wi_clean > 0.0) & (oil_clean <= 0.0))
        prod_mask = ~inj_mask
        if bool(inj_mask.any()):
            inj_dates = dates_all.loc[inj_mask]
            inj_wells = wells_all.loc[inj_mask]
            _check_no_duplicates(inj_wells, inj_dates, "injectors (unified CSV)")
            inj_rows_df = pd.DataFrame(
                {
                    "DATEPRD": inj_dates.to_numpy(),
                    "NPD_WELL_BORE_NAME": inj_wells.to_numpy(),
                    "FLOW_KIND": "injection",
                    "BORE_WI_VOL": wi_clean.loc[inj_mask].to_numpy(dtype=np.float64),
                    "_wi_basis": _detect_basis(cfg.input_basis, wi_c),
                }
            ).sort_values(["NPD_WELL_BORE_NAME", "DATEPRD"]).reset_index(drop=True)
    else:
        prod_mask = pd.Series(True, index=raw_prod_in.index)

    if not bool(prod_mask.any()):
        raise ValueError("Producer table is empty after role/injector partitioning.")

    p_dates = dates_all.loc[prod_mask].reset_index(drop=True)
    p_wells = wells_all.loc[prod_mask].reset_index(drop=True)
    _check_no_duplicates(p_wells, p_dates, "producers")

    # Apply explicit user exclusions only (never hardcode field well names).
    if cfg.excluded_producers:
        keep_mask = ~p_wells.isin(cfg.excluded_producers)
        raw_p = raw_prod_in.loc[prod_mask].loc[keep_mask.to_numpy()].reset_index(drop=True)
        p_dates = p_dates.loc[keep_mask].reset_index(drop=True)
        p_wells = p_wells.loc[keep_mask].reset_index(drop=True)
        p_oil = oil_all.loc[prod_mask].reset_index(drop=True).loc[keep_mask].reset_index(drop=True)
        p_wat = wat_all.loc[prod_mask].reset_index(drop=True).loc[keep_mask].reset_index(drop=True) if wat_all is not None else None
        p_wc = wc_all.loc[prod_mask].reset_index(drop=True).loc[keep_mask].reset_index(drop=True) if wc_all is not None else None
    else:
        raw_p = raw_prod_in.loc[prod_mask].reset_index(drop=True)
        p_oil = oil_all.loc[prod_mask].reset_index(drop=True)
        p_wat = wat_all.loc[prod_mask].reset_index(drop=True) if wat_all is not None else None
        p_wc = wc_all.loc[prod_mask].reset_index(drop=True) if wc_all is not None else None

    if len(p_dates) == 0:
        raise ValueError("Producer table is empty after applying excluded_producers.")

    cadence, step_days = _infer_cadence(p_wells, p_dates)
    oil_basis = _detect_basis(cfg.input_basis, oil_c)

    # Default missing on-stream hours to 24h on active (oil > 0) rows and 0h otherwise.
    has_uptime = hrs_c is not None
    if hrs_c is not None:
        on_hrs = pd.to_numeric(raw_p[hrs_c], errors="coerce").fillna(0.0).clip(0.0, 24.0)
    else:
        on_hrs = pd.Series(np.where(p_oil.fillna(0.0) > 0.0, 24.0, 0.0), dtype=np.float64)

    def _opt_num(col: Optional[str]) -> np.ndarray:
        if col is None:
            return np.full(len(raw_p), np.nan, dtype=np.float64)
        return pd.to_numeric(raw_p[col], errors="coerce").to_numpy(dtype=np.float64)

    bhp_arr = _opt_num(bhp_c)
    whp_arr = _opt_num(whp_c)
    wht_arr = _opt_num(wht_c)
    chk_arr = _opt_num(chk_c)
    dp_chk_arr = _opt_num(dp_chk_c)
    # Treat non-positive downhole pressure readings as invalid/missing sensor values.
    bhp_clean = np.where(np.isfinite(bhp_arr) & (bhp_arr > 0.0), bhp_arr, np.nan)

    oil_raw_arr = p_oil.to_numpy(dtype=np.float64)
    if p_wat is not None:
        wat_raw_arr = p_wat.to_numpy(dtype=np.float64)
    else:
        assert p_wc is not None
        wc_raw_arr = p_wc.to_numpy(dtype=np.float64)
        extreme_wc = (
            np.isfinite(oil_raw_arr)
            & (oil_raw_arr > 0.0)
            & np.isfinite(wc_raw_arr)
            & (wc_raw_arr >= 0.995)
        )
        if np.any(extreme_wc):
            warnings.warn(
                f"Detected {int(np.sum(extreme_wc))} row(s) with oil > 0 and water_cut >= 0.995 "
                "during water-cut-only inversion; capping denominator at max(1 - wc, 0.01) to prevent spikes.",
                UserWarning,
                stacklevel=2,
            )
        wc_safe = np.clip(wc_raw_arr, 0.0, 1.0)
        wat_raw_arr = np.where(
            np.isfinite(oil_raw_arr) & np.isfinite(wc_safe),
            np.maximum(oil_raw_arr, 0.0) * wc_safe / np.maximum(1.0 - wc_safe, 0.01),
            np.nan,
        )

    on_hrs_arr = on_hrs.to_numpy(dtype=np.float64)
    is_active_arr = ((on_hrs_arr >= cfg.min_on_stream_hrs) & np.isfinite(oil_raw_arr) & (oil_raw_arr > 0.0)).astype(float)

    if oil_basis == "volume":
        bore_oil_vol = np.where(np.isfinite(oil_raw_arr), np.maximum(oil_raw_arr, 0.0), 0.0)
        bore_wat_vol = np.where(np.isfinite(wat_raw_arr), np.maximum(wat_raw_arr, 0.0), np.nan)
        oil_24h = np.where(is_active_arr == 1.0, (bore_oil_vol / np.maximum(on_hrs_arr, 1e-6)) * 24.0, np.nan)
        wat_24h = np.where(
            (is_active_arr == 1.0) & np.isfinite(bore_wat_vol),
            (np.nan_to_num(bore_wat_vol, nan=0.0) / np.maximum(on_hrs_arr, 1e-6)) * 24.0,
            np.nan,
        )
    else:
        # Rate basis: convert active 24h rate to booked daily volume via ON_STREAM_HRS / 24.
        oil_24h = np.where(is_active_arr == 1.0, np.maximum(np.nan_to_num(oil_raw_arr, nan=0.0), 0.0), np.nan)
        wat_24h = np.where(
            (is_active_arr == 1.0) & np.isfinite(wat_raw_arr),
            np.maximum(np.nan_to_num(wat_raw_arr, nan=0.0), 0.0),
            np.nan,
        )
        bore_oil_vol = np.where(
            is_active_arr == 1.0,
            np.maximum(np.nan_to_num(oil_raw_arr, nan=0.0), 0.0) * (on_hrs_arr / 24.0),
            0.0,
        )
        bore_wat_vol = np.where(
            np.isfinite(wat_raw_arr),
            np.maximum(np.nan_to_num(wat_raw_arr, nan=0.0), 0.0) * (on_hrs_arr / 24.0),
            np.nan,
        )

    tot_liq_24h = oil_24h + np.nan_to_num(wat_24h, nan=0.0)
    wc_computed = np.where(
        (is_active_arr == 1.0) & np.isfinite(wat_24h) & (tot_liq_24h > 0.0),
        np.clip(wat_24h / np.maximum(tot_liq_24h, 1e-12), 0.0, 1.0),
        np.nan,
    )
    if p_wc is not None:
        wc_explicit = p_wc.to_numpy(dtype=np.float64)
        wc_final = np.where(np.isfinite(wc_explicit), np.clip(wc_explicit, 0.0, 1.0), wc_computed)
    else:
        wc_final = wc_computed

    prod_df = pd.DataFrame(
        {
            "DATEPRD": p_dates.to_numpy(),
            "NPD_WELL_BORE_NAME": p_wells.to_numpy(),
            "FLOW_KIND": "production",
            "ON_STREAM_HRS": on_hrs_arr,
            "AVG_DOWNHOLE_PRESSURE": bhp_clean,
            "AVG_WHP_P": whp_arr,
            "AVG_WHT_P": wht_arr,
            "AVG_CHOKE_SIZE_P": chk_arr,
            "DP_CHOKE_SIZE": dp_chk_arr,
            "BORE_OIL_VOL": bore_oil_vol,
            "BORE_WAT_VOL": bore_wat_vol,
            "BORE_WI_VOL": 0.0,
            "is_active": is_active_arr,
            "oil_24h": oil_24h,
            "wat_24h": wat_24h,
            "water_cut": wc_final,
        }
    ).sort_values(["NPD_WELL_BORE_NAME", "DATEPRD"]).reset_index(drop=True)
    prod_df["DATEPRD"] = _as_dt64_ns(prod_df["DATEPRD"])

    # Apply explicit anomaly masks if supplied.
    if cfg.anomaly_rows:
        for anom_well, anom_date in cfg.anomaly_rows:
            mask = (prod_df["NPD_WELL_BORE_NAME"] == str(anom_well).strip()) & (
                prod_df["DATEPRD"] == pd.Timestamp(anom_date)
            )
            prod_df.loc[mask, ["BORE_WAT_VOL", "wat_24h", "water_cut"]] = np.nan

    # Build aligned date origin & multi-day panel DataFrames.
    all_min_date = prod_df["DATEPRD"].min()
    all_max_date = prod_df["DATEPRD"].max()
    if inj_rows_df is not None and len(inj_rows_df) > 0:
        inj_rows_df["DATEPRD"] = _as_dt64_ns(inj_rows_df["DATEPRD"])
        all_min_date = min(all_min_date, inj_rows_df["DATEPRD"].min())
        all_max_date = max(all_max_date, inj_rows_df["DATEPRD"].max())

    # Build canonical producer panel (`obs_panel_df`) for multi-day cadence.
    obs_panel_parts: List[pd.DataFrame] = []
    for w_name, grp in prod_df.groupby("NPD_WELL_BORE_NAME", sort=True):
        g = grp.sort_values("DATEPRD").reset_index(drop=True)
        dt_arr = _compute_backward_dt_days(g["DATEPRD"], fallback_step=step_days)
        days_arr = (g["DATEPRD"] - all_min_date).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0
        if cadence == "multi_day" and oil_basis == "volume":
            o_rate = np.maximum(g["BORE_OIL_VOL"].fillna(0.0).to_numpy(dtype=np.float64), 0.0) / np.maximum(dt_arr, 1e-6)
            w_rate = np.maximum(g["BORE_WAT_VOL"].fillna(0.0).to_numpy(dtype=np.float64), 0.0) / np.maximum(dt_arr, 1e-6)
        else:
            o_rate = np.where(
                g["is_active"].to_numpy(dtype=np.float64) == 1.0,
                np.maximum(np.nan_to_num(g["oil_24h"].to_numpy(dtype=np.float64), nan=0.0), 0.0),
                0.0,
            )
            w_rate = np.where(
                g["is_active"].to_numpy(dtype=np.float64) == 1.0,
                np.maximum(np.nan_to_num(g["wat_24h"].to_numpy(dtype=np.float64), nan=0.0), 0.0),
                0.0,
            )
        liq_rate = o_rate + w_rate
        wc_p = np.where(
            np.isfinite(g["water_cut"].to_numpy(dtype=np.float64)),
            np.clip(g["water_cut"].to_numpy(dtype=np.float64), 0.0, 1.0),
            np.where(liq_rate > 1e-9, np.clip(w_rate / np.maximum(liq_rate, 1e-9), 0.0, 1.0), 0.0),
        )
        obs_panel_parts.append(
            pd.DataFrame(
                {
                    "well": str(w_name),
                    "date": g["DATEPRD"].to_numpy(),
                    "days": days_arr,
                    "dt_days": dt_arr,
                    "oil_rate_sm3d": o_rate,
                    "wat_rate_sm3d": w_rate,
                    "liq_rate_sm3d": liq_rate,
                    "wc_frac": wc_p,
                    "is_active": g["is_active"].to_numpy(dtype=np.float64),
                    "on_stream_hrs": g["ON_STREAM_HRS"].to_numpy(dtype=np.float64),
                }
            )
        )
    obs_panel_df = (
        pd.concat(obs_panel_parts, ignore_index=True)
        if obs_panel_parts
        else pd.DataFrame(columns=_EMPTY_OBS_PANEL_COLS)
    )
    if not obs_panel_df.empty:
        obs_panel_df["date"] = _as_dt64_ns(obs_panel_df["date"])

    # Build injector daily & panel tables (graceful zero-injection fallback when absent).
    full_cal = pd.date_range(all_min_date, all_max_date, freq="D")
    if inj_rows_df is not None and len(inj_rows_df) > 0:
        injectors = tuple(sorted(inj_rows_df["NPD_WELL_BORE_NAME"].astype(str).unique().tolist()))
        total_wi_sum = float(inj_rows_df["BORE_WI_VOL"].sum())
        has_injectors = bool(len(injectors) > 0 and total_wi_sum > 0.0)

        wi_series = inj_rows_df.groupby("DATEPRD")["BORE_WI_VOL"].sum().sort_index()
        daily_wi = wi_series.reindex(full_cal, fill_value=0.0)
        field_wi_df = pd.DataFrame(
            {
                "daily_wi": daily_wi.to_numpy(dtype=np.float64),
                "field_wi_30d": daily_wi.rolling(30, min_periods=1).mean().to_numpy(dtype=np.float64),
                "field_wi_90d": daily_wi.rolling(90, min_periods=1).mean().to_numpy(dtype=np.float64),
                "cum_wi_mm3": (daily_wi.cumsum() / 1e6).to_numpy(dtype=np.float64),
            },
            index=full_cal,
        )
        field_wi_df.index.name = "DATEPRD"

        inj_for_daily = inj_rows_df[["DATEPRD", "NPD_WELL_BORE_NAME", "FLOW_KIND", "BORE_WI_VOL"]].copy()
        # Pad date span across full_cal so inj_df covers producer dates too.
        inj_df = build_per_injector_daily(inj_for_daily).reindex(full_cal, fill_value=0.0)
        inj_df.index.name = "DATEPRD"
        inj_df.attrs["injector_wells"] = list(injectors)

        inj_panel_parts: List[pd.DataFrame] = []
        for iw, grp in inj_rows_df.groupby("NPD_WELL_BORE_NAME", sort=True):
            gi = grp.sort_values("DATEPRD").reset_index(drop=True)
            dt_i = _compute_backward_dt_days(gi["DATEPRD"], fallback_step=step_days)
            days_i = (gi["DATEPRD"] - all_min_date).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0
            wi_basis = str(gi["_wi_basis"].iloc[0])
            wi_rate = (
                gi["BORE_WI_VOL"].to_numpy(dtype=np.float64) / np.maximum(dt_i, 1e-6)
                if (cadence == "multi_day" and wi_basis == "volume")
                else gi["BORE_WI_VOL"].to_numpy(dtype=np.float64)
            )
            inj_panel_parts.append(
                pd.DataFrame(
                    {
                        "well": str(iw),
                        "date": gi["DATEPRD"].to_numpy(),
                        "days": days_i,
                        "dt_days": dt_i,
                        "winj_rate_sm3d": np.maximum(wi_rate, 0.0),
                    }
                )
            )
        inj_panel_df = pd.concat(inj_panel_parts, ignore_index=True)
        inj_panel_df["date"] = _as_dt64_ns(inj_panel_df["date"])
    else:
        injectors = ()
        has_injectors = False
        zeros = np.zeros(len(full_cal), dtype=np.float64)
        field_wi_df = pd.DataFrame(
            {"daily_wi": zeros, "field_wi_30d": zeros, "field_wi_90d": zeros, "cum_wi_mm3": zeros},
            index=full_cal,
        )
        field_wi_df.index.name = "DATEPRD"
        inj_df = pd.DataFrame(index=full_cal)
        inj_df.index.name = "DATEPRD"
        inj_df.attrs["injector_wells"] = []
        inj_panel_df = pd.DataFrame(columns=_EMPTY_INJ_PANEL_COLS)

    producers = tuple(sorted(prod_df["NPD_WELL_BORE_NAME"].astype(str).unique().tolist()))
    has_bhp = bool(prod_df["AVG_DOWNHOLE_PRESSURE"].notna().any() and (prod_df["AVG_DOWNHOLE_PRESSURE"] > 0).any())
    has_surface_sensors = bool(
        all(prod_df[c].notna().any() for c in ("AVG_WHP_P", "AVG_WHT_P", "AVG_CHOKE_SIZE_P"))
    )

    return FieldDataset(
        prod_df=prod_df,
        field_wi_df=field_wi_df,
        inj_df=inj_df,
        obs_panel_df=obs_panel_df,
        inj_panel_df=inj_panel_df,
        cadence=cadence,
        step_days=step_days,
        producers=producers,
        injectors=injectors,
        has_injectors=has_injectors,
        has_bhp=has_bhp,
        has_surface_sensors=has_surface_sensors,
        has_uptime=has_uptime,
        schema=cfg,
    )


# ---------------------------------------------------------------------------
# Internal Helpers: Chronological Split Resolution
# ---------------------------------------------------------------------------


def _resolve_splits(
    dates: pd.Series,
    cutoff_date: Optional[str],
    val_start: Optional[str],
) -> Tuple[str, str]:
    """Resolve and validate strictly ordered chronological splits (min < val_start < cutoff < max)."""
    d_norm = _as_dt64_ns(dates)
    u_dates = sorted(pd.Timestamp(d) for d in d_norm.dropna().unique())
    if len(u_dates) < 4:
        raise ValueError(f"At least 4 distinct dates are required for splitting, got {len(u_dates)}.")
    min_d, max_d = u_dates[0], u_dates[-1]

    if cutoff_date is None:
        c_idx = int(np.clip(round(0.75 * (len(u_dates) - 1)), 2, len(u_dates) - 2))
        cut_ts = u_dates[c_idx]
    else:
        cut_ts = pd.Timestamp(cutoff_date)

    if val_start is None:
        pre_dates = [d for d in u_dates if d < cut_ts]
        if len(pre_dates) < 2:
            raise ValueError(
                f"Insufficient dates before cutoff_date={cut_ts.strftime('%Y-%m-%d')} "
                f"(found {len(pre_dates)})."
            )
        # Target ~15% of total timeline (≈20% of a 75% pre-cutoff window).
        target_len = max(1, int(round(0.15 * len(u_dates))))
        v_idx = max(1, len(pre_dates) - target_len)
        val_ts = pre_dates[v_idx]
    else:
        val_ts = pd.Timestamp(val_start)

    if not (min_d < val_ts < cut_ts < max_d):
        raise ValueError(
            f"Invalid split ordering: require min_date ({min_d.strftime('%Y-%m-%d')}) "
            f"< val_start ({val_ts.strftime('%Y-%m-%d')}) "
            f"< cutoff_date ({cut_ts.strftime('%Y-%m-%d')}) "
            f"< max_date ({max_d.strftime('%Y-%m-%d')})."
        )
    return val_ts.strftime("%Y-%m-%d"), cut_ts.strftime("%Y-%m-%d")


def _family_weights(model_family: str) -> Tuple[float, float, float]:
    if model_family == "blend_all":
        return (0.50, 0.25, 0.25)
    if model_family == "gru":
        return (1.0, 0.0, 0.0)
    if model_family == "tcn":
        return (0.0, 1.0, 0.0)
    if model_family == "gbr":
        return (0.0, 0.0, 1.0)
    raise ValueError(f"Unsupported model_family={model_family!r}.")


# ---------------------------------------------------------------------------
# Daily Cadence Forecaster
# ---------------------------------------------------------------------------


def _run_daily_forecast(
    dataset: FieldDataset,
    cfg: FieldForecastConfig,
    val_start: str,
    cutoff_date: str,
    device: torch.device,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, str, Dict[str, Any]]:
    cutoff_ts = pd.Timestamp(cutoff_date)
    val_start_ts = pd.Timestamp(val_start)

    # Auto-select feature set using strictly pre-cutoff injection availability.
    inj_cols = [c for c in dataset.inj_df.columns if str(c).startswith("wi::")]
    has_pre_inj = False
    if dataset.has_injectors and inj_cols and len(dataset.inj_df) > 0:
        inj_pre = dataset.inj_df.loc[pd.to_datetime(dataset.inj_df.index) < cutoff_ts, inj_cols]
        if len(inj_pre) > 0 and float(inj_pre.to_numpy(dtype=np.float64).sum()) > 0.0:
            has_pre_inj = True

    crmp_model: Optional[CRMPModel] = None
    koval_model: Optional[KovalFractionalFlowModel] = None
    crmp_params_df = pd.DataFrame()
    koval_params_df = pd.DataFrame()

    prod_pre = dataset.prod_df.loc[pd.to_datetime(dataset.prod_df["DATEPRD"]) < cutoff_ts]
    has_pre_surface_sensors = bool(
        len(prod_pre) > 0
        and all(prod_pre[c].notna().any() for c in ("AVG_WHP_P", "AVG_WHT_P", "AVG_CHOKE_SIZE_P"))
    )

    if has_pre_inj:
        feature_set = "v3_crm_physics"
        crmp_model = CRMPModel().fit(dataset.prod_df, dataset.inj_df, fit_cutoff=cutoff_ts)
        koval_model = KovalFractionalFlowModel().fit(
            dataset.prod_df, crmp_model, dataset.inj_df, fit_cutoff=cutoff_ts
        )
        crmp_params_df = crmp_model.to_parameters_df()
        koval_params_df = koval_model.to_parameters_df()
    elif has_pre_surface_sensors:
        feature_set = "v2_physics"
    else:
        feature_set = "v1_baseline"

    ds = build_horizon_dataset(
        dataset.prod_df,
        dataset.field_wi_df,
        horizon_days=cfg.horizon_days,
        feature_set=feature_set,
        seq_len=cfg.seq_len,
        lag_tolerance_days=cfg.lag_tolerance_days,
        min_well_samples=cfg.min_well_samples,
        min_on_stream_hrs=dataset.schema.min_on_stream_hrs,
        excluded_producers=dataset.schema.excluded_producers,
        inj_df=dataset.inj_df if has_pre_inj else None,
        crmp_model=crmp_model,
        koval_model=koval_model,
        physics_fit_cutoff=cutoff_date if has_pre_inj else None,
        require_surface_sensors=has_pre_surface_sensors,
    )

    td = pd.to_datetime(ds.meta["target_date"])
    tr_mask = (td < val_start_ts).to_numpy()
    va_mask = ((td >= val_start_ts) & (td < cutoff_ts)).to_numpy()
    te_mask = (td >= cutoff_ts).to_numpy()
    tr_gbr_mask = tr_mask | va_mask

    if not tr_mask.any() or not va_mask.any() or not te_mask.any():
        raise ValueError(
            f"Empty daily split after windowing (train={int(tr_mask.sum())}, "
            f"val={int(va_mask.sum())}, test={int(te_mask.sum())}). "
            f"Adjust val_start={val_start}, cutoff_date={cutoff_date}, horizon_days={cfg.horizon_days}, "
            f"or seq_len={cfg.seq_len}."
        )

    scaler = PreCutoffScaler().fit(
        ds,
        fit_mask=tr_mask,
        regime_mask=tr_gbr_mask,
        cutoff_date=cutoff_date,
    )
    X_seq, static_all, w_all, regimes = scaler.transform(ds)
    Y_all = make_targets(ds.meta, target_mode="median_log")

    wg, wt, wb = _family_weights(cfg.model_family)
    seeds = (cfg.ensemble_seeds[0],) if cfg.smoke else tuple(cfg.ensemble_seeds)
    max_epochs = min(cfg.max_epochs, 3) if cfg.smoke else int(cfg.max_epochs)
    mc_n_sims = min(cfg.mc_n_sims, 100) if cfg.smoke else int(cfg.mc_n_sims)
    n_tr = int(tr_mask.sum())
    batch_size = min(128, max(2, n_tr))
    if batch_size > 2 and (n_tr % batch_size == 1):
        batch_size -= 1

    model_cfg = ModelConfig(
        ensemble_seeds=seeds,
        max_epochs=max_epochs,
        early_stop_patience=2 if cfg.smoke else 10,
        lr_patience=1 if cfg.smoke else 4,
        batch_size=batch_size,
        device=str(device),
    )

    va_parts: List[np.ndarray] = []
    te_parts: List[np.ndarray] = []
    part_weights: List[float] = []

    if wg > 0.0:
        gru_va_list: List[np.ndarray] = []
        gru_te_list: List[np.ndarray] = []
        for sd in seeds:
            seed_everything(int(sd), deterministic=True)
            m_gru = QuantileMultiWellGRU(
                X_seq.shape[2],
                static_all.shape[1],
                hidden=model_cfg.hidden_size,
                num_layers=model_cfg.num_layers,
                n_q=3,
                gru_dropout=model_cfg.gru_dropout,
                head_dropout=model_cfg.head_dropout,
            )
            m_gru, _ = train_torch_model(
                m_gru,
                X_seq[tr_mask],
                static_all[tr_mask],
                Y_all[tr_mask],
                w_all[tr_mask],
                X_seq[va_mask],
                static_all[va_mask],
                Y_all[va_mask],
                model_cfg,
                device=device,
                is_quantile=True,
                seed=int(sd),
            )
            p_va, _ = predict_torch_model(m_gru, X_seq[va_mask], static_all[va_mask], device)
            p_te, _ = predict_torch_model(m_gru, X_seq[te_mask], static_all[te_mask], device)
            gru_va_list.append(p_va)
            gru_te_list.append(p_te)
        va_parts.append(np.sort(np.mean(gru_va_list, axis=0), axis=-1))
        te_parts.append(np.sort(np.mean(gru_te_list, axis=0), axis=-1))
        part_weights.append(wg)

    if wt > 0.0:
        tcn_va_list: List[np.ndarray] = []
        tcn_te_list: List[np.ndarray] = []
        for sd in seeds:
            seed_everything(int(sd), deterministic=False)
            m_tcn = QuantileMultiWellTCN(
                X_seq.shape[2],
                static_all.shape[1],
                hidden=48,
                dilations=(1, 2, 4),
                n_q=3,
                dropout=0.2,
                head_dropout=0.15,
            )
            m_tcn, _ = train_torch_model(
                m_tcn,
                X_seq[tr_mask],
                static_all[tr_mask],
                Y_all[tr_mask],
                w_all[tr_mask],
                X_seq[va_mask],
                static_all[va_mask],
                Y_all[va_mask],
                model_cfg,
                device=device,
                is_quantile=True,
                seed=int(sd),
            )
            p_va, _ = predict_torch_model(m_tcn, X_seq[va_mask], static_all[va_mask], device)
            p_te, _ = predict_torch_model(m_tcn, X_seq[te_mask], static_all[te_mask], device)
            tcn_va_list.append(p_va)
            tcn_te_list.append(p_te)
        va_parts.append(np.sort(np.mean(tcn_va_list, axis=0), axis=-1))
        te_parts.append(np.sort(np.mean(tcn_te_list, axis=0), axis=-1))
        part_weights.append(wt)

    if wb > 0.0:
        gbr_max_iter = 40 if cfg.smoke else 200
        min_leaf = max(5, min(25, n_tr // 10))
        gbr_oof = PooledQuantileHistGBR(
            quantiles=(0.10, 0.50, 0.90),
            max_iter=gbr_max_iter,
            min_samples_leaf=min_leaf,
            random_state=int(seeds[0]),
        )
        gbr_oof.fit(ds.X_tab.loc[tr_mask], Y_all[tr_mask], sample_weight=w_all[tr_mask])
        va_parts.append(gbr_oof.predict(ds.X_tab.loc[va_mask]))

        gbr_prod = PooledQuantileHistGBR(
            quantiles=(0.10, 0.50, 0.90),
            max_iter=gbr_max_iter,
            min_samples_leaf=max(5, min(25, int(tr_gbr_mask.sum()) // 10)),
            random_state=int(seeds[0]),
        )
        gbr_prod.fit(ds.X_tab.loc[tr_gbr_mask], Y_all[tr_gbr_mask], sample_weight=w_all[tr_gbr_mask])
        te_parts.append(gbr_prod.predict(ds.X_tab.loc[te_mask]))
        part_weights.append(wb)

    va_raw = blend_quantile_predictions(va_parts, part_weights) if len(va_parts) > 1 else va_parts[0]
    te_raw = blend_quantile_predictions(te_parts, part_weights) if len(te_parts) > 1 else te_parts[0]

    meta_va = ds.meta.loc[va_mask].reset_index(drop=True)
    reg_va = regimes.loc[va_mask].reset_index(drop=True)
    val_oof_df = _enforce_calibrated_non_crossing(
        _preds_to_df(meta_va, reg_va, va_raw, target_mode="median_log")
    )

    meta_te = ds.meta.loc[te_mask].reset_index(drop=True)
    reg_te = regimes.loc[te_mask].reset_index(drop=True)
    pred_te_df = _enforce_calibrated_non_crossing(
        _preds_to_df(meta_te, reg_te, te_raw, target_mode="median_log")
    )

    cal_df = apply_causal_cqr_aci(
        pred_te_df,
        horizon_days=cfg.horizon_days,
        alpha=cfg.alpha,
        aci_gamma=cfg.aci_gamma,
        warmup_df=val_oof_df,
    )
    cal_df = _enforce_calibrated_non_crossing(cal_df)

    scoreboard_df = build_test_scoreboard(cal_df)
    cal_scoreboard_df = build_calibration_scoreboard(cal_df)
    portfolio_mc_df, _ = simulate_correlated_cumulative_oil(
        cal_df,
        val_oof_df,
        n_sims=mc_n_sims,
        seed=cfg.mc_seed,
        method="gaussian_ar1",
    )

    extra_meta = {
        "n_train": int(tr_mask.sum()),
        "n_val": int(va_mask.sum()),
        "n_test": int(te_mask.sum()),
        "eff_horizon_days": int(cfg.horizon_days),
        "has_pre_cutoff_injection": bool(has_pre_inj),
    }
    return (
        cal_df,
        scoreboard_df,
        cal_scoreboard_df,
        portfolio_mc_df,
        crmp_params_df,
        koval_params_df,
        feature_set,
        extra_meta,
    )


# ---------------------------------------------------------------------------
# Multi-Day Cadence Forecaster
# ---------------------------------------------------------------------------


def _align_series_causal(src: pd.Series, target_dates: pd.DatetimeIndex) -> np.ndarray:
    """Align a time-indexed series onto ``target_dates`` using backward-only ffill (zero bfill)."""
    if src.empty or len(target_dates) == 0:
        return np.zeros(len(target_dates), dtype=np.float64)
    s = src.copy()
    s.index = _as_dt64_ns(s.index)
    s = s.sort_index()
    u_idx = s.index.union(target_dates).sort_values()
    return s.reindex(u_idx).ffill().fillna(0.0).reindex(target_dates).to_numpy(dtype=np.float64)


def _build_multiday_features(
    obs_panel_df: pd.DataFrame,
    inj_panel_df: pd.DataFrame,
    horizon_steps: int,
    lookback_steps: int,
    wells: Sequence[str],
) -> pd.DataFrame:
    """Build strictly causal step-level features and H-step targets from multi-day panels."""
    if not inj_panel_df.empty:
        inj_wide = (
            inj_panel_df.pivot_table(index="date", columns="well", values="winj_rate_sm3d", aggfunc="mean")
            .fillna(0.0)
            .sort_index()
        )
        inj_total = inj_wide.sum(axis=1)
        inj_roll3 = inj_total.rolling(3, min_periods=1).mean()
        inj_roll6 = inj_total.rolling(6, min_periods=1).mean()
    else:
        inj_total = pd.Series(dtype=np.float64)
        inj_roll3 = pd.Series(dtype=np.float64)
        inj_roll6 = pd.Series(dtype=np.float64)

    rows: List[Dict[str, Any]] = []
    for wi, w in enumerate(wells):
        gw = obs_panel_df.loc[obs_panel_df["well"] == w].sort_values("date").reset_index(drop=True)
        n = len(gw)
        if n <= horizon_steps:
            continue
        days = gw["days"].to_numpy(dtype=np.float64)
        d_idx = pd.DatetimeIndex(_as_dt64_ns(gw["date"]).to_numpy())
        dates = d_idx.to_numpy()
        oil = np.maximum(gw["oil_rate_sm3d"].to_numpy(dtype=np.float64), 0.0)
        wc = np.clip(gw["wc_frac"].to_numpy(dtype=np.float64), 0.0, 1.0)
        liq = np.maximum(gw["liq_rate_sm3d"].to_numpy(dtype=np.float64), 0.0)
        dt_arr = gw["dt_days"].to_numpy(dtype=np.float64)
        inj_cur_arr = _align_series_causal(inj_total, d_idx)
        inj_r3_arr = _align_series_causal(inj_roll3, d_idx)
        inj_r6_arr = _align_series_causal(inj_roll6, d_idx)

        for i in range(n - horizon_steps):
            d_orig_ts = pd.Timestamp(dates[i])
            d_targ_ts = pd.Timestamp(dates[i + horizon_steps])
            s0 = max(0, i - 3 + 1)
            s1 = max(0, i - 6 + 1)
            s2 = max(0, i - lookback_steps + 1)
            rows.append(
                {
                    "well": w,
                    "well_idx": int(wi),
                    "origin_days": float(days[i]),
                    "lag_date": d_orig_ts,
                    "days": float(days[i + horizon_steps]),
                    "target_date": d_targ_ts,
                    "dt_days": float(dt_arr[i + horizon_steps]),
                    "f_oil_cur": float(oil[i]),
                    "f_oil_r3": float(np.mean(oil[s0 : i + 1])),
                    "f_oil_med3": float(np.median(oil[s0 : i + 1])),
                    "f_oil_r6": float(np.mean(oil[s1 : i + 1])),
                    "f_oil_r12": float(np.mean(oil[s2 : i + 1])),
                    "f_oil_trend": float(oil[i] - oil[s0]),
                    "f_wc_cur": float(wc[i]),
                    "f_wc_r3": float(np.mean(wc[s0 : i + 1])),
                    "f_wc_med3": float(np.median(wc[s0 : i + 1])),
                    "f_wc_r6": float(np.mean(wc[s1 : i + 1])),
                    "f_wc_trend": float(wc[i] - wc[s0]),
                    "f_liq_r3": float(np.mean(liq[s0 : i + 1])),
                    "f_inj_cur": float(inj_cur_arr[i]),
                    "f_inj_r3": float(inj_r3_arr[i]),
                    "f_inj_r6": float(inj_r6_arr[i]),
                    "f_log_age": float(np.log1p(max(days[i], 0.0) / 365.0)),
                    "oil_actual": float(oil[i + horizon_steps]),
                    "wc_actual": float(wc[i + horizon_steps]),
                    "anchor_oil": float(oil[i]),
                    "anchor_wc": float(wc[i]),
                }
            )
    if not rows:
        raise ValueError(f"No multi-day samples constructed for horizon_steps={horizon_steps}.")
    out = pd.DataFrame(rows).sort_values(["well", "target_date"]).reset_index(drop=True)
    out["lag_date"] = _as_dt64_ns(out["lag_date"])
    out["target_date"] = _as_dt64_ns(out["target_date"])
    return out


def _build_multiday_sequences(
    obs_panel_df: pd.DataFrame,
    inj_panel_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    seq_len: int,
    wells: Sequence[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """Build causal 3D sequences `(N, seq_len, 5)` and static `(N, W + 4)` for multi-day cadence."""
    if not inj_panel_df.empty:
        inj_total = (
            inj_panel_df.pivot_table(index="date", columns="well", values="winj_rate_sm3d", aggfunc="mean")
            .fillna(0.0)
            .sum(axis=1)
            .sort_index()
        )
    else:
        inj_total = pd.Series(dtype=np.float64)

    n_wells = len(wells)
    well_to_oh = {w: i for i, w in enumerate(wells)}
    per_well_mat: Dict[str, np.ndarray] = {}
    per_well_idx: Dict[str, Dict[pd.Timestamp, int]] = {}
    for w in wells:
        gw = obs_panel_df.loc[obs_panel_df["well"] == w].sort_values("date").reset_index(drop=True)
        d_idx = pd.DatetimeIndex(_as_dt64_ns(gw["date"]).to_numpy())
        d_ts = [pd.Timestamp(x) for x in d_idx.to_numpy()]
        d_days = gw["days"].to_numpy(dtype=np.float64)
        oil = np.maximum(gw["oil_rate_sm3d"].to_numpy(dtype=np.float64), 0.0)
        wc = np.clip(gw["wc_frac"].to_numpy(dtype=np.float64), 0.0, 1.0)
        liq = np.maximum(gw["liq_rate_sm3d"].to_numpy(dtype=np.float64), 0.0)
        inj = _align_series_causal(inj_total, d_idx)
        log_age = np.log1p(np.maximum(d_days, 0.0) / 365.0)
        per_well_mat[w] = np.column_stack([oil, wc, liq, inj, log_age])
        per_well_idx[w] = {dt_k: i for i, dt_k in enumerate(d_ts)}

    n_rows = len(meta_df)
    x_seq = np.zeros((n_rows, int(seq_len), 5), dtype=np.float64)
    x_stat = np.zeros((n_rows, n_wells + 4), dtype=np.float64)
    w_arr = meta_df["well"].to_numpy()
    orig_arr = _as_dt64_ns(meta_df["lag_date"]).to_numpy()

    for r_i in range(n_rows):
        w = str(w_arr[r_i])
        orig_ts = pd.Timestamp(orig_arr[r_i])
        mat = per_well_mat[w]
        end_i = per_well_idx[w][orig_ts]
        start_i = end_i - int(seq_len) + 1
        if start_i >= 0:
            x_seq[r_i] = mat[start_i : end_i + 1]
        else:
            pad_n = -start_i
            x_seq[r_i, :pad_n] = mat[0]
            x_seq[r_i, pad_n:] = mat[0 : end_i + 1]
        s0 = max(0, end_i - 3 + 1)
        x_stat[r_i, well_to_oh[w]] = 1.0
        x_stat[r_i, n_wells] = mat[end_i, 0]
        x_stat[r_i, n_wells + 1] = mat[end_i, 1]
        x_stat[r_i, n_wells + 2] = float(np.mean(mat[s0 : end_i + 1, 2]))
        x_stat[r_i, n_wells + 3] = float(np.mean(mat[s0 : end_i + 1, 3]))
    return x_seq, x_stat


def _train_predict_multiday_torch(
    model_cls: Any,
    X_seq_tr: np.ndarray,
    X_stat_tr: np.ndarray,
    y_tr: np.ndarray,
    dates_tr: np.ndarray,
    X_seq_eval_list: Sequence[np.ndarray],
    X_stat_eval_list: Sequence[np.ndarray],
    n_wells_oh: int,
    seed: int,
    max_epochs: int,
    device: torch.device,
    batch_size: int = 64,
    val_frac: float = 0.15,
    patience: int = 8,
    wc_residual_bound: Optional[float] = None,
) -> List[np.ndarray]:
    """Train a single-target quantile GRU/TCN strictly on training split and predict on eval arrays."""
    is_conv = model_cls is SingleTargetQuantileTCN
    seed_everything(int(seed), deterministic=not is_conv)

    n_all = len(X_seq_tr)
    d_arr = pd.to_datetime(dates_tr).to_numpy()
    uniq_d = np.sort(np.unique(d_arr))
    if len(uniq_d) >= 6:
        cut_idx = max(1, min(len(uniq_d) - 1, int(len(uniq_d) * (1.0 - float(val_frac)))))
        tr_m = d_arr < uniq_d[cut_idx]
        va_m = d_arr >= uniq_d[cut_idx]
    else:
        split_i = max(1, int(n_all * (1.0 - float(val_frac))))
        tr_m = np.zeros(n_all, dtype=bool)
        tr_m[:split_i] = True
        va_m = ~tr_m
    if not np.any(tr_m) or not np.any(va_m):
        tr_m = np.ones(n_all, dtype=bool)
        va_m = np.ones(n_all, dtype=bool)

    seq_tr_raw = np.asarray(X_seq_tr[tr_m], dtype=np.float64)
    seq_mu = np.mean(seq_tr_raw, axis=(0, 1), keepdims=True)
    seq_sd = np.maximum(np.std(seq_tr_raw, axis=(0, 1), keepdims=True), 1e-6)

    st_tr_np = np.asarray(X_stat_tr[tr_m], dtype=np.float64).copy()
    st_va_np = np.asarray(X_stat_tr[va_m], dtype=np.float64).copy()
    c_mu = np.mean(st_tr_np[:, n_wells_oh:], axis=0, keepdims=True) if st_tr_np.shape[1] > n_wells_oh else None
    c_sd = (
        np.maximum(np.std(st_tr_np[:, n_wells_oh:], axis=0, keepdims=True), 1e-6)
        if st_tr_np.shape[1] > n_wells_oh
        else None
    )
    if c_mu is not None and c_sd is not None:
        st_tr_np[:, n_wells_oh:] = (st_tr_np[:, n_wells_oh:] - c_mu) / c_sd
        st_va_np[:, n_wells_oh:] = (st_va_np[:, n_wells_oh:] - c_mu) / c_sd

    xs_tr = torch.tensor(((seq_tr_raw - seq_mu) / seq_sd).astype(np.float32), device=device)
    st_tr = torch.tensor(st_tr_np.astype(np.float32), device=device)
    yt_tr = torch.tensor(np.asarray(y_tr[tr_m], dtype=np.float32).reshape(-1), device=device)

    xs_va = torch.tensor(
        ((np.asarray(X_seq_tr[va_m], dtype=np.float64) - seq_mu) / seq_sd).astype(np.float32),
        device=device,
    )
    st_va = torch.tensor(st_va_np.astype(np.float32), device=device)
    yt_va = torch.tensor(np.asarray(y_tr[va_m], dtype=np.float32).reshape(-1), device=device)

    kwargs: Dict[str, Any] = {
        "n_seq_feats": xs_tr.shape[-1],
        "n_static_feats": st_tr.shape[-1],
        "hidden": 24,
        "n_q": 3,
        "monotonic_quantiles": True,
    }
    if wc_residual_bound is not None:
        kwargs["wc_residual_bound"] = float(wc_residual_bound)
    if is_conv:
        kwargs["dilations"] = (1, 2)
    else:
        kwargs["num_layers"] = 1

    model = model_cls(**kwargs).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=3, factor=0.5)
    qs = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float32, device=device)

    n_tr = int(xs_tr.shape[0])
    bs = max(2, int(batch_size))
    gen = torch.Generator(device=device).manual_seed(int(seed))
    best_val = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    bad_epochs = 0

    try:
        for _ in range(max(int(max_epochs), 1)):
            model.train()
            perm = torch.randperm(n_tr, generator=gen, device=device)
            for start in range(0, n_tr, bs):
                idx = perm[start : start + bs]
                if is_conv and idx.numel() == 1 and start > 0:
                    continue
                opt.zero_grad(set_to_none=True)
                pred = model(xs_tr[idx], st_tr[idx])
                loss = pinball_loss(pred, yt_tr[idx], qs).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            model.eval()
            with torch.no_grad():
                vpred = model(xs_va, st_va)
                vloss = float(pinball_loss(vpred, yt_va, qs).mean().item())
            sched.step(vloss)
            if vloss < best_val - 1e-7:
                best_val = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= int(patience):
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        outputs: List[np.ndarray] = []
        with torch.no_grad():
            for x_ev, s_ev in zip(X_seq_eval_list, X_stat_eval_list):
                xs_ev = torch.tensor(
                    ((np.asarray(x_ev, dtype=np.float64) - seq_mu) / seq_sd).astype(np.float32),
                    device=device,
                )
                s_np = np.asarray(s_ev, dtype=np.float64).copy()
                if c_mu is not None and c_sd is not None:
                    s_np[:, n_wells_oh:] = (s_np[:, n_wells_oh:] - c_mu) / c_sd
                st_ev = torch.tensor(s_np.astype(np.float32), device=device)
                outputs.append(model(xs_ev, st_ev).cpu().numpy())
    finally:
        if is_conv and torch.cuda.is_available():
            torch.backends.cudnn.deterministic = True
    return outputs


def _multiday_portfolio_mc_df(
    cal_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    step_days: float,
    n_sims: int,
    seed: int,
    shrinkage: float = 0.15,
    sm3_to_bbl: float = SM3_TO_BBL,
) -> pd.DataFrame:
    """Correlated AR(1) + cross-well Portfolio MC cumulative oil table with exact ``dt_days`` weighting."""
    oof_max = pd.to_datetime(oof_df["target_date"]).max()
    blind_min = pd.to_datetime(cal_df["target_date"]).min()
    if oof_max >= blind_min:
        raise ValueError(
            f"Multi-day MC leakage detected: oof max target_date ({oof_max}) >= blind min ({blind_min})."
        )

    wells = sorted(cal_df["well"].astype(str).unique().tolist())
    n_w = len(wells)
    rng = np.random.default_rng(int(seed))

    oof_c = oof_df.copy()
    mid_l = np.log(np.maximum(oof_c["oil_P50_mid"].to_numpy(dtype=np.float64), 1.0))
    lo_l = np.log(np.maximum(oof_c["oil_P90_low"].to_numpy(dtype=np.float64), 1.0))
    hi_l = np.log(np.maximum(oof_c["oil_P10_high"].to_numpy(dtype=np.float64), 1.0))
    y_l = np.log(np.maximum(oof_c["oil_actual"].to_numpy(dtype=np.float64), 1.0))
    s_lo = np.maximum((mid_l - lo_l) / Z_90, 0.02)
    s_hi = np.maximum((hi_l - mid_l) / Z_90, 0.02)
    diff = y_l - mid_l
    oof_c["_z"] = np.clip(np.where(diff >= 0.0, diff / s_hi, diff / s_lo), -4.0, 4.0)

    piv = (
        oof_c.pivot_table(index="target_date", columns="well", values="_z", aggfunc="mean")
        .reindex(columns=wells)
        .sort_index()
    )
    z_mat = piv.to_numpy(dtype=np.float64)

    phi_vec = np.full(n_w, 0.50, dtype=np.float64)
    raw_phis: List[Optional[float]] = []
    n_pairs: List[int] = []
    for wi in range(n_w):
        col = z_mat[:, wi]
        ok = np.isfinite(col[:-1]) & np.isfinite(col[1:])
        n_ok = int(ok.sum())
        n_pairs.append(n_ok)
        if n_ok >= 5:
            x0, x1 = col[:-1][ok], col[1:][ok]
            if float(np.std(x0)) > 1e-6 and float(np.std(x1)) > 1e-6:
                r = float(np.corrcoef(x0, x1)[0, 1])
                raw_phis.append(float(np.clip(r, 0.0, 0.95)) if np.isfinite(r) else None)
            else:
                raw_phis.append(None)
        else:
            raw_phis.append(None)
    valid_phis = [p for p in raw_phis if p is not None]
    pooled_phi = float(np.mean(valid_phis)) if valid_phis else 0.50
    for wi in range(n_w):
        p_raw = raw_phis[wi]
        if p_raw is None:
            phi_vec[wi] = pooled_phi
        else:
            wt = n_pairs[wi] / (n_pairs[wi] + 15.0)
            phi_vec[wi] = float(np.clip(wt * p_raw + (1.0 - wt) * pooled_phi, 0.0, 0.95))

    corr_raw = np.eye(n_w, dtype=np.float64)
    for i in range(n_w):
        for j in range(i + 1, n_w):
            ok = np.isfinite(z_mat[:, i]) & np.isfinite(z_mat[:, j])
            if int(ok.sum()) >= 6:
                xi, xj = z_mat[ok, i], z_mat[ok, j]
                if float(np.std(xi)) > 1e-6 and float(np.std(xj)) > 1e-6:
                    r = float(np.corrcoef(xi, xj)[0, 1])
                    if np.isfinite(r):
                        corr_raw[i, j] = corr_raw[j, i] = float(np.clip(r, -0.95, 0.95))
    corr_psd = _project_psd_corr((1.0 - shrinkage) * corr_raw + shrinkage * np.eye(n_w, dtype=np.float64))
    sigma_eta = _project_psd_cov(corr_psd * (1.0 - np.outer(phi_vec, phi_vec)), eps=1e-5)
    chol_init = np.linalg.cholesky(corr_psd)
    chol_innov = np.linalg.cholesky(sigma_eta)

    blind_dates_u = np.sort(pd.to_datetime(cal_df["target_date"]).unique())
    t_len = len(blind_dates_u)
    date_to_ti = {pd.Timestamp(d): i for i, d in enumerate(blind_dates_u)}

    z_sim = np.empty((int(n_sims), t_len, n_w), dtype=np.float64)
    cur = rng.standard_normal((int(n_sims), n_w)) @ chol_init.T
    z_sim[:, 0, :] = cur
    for t in range(1, t_len):
        eps = rng.standard_normal((int(n_sims), n_w)) @ chol_innov.T
        cur = cur * phi_vec + eps
        z_sim[:, t, :] = cur
    z_sim = np.clip(z_sim, -4.0, 4.0)

    field_totals = np.zeros(int(n_sims), dtype=np.float64)
    tot_act = 0.0
    tot_p50_sum = 0.0
    tot_nlo = 0.0
    tot_nhi = 0.0
    rows: List[Dict[str, Any]] = []
    for wi, w in enumerate(wells):
        gw = cal_df.loc[cal_df["well"].astype(str) == w].sort_values("target_date")
        ti = np.array([date_to_ti[pd.Timestamp(d)] for d in gw["target_date"]], dtype=np.int64)
        dt_a = (
            gw["dt_days"].to_numpy(dtype=np.float64)
            if "dt_days" in gw.columns
            else np.full(len(gw), float(step_days), dtype=np.float64)
        )
        act = gw["oil_actual"].to_numpy(dtype=np.float64)
        p50 = np.maximum(gw["oil_P50_mid"].to_numpy(dtype=np.float64), 0.0)
        p90 = np.maximum(gw["oil_P90_cal"].to_numpy(dtype=np.float64), 0.0)
        p10 = np.maximum(gw["oil_P10_cal"].to_numpy(dtype=np.float64), p50)

        act_k = float(np.sum(act * dt_a)) / 1000.0
        p50_sum_k = float(np.sum(p50 * dt_a)) / 1000.0
        nlo_k = float(np.sum(p90 * dt_a)) / 1000.0
        nhi_k = float(np.sum(p10 * dt_a)) / 1000.0
        n_wid = nhi_k - nlo_k

        pos_p50 = p50[np.isfinite(p50) & (p50 > 0.0)]
        floor = min(1.0, max(1e-3, 0.1 * float(np.median(pos_p50)))) if pos_p50.size > 0 else 1.0
        mid_log = np.log(np.maximum(p50, floor))
        sig_lo = np.maximum((mid_log - np.log(np.maximum(p90, floor))) / Z_90, 0.02)
        sig_hi = np.maximum((np.log(np.maximum(p10, floor)) - mid_log) / Z_90, 0.02)
        sl_1d, sh_1d = _cap_mc_log_scales(sig_lo, sig_hi)
        shift = _clipped_split_lognormal_log_shift(sl_1d, sh_1d)[None, :]

        zw = z_sim[:, ti, wi]
        sigma = np.where(zw >= 0.0, sh_1d[None, :], sl_1d[None, :])
        log_y = np.clip(
            mid_log[None, :] - shift + sigma * zw,
            mid_log[None, :] + MC_LOG_CLIP_LO,
            mid_log[None, :] + MC_LOG_CLIP_HI,
        )
        rate_sim = np.where(p50[None, :] > 0.0, np.exp(log_y), 0.0)
        w_draws = np.sum(rate_sim * dt_a[None, :], axis=1) / 1000.0
        field_totals += w_draws

        p90_mc = float(np.quantile(w_draws, 0.10))
        p50_mc = float(np.quantile(w_draws, 0.50))
        p10_mc = float(np.quantile(w_draws, 0.90))
        mc_wid = p10_mc - p90_mc

        tot_act += act_k
        tot_p50_sum += p50_sum_k
        tot_nlo += nlo_k
        tot_nhi += nhi_k
        rows.append(
            {
                "Well": w,
                "Regime": str(gw["regime"].iloc[0]),
                "Test Days": int(np.sum(dt_a)),
                "Actual (kSm3)": act_k,
                "Actual (kbbl)": act_k * sm3_to_bbl,
                "P50_daily_sum (kSm3)": p50_sum_k,
                "Sum_P90_cqr (kSm3)": nlo_k,
                "Sum_P10_cqr (kSm3)": nhi_k,
                "Naive_Width (kSm3)": n_wid,
                "P90_mc (kSm3)": p90_mc,
                "P50_mc (kSm3)": p50_mc,
                "P10_mc (kSm3)": p10_mc,
                "P90_mc (kbbl)": p90_mc * sm3_to_bbl,
                "P50_mc (kbbl)": p50_mc * sm3_to_bbl,
                "P10_mc (kbbl)": p10_mc * sm3_to_bbl,
                "MC_Width (kSm3)": mc_wid,
                "Width_Reduction (%)": (1.0 - mc_wid / max(n_wid, 1e-9)) * 100.0,
                "Actual_In_MC_Band": bool(p90_mc <= act_k <= p10_mc),
                "P50_Drift (%)": (p50_mc - p50_sum_k) / max(p50_sum_k, 1e-9) * 100.0,
                "Method": "gaussian_ar1",
                "Phi_AR1": float(phi_vec[wi]),
                "Gamma_Bias": 0.0,
            }
        )

    tot_n_wid = tot_nhi - tot_nlo
    tot_p90_mc = float(np.quantile(field_totals, 0.10))
    tot_p50_mc = float(np.quantile(field_totals, 0.50))
    tot_p10_mc = float(np.quantile(field_totals, 0.90))
    tot_mc_wid = tot_p10_mc - tot_p90_mc
    rows.append(
        {
            "Well": f"FIELD TOTAL ({n_w} wells)",
            "Regime": "All",
            "Test Days": int(np.sum(cal_df["dt_days"].to_numpy(dtype=np.float64))),
            "Actual (kSm3)": tot_act,
            "Actual (kbbl)": tot_act * sm3_to_bbl,
            "P50_daily_sum (kSm3)": tot_p50_sum,
            "Sum_P90_cqr (kSm3)": tot_nlo,
            "Sum_P10_cqr (kSm3)": tot_nhi,
            "Naive_Width (kSm3)": tot_n_wid,
            "P90_mc (kSm3)": tot_p90_mc,
            "P50_mc (kSm3)": tot_p50_mc,
            "P10_mc (kSm3)": tot_p10_mc,
            "P90_mc (kbbl)": tot_p90_mc * sm3_to_bbl,
            "P50_mc (kbbl)": tot_p50_mc * sm3_to_bbl,
            "P10_mc (kbbl)": tot_p10_mc * sm3_to_bbl,
            "MC_Width (kSm3)": tot_mc_wid,
            "Width_Reduction (%)": (1.0 - tot_mc_wid / max(tot_n_wid, 1e-9)) * 100.0,
            "Actual_In_MC_Band": bool(tot_p90_mc <= tot_act <= tot_p10_mc),
            "P50_Drift (%)": (tot_p50_mc - tot_p50_sum) / max(tot_p50_sum, 1e-9) * 100.0,
            "Method": "gaussian_ar1",
            "Phi_AR1": float(np.mean(phi_vec)),
            "Gamma_Bias": 0.0,
        }
    )
    return pd.DataFrame(rows)


def _run_multiday_forecast(
    dataset: FieldDataset,
    cfg: FieldForecastConfig,
    val_start: str,
    cutoff_date: str,
    device: torch.device,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, str, Dict[str, Any]]:
    cutoff_ts = pd.Timestamp(cutoff_date)
    val_start_ts = pd.Timestamp(val_start)

    step_days = float(dataset.step_days)
    horizon_steps = max(1, int(round(cfg.horizon_days / max(step_days, 1e-6))))
    eff_horizon_days = int(round(horizon_steps * step_days))
    lookback_steps = max(2, min(int(cfg.seq_len), 12))
    wells = list(dataset.producers)
    feat_cols = list(_MULTIDAY_TAB_COLS)

    panel_df = _build_multiday_features(
        dataset.obs_panel_df,
        dataset.inj_panel_df,
        horizon_steps=horizon_steps,
        lookback_steps=lookback_steps,
        wells=wells,
    )
    td = pd.to_datetime(panel_df["target_date"])
    tr_mask = (td < val_start_ts).to_numpy()
    va_mask = ((td >= val_start_ts) & (td < cutoff_ts)).to_numpy()
    te_mask = (td >= cutoff_ts).to_numpy()
    tr_gbr_mask = tr_mask | va_mask

    if not tr_mask.any() or not va_mask.any() or not te_mask.any():
        raise ValueError(
            f"Empty multi-day split after windowing (train={int(tr_mask.sum())}, "
            f"val={int(va_mask.sum())}, test={int(te_mask.sum())}). "
            f"Adjust val_start={val_start}, cutoff_date={cutoff_date}, or horizon_days={cfg.horizon_days}."
        )

    tr_df = panel_df.loc[tr_mask].reset_index(drop=True)
    va_df = panel_df.loc[va_mask].reset_index(drop=True)
    te_df = panel_df.loc[te_mask].reset_index(drop=True)
    tr_gbr_df = panel_df.loc[tr_gbr_mask].reset_index(drop=True)

    wg, wt, wb = _family_weights(cfg.model_family)
    seeds = (cfg.ensemble_seeds[0],) if cfg.smoke else tuple(cfg.ensemble_seeds)
    max_epochs = min(cfg.max_epochs, 3) if cfg.smoke else int(cfg.max_epochs)
    mc_n_sims = min(cfg.mc_n_sims, 100) if cfg.smoke else int(cfg.mc_n_sims)
    wc_bound = 0.15 if eff_horizon_days >= 90 else None

    o_base_tr = tr_df["anchor_oil"].to_numpy(dtype=np.float64)
    o_base_va = va_df["anchor_oil"].to_numpy(dtype=np.float64)
    o_base_te = te_df["anchor_oil"].to_numpy(dtype=np.float64)
    o_base_tr_g = tr_gbr_df["anchor_oil"].to_numpy(dtype=np.float64)

    w_base_tr = tr_df["anchor_wc"].to_numpy(dtype=np.float64)
    w_base_va = va_df["anchor_wc"].to_numpy(dtype=np.float64)
    w_base_te = te_df["anchor_wc"].to_numpy(dtype=np.float64)
    w_base_tr_g = tr_gbr_df["anchor_wc"].to_numpy(dtype=np.float64)

    y_do_tr = tr_df["oil_actual"].to_numpy(dtype=np.float64) - o_base_tr
    y_dw_tr = tr_df["wc_actual"].to_numpy(dtype=np.float64) - w_base_tr
    y_do_tr_g = tr_gbr_df["oil_actual"].to_numpy(dtype=np.float64) - o_base_tr_g
    y_dw_tr_g = tr_gbr_df["wc_actual"].to_numpy(dtype=np.float64) - w_base_tr_g

    va_o_parts: List[np.ndarray] = []
    va_w_parts: List[np.ndarray] = []
    te_o_parts: List[np.ndarray] = []
    te_w_parts: List[np.ndarray] = []
    part_weights: List[float] = []

    if wb > 0.0:
        gbr_max_iter = 40 if cfg.smoke else 100

        def _fit_pred_gbr(df_fit: pd.DataFrame, do_fit: np.ndarray, dw_fit: np.ndarray, df_ev: pd.DataFrame, ob_ev: np.ndarray, wb_ev: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            X_fit = df_fit[feat_cols].to_numpy(dtype=np.float64).copy()
            X_ev = df_ev[feat_cols].to_numpy(dtype=np.float64).copy()
            mu = np.mean(X_fit[:, 1:], axis=0, keepdims=True)
            sd = np.maximum(np.std(X_fit[:, 1:], axis=0, keepdims=True), 1e-6)
            X_fit[:, 1:] = (X_fit[:, 1:] - mu) / sd
            X_ev[:, 1:] = (X_ev[:, 1:] - mu) / sd
            min_leaf = max(5, min(20, len(df_fit) // 10))
            oq = np.zeros((len(df_ev), 3), dtype=np.float64)
            wq = np.zeros((len(df_ev), 3), dtype=np.float64)
            for qi, q_lvl in enumerate((0.10, 0.50, 0.90)):
                mo = HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=q_lvl,
                    max_iter=gbr_max_iter,
                    max_depth=4,
                    min_samples_leaf=min_leaf,
                    categorical_features=[0],
                    random_state=int(seeds[0]) + qi,
                )
                mo.fit(X_fit, do_fit)
                oq[:, qi] = np.maximum(ob_ev + mo.predict(X_ev), 0.0)

                mw = HistGradientBoostingRegressor(
                    loss="quantile",
                    quantile=q_lvl,
                    max_iter=gbr_max_iter,
                    max_depth=4,
                    min_samples_leaf=min_leaf,
                    categorical_features=[0],
                    random_state=int(seeds[0]) + 10 + qi,
                )
                mw.fit(X_fit, dw_fit)
                dw = mw.predict(X_ev)
                if wc_bound is not None:
                    dw = np.clip(dw, -wc_bound, wc_bound)
                wq[:, qi] = np.clip(wb_ev + dw, 0.0, 1.0)
            return np.sort(oq, axis=-1), np.sort(wq, axis=-1)

        vo, vw = _fit_pred_gbr(tr_df, y_do_tr, y_dw_tr, va_df, o_base_va, w_base_va)
        to, tw = _fit_pred_gbr(tr_gbr_df, y_do_tr_g, y_dw_tr_g, te_df, o_base_te, w_base_te)
        va_o_parts.append(vo)
        va_w_parts.append(vw)
        te_o_parts.append(to)
        te_w_parts.append(tw)
        part_weights.append(wb)

    if wg > 0.0 or wt > 0.0:
        x_seq_tr, x_stat_tr = _build_multiday_sequences(dataset.obs_panel_df, dataset.inj_panel_df, tr_df, seq_len=lookback_steps, wells=wells)
        x_seq_va, x_stat_va = _build_multiday_sequences(dataset.obs_panel_df, dataset.inj_panel_df, va_df, seq_len=lookback_steps, wells=wells)
        x_seq_te, x_stat_te = _build_multiday_sequences(dataset.obs_panel_df, dataset.inj_panel_df, te_df, seq_len=lookback_steps, wells=wells)
        o_scale = max(float(np.std(y_do_tr)), 1.0)
        y_do_tr_s = y_do_tr / o_scale
        dates_tr = tr_df["target_date"].to_numpy()
        n_w_oh = len(wells)

        for fam_w, model_cls in ((wg, SingleTargetQuantileGRU), (wt, SingleTargetQuantileTCN)):
            if fam_w <= 0.0:
                continue
            vo_list, vw_list, to_list, tw_list = [], [], [], []
            for sd in seeds:
                po_va, po_te = _train_predict_multiday_torch(
                    model_cls,
                    x_seq_tr,
                    x_stat_tr,
                    y_do_tr_s,
                    dates_tr,
                    [x_seq_va, x_seq_te],
                    [x_stat_va, x_stat_te],
                    n_wells_oh=n_w_oh,
                    seed=int(sd),
                    max_epochs=max_epochs,
                    device=device,
                    wc_residual_bound=None,
                )
                pw_va, pw_te = _train_predict_multiday_torch(
                    model_cls,
                    x_seq_tr,
                    x_stat_tr,
                    y_dw_tr,
                    dates_tr,
                    [x_seq_va, x_seq_te],
                    [x_stat_va, x_stat_te],
                    n_wells_oh=n_w_oh,
                    seed=int(sd) + 1000,
                    max_epochs=max_epochs,
                    device=device,
                    wc_residual_bound=wc_bound,
                )
                vo_list.append(np.sort(np.maximum(o_base_va[:, None] + po_va * o_scale, 0.0), axis=-1))
                to_list.append(np.sort(np.maximum(o_base_te[:, None] + po_te * o_scale, 0.0), axis=-1))
                vw_list.append(np.sort(np.clip(w_base_va[:, None] + pw_va, 0.0, 1.0), axis=-1))
                tw_list.append(np.sort(np.clip(w_base_te[:, None] + pw_te, 0.0, 1.0), axis=-1))
            va_o_parts.append(np.mean(vo_list, axis=0))
            va_w_parts.append(np.mean(vw_list, axis=0))
            te_o_parts.append(np.mean(to_list, axis=0))
            te_w_parts.append(np.mean(tw_list, axis=0))
            part_weights.append(fam_w)

    w_norm = np.asarray(part_weights, dtype=np.float64)
    w_norm = w_norm / np.sum(w_norm)
    va_oil_q = np.sort(sum(wi * a for wi, a in zip(w_norm, va_o_parts)), axis=-1)
    va_wc_q = np.sort(sum(wi * a for wi, a in zip(w_norm, va_w_parts)), axis=-1)
    te_oil_q = np.sort(sum(wi * a for wi, a in zip(w_norm, te_o_parts)), axis=-1)
    te_wc_q = np.sort(sum(wi * a for wi, a in zip(w_norm, te_w_parts)), axis=-1)

    def _assemble_df(df_sub: pd.DataFrame, oq: np.ndarray, wq: np.ndarray) -> pd.DataFrame:
        out = df_sub[
            ["well", "target_date", "lag_date", "dt_days", "oil_actual", "wc_actual", "anchor_oil", "anchor_wc"]
        ].copy()
        out.insert(1, "regime", "Continuous")
        out["oil_P90_low"], out["oil_P50_mid"], out["oil_P10_high"] = oq[:, 0], oq[:, 1], oq[:, 2]
        out["wc_P90_low"], out["wc_P50_mid"], out["wc_P10_high"] = wq[:, 0], wq[:, 1], wq[:, 2]
        return _enforce_calibrated_non_crossing(out)

    val_oof_df = _assemble_df(va_df, va_oil_q, va_wc_q)
    pred_te_df = _assemble_df(te_df, te_oil_q, te_wc_q)

    cal_df = apply_causal_cqr_aci(
        pred_te_df,
        horizon_days=eff_horizon_days,
        alpha=cfg.alpha,
        aci_gamma=cfg.aci_gamma,
        warmup_df=val_oof_df,
    )
    cal_df = _enforce_calibrated_non_crossing(cal_df)

    scoreboard_df = build_test_scoreboard(cal_df)
    cal_scoreboard_df = build_calibration_scoreboard(cal_df)
    portfolio_mc_df = _multiday_portfolio_mc_df(
        cal_df,
        val_oof_df,
        step_days=step_days,
        n_sims=mc_n_sims,
        seed=cfg.mc_seed,
    )

    has_pre_inj_md = False
    if not dataset.inj_panel_df.empty:
        inj_pre_md = dataset.inj_panel_df.loc[
            pd.to_datetime(dataset.inj_panel_df["date"]) < cutoff_ts,
            "winj_rate_sm3d",
        ]
        if len(inj_pre_md) > 0 and float(inj_pre_md.to_numpy(dtype=np.float64).sum()) > 0.0:
            has_pre_inj_md = True
    feature_set = "multiday_causal_inj" if has_pre_inj_md else "multiday_causal_rates"
    extra_meta = {
        "n_train": int(tr_mask.sum()),
        "n_val": int(va_mask.sum()),
        "n_test": int(te_mask.sum()),
        "horizon_steps": int(horizon_steps),
        "eff_horizon_days": int(eff_horizon_days),
        "lookback_steps": int(lookback_steps),
    }
    return (
        cal_df,
        scoreboard_df,
        cal_scoreboard_df,
        portfolio_mc_df,
        pd.DataFrame(),
        pd.DataFrame(),
        feature_set,
        extra_meta,
    )


# ---------------------------------------------------------------------------
# Public Entrypoint: run_field_forecast
# ---------------------------------------------------------------------------


def run_field_forecast(
    dataset: FieldDataset,
    config: Optional[FieldForecastConfig] = None,
    output_dir: Optional[Path | str] = None,
) -> FieldForecastResult:
    """Run zero-leakage forecasting, causal CQR+ACI calibration, and Portfolio MC on a ``FieldDataset``."""
    cfg = config if config is not None else FieldForecastConfig()
    device = resolve_device(cfg.device)

    val_start, cutoff_date = _resolve_splits(
        dataset.prod_df["DATEPRD"],
        cutoff_date=cfg.cutoff_date,
        val_start=cfg.val_start,
    )

    if dataset.cadence == "daily":
        (
            cal_df,
            scoreboard_df,
            cal_scoreboard_df,
            portfolio_mc_df,
            crmp_params_df,
            koval_params_df,
            feature_set,
            extra_meta,
        ) = _run_daily_forecast(dataset, cfg, val_start, cutoff_date, device)
    else:
        (
            cal_df,
            scoreboard_df,
            cal_scoreboard_df,
            portfolio_mc_df,
            crmp_params_df,
            koval_params_df,
            feature_set,
            extra_meta,
        ) = _run_multiday_forecast(dataset, cfg, val_start, cutoff_date, device)

    out_path: Optional[Path] = Path(output_dir) if output_dir is not None else None
    metadata: Dict[str, Any] = {
        "cadence": dataset.cadence,
        "step_days": float(dataset.step_days),
        "val_start": val_start,
        "cutoff_date": cutoff_date,
        "horizon_days": int(cfg.horizon_days),
        "feature_set": feature_set,
        "model_family": cfg.model_family,
        "smoke": bool(cfg.smoke),
        "device": str(device),
        "producers": list(dataset.producers),
        "injectors": list(dataset.injectors),
        "has_injectors": bool(dataset.has_injectors),
        "has_bhp": bool(dataset.has_bhp),
        "has_surface_sensors": bool(dataset.has_surface_sensors),
        "has_uptime": bool(dataset.has_uptime),
        **extra_meta,
    }

    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)
        atomic_save_csv(cal_df, out_path / "calibrated_predictions.csv")
        atomic_save_csv(scoreboard_df, out_path / "test_scoreboard.csv")
        atomic_save_csv(cal_scoreboard_df, out_path / "calibration_scoreboard.csv")
        atomic_save_csv(portfolio_mc_df, out_path / "portfolio_mc.csv")
        atomic_write_json(metadata, out_path / "run_metadata.json")
        if not crmp_params_df.empty:
            atomic_save_csv(crmp_params_df, out_path / "crmp_parameters.csv")
        if not koval_params_df.empty:
            atomic_save_csv(koval_params_df, out_path / "koval_parameters.csv")

    return FieldForecastResult(
        cadence=dataset.cadence,
        step_days=float(dataset.step_days),
        cutoff_date=cutoff_date,
        val_start=val_start,
        horizon_days=int(cfg.horizon_days),
        feature_set=feature_set,
        predictions_df=cal_df,
        scoreboard_df=scoreboard_df,
        calibration_scoreboard_df=cal_scoreboard_df,
        portfolio_mc_df=portfolio_mc_df,
        crmp_params_df=crmp_params_df,
        koval_params_df=koval_params_df,
        metadata=metadata,
        output_dir=out_path,
    )
