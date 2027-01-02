"""Generic waterflood CSV schema resolution, validation, and ingestion."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from volve.physics import build_per_injector_daily

# ---------------------------------------------------------------------------
# Case-insensitive column alias registries
# ---------------------------------------------------------------------------

_ALIASES: dict[str, tuple[str, ...]] = {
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

_VOLUME_ALIASES = frozenset(
    {
        "oil_vol",
        "bore_oil_vol",
        "water_vol",
        "bore_wat_vol",
        "water_inj_vol",
        "bore_wi_vol",
        "wi_vol",
    }
)

_PROD_ROLES = frozenset({"production", "producer", "prod", "oil", "p"})
_INJ_ROLES = frozenset({"injection", "injector", "inj", "water_injection", "wi", "i"})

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

    date_col: str | None = None
    well_col: str | None = None
    oil_col: str | None = None
    water_col: str | None = None
    water_cut_col: str | None = None
    role_col: str | None = None
    water_inj_col: str | None = None
    on_stream_hrs_col: str | None = None
    bhp_col: str | None = None
    whp_col: str | None = None
    wht_col: str | None = None
    choke_col: str | None = None
    dp_choke_col: str | None = None
    excluded_producers: tuple[str, ...] = ()
    anomaly_rows: tuple[tuple[str, str], ...] = ()
    min_on_stream_hrs: float = 6.0
    input_basis: str = "auto"  # "auto" | "rate" | "volume"

    def __post_init__(self) -> None:
        if self.input_basis not in {"auto", "rate", "volume"}:
            raise ValueError(f"Invalid input_basis={self.input_basis!r}. Expected 'auto', 'rate', or 'volume'.")
        if self.min_on_stream_hrs < 0.0:
            raise ValueError(f"min_on_stream_hrs must be non-negative, got {self.min_on_stream_hrs!r}.")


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
    producers: tuple[str, ...]
    injectors: tuple[str, ...]
    has_injectors: bool
    has_bhp: bool
    has_surface_sensors: bool
    has_uptime: bool
    schema: FieldSchema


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
    explicit: str | None = None,
    required: bool = False,
    table_label: str = "CSV",
) -> str | None:
    """Resolve column name via explicit override or safe case-insensitive aliases."""
    cols = list(df.columns)
    lower_map: dict[str, str] = {}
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
            f"Explicit column {explicit!r} for '{canonical}' not found in {table_label}. Available columns: {cols}."
        )

    for alias in _ALIASES.get(canonical, (canonical,)):
        if alias in lower_map:
            return lower_map[alias]

    if required:
        aliases_str = ", ".join(_ALIASES.get(canonical, (canonical,)))
        raise ValueError(
            f"Required column '{canonical}' (aliases: {aliases_str}) "
            f"not found in {table_label}. Available columns: {cols}."
        )
    return None


def _check_non_negative(series: pd.Series, label: str) -> None:
    vals = series.to_numpy(dtype=np.float64)
    if bool(np.isinf(vals).any()):
        raise ValueError(f"Non-finite (Inf) value(s) detected in '{label}' (count={int(np.isinf(vals).sum())}).")
    neg = np.isfinite(vals) & (vals < 0.0)
    if bool(neg.any()):
        min_val = float(np.nanmin(vals))
        raise ValueError(f"Negative value(s) detected in '{label}' (count={int(neg.sum())}, min={min_val:.4g}).")


def _check_no_duplicates(wells: pd.Series, dates: pd.Series, label: str) -> None:
    tmp = pd.DataFrame({"well": wells.astype(str).str.strip(), "date": dates})
    dup_mask = tmp.duplicated(["well", "date"], keep=False)
    if bool(dup_mask.any()):
        sample = tmp.loc[dup_mask].head(3).to_dict(orient="records")
        raise ValueError(f"Duplicate (well, date) row(s) detected in {label} (count={int(dup_mask.sum())}): {sample}.")


def _infer_cadence(
    wells: pd.Series,
    dates: pd.Series,
    cutoff_date: str | pd.Timestamp | None = None,
) -> tuple[Literal["daily", "multi_day"], float]:
    """Infer sampling cadence from median positive per-well date step in days.

    When ``cutoff_date`` is provided, restricts inference strictly to pre-cutoff rows
    (``dates < cutoff_date``), falling back to full dates only if fewer than 2 pre-cutoff
    dates exist per well.
    """

    def _collect_diffs(w_s: pd.Series, d_s: pd.Series) -> list[np.ndarray]:
        tmp = pd.DataFrame({"well": w_s.astype(str).str.strip(), "date": d_s}).sort_values(["well", "date"])
        out: list[np.ndarray] = []
        for _, grp in tmp.groupby("well", sort=False):
            d = grp["date"].to_numpy()
            if len(d) >= 2:
                dt_days = np.diff(d).astype("timedelta64[s]").astype(np.float64) / 86400.0
                pos = dt_days[dt_days > 1e-6]
                if pos.size > 0:
                    out.append(pos)
        return out

    diffs: list[np.ndarray] = []
    if cutoff_date is not None:
        cutoff_ts = pd.Timestamp(cutoff_date)
        pre_mask = _as_dt64_ns(dates) < cutoff_ts
        if bool(pre_mask.any()):
            diffs = _collect_diffs(wells.loc[pre_mask], dates.loc[pre_mask])
    if not diffs:
        diffs = _collect_diffs(wells, dates)
    if not diffs:
        return "daily", 1.0
    all_pos = np.concatenate(diffs)
    step_days = float(np.median(all_pos))
    cadence: Literal["daily", "multi_day"] = "daily" if step_days <= 1.5 else "multi_day"
    return cadence, step_days


def _detect_basis(input_basis: str, col_name: str | None) -> str:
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


def _build_obs_panel_df(
    prod_df: pd.DataFrame,
    all_min_date: pd.Timestamp,
    cadence: Literal["daily", "multi_day"],
    step_days: float,
    oil_basis: str,
) -> pd.DataFrame:
    """Build canonical producer panel (`obs_panel_df`) using strictly backward interval lengths."""
    obs_panel_parts: list[pd.DataFrame] = []
    for w_name, grp in prod_df.groupby("NPD_WELL_BORE_NAME", sort=True):
        g = grp.sort_values("DATEPRD").reset_index(drop=True)
        dt_arr = _compute_backward_dt_days(g["DATEPRD"], fallback_step=step_days)
        days_arr = (g["DATEPRD"] - all_min_date).dt.total_seconds().to_numpy(dtype=np.float64) / 86400.0
        if cadence == "multi_day" and oil_basis == "volume":
            o_rate = np.maximum(g["BORE_OIL_VOL"].fillna(0.0).to_numpy(dtype=np.float64), 0.0) / np.maximum(
                dt_arr, 1e-6
            )
            w_rate = np.maximum(g["BORE_WAT_VOL"].fillna(0.0).to_numpy(dtype=np.float64), 0.0) / np.maximum(
                dt_arr, 1e-6
            )
        else:
            o_rate = np.where(
                g["is_active"].to_numpy(dtype=np.float64) == 1.0,
                np.maximum(
                    np.nan_to_num(g["oil_24h"].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0
                ),
                0.0,
            )
            w_rate = np.where(
                g["is_active"].to_numpy(dtype=np.float64) == 1.0,
                np.maximum(
                    np.nan_to_num(g["wat_24h"].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0), 0.0
                ),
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
    obs_panel_df.attrs["oil_basis"] = oil_basis
    return obs_panel_df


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


# ---------------------------------------------------------------------------
# Public Loader: load_field_csv
# ---------------------------------------------------------------------------


def load_field_csv(
    producers_csv: Path | str,
    injectors_csv: Path | str | None = None,
    schema: FieldSchema | None = None,
    cutoff_date: str | pd.Timestamp | None = None,
) -> FieldDataset:
    """Load and validate a generic waterflood field CSV dataset (daily or multi-day cadence).

    Accepts either:
      - A single unified long CSV containing both producer and injector rows
        (separated via ``role``/``flow_kind`` column or positive ``water_inj`` rows with zero oil), OR
      - Separate ``producers_csv`` and optional ``injectors_csv`` files.

    Performs zero field-specific well exclusions or anomaly masking unless explicitly
    configured via ``schema``. When partitioning a roleless unified CSV, supplying
    ``cutoff_date`` classifies wells strictly from pre-cutoff rows (``date < cutoff_date``);
    when ``cutoff_date`` is omitted, roleless classification uses causal cumulative history
    with leading zero-rate rows assigned by each well's first active event so pure injectors
    with leading shut-ins remain in ``inj_panel_df``.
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
    hrs_c = _resolve_col(
        raw_prod_in, "on_stream_hrs", cfg.on_stream_hrs_col, required=False, table_label="producers CSV"
    )
    bhp_c = _resolve_col(raw_prod_in, "bhp", cfg.bhp_col, required=False, table_label="producers CSV")
    whp_c = _resolve_col(raw_prod_in, "whp", cfg.whp_col, required=False, table_label="producers CSV")
    wht_c = _resolve_col(raw_prod_in, "wht", cfg.wht_col, required=False, table_label="producers CSV")
    chk_c = _resolve_col(raw_prod_in, "choke", cfg.choke_col, required=False, table_label="producers CSV")
    dp_chk_c = _resolve_col(raw_prod_in, "dp_choke", cfg.dp_choke_col, required=False, table_label="producers CSV")
    assert date_c and well_c and oil_c

    if wat_c is None and wc_c is None:
        wat_aliases = ", ".join(_ALIASES["water"])
        wc_aliases = ", ".join(_ALIASES["water_cut"])
        raise ValueError(
            "Producers CSV must include either a water rate/volume column "
            f"(aliases: {wat_aliases}) or a water_cut column (aliases: {wc_aliases})."
        )

    # Parse dates, well names, and numeric validations upfront on the input frame.
    dates_all = _parse_dates_strict(raw_prod_in[date_c], f"producers.{date_c}")
    wells_all = raw_prod_in[well_c].astype(str).str.strip()
    oil_all = pd.to_numeric(raw_prod_in[oil_c], errors="coerce")
    _check_non_negative(oil_all, f"producers.{oil_c}")

    wat_all: pd.Series | None = None
    if wat_c is not None:
        wat_all = pd.to_numeric(raw_prod_in[wat_c], errors="coerce")
        _check_non_negative(wat_all, f"producers.{wat_c}")

    wc_all: pd.Series | None = None
    if wc_c is not None:
        wc_all = pd.to_numeric(raw_prod_in[wc_c], errors="coerce")
        wc_vals = wc_all.to_numpy(dtype=np.float64)
        if bool(np.isinf(wc_vals).any()):
            raise ValueError(f"Non-finite (Inf) value(s) detected in '{wc_c}' (count={int(np.isinf(wc_vals).sum())}).")
        bad_wc = np.isfinite(wc_vals) & ((wc_vals < 0.0) | (wc_vals > 1.0))
        if bool(bad_wc.any()):
            raise ValueError(
                f"Out-of-range water_cut value(s) in '{wc_c}' (expected [0, 1], "
                f"min={float(np.nanmin(wc_vals)):.4g}, max={float(np.nanmax(wc_vals)):.4g})."
            )

    wi_in_all: pd.Series | None = None
    if wi_c is not None:
        wi_in_all = pd.to_numeric(raw_prod_in[wi_c], errors="coerce")
        _check_non_negative(wi_in_all, f"producers.{wi_c}")

    # Partition unified CSV or load separate injectors CSV.
    inj_rows_df: pd.DataFrame | None = None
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
        if bool(inj_mask.any()):
            if wi_c is not None:
                inj_dates = dates_all.loc[inj_mask]
                inj_wells = wells_all.loc[inj_mask]
                _check_no_duplicates(inj_wells, inj_dates, "injectors (unified CSV)")
                inj_rows_df = (
                    pd.DataFrame(
                        {
                            "DATEPRD": inj_dates.to_numpy(),
                            "NPD_WELL_BORE_NAME": inj_wells.to_numpy(),
                            "FLOW_KIND": "injection",
                            "BORE_WI_VOL": wi_in_all.loc[inj_mask].fillna(0.0).to_numpy(dtype=np.float64),  # type: ignore[union-attr]
                            "_wi_basis": _detect_basis(cfg.input_basis, wi_c),
                        }
                    )
                    .sort_values(["NPD_WELL_BORE_NAME", "DATEPRD"])
                    .reset_index(drop=True)
                )
            else:
                warnings.warn(
                    f"Unified CSV contains {int(inj_mask.sum())} injector role row(s) in '{role_c}' "
                    "but no water_inj column was found; injector rows will be ignored.",
                    UserWarning,
                    stacklevel=2,
                )
    elif wi_in_all is not None:
        wi_clean = wi_in_all.fillna(0.0)
        oil_clean = oil_all.fillna(0.0)
        if cutoff_date is not None:
            cutoff_ts = pd.Timestamp(cutoff_date)
            pre_mask = dates_all < cutoff_ts
            pre_wi_by_well = wi_clean.loc[pre_mask].groupby(wells_all.loc[pre_mask]).max()
            pre_oil_by_well = oil_clean.loc[pre_mask].groupby(wells_all.loc[pre_mask]).max()
            well_max_wi = wells_all.map(pre_wi_by_well).fillna(0.0)
            well_max_oil = wells_all.map(pre_oil_by_well).fillna(0.0)
            pure_inj_well = (well_max_wi > 0.0) & (well_max_oil <= 0.0)
            inj_mask = (pure_inj_well & (oil_clean <= 0.0)) | ((wi_clean > 0.0) & (oil_clean <= 0.0))
        else:
            order_df = pd.DataFrame(
                {
                    "_well": wells_all,
                    "_date": dates_all,
                    "_wi": wi_clean,
                    "_oil": oil_clean,
                },
                index=raw_prod_in.index,
            ).sort_values(["_well", "_date"], kind="mergesort")
            cum_wi = order_df.groupby("_well", sort=False)["_wi"].cummax().reindex(raw_prod_in.index)
            cum_oil = order_df.groupby("_well", sort=False)["_oil"].cummax().reindex(raw_prod_in.index)
            active_rows = order_df.loc[(order_df["_wi"] > 0.0) | (order_df["_oil"] > 0.0)]
            first_active = active_rows.groupby("_well", sort=False).first()
            first_is_inj_map = (first_active["_wi"] > 0.0) & (first_active["_oil"] <= 0.0)
            first_inj_wells = frozenset(first_is_inj_map.index[first_is_inj_map].tolist())
            first_is_inj = wells_all.isin(first_inj_wells).to_numpy(dtype=bool)
            leading_zero = ((cum_wi <= 0.0) & (cum_oil <= 0.0)).to_numpy(dtype=bool)
            causal_inj = ((cum_wi > 0.0) & (cum_oil <= 0.0)).to_numpy(dtype=bool)
            inj_state = pd.Series(causal_inj | (leading_zero & first_is_inj), index=raw_prod_in.index)
            inj_mask = (inj_state & (oil_clean <= 0.0)) | ((wi_clean > 0.0) & (oil_clean <= 0.0))
        prod_mask = ~inj_mask
        if bool(inj_mask.any()):
            inj_dates = dates_all.loc[inj_mask]
            inj_wells = wells_all.loc[inj_mask]
            _check_no_duplicates(inj_wells, inj_dates, "injectors (unified CSV)")
            inj_rows_df = (
                pd.DataFrame(
                    {
                        "DATEPRD": inj_dates.to_numpy(),
                        "NPD_WELL_BORE_NAME": inj_wells.to_numpy(),
                        "FLOW_KIND": "injection",
                        "BORE_WI_VOL": wi_clean.loc[inj_mask].to_numpy(dtype=np.float64),
                        "_wi_basis": _detect_basis(cfg.input_basis, wi_c),
                    }
                )
                .sort_values(["NPD_WELL_BORE_NAME", "DATEPRD"])
                .reset_index(drop=True)
            )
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
        p_wat = (
            wat_all.loc[prod_mask].reset_index(drop=True).loc[keep_mask].reset_index(drop=True)
            if wat_all is not None
            else None
        )
        p_wc = (
            wc_all.loc[prod_mask].reset_index(drop=True).loc[keep_mask].reset_index(drop=True)
            if wc_all is not None
            else None
        )
    else:
        raw_p = raw_prod_in.loc[prod_mask].reset_index(drop=True)
        p_oil = oil_all.loc[prod_mask].reset_index(drop=True)
        p_wat = wat_all.loc[prod_mask].reset_index(drop=True) if wat_all is not None else None
        p_wc = wc_all.loc[prod_mask].reset_index(drop=True) if wc_all is not None else None

    if len(p_dates) == 0:
        raise ValueError("Producer table is empty after applying excluded_producers.")

    cadence, step_days = _infer_cadence(p_wells, p_dates, cutoff_date=cutoff_date)
    oil_basis = _detect_basis(cfg.input_basis, oil_c)

    # Default missing on-stream hours to 24h on active (oil > 0) rows and 0h otherwise.
    has_uptime = hrs_c is not None
    if hrs_c is not None:
        on_hrs = pd.to_numeric(raw_p[hrs_c], errors="coerce").fillna(0.0).clip(0.0, 24.0)
    else:
        on_hrs = pd.Series(np.where(p_oil.fillna(0.0) > 0.0, 24.0, 0.0), dtype=np.float64)

    def _opt_num(col: str | None) -> np.ndarray:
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
        extreme_wc = np.isfinite(oil_raw_arr) & (oil_raw_arr > 0.0) & np.isfinite(wc_raw_arr) & (wc_raw_arr >= 0.995)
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
    is_active_arr = ((on_hrs_arr >= cfg.min_on_stream_hrs) & np.isfinite(oil_raw_arr) & (oil_raw_arr > 0.0)).astype(
        float
    )

    if oil_basis == "volume":
        bore_oil_vol = np.where(np.isfinite(oil_raw_arr), np.maximum(oil_raw_arr, 0.0), 0.0)
        bore_wat_vol = np.where(np.isfinite(wat_raw_arr), np.maximum(wat_raw_arr, 0.0), np.nan)
        oil_24h = np.where(is_active_arr == 1.0, (bore_oil_vol / np.maximum(on_hrs_arr, 1e-6)) * 24.0, np.nan)
        wat_24h = np.where(
            (is_active_arr == 1.0) & np.isfinite(bore_wat_vol),
            (np.nan_to_num(bore_wat_vol, nan=0.0, posinf=0.0, neginf=0.0) / np.maximum(on_hrs_arr, 1e-6)) * 24.0,
            np.nan,
        )
    else:
        # Rate basis: convert active 24h rate to booked daily volume via ON_STREAM_HRS / 24.
        oil_24h = np.where(
            is_active_arr == 1.0, np.maximum(np.nan_to_num(oil_raw_arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0), np.nan
        )
        wat_24h = np.where(
            (is_active_arr == 1.0) & np.isfinite(wat_raw_arr),
            np.maximum(np.nan_to_num(wat_raw_arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0),
            np.nan,
        )
        bore_oil_vol = np.where(
            is_active_arr == 1.0,
            np.maximum(np.nan_to_num(oil_raw_arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0) * (on_hrs_arr / 24.0),
            0.0,
        )
        bore_wat_vol = np.where(
            is_active_arr == 1.0,
            np.where(
                np.isfinite(wat_raw_arr),
                np.maximum(np.nan_to_num(wat_raw_arr, nan=0.0, posinf=0.0, neginf=0.0), 0.0) * (on_hrs_arr / 24.0),
                np.nan,
            ),
            0.0,
        )

    tot_liq_24h = oil_24h + np.nan_to_num(wat_24h, nan=0.0, posinf=0.0, neginf=0.0)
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

    prod_df = (
        pd.DataFrame(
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
        )
        .sort_values(["NPD_WELL_BORE_NAME", "DATEPRD"])
        .reset_index(drop=True)
    )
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
    obs_panel_df = _build_obs_panel_df(
        prod_df,
        all_min_date=all_min_date,
        cadence=cadence,
        step_days=step_days,
        oil_basis=oil_basis,
    )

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

        inj_panel_parts: list[pd.DataFrame] = []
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
        inj_panel_df.attrs["wi_basis"] = str(inj_rows_df["_wi_basis"].iloc[0])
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
    has_surface_sensors = bool(all(prod_df[c].notna().any() for c in ("AVG_WHP_P", "AVG_WHT_P", "AVG_CHOKE_SIZE_P")))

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
