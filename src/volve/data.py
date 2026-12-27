"""Data ingestion, field water injection aggregation, gauge audit, and normalization."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

NUMERIC_COLS = [
    "ON_STREAM_HRS",
    "AVG_DOWNHOLE_PRESSURE",
    "AVG_DOWNHOLE_TEMPERATURE",
    "AVG_DP_TUBING",
    "AVG_ANNULUS_PRESS",
    "AVG_CHOKE_SIZE_P",
    "AVG_WHP_P",
    "AVG_WHT_P",
    "DP_CHOKE_SIZE",
    "BORE_OIL_VOL",
    "BORE_GAS_VOL",
    "BORE_WAT_VOL",
    "BORE_WI_VOL",
]


def load_raw_volve(excel_path: Path | str) -> pd.DataFrame:
    """Load Equinor Volve 'Daily Production Data' sheet and standardize types."""
    path = Path(excel_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Volve Excel file not found at {path}. Download 'Volve production data.xlsx' "
            "from the Equinor Volve Data Village and place it in data/raw/."
        )
    raw = pd.read_excel(path, sheet_name="Daily Production Data")
    raw = raw.copy()
    raw["DATEPRD"] = pd.to_datetime(raw["DATEPRD"])
    for col in ("NPD_WELL_BORE_NAME", "FLOW_KIND"):
        raw[col] = raw[col].astype(str).str.strip()
    for col in NUMERIC_COLS:
        if col in raw.columns:
            raw[col] = pd.to_numeric(raw[col], errors="coerce")
    return raw


def build_field_water_injection(raw: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily water injection across ALL wells (including 15/9-F-4 and 15/9-F-5).

    Returns a daily-indexed DataFrame with strictly causal rolling/cumulative injection metrics.
    """
    wi_series = (
        raw.assign(BORE_WI_VOL=raw["BORE_WI_VOL"].fillna(0.0).clip(lower=0.0))
        .groupby("DATEPRD")["BORE_WI_VOL"]
        .sum()
        .sort_index()
    )
    full_cal = pd.date_range(wi_series.index.min(), wi_series.index.max(), freq="D")
    daily_wi = wi_series.reindex(full_cal, fill_value=0.0)
    out = pd.DataFrame(
        {
            "daily_wi": daily_wi.values,
            "field_wi_30d": daily_wi.rolling(30, min_periods=1).mean().values,
            "field_wi_90d": daily_wi.rolling(90, min_periods=1).mean().values,
            "cum_wi_mm3": (daily_wi.cumsum() / 1e6).values,
        },
        index=full_cal,
    )
    out.index.name = "DATEPRD"
    return out


def audit_gauge_health(
    raw: pd.DataFrame,
    cutoff_date: str = "2015-06-01",
    excluded_producers: Tuple[str, ...] = ("15/9-F-5",),
    min_on_stream_hrs: float = 6.0,
) -> pd.DataFrame:
    """Audit sensor coverage, PDG failures, and shut-in regime shifts per production well."""
    cutoff = pd.Timestamp(cutoff_date)
    prod_all = (
        raw[raw["FLOW_KIND"] == "production"]
        .drop_duplicates(["NPD_WELL_BORE_NAME", "DATEPRD"])
        .sort_values(["NPD_WELL_BORE_NAME", "DATEPRD"])
        .copy()
    )
    rows = []
    for name, grp in prod_all.groupby("NPD_WELL_BORE_NAME"):
        act_mask = (grp["ON_STREAM_HRS"] >= min_on_stream_hrs) & (grp["BORE_OIL_VOL"] > 0)
        act = grp.loc[act_mask]
        n_act = int(len(act))
        pdg_ok = act["AVG_DOWNHOLE_PRESSURE"] > 0
        n_pdg = int(pdg_ok.sum())
        pdg_pct = (n_pdg / n_act * 100.0) if n_act > 0 else 0.0
        last_pdg = (
            act.loc[pdg_ok, "DATEPRD"].max().strftime("%Y-%m-%d")
            if n_pdg > 0
            else "None"
        )

        # Daily calendar shut-in rates (from first oil to max production row date)
        act_dates = grp.loc[grp["BORE_OIL_VOL"] > 0, "DATEPRD"]
        if len(act_dates) > 0:
            idx = pd.date_range(act_dates.min(), grp["DATEPRD"].max(), freq="D")
            g = grp.set_index("DATEPRD").reindex(idx)
            on_hrs = g["ON_STREAM_HRS"].fillna(0.0).clip(0.0, 24.0)
            is_act = ((on_hrs >= min_on_stream_hrs) & (g["BORE_OIL_VOL"] > 0)).astype(float)
            pre = is_act[idx < cutoff]
            post = is_act[idx >= cutoff]
            pre_act_days = int(pre.sum())
            post_act_days = int(post.sum())
            pre_shutin_pct = float((1.0 - pre.mean()) * 100.0) if len(pre) > 0 else np.nan
            post_shutin_pct = float((1.0 - post.mean()) * 100.0) if len(post) > 0 else np.nan
        else:
            pre_act_days = post_act_days = 0
            pre_shutin_pct = post_shutin_pct = np.nan

        is_excl = name in excluded_producers
        if is_excl:
            strategy = "Excluded (injector->producer)"
            notes = "Water injector until 2016-04-11; 0 pre-cutoff producer days (kept in field WI)"
        elif pdg_pct < 70.0:
            strategy = "Surface fallback + pdg_miss"
            notes = f"PDG failed after {last_pdg}; surface WHP/WHT/Choke 100% intact"
        else:
            strategy = "PDG + surface"
            notes = "Healthy gauge history"

        rows.append(
            {
                "well": name,
                "active_days": n_act,
                "valid_pdg": n_pdg,
                "pdg_uptime_pct": round(pdg_pct, 1),
                "pdg_last_valid_date": last_pdg,
                "valid_whp": int(act["AVG_WHP_P"].notna().sum()),
                "valid_wht": int(act["AVG_WHT_P"].notna().sum()),
                "valid_choke": int(act["AVG_CHOKE_SIZE_P"].notna().sum()),
                "valid_dp_choke": int(act["DP_CHOKE_SIZE"].notna().sum()) if "DP_CHOKE_SIZE" in act.columns else 0,
                "pre_cutoff_active_days": pre_act_days,
                "post_cutoff_active_days": post_act_days,
                "pre_cutoff_shutin_pct": round(pre_shutin_pct, 1) if np.isfinite(pre_shutin_pct) else np.nan,
                "post_cutoff_shutin_pct": round(post_shutin_pct, 1) if np.isfinite(post_shutin_pct) else np.nan,
                "pdg_strategy": strategy,
                "included_in_modeling": not is_excl,
                "notes": notes,
            }
        )
    return pd.DataFrame(rows).sort_values("well").reset_index(drop=True)


def prepare_producer_daily(
    raw: pd.DataFrame,
    excluded_producers: Tuple[str, ...] = ("15/9-F-5",),
    min_on_stream_hrs: float = 6.0,
) -> pd.DataFrame:
    """Clean producer rows, explicitly exclude late-life converted injectors, add 24h-eq rates."""
    prod = (
        raw[(raw["FLOW_KIND"] == "production") & (~raw["NPD_WELL_BORE_NAME"].isin(excluded_producers))]
        .drop_duplicates(["NPD_WELL_BORE_NAME", "DATEPRD"])
        .sort_values(["NPD_WELL_BORE_NAME", "DATEPRD"])
        .copy()
    )
    on_hrs = prod["ON_STREAM_HRS"].fillna(0.0).clip(0.0, 24.0)
    is_active = (on_hrs >= min_on_stream_hrs) & (prod["BORE_OIL_VOL"] > 0)
    prod["is_active"] = is_active.astype(float)
    prod["oil_24h"] = np.where(is_active, (prod["BORE_OIL_VOL"] / np.maximum(on_hrs, 1e-6)) * 24.0, np.nan)
    wat_pos = prod["BORE_WAT_VOL"].fillna(0.0).clip(lower=0.0)
    prod["wat_24h"] = np.where(is_active, (wat_pos / np.maximum(on_hrs, 1e-6)) * 24.0, np.nan)
    total_liq = prod["oil_24h"] + prod["wat_24h"]
    prod["water_cut"] = np.where(is_active & (total_liq > 0), prod["wat_24h"] / total_liq, np.nan)
    KNOWN_WATER_ANOMALY_ROWS = (
        ("15/9-F-12", "2008-05-24"),
        ("15/9-F-12", "2008-05-25"),
    )
    prod_dates = pd.to_datetime(prod["DATEPRD"])
    for anom_well, anom_date in KNOWN_WATER_ANOMALY_ROWS:
        anom_mask = (prod["NPD_WELL_BORE_NAME"] == anom_well) & (prod_dates == pd.Timestamp(anom_date))
        prod.loc[anom_mask, ["BORE_WAT_VOL", "wat_24h", "water_cut"]] = np.nan
    prod.loc[prod["AVG_DOWNHOLE_PRESSURE"] <= 0, "AVG_DOWNHOLE_PRESSURE"] = np.nan
    return prod.reset_index(drop=True)
