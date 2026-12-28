"""Lazy optional-dependency Eclipse/OPM summary and UNRST readers.

Intentionally contains **zero** top-level imports of ``opm``, ``resdata``, ``res2df``,
or ``resfo``, and zero internal ``volve.*`` imports so Windows/CI environments run
without OPM binaries installed.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


def _normalize_summary_index(summary_df: pd.DataFrame) -> pd.DataFrame:
    df = summary_df.copy()
    if "DATE" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
        df = df.set_index(pd.to_datetime(df["DATE"], format="mixed"))
    else:
        df.index = pd.to_datetime(df.index, format="mixed")
    df = df.sort_index()
    return df


def _get_well_series(df: pd.DataFrame, prefix: str, well: str) -> pd.Series:
    col = f"{prefix}:{well}"
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=np.float64)


def read_opm_summary_dataframe(deck_or_smspec_path: Path | str) -> Tuple[pd.DataFrame, str]:
    """Read an Eclipse/OPM ``.DATA`` / ``.SMSPEC`` case into a Pandas DataFrame via 3-tier fallback."""
    p = Path(deck_or_smspec_path).resolve()
    data_path = p if p.suffix.upper() == ".DATA" else p.with_suffix(".DATA")
    smspec_path = p if p.suffix.upper() == ".SMSPEC" else p.with_suffix(".SMSPEC")
    errors: List[str] = []

    if data_path.is_file():
        try:
            from res2df import ResdataFiles, summary as res2df_summary

            df = res2df_summary.df(ResdataFiles(str(data_path)), time_index="raw")
            return _normalize_summary_index(df), "res2df"
        except Exception as exc:
            errors.append(f"res2df: {type(exc).__name__}: {exc}")

    if smspec_path.is_file():
        try:
            from resdata.summary import Summary

            smry = Summary(str(smspec_path))
            try:
                df = smry.pandas_frame()
            except Exception:
                df = pd.DataFrame(
                    {k: smry.numpy_vector(k) for k in smry.keys()},
                    index=pd.to_datetime(smry.dates),
                )
            return _normalize_summary_index(df), "resdata"
        except Exception as exc:
            errors.append(f"resdata: {type(exc).__name__}: {exc}")

        try:
            from opm.io.ecl import ESmry

            esmry = ESmry(str(smspec_path))
            dates = esmry.dates() if callable(esmry.dates) else esmry.dates
            df = pd.DataFrame(
                {k: esmry[k] for k in esmry.keys()},
                index=pd.to_datetime(dates),
            )
            return _normalize_summary_index(df), "opm.io.ecl.ESmry"
        except Exception as exc:
            errors.append(f"opm: {type(exc).__name__}: {exc}")

    raise RuntimeError(f"Failed to read OPM summary at {p}. Errors: {errors}")


def list_unrst_report_steps(unrst_path: Path | str) -> List[Tuple[int, dt.date]]:
    """Inspect ``.UNRST`` restart snapshots and return sorted ``(report_step, date)`` pairs."""
    p = Path(unrst_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"UNRST file not found: {p}")
    errors: List[str] = []

    # Tier 1: opm.io.ecl.ERst (report_steps already lists valid saved steps; no has_report_step() in 2026.10)
    try:
        from opm.io.ecl import ERst

        rst = ERst(str(p))
        steps = [int(s) for s in rst.report_steps]
        out: List[Tuple[int, dt.date]] = []
        for s in steps:
            hdr = rst["INTEHEAD", s]
            day, mon, year = int(hdr[64]), int(hdr[65]), int(hdr[66])
            out.append((s, dt.date(year, mon, day)))
        if out:
            return sorted(out, key=lambda x: x[0])
    except Exception as exc:
        errors.append(f"opm: {type(exc).__name__}: {exc}")

    # Tier 2: resdata.resfile.ResdataFile (uses count()/iget_named_kw(), no get_report_steps() in 7.x)
    try:
        from resdata.resfile import ResdataFile

        rf = ResdataFile(str(p))
        n_ih = int(rf.count("INTEHEAD")) if hasattr(rf, "count") else 0
        if n_ih > 0:
            has_seq = hasattr(rf, "count") and int(rf.count("SEQNUM")) == n_ih
            rep_list = list(rf.report_steps) if hasattr(rf, "report_steps") else []
            out_rd: List[Tuple[int, dt.date]] = []
            for k in range(n_ih):
                hdr = rf.iget_named_kw("INTEHEAD", k)
                day, mon, year = int(hdr[64]), int(hdr[65]), int(hdr[66])
                if has_seq:
                    step_num = int(rf.iget_named_kw("SEQNUM", k)[0])
                elif k < len(rep_list):
                    step_num = int(rep_list[k])
                elif hasattr(rf, "iget_report_step"):
                    step_num = int(rf.iget_report_step(k))
                else:
                    step_num = k
                out_rd.append((step_num, dt.date(year, mon, day)))
            if out_rd:
                return sorted(out_rd, key=lambda x: x[0])
    except Exception as exc:
        errors.append(f"resdata: {type(exc).__name__}: {exc}")

    # Tier 3: pure-Python resfo streaming fallback (bundled with resdata 7.x)
    try:
        import resfo

        cur_step: Optional[int] = None
        out_rf: List[Tuple[int, dt.date]] = []
        for entry in resfo.lazy_read(str(p)):
            kw = str(entry.read_keyword()).strip().upper()
            if kw == "SEQNUM":
                arr = entry.read_array()
                cur_step = int(arr[0])
            elif kw == "INTEHEAD" and cur_step is not None:
                arr = entry.read_array()
                day, mon, year = int(arr[64]), int(arr[65]), int(arr[66])
                out_rf.append((cur_step, dt.date(year, mon, day)))
                cur_step = None
        if out_rf:
            return sorted(out_rf, key=lambda x: x[0])
    except Exception as exc:
        errors.append(f"resfo: {type(exc).__name__}: {exc}")

    raise RuntimeError(f"Could not inspect UNRST report steps in {p}. Errors: {errors}")
