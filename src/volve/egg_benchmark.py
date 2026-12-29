"""Egg Model twin-experiment benchmark orchestrator CLI and re-export facade.

Reuses ``volve.egg_mode1`` and ``volve.egg_mode2``, routing all CSV outputs through
``volve.io_utils.atomic_write_csv``.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from volve.egg_decks import (
    EGG_STEP_DAYS,
    EGG_TCUT_DAYS,
)
from volve.egg_mode1 import _fit_predict_arps_dca as _fit_predict_arps_dca
from volve.egg_mode1 import _fit_predict_crmp_koval_open_loop as _fit_predict_crmp_koval_open_loop
from volve.egg_mode1 import _fit_predict_crmp_koval_rolling_origin as _fit_predict_crmp_koval_rolling_origin
from volve.egg_mode1 import _infer_step_days as _infer_step_days
from volve.egg_mode1 import (
    _panel_to_monthly_crmp_inputs,
    _simulate_toy_egg_summary,
    generate_synthetic_egg_dataset,
    run_egg_mode1_open_loop,
)
from volve.egg_mode1 import _predict_last30d_median as _predict_last30d_median
from volve.egg_mode2 import _build_causal_3d_sequences as _build_causal_3d_sequences
from volve.egg_mode2 import _build_rolling_features as _build_rolling_features
from volve.egg_mode2 import _enforce_non_crossing as _enforce_non_crossing
from volve.egg_mode2 import _fit_predict_egg_models_for_split as _fit_predict_egg_models_for_split
from volve.egg_mode2 import _macro_well_oil_wc as _macro_well_oil_wc
from volve.egg_mode2 import (
    _portfolio_mc_bands,
    _train_predict_torch_quantile,
    run_egg_mode2_rolling,
)
from volve.egg_mode2 import _resolve_opm_lead_days as _resolve_opm_lead_days
from volve.io_utils import atomic_write_csv

__all__ = [
    "generate_synthetic_egg_dataset",
    "run_egg_mode1_open_loop",
    "run_egg_mode2_rolling",
    "main",
    "_simulate_toy_egg_summary",
    "_panel_to_monthly_crmp_inputs",
    "_train_predict_torch_quantile",
    "_portfolio_mc_bands",
]


def _load_realization_csvs(summary_dir: Path, pattern: str) -> dict[int, pd.DataFrame]:
    """Load realization summary CSVs matching ``pattern`` (e.g. ``prior_frozen_r*.csv``)."""
    out: dict[int, pd.DataFrame] = {}
    for p in sorted(summary_dir.glob(pattern)):
        m = re.search(r"_r(\d+)\.csv$", p.name)
        if not m:
            continue
        rid = int(m.group(1))
        out[rid] = pd.read_csv(p)
    return out


def _write_egg_outputs(out_dir: Path, m1: dict[str, Any], m2: dict[str, Any]) -> None:
    """Persist all 8 Egg benchmark CSV deliverables atomically."""
    atomic_write_csv(m1["scoreboard"], out_dir / "egg_mode1_scoreboard.csv", index=False)
    atomic_write_csv(m1["per_well"], out_dir / "egg_mode1_per_well.csv", index=False)
    atomic_write_csv(m1["posterior_weights"], out_dir / "egg_posterior_weights.csv", index=False)
    atomic_write_csv(m2["scoreboard"], out_dir / "egg_mode2_scoreboard.csv", index=False)
    atomic_write_csv(m2["per_well"], out_dir / "egg_mode2_per_well.csv", index=False)
    atomic_write_csv(m2["cv_summary"], out_dir / "egg_mode2_cv.csv", index=False)
    if not m2["h90_exact_parity"].empty:
        atomic_write_csv(m2["h90_exact_parity"], out_dir / "egg_mode2_h90_exact_parity.csv", index=False)
    mc_df = (
        pd.DataFrame.from_dict(m2["portfolio_mc"], orient="index").reset_index().rename(columns={"index": "horizon"})
    )
    atomic_write_csv(mc_df, out_dir / "egg_portfolio_mc.csv", index=False)


def main(argv: Sequence[str] | None = None, prog: str | None = None) -> int:
    """CLI entry point for `volve benchmark-egg` and `python -m volve.egg_benchmark`."""
    parser = argparse.ArgumentParser(
        prog=prog, description="Run Egg Model OPM Twin-Experiment Mode 1 & Mode 2 benchmarks."
    )
    parser.add_argument(
        "--egg-dir",
        "--output-dir",
        dest="egg_dir",
        type=Path,
        default=Path("outputs/egg"),
        help="Output directory for benchmark CSVs (default: outputs/egg).",
    )
    parser.add_argument(
        "--from-summaries",
        type=Path,
        default=None,
        help="Load pre-computed plain CSV summaries (egg_observed_panel.csv, egg_injector_panel.csv, prior_frozen_r*.csv, etc.).",
    )
    parser.add_argument(
        "--t-cut-days",
        type=int,
        default=EGG_TCUT_DAYS,
        help=f"Blind forecast cutoff time in days (default: {EGG_TCUT_DAYS}).",
    )
    parser.add_argument(
        "--step-days",
        type=int,
        default=EGG_STEP_DAYS,
        help=f"Simulation reporting step size in days (default: {EGG_STEP_DAYS}).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44, 45, 46],
        help="Random seeds for Mode 2 ML ensembles (default: 42 43 44 45 46).",
    )
    parser.add_argument(
        "--max-epochs",
        "--epochs",
        dest="max_epochs",
        type=int,
        default=60,
        help="Maximum training epochs for Mode 2 neural models (default: 60).",
    )
    parser.add_argument("--smoke", action="store_true", help="Run fast synthetic smoke benchmark (<10s).")
    args = parser.parse_args(argv)

    out_dir = Path(args.egg_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        ds = generate_synthetic_egg_dataset(n_prior=6, total_days=900, step_days=10, t_cut_days=600, seed=2026)
        m1 = run_egg_mode1_open_loop(
            ds["obs_df"],
            ds["inj_df"],
            ds["prior_frozen"],
            t_cut_days=ds["t_cut_days"],
            oracle_geology_summary=ds["oracle_geo_frozen"],
            prior_oracle_inj_summaries=ds["prior_oracle_inj"],
        )
        m2 = run_egg_mode2_rolling(
            ds["obs_df"],
            ds["inj_df"],
            t_cut_days=ds["t_cut_days"],
            horizons_days=(30, 90),
            step_days=ds["step_days"],
            seeds=(int(args.seeds[0]),),
            max_epochs=min(int(args.max_epochs), 3),
            n_mc_paths=500,
        )
        _write_egg_outputs(out_dir, m1, m2)
        print(
            f"[SMOKE OK] Mode 1 drift={m1['max_conservation_drift_ksm3']:.6f} kSm3 | "
            f"Mode 2 drift={m2['max_conservation_drift_ksm3']:.6f} kSm3 | "
            f"outputs -> {out_dir}"
        )
        return 0

    if args.from_summaries is not None:
        sdir = Path(args.from_summaries)
        obs_path = sdir / "egg_observed_panel.csv"
        inj_path = sdir / "egg_injector_panel.csv"
        if not obs_path.is_file() or not inj_path.is_file():
            raise FileNotFoundError(f"Expected egg_observed_panel.csv and egg_injector_panel.csv in {sdir}")
        obs_df = pd.read_csv(obs_path)
        inj_df = pd.read_csv(inj_path)
        prior_frozen = _load_realization_csvs(sdir, "prior_frozen_r*.csv")
        if not prior_frozen:
            raise FileNotFoundError(f"No prior_frozen_r*.csv files found in {sdir}")
        oracle_geo_path = sdir / "oracle_geology_frozen.csv"
        oracle_geo = pd.read_csv(oracle_geo_path) if oracle_geo_path.is_file() else None
        prior_oracle_inj = _load_realization_csvs(sdir, "prior_oracle_inj_r*.csv") or None
        q_ol_path = sdir / "opm_quarterly_open_loop_posterior.csv"
        q_ol_df = pd.read_csv(q_ol_path) if q_ol_path.is_file() else None
        roll90_exact_path = sdir / "opm_rolling_90d_exact_posterior.csv"
        roll90_legacy_path = sdir / "opm_rolling_90d_posterior.csv"
        if roll90_exact_path.is_file():
            roll90_df = pd.read_csv(roll90_exact_path)
        elif roll90_legacy_path.is_file():
            roll90_df = pd.read_csv(roll90_legacy_path)
        else:
            roll90_df = None

        m1 = run_egg_mode1_open_loop(
            obs_df,
            inj_df,
            prior_frozen,
            t_cut_days=int(args.t_cut_days),
            oracle_geology_summary=oracle_geo,
            prior_oracle_inj_summaries=prior_oracle_inj,
        )
        m2 = run_egg_mode2_rolling(
            obs_df,
            inj_df,
            t_cut_days=int(args.t_cut_days),
            horizons_days=(30, 90),
            step_days=int(args.step_days),
            seeds=tuple(int(s) for s in args.seeds),
            max_epochs=int(args.max_epochs),
            opm_rolling_90d_panel=roll90_df,
            opm_quarterly_open_loop_panel=q_ol_df,
        )
        _write_egg_outputs(out_dir, m1, m2)
        print(
            f"[FROM-SUMMARIES OK] Mode 1 drift={m1['max_conservation_drift_ksm3']:.6f} kSm3 | "
            f"Mode 2 drift={m2['max_conservation_drift_ksm3']:.6f} kSm3 | "
            f"outputs -> {out_dir}"
        )
        return 0

    raise SystemExit(
        "Full Egg benchmark needs pre-computed OPM Flow summary CSVs. "
        "Pass --from-summaries <dir> to score existing summaries, or --smoke for a local synthetic run."
    )


if __name__ == "__main__":
    raise SystemExit(main())
