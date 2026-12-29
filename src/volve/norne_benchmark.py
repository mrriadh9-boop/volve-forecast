"""Norne head-to-head benchmark: OPM Flow vs. analytical physics and probabilistic ML.

Strictly Windows/CI-safe (zero hard ``resdata`` or ``opm`` imports). All models consume ONLY
observed producer/injector history — never OPM-simulated oil rates, water cuts, or WBHP.

Two explicitly separated modes share the exact monthly volume-weighted cohort
(10 scored producers, 4 excluded, T_cut = 2005-09-01, 15 blind months, conserved
``field_cum_oil_obs_ksm3 = 3450.4446 kSm3``):
- Mode 1: Pure 15-month open-loop forecast from ``T_cut`` (direct OPM Flow parity).
- Mode 2: Rolling causal multi-horizon benchmark (``H=1`` & ``H=3`` months) with 3-fold
  expanding pre-cutoff CV, strictly causal CQR+ACI, and monthly Jensen-centered Portfolio MC.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from volve.io_utils import atomic_write_csv, atomic_write_text
from volve.norne_open_loop import BG_RES_EQUIV as BG_RES_EQUIV
from volve.norne_open_loop import FLOWING_OIL_RATE_THRESHOLD_SM3D as FLOWING_OIL_RATE_THRESHOLD_SM3D
from volve.norne_open_loop import (
    NORNE_EXCLUDED_WELLS,
    NORNE_TCUT,
    _load_opm_runtime_sec,
    _plot_mode1_figure,
    load_norne_panels,
    run_mode1_open_loop_benchmark,
)
from volve.norne_open_loop import NORNE_INJECTOR_WELLS as NORNE_INJECTOR_WELLS
from volve.norne_open_loop import NORNE_INTERMITTENT_WELLS as NORNE_INTERMITTENT_WELLS
from volve.norne_open_loop import NORNE_REGIME_MAP as NORNE_REGIME_MAP
from volve.norne_open_loop import NORNE_SCORED_WELLS as NORNE_SCORED_WELLS
from volve.norne_open_loop import OPM_RUNTIME_SEC as OPM_RUNTIME_SEC
from volve.norne_open_loop import MonthlyCRMPKovalModel as MonthlyCRMPKovalModel
from volve.norne_open_loop import MonthlyCRMPKovalParams as MonthlyCRMPKovalParams
from volve.norne_open_loop import _fit_predict_arps_open_loop as _fit_predict_arps_open_loop
from volve.norne_open_loop import _last_active_pre_tcut as _last_active_pre_tcut
from volve.norne_open_loop import _make_pred_row as _make_pred_row
from volve.norne_open_loop import assert_norne_obs_conservation as assert_norne_obs_conservation
from volve.norne_open_loop import extract_norne_injector_monthly as extract_norne_injector_monthly
from volve.norne_rolling import CAUSAL_CQR_HORIZON_DAYS as CAUSAL_CQR_HORIZON_DAYS
from volve.norne_rolling import DEFAULT_CV_FOLDS as DEFAULT_CV_FOLDS
from volve.norne_rolling import OIL_DELTA_CLIP_HI as OIL_DELTA_CLIP_HI
from volve.norne_rolling import OIL_DELTA_CLIP_LO as OIL_DELTA_CLIP_LO
from volve.norne_rolling import _active_to_active_oil_mask as _active_to_active_oil_mask
from volve.norne_rolling import _baseline_rolling_preds_from_meta as _baseline_rolling_preds_from_meta
from volve.norne_rolling import _build_ml_pred_df as _build_ml_pred_df
from volve.norne_rolling import _build_norne_ml_split_masks as _build_norne_ml_split_masks
from volve.norne_rolling import _causal_dca_predict_single as _causal_dca_predict_single
from volve.norne_rolling import _classify_window_regimes as _classify_window_regimes
from volve.norne_rolling import _deltas_to_orig_quantiles as _deltas_to_orig_quantiles
from volve.norne_rolling import _ml_pred_df_to_scoreboard_panel as _ml_pred_df_to_scoreboard_panel
from volve.norne_rolling import (
    _plot_mode2_figure,
    run_mode2_rolling_benchmark,
)
from volve.norne_rolling import _resolve_pre_tcut_cv_folds as _resolve_pre_tcut_cv_folds
from volve.norne_rolling import _safe_range as _safe_range
from volve.norne_rolling import _scale_seq_stat_pre_split as _scale_seq_stat_pre_split
from volve.norne_rolling import build_norne_monthly_causal_dataset as build_norne_monthly_causal_dataset
from volve.norne_rolling import calibrate_norne_cqr_aci as calibrate_norne_cqr_aci
from volve.norne_rolling import fit_predict_norne_ml_split as fit_predict_norne_ml_split
from volve.norne_rolling import simulate_monthly_correlated_cumulative_oil as simulate_monthly_correlated_cumulative_oil

__all__ = [
    "regenerate_norne_figures_from_cache",
    "write_norne_summary_report",
    "run_norne_benchmark",
    "parse_args",
    "main",
]


def regenerate_norne_figures_from_cache(
    norne_dir: Path | str = "outputs/norne",
    t_cut: str = NORNE_TCUT,
) -> None:
    """Regenerate both Norne PNG figures strictly from cached CSVs (zero PyTorch, zero OPM, zero CSV writes)."""
    d = Path(norne_dir)
    obs, inj = load_norne_panels(norne_dir=d, raw_summary_csv=None)
    sb1_cached = pd.read_csv(d / "open_loop_scoreboard.csv")
    sb2_cached = pd.read_csv(d / "rolling_scoreboard.csv")
    pw_all = pd.read_csv(d / "per_well_comparison.csv")
    pw1_cached = pw_all.loc[pw_all["mode"] == "mode1_open_loop"].copy()

    # Deterministic analytical Mode 1 curves in memory only (~0.4s); CSV metrics come strictly from cache.
    mode1_mem = run_mode1_open_loop_benchmark(obs, inj, opm_dir=d, t_cut=t_cut)
    mode1_for_plot = {
        "scoreboard_df": sb1_cached,
        "per_well_df": pw1_cached,
        "pred_panels": mode1_mem["pred_panels"],
    }
    mode2_for_plot = {
        "scoreboard_df": sb2_cached,
        "mc_bundles": {},
        "blind_preds_by_h": {},
    }
    _plot_mode1_figure(obs, mode1_for_plot, mode2_for_plot, d / "open_loop_opm_vs_crmp.png", pd.Timestamp(t_cut))
    _plot_mode2_figure(mode1_for_plot, mode2_for_plot, d / "rolling_cqr_and_runtime.png")


def write_norne_summary_report(
    mode1_res: dict[str, Any],
    mode2_res: dict[str, Any],
    per_well_cmp: pd.DataFrame,
    out_path: Path,
    t_cut: str,
    obs: pd.DataFrame | None = None,
) -> None:
    """Write the Markdown summary report combining Norne Mode 1 and Mode 2 results."""
    sb1 = mode1_res["scoreboard_df"]
    sb2 = mode2_res["scoreboard_df"]
    cv_df = mode2_res["cv_df"]
    obs_k = mode1_res["exact_obs_ksm3"]

    m1_cols = [
        "case_name",
        "n_scored_wells",
        "n_wc_scored_wells",
        "n_wc_periods_total",
        "n_excluded_wells",
        "oil_wape_continuous_pct",
        "oil_wape_vol_weighted_pct",
        "active_only_oil_wape_all10_pct",
        "oil_mean_error_pct",
        "wc_mae_continuous_pts",
        "wc_mean_error_pts",
        "field_cum_oil_obs_ksm3",
        "field_cum_oil_err_pct",
        "total_runtime_sec",
    ]
    m2_cols = [
        "horizon_months",
        "case_name",
        "n_wc_scored_wells",
        "n_wc_periods_total",
        "oil_wape_continuous_pct",
        "oil_wape_vol_weighted_pct",
        "active_only_oil_wape_all10_pct",
        "wc_mae_continuous_pts",
        "wc_mean_error_pts",
        "field_cum_oil_obs_ksm3",
        "field_cum_oil_err_pct",
        "oil_cov_cal_pct",
        "oil_cov_cal_active_pct",
        "wc_cov_cal_pct",
        "oil_winkler_cal",
        "wc_winkler_cal",
        "max_oil_p10_cal",
        "mc_p90_ksm3",
        "mc_p10_ksm3",
        "mc_p50_drift_pct",
        "mc_width_reduction_pct",
        "mc_actual_in_band",
        "total_runtime_sec",
    ]
    cv_cols = [
        "horizon_months",
        "case_name",
        "n_wc_scored_wells",
        "n_wc_periods_total",
        "oil_wape_continuous_pct",
        "oil_wape_vol_weighted_pct",
        "active_only_oil_wape_all10_pct",
        "wc_mae_continuous_pts",
        "wc_mean_error_pts",
        "field_cum_oil_err_pct",
    ]
    d1_rows = per_well_cmp.loc[per_well_cmp["well"] == "D-1CH"]

    audit_by_h = mode2_res.get("mask_audit_by_h", {})
    audit_lines: list[str] = [
        "## Active-Transition Training Mask",
        "- `_build_norne_ml_split_masks()` restricts Mode 2 oil training and validation masks (`tr_oil_nn`, `va_oil_nn`, `tr_oil_gbr`) to active-to-active transitions (`oil_actual > 1.0` AND `anchor_oil > 1.0` Sm3/d), keeping `y_oil` aligned with the inverse delta clip (`[-8.5, 2.0]`) and the `tr_wc_*` masks. Model architecture (`hidden=32`), seeds `(42, 43, 44)`, hyperparameters, Mode 1, CQR+ACI, Portfolio MC, and the blind evaluation cohort (`15` months x `10` wells, `3450.4446 kSm3`) are evaluated on the full unfiltered blind test split.",
    ]
    if audit_by_h:
        audit_rows: list[dict[str, Any]] = []
        for h_key in sorted(audit_by_h):
            ba = audit_by_h[h_key].get("blind", {})
            for split_lbl in ("tr_oil_nn", "va_oil_nn", "tr_oil_gbr"):
                audit_rows.append(
                    {
                        "horizon": f"H={h_key}m",
                        "mask": split_lbl,
                        "N_before": ba.get(f"n_{split_lbl}_started"),
                        "N_active": ba.get(f"n_{split_lbl}_active"),
                        "removed": ba.get(f"n_{split_lbl}_removed"),
                        "zero_anc": ba.get(f"n_{split_lbl}_zero_anchor"),
                        "shutin_tgt": ba.get(f"n_{split_lbl}_shutin_target"),
                        "y_before": f"[{ba.get(f'y_oil_{split_lbl}_min_before', float('nan')):+.2f}, {ba.get(f'y_oil_{split_lbl}_max_before', float('nan')):+.2f}]",
                        "y_after": f"[{ba.get(f'y_oil_{split_lbl}_min_after', float('nan')):+.2f}, {ba.get(f'y_oil_{split_lbl}_max_after', float('nan')):+.2f}]",
                    }
                )
            audit_lines.append(
                f"- **`H={h_key}m` Blind Split Spikes (`y_oil > 5.5`):** "
                f"`{ba.get('n_spikes_gt5p5_before', 0)}` -> **`{ba.get('n_spikes_gt5p5_after', 0)}`** "
                f"(unfiltered blind test rows preserved: `N_test = {ba.get('n_test', 0)}`)."
            )
        audit_lines.append("```text\n" + pd.DataFrame(audit_rows).to_string(index=False) + "\n```")

    opm_t = _load_opm_runtime_sec(out_path.parent)
    h_t = opm_t["wconhist_oracle"][0]
    r_lo = min(opm_t[c][1] for c in ("opm_blind_bhp_frozen_inj", "opm_blind_lrat_frozen_inj", "opm_oracle_inj_bhp"))
    r_hi = max(opm_t[c][1] for c in ("opm_blind_bhp_frozen_inj", "opm_blind_lrat_frozen_inj", "opm_oracle_inj_bhp"))
    pred_panels = mode1_res.get("pred_panels") or {}
    sample_panel = next(iter(pred_panels.values()), None)
    if sample_panel is not None and not sample_panel.empty and "month_start" in sample_panel.columns:
        bm = sorted(pd.to_datetime(sample_panel["month_start"], format="mixed").unique())
        n_blind_m = len(bm)
        bm_range = f"{pd.Timestamp(bm[0]).strftime('%Y-%m-%d')} .. {pd.Timestamp(bm[-1]).strftime('%Y-%m-%d')}"
    elif obs is not None and not obs.empty and "month_start" in obs.columns:
        obs_m = pd.to_datetime(obs["month_start"], format="mixed")
        blind_m = sorted(obs_m[obs_m >= pd.Timestamp(t_cut)].unique())
        if blind_m:
            n_blind_m = len(blind_m)
            bm_range = (
                f"{pd.Timestamp(blind_m[0]).strftime('%Y-%m-%d')} .. {pd.Timestamp(blind_m[-1]).strftime('%Y-%m-%d')}"
            )
        else:
            n_blind_m = 0
            bm_range = f"{t_cut} .. {pd.Timestamp(obs_m.max()).strftime('%Y-%m-%d')}"
    else:
        n_blind_m = 0
        bm_range = f"{t_cut} .. unknown"
    lines = [
        "# Norne Head-to-Head Benchmark Summary",
        f"- **Branch:** `main` | **T_cut:** `{t_cut}` (`{n_blind_m}` blind months `{bm_range}`)",
        f"- **Cohort Parity:** `10` scored wells (`6` continuous, `4` intermittent); `4` excluded (`{list(NORNE_EXCLUDED_WELLS)}`)",
        f"- **Exact Ground-Truth Conservation:** `field_cum_oil_obs_ksm3 = {obs_k:.4f} kSm3` **verified across EVERY row** of Mode 1 & Mode 2 (`tol = 0.001 kSm3`).",
        "- **Zero-Leakage Note:** Analytical & ML models consume ONLY observed producer/injector monthly data (never OPM-simulated rates, WC, or WBHP). `wconhist_oracle` is WC-only and excluded from Oil rankings.",
        "",
        "## Mode 1 — Pure 15-Month Open-Loop from `T_cut` (Direct OPM Flow Parity)",
        "```text\n" + sb1[m1_cols].round(2).to_string(index=False) + "\n```",
        "",
        "## Mode 2 — Pre-Cutoff 3-Fold Expanding CV (`2004-03 .. 2005-08`, Strictly `< T_cut`)",
        "> *CV Regime Stratification:* `cv_regime_map` is computed strictly from CV-window observed activity (`>= 80%` active months), never applying blind-period `NORNE_REGIME_MAP` backward.",
        "```text\n" + cv_df[cv_cols].round(2).to_string(index=False) + "\n```",
        "",
        "## Mode 2 — Blind Test Rolling Causal Multi-Horizon (`H=1m` & `H=3m`)",
        f"> *Calibration & Modeling Notes:* Column-scaled SLSQP, strictly causal active-to-active CQR+ACI with `max_oil_cap = 2.5 * max_train_oil_rate`, clipped-support Jensen-centered Portfolio MC using pre-cutoff calibrated OOF, carried-forward WC parity across all 7 models, dynamic `val_start_blind`, clipped active oil target `[-8.5, 2.0]`, and `val_start`-fit neural physics features. Blind evaluation conserves `field_cum_oil_obs_ksm3 = {obs_k:.4f} kSm3`.",
        "```text\n" + sb2[m2_cols].round(2).to_string(index=False) + "\n```",
        "",
        *audit_lines,
        "",
        "## Highlight: `D-1CH` Water-Cut Recovery (OPM Flow vs Analytical Physics vs ML)",
        "```text\n"
        + d1_rows[
            [
                "mode",
                "case_name",
                "oil_wape_pct",
                "wc_mae_pts",
                "obs_mean_wc_pct",
                "pred_mean_wc_pct",
                "cum_oil_err_pct",
            ]
        ]
        .round(2)
        .to_string(index=False)
        + "\n```",
        "",
        "## Limitations",
        "- **Open-Loop Shut-In Blindness:** Mode 1 models (`OPM`, `CRMP+Koval`, `Arps DCA`, `Naive`) have zero knowledge of post-`T_cut` operational shut-ins (`B-1H` active only 2/15 mo, `E-2AH` 6/15 mo, `D-4AH` 8/15 mo), inflating unweighted macro All-10 Oil WAPE across every open-loop method.",
        "- **Young-Well & Small-Sample Monthly Panel:** Only `109` monthly steps (`94` pre-cutoff) exist; `E-2AH` (`1` active pre-cutoff month) and `E-3CH` (`4` active pre-cutoff months) require CRMP/Koval/DCA fallbacks and unstarted masking for `E-2AH` at `H=3m` (`2005-09`, `2005-10`).",
        "- **WAG Gas Equivalence Approximation:** `tot_inj_rate = winj_rate + 0.004 * ginj_rate` approximates ~250 bar reservoir gas FVF without full EOS PVT coupling, whereas OPM Flow solves 3-phase black-oil + gas dissolution rigorously.",
        "- **Deck Artifact (`E-3CH`):** `NORNE_ATW2013.DATA` enforces an atmospheric `1.01325 bara` BHP floor on `E-3CH`.",
        f"- **Compute Context:** OPM Flow runtimes reflect 4-rank CPU High-RAM Colab (`{h_t:.2f}s` history checkpoint + `{r_lo:.2f}–{r_hi:.2f}s` restarts); CRMP+Koval and Mode 2 ML runtimes reflect local Windows GTX 1650.",
    ]
    atomic_write_text("\n".join(lines) + "\n", out_path, encoding="utf-8")


def run_norne_benchmark(
    norne_dir: Path | str = "outputs/norne",
    raw_summary_csv: Path | str | None = None,
    t_cut: str = NORNE_TCUT,
    seeds: Sequence[int] = (42, 43, 44),
    max_epochs: int = 60,
) -> dict[str, Any]:
    """Execute complete Norne Mode 1 + Mode 2 benchmark and export all deliverables."""
    out_dir = Path(norne_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    obs, inj = load_norne_panels(norne_dir=out_dir, raw_summary_csv=raw_summary_csv)

    mode1_res = run_mode1_open_loop_benchmark(obs, inj, opm_dir=out_dir, t_cut=t_cut)
    mode2_res = run_mode2_rolling_benchmark(obs, inj, horizons=(1, 3), t_cut=t_cut, seeds=seeds, max_epochs=max_epochs)

    # Export clean CSVs
    atomic_write_csv(mode1_res["scoreboard_df"], out_dir / "open_loop_scoreboard.csv", index=False)
    atomic_write_csv(mode2_res["cv_df"], out_dir / "rolling_cv_scoreboard.csv", index=False)
    atomic_write_csv(mode2_res["scoreboard_df"], out_dir / "rolling_scoreboard.csv", index=False)

    pw1 = mode1_res["per_well_df"].copy()
    pw1["mode"] = "mode1_open_loop"
    pw2 = mode2_res["per_well_df"].copy()
    pw2["mode"] = pw2["horizon_months"].apply(lambda h: f"mode2_rolling_h{int(h)}m")
    per_well_cmp = pd.concat([pw1, pw2], ignore_index=True)
    atomic_write_csv(per_well_cmp, out_dir / "per_well_comparison.csv", index=False)

    # Figures
    _plot_mode1_figure(obs, mode1_res, mode2_res, out_dir / "open_loop_opm_vs_crmp.png", pd.Timestamp(t_cut))
    _plot_mode2_figure(mode1_res, mode2_res, out_dir / "rolling_cqr_and_runtime.png")

    # Summary report
    write_norne_summary_report(
        mode1_res,
        mode2_res,
        per_well_cmp,
        out_dir / "summary_report.md",
        t_cut=t_cut,
        obs=obs,
    )

    return {"mode1": mode1_res, "mode2": mode2_res, "per_well_cmp": per_well_cmp}


def parse_args(argv: Sequence[str] | None = None, prog: str | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Norne Mode 1 + Mode 2 benchmark runner."""
    parser = argparse.ArgumentParser(
        prog=prog, description="Run the Norne head-to-head benchmark (Mode 1 open-loop + Mode 2 rolling monthly)."
    )
    parser.add_argument(
        "--norne-dir",
        "--output-dir",
        dest="norne_dir",
        default="outputs/norne",
        help="Directory containing Norne observed/OPM CSVs and destination for outputs (default: outputs/norne).",
    )
    parser.add_argument(
        "--raw-summary-csv",
        default=None,
        help="Optional path to raw norne_history_summary.csv for rebuilding monthly injector totals.",
    )
    parser.add_argument(
        "--t-cut",
        "--cutoff",
        dest="t_cut",
        default=NORNE_TCUT,
        help=f"Blind forecast cutoff date YYYY-MM-DD (default: {NORNE_TCUT}).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 43, 44],
        help="Random seeds for Mode 2 GRU/TCN ensembles (default: 42 43 44).",
    )
    parser.add_argument(
        "--max-epochs",
        "--epochs",
        dest="max_epochs",
        type=int,
        default=60,
        help="Maximum training epochs for Mode 2 neural models (default: 60).",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None, prog: str | None = None) -> None:
    """CLI entry point for `volve benchmark-norne` and `python -m volve.norne_benchmark`."""
    args = parse_args(argv, prog=prog)
    t_start = time.perf_counter()
    run_norne_benchmark(
        norne_dir=args.norne_dir,
        raw_summary_csv=args.raw_summary_csv,
        t_cut=args.t_cut,
        seeds=tuple(args.seeds),
        max_epochs=int(args.max_epochs),
    )
    report_path = Path(args.norne_dir) / "summary_report.md"
    print(f"\n[DONE] Norne benchmark completed in {time.perf_counter() - t_start:.1f}s")
    if report_path.is_file():
        print(report_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
