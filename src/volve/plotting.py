"""Publication-quality matplotlib visualizations (non-blocking Agg backend by default)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import numpy as np
import pandas as pd


def _get_plt(show: bool = False):
    if not show:
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    return plt


def break_gaps(dates, values, max_gap_days: int = 7) -> Tuple[List, List]:
    """Insert NaNs across production shut-in gaps so lines do not interpolate across them."""
    s = pd.Series(values, index=pd.to_datetime(dates)).sort_index()
    is_gap = s.index.to_series().diff().dt.days > max_gap_days
    out_d, out_v = [], []
    for dt, val, g in zip(s.index, s.values, is_gap):
        if g:
            out_d.append(dt - pd.Timedelta(days=1))
            out_v.append(np.nan)
        out_d.append(dt)
        out_v.append(val)
    return out_d, out_v


def plot_field_history_and_gauges(
    prod_df: pd.DataFrame,
    out_path: Path,
    val_start: str = "2015-03-01",
    test_cutoff: str = "2015-06-01",
    show: bool = False,
) -> None:
    """Overview of 24h-normalized oil rates, water cut, PDG failure, and temporal splits."""
    plt = _get_plt(show)
    act = prod_df[(prod_df["is_active"] == 1.0) & prod_df["oil_24h"].notna()].copy()
    order = act.groupby("NPD_WELL_BORE_NAME")["BORE_OIL_VOL"].sum().sort_values(ascending=False).index.tolist()

    fig, axes = plt.subplots(len(order), 1, figsize=(13.5, 2.55 * len(order)), sharex=True)
    if len(order) == 1:
        axes = np.array([axes])

    vs_dt = pd.Timestamp(val_start)
    tc_dt = pd.Timestamp(test_cutoff)
    pdg_fail_dt = pd.Timestamp("2010-10-11")

    shared_handles: List[Any] = []
    shared_labels: List[str] = []

    for ax, w in zip(axes, order):
        g = act[act["NPD_WELL_BORE_NAME"] == w].sort_values("DATEPRD")
        d, v_oil = break_gaps(g["DATEPRD"], g["oil_24h"].values)
        (h_oil,) = ax.plot(d, v_oil, color="#1f4e79", linewidth=1.1, label="Active oil rate")
        h_vs = ax.axvline(vs_dt, color="#d97706", linestyle="--", linewidth=1.2, label="Validation start (Mar 2015)")
        h_tc = ax.axvline(tc_dt, color="#b91c1c", linestyle="-", linewidth=1.5, label="Test cutoff (Jun 2015)")
        if w == order[0]:
            shared_handles.extend([h_oil, h_vs, h_tc])
            shared_labels.extend(["Active oil rate", "Validation start (Mar 2015)", "Test cutoff (Jun 2015)"])
        if w == "15/9-F-12":
            h_pdg = ax.axvline(pdg_fail_dt, color="#6b21a8", linestyle=":", linewidth=1.6, label="F-12 gauge failure (Oct 2010)")
            shared_handles.append(h_pdg)
            shared_labels.append("F-12 gauge failure (Oct 2010)")
            ax.annotate(
                "Downhole pressure gauge failed (Oct 2010)",
                xy=(pdg_fail_dt, float(np.nanmax(g["oil_24h"])) * 0.72),
                xytext=(pdg_fail_dt + pd.Timedelta(days=120), float(np.nanmax(g["oil_24h"])) * 0.78),
                fontsize=8.2,
                color="#581c87",
                arrowprops=dict(arrowstyle="->", color="#6b21a8", lw=1.0),
            )
        ax.set_ylabel("Oil\n(Sm³/24h)", fontsize=9)
        ax.set_title(f"{w} ({len(g)} active days)", loc="left", fontsize=10, fontweight="bold")
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel("Date")
    fig.suptitle("Volve field — producing well history", fontsize=12, fontweight="bold", y=1.015)
    fig.legend(
        shared_handles,
        shared_labels,
        loc="upper center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.988),
        frameon=True,
        fontsize=8.8,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_step5_raw_forecast(
    pred_df: pd.DataFrame,
    scoreboard_df: pd.DataFrame,
    out_path: Path,
    show: bool = False,
) -> None:
    """Plot raw 5-seed P90/P50/P10 oil and water-cut forecasts vs. actual and naive."""
    plt = _get_plt(show)
    order = pred_df.groupby("well")["oil_actual"].mean().sort_values(ascending=False).index.tolist()
    fig, axes = plt.subplots(len(order), 2, figsize=(15, 3.6 * len(order)))
    if len(order) == 1:
        axes = np.array([axes])

    for i, name in enumerate(order):
        te = pred_df[pred_df["well"] == name].sort_values("target_date")
        r = scoreboard_df[scoreboard_df["Well"] == name].iloc[0]

        d, o_act = break_gaps(te["target_date"], te["oil_actual"].values)
        _, o_lo = break_gaps(te["target_date"], te["oil_P90_low"].values)
        _, o_mid = break_gaps(te["target_date"], te["oil_P50_mid"].values)
        _, o_hi = break_gaps(te["target_date"], te["oil_P10_high"].values)
        _, o_nai = break_gaps(te["target_date"], te["anchor_oil"].values)

        axes[i, 0].fill_between(d, o_lo, o_hi, color="#dc2626", alpha=0.18, label=f"Raw P90–P10 ({r['Oil Band Cov (%)']:.0f}% cov)")
        axes[i, 0].plot(d, o_act, color="black", linewidth=1.35, label="Actual oil")
        axes[i, 0].plot(d, o_nai, color="gray", linestyle=":", linewidth=1.3, label=f"Naive ({r['Oil Naive (%)']:.1f}%)")
        axes[i, 0].plot(d, o_mid, color="#dc2626", linewidth=1.4, label=f"P50 ({r['Oil P50 Ens (%)']:.1f}%)")
        axes[i, 0].set_title(f"{name} ({r['Regime']}) — 30-Day Oil (Raw P90 / P50 / P10)")
        axes[i, 0].set_ylabel("Oil (Sm³/24h)")
        axes[i, 0].grid(alpha=0.2)
        axes[i, 0].tick_params(axis="x", labelsize=8)
        axes[i, 0].legend(loc="best", fontsize=8)

        _, w_act = break_gaps(te["target_date"], te["wc_actual"].values * 100.0)
        _, w_lo = break_gaps(te["target_date"], te["wc_P90_low"].values * 100.0)
        _, w_mid = break_gaps(te["target_date"], te["wc_P50_mid"].values * 100.0)
        _, w_hi = break_gaps(te["target_date"], te["wc_P10_high"].values * 100.0)

        axes[i, 1].fill_between(d, w_lo, w_hi, color="#0d9488", alpha=0.18, label=f"Raw P90–P10 ({r['WC Band Cov (%)']:.0f}% cov)")
        axes[i, 1].plot(d, w_act, color="black", linewidth=1.35, label="Actual WC")
        axes[i, 1].plot(d, w_mid, color="#0d9488", linewidth=1.4, label=f"P50 ({r['WC P50 Ens (pts)']:.1f} pts)")
        axes[i, 1].set_title(f"{name} — 30-Day Water Cut (Raw P90 / P50 / P10)")
        axes[i, 1].set_ylabel("Water Cut (%)")
        axes[i, 1].set_ylim(-2, 102)
        axes[i, 1].grid(alpha=0.2)
        axes[i, 1].tick_params(axis="x", labelsize=8)
        axes[i, 1].legend(loc="best", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_step6_calibrated(
    cal_df: pd.DataFrame,
    scoreboard_df: pd.DataFrame,
    out_path: Path,
    show: bool = False,
) -> None:
    """Plot causal CQR+ACI calibrated P90/P50/P10 bands vs. raw coverage."""
    plt = _get_plt(show)
    order = cal_df.groupby("well")["oil_actual"].mean().sort_values(ascending=False).index.tolist()
    fig, axes = plt.subplots(len(order), 2, figsize=(15, 3.35 * len(order)))
    if len(order) == 1:
        axes = np.array([axes])

    for i, w in enumerate(order):
        te = cal_df[cal_df["well"] == w].sort_values("target_date")
        r = scoreboard_df[scoreboard_df["Well"] == w].iloc[0]

        d, o_act = break_gaps(te["target_date"], te["oil_actual"].values)
        _, o_lo = break_gaps(te["target_date"], te["oil_P90_cal"].values)
        _, o_mid = break_gaps(te["target_date"], te["oil_P50_mid"].values)
        _, o_hi = break_gaps(te["target_date"], te["oil_P10_cal"].values)

        axes[i, 0].fill_between(
            d,
            o_lo,
            o_hi,
            color="#dc2626",
            alpha=0.18,
            label=f"80% interval ({r['Oil Cov CQR (%)']:.0f}% vs {r['Oil Cov Raw (%)']:.0f}% raw)",
        )
        axes[i, 0].plot(d, o_act, color="black", linewidth=1.35, label="Actual")
        axes[i, 0].plot(d, o_mid, color="#dc2626", linewidth=1.3, label=f"P50 ({r['Oil P50 (%)']:.1f}% WAPE)")
        axes[i, 0].set_title(f"{w} ({r['Regime']})", loc="left", fontsize=10, fontweight="bold")
        axes[i, 0].set_ylabel("Oil (Sm³/24h)")
        axes[i, 0].grid(alpha=0.2)
        axes[i, 0].tick_params(axis="x", labelsize=8)
        axes[i, 0].legend(loc="best", fontsize=8)

        _, w_act = break_gaps(te["target_date"], te["wc_actual"].values * 100.0)
        _, w_lo = break_gaps(te["target_date"], te["wc_P90_cal"].values * 100.0)
        _, w_mid = break_gaps(te["target_date"], te["wc_P50_mid"].values * 100.0)
        _, w_hi = break_gaps(te["target_date"], te["wc_P10_cal"].values * 100.0)

        axes[i, 1].fill_between(
            d,
            w_lo,
            w_hi,
            color="#0d9488",
            alpha=0.18,
            label=f"80% interval ({r['WC Cov CQR (%)']:.0f}% vs {r['WC Cov Raw (%)']:.0f}% raw)",
        )
        axes[i, 1].plot(d, w_act, color="black", linewidth=1.35, label="Actual")
        axes[i, 1].plot(d, w_mid, color="#0d9488", linewidth=1.3, label="P50")
        axes[i, 1].set_title(f"{w}", loc="left", fontsize=10, fontweight="bold")
        axes[i, 1].set_ylabel("Water Cut (%)")
        axes[i, 1].set_ylim(-2, 102)
        axes[i, 1].grid(alpha=0.2)
        axes[i, 1].tick_params(axis="x", labelsize=8)
        axes[i, 1].legend(loc="best", fontsize=8)

    fig.text(
        0.28,
        0.992,
        "30-Day Oil Rate — Calibrated 80% Prediction Interval",
        ha="center",
        va="top",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.text(
        0.75,
        0.992,
        "30-Day Water Cut — Calibrated 80% Prediction Interval",
        ha="center",
        va="top",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_step6_highlight(
    cal_df: pd.DataFrame,
    scoreboard_df: pd.DataFrame,
    out_path: Path,
    wells: Tuple[str, ...] = ("15/9-F-12", "15/9-F-1 C"),
    show: bool = False,
) -> None:
    """Compact 2-well highlight (continuous + cyclic) for README presentation."""
    plt = _get_plt(show)
    fig, axes = plt.subplots(len(wells), 2, figsize=(13.5, 3.4 * len(wells)))
    if len(wells) == 1:
        axes = np.array([axes])

    for i, w in enumerate(wells):
        te = cal_df[cal_df["well"] == w].sort_values("target_date")
        r = scoreboard_df[scoreboard_df["Well"] == w].iloc[0]

        d, o_act = break_gaps(te["target_date"], te["oil_actual"].values)
        _, o_lo = break_gaps(te["target_date"], te["oil_P90_cal"].values)
        _, o_mid = break_gaps(te["target_date"], te["oil_P50_mid"].values)
        _, o_hi = break_gaps(te["target_date"], te["oil_P10_cal"].values)

        axes[i, 0].fill_between(
            d,
            o_lo,
            o_hi,
            color="#dc2626",
            alpha=0.18,
            label=f"80% interval ({r['Oil Cov CQR (%)']:.0f}% vs {r['Oil Cov Raw (%)']:.0f}% raw)",
        )
        axes[i, 0].plot(d, o_act, color="black", linewidth=1.35, label="Actual")
        axes[i, 0].plot(d, o_mid, color="#dc2626", linewidth=1.3, label=f"P50 ({r['Oil P50 (%)']:.1f}% WAPE)")
        axes[i, 0].set_title(f"{w} ({r['Regime']})", loc="left", fontsize=10, fontweight="bold")
        axes[i, 0].set_ylabel("Oil (Sm³/24h)")
        axes[i, 0].grid(alpha=0.2)
        axes[i, 0].tick_params(axis="x", labelsize=8)
        axes[i, 0].legend(loc="best", fontsize=8)

        _, w_act = break_gaps(te["target_date"], te["wc_actual"].values * 100.0)
        _, w_lo = break_gaps(te["target_date"], te["wc_P90_cal"].values * 100.0)
        _, w_mid = break_gaps(te["target_date"], te["wc_P50_mid"].values * 100.0)
        _, w_hi = break_gaps(te["target_date"], te["wc_P10_cal"].values * 100.0)

        axes[i, 1].fill_between(
            d,
            w_lo,
            w_hi,
            color="#0d9488",
            alpha=0.18,
            label=f"80% interval ({r['WC Cov CQR (%)']:.0f}% vs {r['WC Cov Raw (%)']:.0f}% raw)",
        )
        axes[i, 1].plot(d, w_act, color="black", linewidth=1.35, label="Actual")
        axes[i, 1].plot(d, w_mid, color="#0d9488", linewidth=1.3, label="P50")
        axes[i, 1].set_title(f"{w}", loc="left", fontsize=10, fontweight="bold")
        axes[i, 1].set_ylabel("Water Cut (%)")
        axes[i, 1].set_ylim(-2, 102)
        axes[i, 1].grid(alpha=0.2)
        axes[i, 1].tick_params(axis="x", labelsize=8)
        axes[i, 1].legend(loc="best", fontsize=8)

    fig.text(
        0.28,
        0.992,
        "30-Day Oil Rate (80% Prediction Interval)",
        ha="center",
        va="top",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.text(
        0.75,
        0.992,
        "30-Day Water Cut (80% Prediction Interval)",
        ha="center",
        va="top",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.945])
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_step7a_importance(
    perm_df: pd.DataFrame,
    out_path: Path,
    show: bool = False,
    model_label: str = "Final 3-Way Blend P50",
) -> None:
    """Plot within-well grouped permutation importance for Oil and Water Cut."""
    plt = _get_plt(show)
    base_oil = float(perm_df["Baseline Oil Err (%)"].iloc[0])
    base_wc = float(perm_df["Baseline WC Err (pts)"].iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.9))
    p_oil = perm_df.sort_values("Delta Oil Err (%)", ascending=True)
    axes[0].barh(
        p_oil["Short Label"],
        p_oil["Delta Oil Err (%)"],
        xerr=p_oil["Oil Std (%)"],
        color="#dc2626",
        alpha=0.82,
        capsize=3,
    )
    axes[0].axvline(0.0, color="black", linewidth=0.8)
    axes[0].set_title(f"Oil Sensitivity — {model_label} (Base MAE = {base_oil:.1f}%)")
    axes[0].set_xlabel("Increase in Oil Error when Shuffled (% points)")
    axes[0].grid(axis="x", alpha=0.25)

    p_wc = perm_df.sort_values("Delta WC Err (pts)", ascending=True)
    axes[1].barh(
        p_wc["Short Label"],
        p_wc["Delta WC Err (pts)"],
        xerr=p_wc["WC Std (pts)"],
        color="#0d9488",
        alpha=0.82,
        capsize=3,
    )
    axes[1].axvline(0.0, color="black", linewidth=0.8)
    axes[1].set_title(f"Water Cut Sensitivity — {model_label} (Base MAE = {base_wc:.1f} pts)")
    axes[1].set_xlabel("Increase in Water Cut Error when Shuffled (pts)")
    axes[1].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_step7b_horizons(
    hor_df: pd.DataFrame,
    out_path: Path,
    show: bool = False,
) -> None:
    """Plot 7d / 30d / 90d forecast skill decay for all 5 wells."""
    plt = _get_plt(show)
    h_all = hor_df[hor_df["Scope"] == "All 5 wells"].sort_values("Horizon (days)")
    horizons = sorted(h_all["Horizon (days)"].unique().tolist())

    x_labels = []
    for h_val, fs_val in zip(h_all["Horizon (days)"], h_all["Feature_Set"]) if "Feature_Set" in h_all.columns else [(h, "") for h in horizons]:
        fs_s = str(fs_val)
        if fs_s == "v3_crm_physics":
            x_labels.append(f"{int(h_val)}d\n(+physics)")
        elif int(h_val) >= 90 and "Feature_Set" in h_all.columns and fs_s != str(h_all["Feature_Set"].iloc[0]):
            x_labels.append(f"{int(h_val)}d\n(+physics)")
        else:
            x_labels.append(f"{int(h_val)}d")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.7))
    axes[0].plot(h_all["Horizon (days)"], h_all["Oil Naive (%)"], "o:", color="gray", linewidth=1.9, label="Last observed")
    if "Oil CRMP+Koval (%)" in h_all.columns:
        axes[0].plot(h_all["Horizon (days)"], h_all["Oil CRMP+Koval (%)"], "v--", color="#d97706", linewidth=1.9, label="Physics (CRMP+Koval)")
    axes[0].plot(h_all["Horizon (days)"], h_all["Oil Q-HistGBR (%)"], "s-.", color="#7e22ce", linewidth=1.8, label="HistGBR")
    if "Oil Blend (%)" in h_all.columns:
        axes[0].plot(h_all["Horizon (days)"], h_all["Oil Blend (%)"], "^-", color="#0f766e", linewidth=2.2, label="Final ensemble")
    axes[0].set_xticks(horizons)
    axes[0].set_xticklabels(x_labels)
    axes[0].set_xlabel("Forecast horizon (days ahead)")
    axes[0].set_ylabel("Mean well oil error (%)")
    axes[0].set_title("Oil error across horizons (all 5 wells)", fontsize=11, fontweight="bold")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="best", fontsize=8.8)

    axes[1].plot(h_all["Horizon (days)"], h_all["WC Naive (pts)"], "o:", color="gray", linewidth=1.9, label="Last observed")
    if "WC Koval (pts)" in h_all.columns:
        axes[1].plot(h_all["Horizon (days)"], h_all["WC Koval (pts)"], "v--", color="#d97706", linewidth=1.9, label="Physics (CRMP+Koval)")
    axes[1].plot(h_all["Horizon (days)"], h_all["WC Q-HistGBR (pts)"], "s-.", color="#7e22ce", linewidth=1.8, label="HistGBR")
    if "WC Blend (pts)" in h_all.columns:
        axes[1].plot(h_all["Horizon (days)"], h_all["WC Blend (pts)"], "^-", color="#1d4ed8", linewidth=2.2, label="Final ensemble")
    axes[1].set_xticks(horizons)
    axes[1].set_xticklabels(x_labels)
    axes[1].set_xlabel("Forecast horizon (days ahead)")
    axes[1].set_ylabel("Mean water cut error (pts)")
    axes[1].set_title("Water cut error across horizons (all 5 wells)", fontsize=11, fontweight="bold")
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="best", fontsize=8.8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_step6_portfolio_cumulative_mc(
    sim_bundle: Dict[str, Any],
    oof_val_df: Optional[pd.DataFrame],
    out_path: Path,
    show: bool = False,
    blind_val_df: Optional[pd.DataFrame] = None,
) -> None:
    """3-panel diagnostic figure for correlated portfolio cumulative oil P90 / P50 / P10."""
    plt = _get_plt(show)
    from matplotlib.gridspec import GridSpec

    fig = plt.figure(figsize=(15.0, 9.5))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.15, 1.0], hspace=0.33, wspace=0.25)

    # Top panel: cumulative portfolio trajectory
    ax_top = fig.add_subplot(gs[0, :])
    dates = sim_bundle["dates"]
    ax_top.fill_between(
        dates,
        sim_bundle["cum_p90_mc"],
        sim_bundle["cum_p10_mc"],
        color="#2563eb",
        alpha=0.22,
        label=f"Correlated MC P90–P10 ({sim_bundle['p90_mc_total_ksm3']:.1f}–{sim_bundle['p10_mc_total_ksm3']:.1f} kSm³)",
    )
    ax_top.plot(dates, sim_bundle["cum_p50_mc"], color="#1d4ed8", linewidth=2.0, label=f"MC P50 ({sim_bundle['p50_mc_total_ksm3']:.1f} kSm³)")
    ax_top.plot(dates, sim_bundle["cum_actual"], color="black", linewidth=2.0, label=f"Actual ({sim_bundle['actual_total_ksm3']:.1f} kSm³)")
    ax_top.plot(
        dates,
        sim_bundle["cum_naive_p90"],
        color="#6b7280",
        linestyle="--",
        linewidth=1.3,
        label=f"Naive Daily Sum P90–P10 ({sim_bundle['naive_p90_total_ksm3']:.1f}–{sim_bundle['naive_p10_total_ksm3']:.1f} kSm³)",
    )
    ax_top.plot(dates, sim_bundle["cum_naive_p10"], color="#6b7280", linestyle="--", linewidth=1.3)
    ax_top.set_title(
        "Portfolio Cumulative Active-Day Oil — Correlated Monte Carlo vs. Daily Sum",
        fontsize=12,
        fontweight="bold",
    )
    ax_top.set_ylabel("Cumulative Field Oil (kSm³)")
    ax_top.grid(alpha=0.25)
    ax_top.legend(loc="upper left", fontsize=8.8)

    # Bottom-left panel: final cumulative histogram
    ax_hist = fig.add_subplot(gs[1, 0])
    draws = sim_bundle["final_portfolio_draws"]
    ax_hist.hist(draws, bins=38, color="#3b82f6", alpha=0.55, edgecolor="#1e3a8a", linewidth=0.4)
    ax_hist.axvline(
        sim_bundle["p90_mc_total_ksm3"],
        color="#1d4ed8",
        linestyle="--",
        linewidth=1.6,
        label=f"MC P90–P10 ({sim_bundle['p90_mc_total_ksm3']:.1f}–{sim_bundle['p10_mc_total_ksm3']:.1f})",
    )
    ax_hist.axvline(sim_bundle["p10_mc_total_ksm3"], color="#1d4ed8", linestyle="--", linewidth=1.6)
    ax_hist.axvline(sim_bundle["p50_mc_total_ksm3"], color="#1e40af", linestyle="-", linewidth=1.8, label=f"MC P50 ({sim_bundle['p50_mc_total_ksm3']:.1f})")
    ax_hist.axvline(sim_bundle["actual_total_ksm3"], color="black", linestyle="-", linewidth=2.2, label=f"Actual ({sim_bundle['actual_total_ksm3']:.1f})")
    ax_hist.axvline(sim_bundle["naive_p90_total_ksm3"], color="#6b7280", linestyle=":", linewidth=1.4, label="Daily sum P90–P10")
    ax_hist.axvline(sim_bundle["naive_p10_total_ksm3"], color="#6b7280", linestyle=":", linewidth=1.4)
    ax_hist.set_title("Final Portfolio Cumulative Distribution (kSm³)", fontsize=10.5, fontweight="bold")
    ax_hist.set_xlabel("Total Active-Day Oil (kSm³)")
    ax_hist.set_ylabel("Simulated Paths")
    ax_hist.grid(alpha=0.25)
    ax_hist.legend(loc="best", fontsize=8.0)

    # Bottom-right panel: pre-cutoff OOF residual correlation heatmap
    ax_hm = fig.add_subplot(gs[1, 1])
    cm = sim_bundle["corr_model"]
    corr = cm.corr_matrix
    wells = [w.replace("15/9-", "") for w in cm.well_names]
    im = ax_hm.imshow(corr, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax_hm.set_xticks(range(len(wells)))
    ax_hm.set_xticklabels(wells, rotation=25, ha="right", fontsize=8.5)
    ax_hm.set_yticks(range(len(wells)))
    ax_hm.set_yticklabels(wells, fontsize=8.5)
    for i in range(len(wells)):
        for j in range(len(wells)):
            if i == j:
                phi = cm.phi_per_well[cm.well_names[i]]
                if sim_bundle["method"] == "gaussian_ar1_bias" and cm.gamma_per_well:
                    gam = cm.gamma_per_well.get(cm.well_names[i], cm.pooled_gamma)
                    txt = f"φ={phi:.2f}\nγ={gam:.2f}"
                else:
                    txt = f"φ={phi:.2f}"
                color = "white"
            else:
                txt = f"{corr[i, j]:+.2f}"
                color = "black" if abs(corr[i, j]) < 0.6 else "white"
            ax_hm.text(j, i, txt, ha="center", va="center", fontsize=7.6, color=color, fontweight="bold" if i == j else "normal")
    fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04, label="Residual correlation")
    ax_hm.set_title("Cross-well residual correlation (pre-cutoff)", fontsize=10.5, fontweight="bold")

    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_step6c_booked_calendar_oil(
    booked_df: pd.DataFrame,
    out_path: Path,
    show: bool = False,
) -> None:
    """2-panel diagnostic: calendar-day oil comparison + shut-in vs. rate error breakdown."""
    plt = _get_plt(show)
    well_df = booked_df[
        ~booked_df["Well"].astype(str).str.startswith(("FIELD TOTAL", "MEAN |Well Err|"))
    ].copy().reset_index(drop=True)
    tot_rows = booked_df[booked_df["Well"].astype(str).str.startswith("FIELD TOTAL")]

    sel_mode = (
        str(booked_df["Selected_Stage1_Mode"].iloc[0])
        if ("Selected_Stage1_Mode" in booked_df.columns and len(booked_df) > 0)
        else "CV-Selected"
    )
    two_stage_label = "2-stage (60-day uptime)" if sel_mode == "naive_trailing_60d" else f"2-stage ({sel_mode})"

    labels = [str(w).replace("15/9-", "") for w in well_df["Well"]]
    if len(tot_rows) > 0:
        decomp_df = pd.concat([well_df, tot_rows.iloc[[0]]], ignore_index=True)
        d_labels = labels + ["FIELD\nTOTAL"]
    else:
        decomp_df = well_df
        d_labels = labels

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1.15]})

    # Left panel: grouped bars per well (kSm3)
    x = np.arange(len(well_df))
    w_bar = 0.20
    ax0 = axes[0]
    ax0.bar(x - 1.5 * w_bar, well_df["Actual Booked (kSm3)"], width=w_bar, color="#0f172a", label="Actual")
    ax0.bar(x - 0.5 * w_bar, well_df["Naive Booked (kSm3)"], width=w_bar, color="#94a3b8", label="Last observed")
    ax0.bar(x + 0.5 * w_bar, well_df["CV-Selected 2-Stage (kSm3)"], width=w_bar, color="#0f766e", label=two_stage_label)
    ax0.bar(x + 1.5 * w_bar, well_df["ML Hurdle Challenger (kSm3)"], width=w_bar, color="#d97706", alpha=0.88, label="ML hurdle")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels, fontsize=9.5)
    ax0.set_ylabel("Calendar-day oil (kSm³)")
    ax0.set_title("Calendar-day oil by producer", fontsize=11, fontweight="bold")
    ax0.grid(axis="y", alpha=0.25)
    ax0.legend(loc="best", fontsize=8.3)

    # Right panel: horizontal shut-in vs rate error decomposition (kSm3)
    ax1 = axes[1]
    y = np.arange(len(decomp_df))
    h_bar = 0.36
    sh_vals = decomp_df["Shut-In / Uptime Err (kSm3)"].to_numpy(dtype=np.float64)
    rt_vals = decomp_df["Rate Err (kSm3)"].to_numpy(dtype=np.float64)
    sh_shares = decomp_df["Shut-In Err Share (%)"].to_numpy(dtype=np.float64)

    ax1.barh(y - h_bar / 2.0, sh_vals, height=h_bar, color="#2563eb", alpha=0.88, label="Shut-in / uptime error")
    ax1.barh(y + h_bar / 2.0, rt_vals, height=h_bar, color="#dc2626", alpha=0.85, label="Active-day rate error")
    ax1.axvline(0.0, color="black", linewidth=0.9)
    all_vals = np.concatenate([sh_vals, rt_vals]) if len(decomp_df) > 0 else np.array([0.0])
    min_v, max_v = float(np.min(all_vals)), float(np.max(all_vals))
    if min_v >= -8.0 and max_v <= 45.0:
        lo, hi = -10.0, 55.0
    else:
        lo, hi = min(-10.0, min_v * 1.25), max(55.0, max_v * 1.38)
    ax1.set_xlim(lo, hi)
    offset_x = 1.2 if hi <= 60.0 else hi * 0.025
    for yi, sv, rv, share in zip(y, sh_vals, rt_vals, sh_shares):
        pos_x = max(sv, rv, 0.0) + offset_x
        ax1.text(pos_x, yi, f"{share:.0f}% shut-in", va="center", ha="left", fontsize=8.0, color="#334155")
    ax1.set_yticks(y)
    ax1.set_yticklabels(d_labels, fontsize=9.2)
    ax1.invert_yaxis()
    ax1.set_xlabel("Calendar-day oil error (kSm³, forecast − actual)")
    ax1.set_title("Error breakdown: shut-in vs. rate", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(loc="best", fontsize=8.3)

    fig.suptitle(
        "Calendar-day oil and error breakdown",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_crmp_connectivity(
    params_df: pd.DataFrame,
    out_path: Path,
    show: bool = False,
) -> None:
    """2-panel CRMP diagnostic: injector-producer allocation heatmap + drainage time constants."""
    plt = _get_plt(show)
    f_cols = [c for c in params_df.columns if c.startswith("f_")]
    producers = params_df["producer"].astype(str).tolist()
    mat = params_df[f_cols].to_numpy(dtype=np.float64) if f_cols else np.zeros((len(producers), 1))
    fit_cutoff = str(params_df["fit_cutoff"].iloc[0]) if ("fit_cutoff" in params_df.columns and len(params_df) > 0) else ""

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), gridspec_kw={"width_ratios": [1.05, 1.25]})

    ax_hm = axes[0]
    im = ax_hm.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    x_labels = []
    for ci, fc in enumerate(f_cols):
        col_sum = float(mat[:, ci].sum())
        tag = fc[2:]
        x_labels.append(f"{tag}\n(sum={col_sum:.2f})")
    ax_hm.set_xticks(range(len(f_cols)))
    ax_hm.set_xticklabels(x_labels, fontsize=9.5, fontweight="bold")
    ax_hm.set_yticks(range(len(producers)))
    ax_hm.set_yticklabels([p.replace("15/9-", "") for p in producers], fontsize=9.5)
    for i in range(len(producers)):
        for j in range(len(f_cols)):
            v = mat[i, j]
            color = "white" if v >= 0.55 else "#0f172a"
            ax_hm.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9.5, color=color, fontweight="bold")
    fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04, label="Allocation factor")
    ax_hm.set_title("Injector-to-producer allocation", fontsize=11, fontweight="bold")

    ax_tau = axes[1]
    y_pos = np.arange(len(producers))
    taus = params_df["tau_days"].to_numpy(dtype=np.float64)
    j_vals = params_df["J_bhp"].to_numpy(dtype=np.float64) if "J_bhp" in params_df.columns else np.zeros(len(producers))
    colors = ["#0284c7" if j > 0 else "#64748b" for j in j_vals]
    bars = ax_tau.barh(y_pos, taus, color=colors, alpha=0.88, edgecolor="#0f172a", linewidth=0.5)
    ax_tau.set_yticks(y_pos)
    ax_tau.set_yticklabels([p.replace("15/9-", "") for p in producers], fontsize=9.5)
    ax_tau.invert_yaxis()
    max_tau = max(float(np.max(taus)) if len(taus) > 0 else 100.0, 50.0)
    ax_tau.set_xlim(0.0, max_tau * 1.65)
    for bar, tau_v, j_v in zip(bars, taus, j_vals):
        lbl = f"{tau_v:.0f} d" if j_v > 0 else f"{tau_v:.0f} d (no downhole gauge)"
        ax_tau.text(
            float(bar.get_width()) + max_tau * 0.025,
            bar.get_y() + bar.get_height() / 2.0,
            lbl,
            va="center",
            fontsize=8.6,
            color="#0f172a",
        )
    ax_tau.set_xlabel("Drainage time constant (days)")
    ax_tau.set_title("Drainage time constant", fontsize=11, fontweight="bold")
    ax_tau.grid(axis="x", alpha=0.25)

    fig.suptitle(
        f"Volve field — pre-cutoff CRMP connectivity (< {fit_cutoff})",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
