"""CI-safe drift guard ensuring README headline metrics and local links stay synchronized."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
README_PATH = REPO_ROOT / "README.md"


def _load_readme() -> str:
    return README_PATH.read_text(encoding="utf-8")


def test_readme_volve_headline_metrics_match_csvs() -> None:
    readme = _load_readme()

    sb5 = pd.read_csv(REPO_ROOT / "outputs/tables/step5_scoreboard.csv").set_index("Well")
    sb6 = pd.read_csv(REPO_ROOT / "outputs/tables/step6_scoreboard.csv").set_index("Well")
    cum = pd.read_csv(REPO_ROOT / "outputs/tables/step6_cumulative.csv").set_index("Well")
    mc = pd.read_csv(REPO_ROOT / "outputs/tables/step6_portfolio_mc.csv").set_index("Well")
    bk = pd.read_csv(REPO_ROOT / "outputs/tables/step6c_booked_calendar_oil.csv").set_index("Well")
    hor = pd.read_csv(REPO_ROOT / "outputs/tables/step7b_horizons.csv")

    h7 = hor[(hor["Horizon (days)"] == 7) & (hor["Scope"] == "All 5 wells")].iloc[0]
    h90 = hor[(hor["Horizon (days)"] == 90) & (hor["Scope"] == "All 5 wells")].iloc[0]
    mc_tot = mc.loc["FIELD TOTAL (5 wells)"]
    cum_tot = cum.loc["FIELD TOTAL (5 wells)"]
    bk_tot = bk.loc["FIELD TOTAL (5 wells)"]
    bk_abs = bk.loc["MEAN |Well Err| (5 wells)"]

    expected_tokens = [
        # 7-day oil WAPE & water-cut MAE (all 5 wells)
        f"{h7['Oil Naive (%)']:.1f}%",
        f"{h7['Oil CRMP+Koval (%)']:.1f}%",
        f"{h7['Oil Blend (%)']:.1f}%",
        f"{h7['WC Naive (pts)']:.1f}",
        f"{h7['WC Koval (pts)']:.1f}",
        f"{h7['WC Blend (pts)']:.1f}",
        # 30-day oil WAPE & water-cut MAE (all 5 wells + continuous 4 + rolling DCA)
        f"{sb5.loc['MEAN (All 5 wells)', 'Oil Naive (%)']:.1f}%",
        f"{sb5.loc['MEAN (All 5 wells)', 'Oil CRMP+Koval (%)']:.1f}%",
        f"{sb5.loc['MEAN (All 5 wells)', 'Oil P50 Ens (%)']:.1f}%",
        f"{sb5.loc['MEAN (All 5 wells)', 'WC Naive (pts)']:.1f}",
        f"{sb5.loc['MEAN (All 5 wells)', 'WC Koval (pts)']:.1f}",
        f"{sb5.loc['MEAN (All 5 wells)', 'WC P50 Ens (pts)']:.1f}",
        f"{sb5.loc['MEAN (Continuous)', 'Oil P50 Ens (%)']:.1f}%",
        f"{sb5.loc['MEAN (Continuous)', 'Oil Naive (%)']:.1f}%",
        f"{sb5.loc['MEAN (All 5 wells)', 'Oil Rolling DCA (%)']:.1f}%",
        f"{sb5.loc['MEAN (Continuous)', 'Oil Rolling DCA (%)']:.1f}%",
        # 90-day oil WAPE & water-cut MAE (all 5 wells)
        f"{h90['Oil Naive (%)']:.1f}%",
        f"{h90['Oil CRMP+Koval (%)']:.1f}%",
        f"{h90['Oil Blend (%)']:.1f}%",
        f"{h90['WC Naive (pts)']:.1f}",
        f"{h90['WC Koval (pts)']:.1f}",
        f"{h90['WC Blend (pts)']:.1f}",
        # 30-day CQR+ACI coverages (calibrated & raw)
        f"{sb6.loc['MEAN (All 5 wells)', 'Oil Cov CQR (%)']:.1f}%",
        f"{sb6.loc['MEAN (All 5 wells)', 'WC Cov CQR (%)']:.1f}%",
        f"{sb6.loc['MEAN (All 5 wells)', 'Oil Cov Raw (%)']:.1f}%",
        f"{sb6.loc['MEAN (All 5 wells)', 'WC Cov Raw (%)']:.1f}%",
        # Active-day cumulative + MC P90-P10 bounds + width reduction
        f"{cum_tot['P50 (kSm3)']:.1f} kSm³",
        f"{cum_tot['Actual (kSm3)']:.1f} kSm³",
        f"{cum_tot['P50 Err (%)']:+.1f}%",
        f"{mc_tot['P90_mc (kSm3)']:.1f}–{mc_tot['P10_mc (kSm3)']:.1f} kSm³",
        f"{mc_tot['Width_Reduction (%)']:.1f}%",
        # Calendar-day oil totals + mean abs well error
        f"{bk_tot['CV-Selected 2-Stage (kSm3)']:.1f} kSm³",
        f"{bk_tot['Actual Booked (kSm3)']:.1f} kSm³",
        f"{bk_tot['CV-Selected Err (%)']:+.1f}%",
        f"{bk_abs['CV-Selected Err (%)']:.1f}%",
        f"{bk_abs['Naive Err (%)']:.1f}%",
    ]
    missing = [tok for tok in expected_tokens if tok not in readme]
    assert not missing, f"Volve README metrics drifted from CSVs: {missing}"


def test_readme_norne_headline_metrics_match_csvs() -> None:
    readme = _load_readme()

    n1 = pd.read_csv(REPO_ROOT / "outputs/phase3b_norne/norne_mode1_open_loop_scoreboard.csv").set_index("case_name")
    n2 = pd.read_csv(REPO_ROOT / "outputs/phase3b_norne/norne_mode2_rolling_scoreboard.csv")
    n2_1 = n2[n2["horizon_months"] == 1].set_index("case_name")
    n2_3 = n2[n2["horizon_months"] == 3].set_index("case_name")

    expected_tokens = [
        # Mode 1 observed field oil
        f"{n1.loc['opm_blind_bhp_frozen_inj', 'field_cum_oil_obs_ksm3']:,.1f} kSm³",
        # Mode 1 OPM Flow vs CRMP+Koval
        f"{n1.loc['opm_blind_bhp_frozen_inj', 'oil_wape_continuous_pct']:.1f}%",
        f"{n1.loc['opm_blind_bhp_frozen_inj', 'wc_mae_continuous_pts']:.1f}",
        f"{n1.loc['opm_blind_bhp_frozen_inj', 'field_cum_oil_err_pct']:+.1f}%",
        f"{n1.loc['opm_oracle_inj_bhp', 'field_cum_oil_err_pct']:+.1f}%",
        f"{n1.loc['crmp_koval_open_loop_frozen_inj', 'oil_wape_continuous_pct']:.1f}%",
        f"{n1.loc['crmp_koval_open_loop_frozen_inj', 'wc_mae_continuous_pts']:.1f}",
        f"{n1.loc['crmp_koval_open_loop_frozen_inj', 'field_cum_oil_err_pct']:+.1f}%",
        f"{n1.loc['crmp_koval_open_loop_frozen_inj', 'total_runtime_sec']:.2f} s",
        # Mode 2 1-month and 3-month continuous oil WAPE
        f"{n2_1.loc['rolling_dca', 'oil_wape_continuous_pct']:.1f}%",
        f"{n2_3.loc['rolling_dca', 'oil_wape_continuous_pct']:.1f}%",
        f"{n2_1.loc['Blend (50/25/25)', 'oil_wape_continuous_pct']:.1f}%",
        f"{n2_3.loc['Blend (50/25/25)', 'oil_wape_continuous_pct']:.1f}%",
        f"{n2_1.loc['rolling_naive', 'oil_wape_continuous_pct']:.1f}%",
        f"{n2_3.loc['rolling_naive', 'oil_wape_continuous_pct']:.1f}%",
    ]
    missing = [tok for tok in expected_tokens if tok not in readme]
    assert not missing, f"Norne README metrics drifted from CSVs: {missing}"


def test_readme_local_links_and_images_exist() -> None:
    readme = _load_readme()
    links = re.findall(r"\]\(([^)#]+)\)", readme)
    local_links = [lnk for lnk in links if not lnk.startswith(("http://", "https://", "mailto:"))]
    assert local_links, "Expected at least one local markdown link in README.md"
    broken = [lnk for lnk in local_links if not (REPO_ROOT / lnk).exists()]
    assert not broken, f"Broken local links/images in README.md: {broken}"
