"""CI-safe drift guard ensuring README headline metrics and local links stay synchronized."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

import volve

REPO_ROOT = Path(__file__).resolve().parents[1]
README_PATH = REPO_ROOT / "README.md"
RESULTS_PATH = REPO_ROOT / "docs/RESULTS.md"


def _load_readme() -> str:
    return README_PATH.read_text(encoding="utf-8")


def _load_results() -> str:
    return RESULTS_PATH.read_text(encoding="utf-8")


def test_readme_volve_headline_metrics_match_csvs() -> None:
    readme = _load_readme()

    sb5 = pd.read_csv(REPO_ROOT / "outputs/tables/test_scoreboard.csv").set_index("Well")
    sb6 = pd.read_csv(REPO_ROOT / "outputs/tables/calibration_scoreboard.csv").set_index("Well")
    boot = pd.read_csv(REPO_ROOT / "outputs/tables/bootstrap_cis.csv").set_index("Metric")
    cum = pd.read_csv(REPO_ROOT / "outputs/tables/cumulative_active_oil.csv").set_index("Well")
    mc = pd.read_csv(REPO_ROOT / "outputs/tables/portfolio_mc.csv").set_index("Well")
    bk = pd.read_csv(REPO_ROOT / "outputs/tables/calendar_oil_summary.csv").set_index("Well")
    hor = pd.read_csv(REPO_ROOT / "outputs/tables/horizon_benchmark.csv")

    boot_diff = boot.loc["Oil Naive - P50 Margin (% pts)"]
    results_doc = _load_results()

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
        # 30-day CQR+ACI coverages (calibrated & raw) and oil/WC width tradeoff
        f"{sb6.loc['MEAN (All 5 wells)', 'Oil Cov CQR (%)']:.1f}%",
        f"{sb6.loc['MEAN (All 5 wells)', 'WC Cov CQR (%)']:.1f}%",
        f"{sb6.loc['MEAN (All 5 wells)', 'Oil Cov Raw (%)']:.1f}%",
        f"{sb6.loc['MEAN (All 5 wells)', 'WC Cov Raw (%)']:.1f}%",
        f"{sb6.loc['MEAN (All 5 wells)', 'Oil Width Raw (Sm3/d)']:.1f}",
        f"{sb6.loc['MEAN (All 5 wells)', 'Oil Width CQR (Sm3/d)']:.1f}",
        # Paired bootstrap improvement CI bounds
        f"{boot_diff['CI_95_Low']:.2f}",
        f"{boot_diff['CI_95_High']:.2f}",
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

    results_expected = [
        f"{boot_diff['Estimate']:+.2f} pts",
        f"{boot_diff['CI_95_Low']:+.2f}",
        f"{boot_diff['CI_95_High']:+.2f}",
    ]
    results_missing = [tok for tok in results_expected if tok not in results_doc]
    assert not results_missing, f"Volve RESULTS.md bootstrap CI drifted from CSVs: {results_missing}"

    # v0.8.0 coupled calendar-day MC, 90d paired horizon CIs, and 5-origin backtest drift guards
    cal_mc = pd.read_csv(REPO_ROOT / "outputs/tables/calendar_portfolio_mc.csv").set_index("Well")
    cal_mc_tot = cal_mc.loc["FIELD TOTAL (5 wells)"]
    cal_mc_band = f"{cal_mc_tot['MC P90 (kSm3)']:.1f}–{cal_mc_tot['MC P10 (kSm3)']:.1f} kSm³"
    assert cal_mc_band in readme, f"README missing calendar MC P90-P10 band: {cal_mc_band}"
    assert f"{cal_mc_tot['MC P90 (kSm3)']:.1f} – {cal_mc_tot['MC P10 (kSm3)']:.1f}" in results_doc

    hboot = pd.read_csv(REPO_ROOT / "outputs/tables/horizon_bootstrap_cis.csv")
    hb90_oil = hboot[
        (hboot["Horizon (days)"] == 90) & (hboot["Scope"] == "All 5 wells") & (hboot["Metric"].str.startswith("Oil"))
    ].iloc[0]
    hb90_wc = hboot[
        (hboot["Horizon (days)"] == 90) & (hboot["Scope"] == "All 5 wells") & (hboot["Metric"].str.startswith("WC"))
    ].iloc[0]
    for doc_name, doc_txt in (("README.md", readme), ("docs/RESULTS.md", results_doc)):
        for tok in (
            f"{hb90_oil['CI_95_Low']:+.2f}",
            f"{hb90_oil['CI_95_High']:+.2f}",
            f"{hb90_wc['CI_95_Low']:+.2f}",
            f"{hb90_wc['CI_95_High']:+.2f}",
        ):
            assert tok in doc_txt, f"{doc_name} missing 90d paired bootstrap CI token: {tok}"

    mo = pd.read_csv(REPO_ROOT / "outputs/tables/multi_origin_backtest.csv")
    oil_wins = int((mo["oil_margin_pct"] > 0.0).sum())
    wc_wins = int((mo["wc_margin_pts"] > 0.0).sum())
    n_orig = len(mo)
    assert f"{oil_wins}/{n_orig}" in readme and f"{wc_wins}/{n_orig}" in readme
    assert f"{oil_wins}/{n_orig}" in results_doc and f"{wc_wins}/{n_orig}" in results_doc


def test_readme_norne_headline_metrics_match_csvs() -> None:
    readme = _load_readme()

    n1 = pd.read_csv(REPO_ROOT / "outputs/norne/open_loop_scoreboard.csv").set_index("case_name")
    n2 = pd.read_csv(REPO_ROOT / "outputs/norne/rolling_scoreboard.csv")
    n2_1 = n2[n2["horizon_months"] == 1].set_index("case_name")
    n2_3 = n2[n2["horizon_months"] == 3].set_index("case_name")

    expected_tokens = [
        # Mode 1 observed field oil
        f"{n1.loc['opm_blind_bhp_frozen_inj', 'field_cum_oil_obs_ksm3']:,.1f} kSm³",
        # Mode 1 OPM Flow vs CRMP+Koval (including all-10 water cut)
        f"{n1.loc['opm_blind_bhp_frozen_inj', 'oil_wape_continuous_pct']:.1f}%",
        f"{n1.loc['opm_blind_bhp_frozen_inj', 'wc_mae_continuous_pts']:.1f}",
        f"{n1.loc['opm_blind_bhp_frozen_inj', 'wc_mean_error_pts']:.1f}",
        f"{n1.loc['opm_blind_bhp_frozen_inj', 'field_cum_oil_err_pct']:+.1f}%",
        f"{n1.loc['opm_oracle_inj_bhp', 'field_cum_oil_err_pct']:+.1f}%",
        f"{n1.loc['crmp_koval_open_loop_frozen_inj', 'oil_wape_continuous_pct']:.1f}%",
        f"{n1.loc['crmp_koval_open_loop_frozen_inj', 'wc_mae_continuous_pts']:.1f}",
        f"{n1.loc['crmp_koval_open_loop_frozen_inj', 'wc_mean_error_pts']:.1f}",
        f"{n1.loc['crmp_koval_open_loop_frozen_inj', 'field_cum_oil_err_pct']:+.1f}%",
        f"{n1.loc['crmp_koval_open_loop_frozen_inj', 'total_runtime_sec']:.2f} s",
        # Mode 2 1-month and 3-month continuous oil WAPE and key expanded rows
        f"{n2_1.loc['rolling_dca', 'oil_wape_continuous_pct']:.1f}%",
        f"{n2_3.loc['rolling_dca', 'oil_wape_continuous_pct']:.1f}%",
        f"{n2_3.loc['Q-HistGBR', 'oil_wape_continuous_pct']:.1f}%",
        f"{n2_3.loc['Q-GRU', 'wc_mae_continuous_pts']:.1f}",
        f"{n2_1.loc['Blend (50/25/25)', 'oil_wape_continuous_pct']:.1f}%",
        f"{n2_3.loc['Blend (50/25/25)', 'oil_wape_continuous_pct']:.1f}%",
    ]
    missing = [tok for tok in expected_tokens if tok not in readme]
    assert not missing, f"Norne README metrics drifted from CSVs: {missing}"


def test_readme_egg_and_foundation_metrics_match_csvs() -> None:
    readme = _load_readme()
    results = _load_results()

    m1 = pd.read_csv(REPO_ROOT / "outputs/egg/egg_mode1_scoreboard.csv").set_index("case")
    m2 = pd.read_csv(REPO_ROOT / "outputs/egg/egg_mode2_scoreboard.csv")
    h90 = pd.read_csv(REPO_ROOT / "outputs/egg/egg_mode2_h90_exact_parity.csv").set_index("model")
    mc = pd.read_csv(REPO_ROOT / "outputs/egg/egg_portfolio_mc.csv").set_index("horizon")
    fc = pd.read_csv(REPO_ROOT / "outputs/tables/foundation_challenger.csv")

    # Conserved observed cumulative oil
    obs_m1 = m1["field_cum_oil_obs_ksm3"]
    assert obs_m1.max() - obs_m1.min() <= 1e-3
    obs_str = f"{obs_m1.iloc[0]:.1f} kSm³"
    assert obs_str in readme and obs_str in results

    # Mode 1 headlines
    m1_tokens = [
        f"{m1.loc['OPM Oracle-Geology', 'oil_wape_pct']:.1f}%",
        f"{m1.loc['OPM Pre-T_cut Posterior (N=20)', 'oil_wape_pct']:.1f}%",
        f"{m1.loc['OPM Prior (N=20)', 'oil_wape_pct']:.1f}%",
        f"{m1.loc['Arps DCA', 'oil_wape_pct']:.1f}%",
        f"{m1.loc['CRMP + Koval', 'oil_wape_pct']:.1f}%",
    ]
    for doc_name, doc in (("README.md", readme), ("docs/RESULTS.md", results)):
        missing = [t for t in m1_tokens if t not in doc]
        assert not missing, f"{doc_name} missing Egg Mode 1 tokens: {missing}"

    # Mode 2 + Exact H=90d parity + Portfolio MC
    m2_30 = m2[m2["horizon_days"] == 30].set_index("model")
    m2_90 = m2[m2["horizon_days"] == 90].set_index("model")
    m2_tokens = [
        f"{m2_30.loc['Q-HistGBR', 'oil_wape_pct']:.1f}%",
        f"{m2_90.loc['Q-HistGBR', 'oil_wape_pct']:.1f}%",
        f"{m2_30.loc['Ensemble (50/25/25) CQR+ACI', 'oil_wape_pct']:.1f}%",
        f"{m2_90.loc['Ensemble (50/25/25) CQR+ACI', 'oil_wape_pct']:.1f}%",
        f"{h90.loc['OPM Rolling 90d Posterior (exact H=90d)', 'oil_wape_pct']:.1f}%",
        f"{mc.loc['H=30d', 'mc_cum_oil_p90_ksm3']:.1f}–{mc.loc['H=30d', 'mc_cum_oil_p10_ksm3']:.1f}",
        f"{mc.loc['H=90d', 'mc_cum_oil_p90_ksm3']:.1f}–{mc.loc['H=90d', 'mc_cum_oil_p10_ksm3']:.1f}",
    ]
    for doc_name, doc in (("README.md", readme), ("docs/RESULTS.md", results)):
        missing = [t for t in m2_tokens if t not in doc]
        assert not missing, f"{doc_name} missing Egg Mode 2/MC tokens: {missing}"

    # Foundation challenger headline tokens (tiny / base / large on Egg & Volve)
    fc_idx = fc.set_index(["benchmark", "model_tag", "horizon_days"])
    fc_tokens = [
        f"{fc_idx.loc[('egg_mode2', 'chronos-3-tiny', 30), 'oil_wape_pct']:.1f}%",
        f"{fc_idx.loc[('egg_mode2', 'chronos-3-base', 30), 'oil_wape_pct']:.1f}%",
        f"{fc_idx.loc[('egg_mode2', 'chronos-3-large', 30), 'oil_wape_pct']:.1f}%",
        f"{fc_idx.loc[('volve_blind', 'chronos-3-tiny', 30), 'oil_wape_pct']:.1f}%",
        f"{fc_idx.loc[('volve_blind', 'chronos-3-base', 90), 'oil_wape_pct']:.1f}%",
        f"{fc_idx.loc[('volve_blind', 'chronos-3-large', 30), 'oil_wape_pct']:.1f}%",
    ]
    for doc_name, doc in (("README.md", readme), ("docs/RESULTS.md", results)):
        missing = [t for t in fc_tokens if t not in doc]
        assert not missing, f"{doc_name} missing Foundation challenger tokens: {missing}"


def test_readme_egg_opt_metrics_match_csvs() -> None:
    readme = _load_readme()
    results = _load_results()

    sb = pd.read_csv(REPO_ROOT / "outputs/egg/egg_opt_scoreboard.csv")
    assert len(sb) == 12, f"Expected 12 rows (6 policies x 2 cutoffs), got {len(sb)}"
    assert (sb["pre_tcut_drift_ksm3"] <= 1e-3).all(), "Pre-T_cut cumulative oil drift exceeded 1e-3 kSm3"

    idx = sb.set_index(["t_cut_days", "policy"])
    p_froz = "Frozen Pre-T_cut"
    p_p90_k1 = "CRMP+Gentil P90-Aware Opt (lambda=0.5, VRR=1, K=1)"
    p_p90_k4 = "CRMP+Gentil P90-Aware Staged Opt (lambda=0.5, VRR=1, K=4)"
    p_npv = "CRMP+Gentil P90-Aware NPV Opt (lambda=0.5, c_w=0.05, K=1)"

    expected_tokens = [
        f"{idx.loc[(2160, p_froz), 'cum_oil_ksm3']:.2f}",
        f"{idx.loc[(2160, p_p90_k1), 'cum_oil_ksm3']:.2f}",
        f"{idx.loc[(2160, p_p90_k1), 'delta_oil_pct']:+.2f}%",
        f"{idx.loc[(2160, p_p90_k1), 'delta_oil_ksm3']:+.2f}",
        f"{idx.loc[(2160, p_npv), 'delta_npv_ksm3']:+.2f}",
        f"{idx.loc[(1440, p_froz), 'cum_oil_ksm3']:.2f}",
        f"{idx.loc[(1440, p_p90_k4), 'cum_oil_ksm3']:.2f}",
        f"{idx.loc[(1440, p_p90_k4), 'delta_oil_pct']:+.2f}%",
        f"{idx.loc[(1440, p_p90_k4), 'delta_oil_ksm3']:+.2f}",
        f"{idx.loc[(1440, p_npv), 'delta_npv_ksm3']:+.2f}",
        f"{idx.loc[(2160, p_npv), 'delta_wat_pct']:+.1f}%",
    ]
    for doc_name, doc in (("README.md", readme), ("docs/RESULTS.md", results)):
        missing = [tok for tok in expected_tokens if tok not in doc]
        assert not missing, f"{doc_name} missing Egg optimization tokens: {missing}"


def test_readme_local_links_and_images_exist() -> None:
    doc_paths = [
        README_PATH,
        REPO_ROOT / "docs/RESULTS.md",
        REPO_ROOT / "docs/CUSTOM_FIELD.md",
        REPO_ROOT / "docs/ARCHITECTURE.md",
        REPO_ROOT / "docs/DECISIONS.md",
    ]
    docs_index = REPO_ROOT / "docs/README.md"
    if docs_index.exists():
        doc_paths.append(docs_index)
    broken: list[str] = []
    for doc in doc_paths:
        assert doc.exists(), f"Missing documentation file: {doc.relative_to(REPO_ROOT)}"
        text = re.sub(r"```.*?```", "", doc.read_text(encoding="utf-8"), flags=re.DOTALL)
        text = re.sub(r"`[^`\n]*`", "", text)
        links = re.findall(r"\]\(([^)\s]+)\)", text)
        for lnk in links:
            if lnk.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target = lnk.split("#", 1)[0]
            if target and not (doc.parent / target).exists():
                broken.append(f"{doc.relative_to(REPO_ROOT)} -> {lnk}")
    assert not broken, f"Broken local links/images: {broken}"


def test_readme_has_local_links() -> None:
    links = re.findall(r"\]\(([^)#\s]+)\)", _load_readme())
    local_links = [lnk for lnk in links if not lnk.startswith(("http://", "https://", "mailto:"))]
    assert local_links, "Expected at least one local markdown link in README.md"


def test_readme_no_broken_markdown_tables() -> None:
    lines = _load_readme().splitlines()
    violations: list[str] = []
    fence_char: str | None = None
    fence_len = 0
    prev_was_table = False

    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        fence_match = re.match(r"^(`{3,}|~{3,})(.*)$", stripped)

        if fence_char is not None:
            if (
                fence_match
                and fence_match.group(1)[0] == fence_char
                and len(fence_match.group(1)) >= fence_len
                and not fence_match.group(2).strip()
            ):
                fence_char = None
                fence_len = 0
            prev_was_table = False
            continue

        is_table_row = len(stripped) >= 2 and stripped.startswith("|") and stripped.endswith("|")
        if prev_was_table and stripped and not is_table_row:
            violations.append(
                f"README.md:{lineno}: non-blank non-table line immediately follows table row: {stripped!r}"
            )

        if fence_match and (fence_match.group(1)[0] == "~" or "`" not in fence_match.group(2)):
            fence_char = fence_match.group(1)[0]
            fence_len = len(fence_match.group(1))
            prev_was_table = False
            continue

        prev_was_table = is_table_row

    assert not violations, "Broken Markdown tables detected:\n" + "\n".join(violations)


def _extract_pyproject_version(pyproject_text: str) -> str:
    in_project = False
    for line in pyproject_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_project = stripped == "[project]"
            continue
        if in_project:
            match = re.match(r'^version\s*=\s*["\']([^"\']+)["\']\s*(?:#.*)?$', stripped)
            if match:
                return match.group(1)
    raise AssertionError("Could not find [project] version in pyproject.toml")


def test_version_metadata_in_sync() -> None:
    pkg_version = volve.__version__
    assert isinstance(pkg_version, str) and pkg_version.strip(), "volve.__version__ must be a non-empty string"

    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    pyproject_version = _extract_pyproject_version(pyproject_text)

    citation_text = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    citation_match = re.search(r'^version:\s*["\']?([^\s"\'#]+)["\']?\s*(?:#.*)?$', citation_text, flags=re.MULTILINE)
    assert citation_match is not None, "Could not find version in CITATION.cff"
    citation_version = citation_match.group(1)

    assert pkg_version == pyproject_version == citation_version, (
        f"Version mismatch: volve.__version__={pkg_version!r}, "
        f"pyproject.toml={pyproject_version!r}, CITATION.cff={citation_version!r}"
    )
