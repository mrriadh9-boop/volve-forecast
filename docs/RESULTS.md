# Detailed Results & Benchmark Reference

This document holds the full per-well tables, cross-validation logs, metric definitions, and diagnostics behind [README.md](../README.md). All Volve metrics reflect the `v0.6.0` canonical run (`joint_v1_baseline` at 7d and 30d; `joint_v3_crm_koval_resid` at 90d), and all Norne metrics reflect `outputs/phase3b_norne/`.

---

## 1. Metric Definitions & Accounting Conventions

- **Oil Mean Error (%)** (unweighted macro well-mean of per-well WAPE):
  $$\text{Oil Mean Error (\%)} = \frac{1}{|W|} \sum_{w \in W} \left( \frac{\sum_{i \in w} |y_i - \hat{y}_i|}{\sum_{i \in w} y_i} \times 100 \right) = \frac{1}{|W|} \sum_{w \in W} \left( \frac{\text{MAE}_w}{\bar{y}_w} \times 100 \right)$$
  Every well receives equal weight (`1/5` across all 5 wells, `1/4` across the 4 continuous wells). This is not micro row-mean MAPE or sMAPE.
- **Water Cut Mean Error (pts)** (unweighted macro well-mean MAE in percentage points):
  $$\text{WC Mean Error (pts)} = \frac{1}{|W|} \sum_{w \in W} \left( \frac{100}{N_w} \sum_{i \in w} |w_i - \hat{w}_i| \right)$$
- **Active-Day 24h-Equivalent (Step 6B) vs. Calendar-Day Booked Oil (Step 6C):** Step 6B sums 24h-normalized deliverability (`oil_24h`) on active days (`ON_STREAM_HRS >= 6.0` and `BORE_OIL_VOL > 0`, 1,724 rows, `722.9 kSm³`). Step 6C multiplies Stage-1 predicted uptime by Stage-2 deliverability across all 2,226 post-cutoff calendar days (`727.4 kSm³` booked), with exact decomposition:
  $$\underbrace{\hat{u}_i \hat{r}_i - u_i r_i}_{\text{Total Booked Err}} = \underbrace{(\hat{u}_i - u_i)\hat{r}_i}_{\text{Shut-In / Uptime Err}} + \underbrace{u_i(\hat{r}_i - r_i)}_{\text{Active-Day Rate Err}}$$
- **Winkler Interval Score** (lower is sharper and better covered, $\alpha = 0.20$):
  $$S_\alpha(l, u; y) = (u - l) + \frac{2}{\alpha}(l - y)_+ + \frac{2}{\alpha}(y - u)_+$$
  Evaluated in log-space for oil (`log(max(q, 1.0))`) and linear `[0, 1]` space for water cut.

---

## 2. Volve Headline Summary & Comparison With Earlier Ablation (`v0.6.0` vs. `v0.4.0`)

Test split: `>= 2015-06-01` (1,724 active well-days, 2,226 calendar well-days), 30-day horizon.

| Metric | Naive Baseline | `v0.4.0` Ablation | `v0.6.0` Canonical (`50/25/25`) | `v0.6.0` 95% Block-Bootstrap CI |
| :--- | :---: | :---: | :---: | :---: |
| Oil Mean Error - All 5 Wells (1,724 active days) | 20.56% | 17.40% | 17.91% (+2.65 pts vs. Naive) | 15.45% - 21.10% |
| Oil Mean Error - Continuous (4 wells) | 15.66% | 12.86% | 13.15% | 11.74% - 14.54% |
| Oil Mean Error - Cyclic (`15/9-F-1 C`) | 40.17% | 35.54% | 36.96% (HistGBR: 33.87%) | - |
| Water Cut Mean Error - All 5 Wells | 3.97 pts | 3.25 pts | 3.26 pts | 2.85 - 3.73 pts |
| CQR + ACI Oil Coverage (target 80%) | - | 75.77% (Winkler 1.126, W 285.7) | 75.67% (raw 68.2%, W 300.0 Sm³/d, Winkler 1.112) | 71.84% - 79.64% |
| CQR + ACI WC Coverage (target 80%) | - | 78.48% (Winkler 0.211, W 13.7) | 77.89% (raw 64.8%, W 12.7 pts, Winkler 0.204) | 72.92% - 82.12% |
| Active-Day Cum Oil (Actual 722.9 kSm³) | +10.12% (796.1) | +5.14% (760.1) | +5.63% (763.6 kSm³) | +3.45% - +7.90% |
| Correlated Portfolio MC P90-P10 (kSm³) | - | 700.5 - 833.0 (-71.7% W, -0.07% drift) | 699.5 - 849.1 (P50 764.8, drift +0.15%, Actual IN, 5/5 IN, -69.3% W) | - |
| Calendar-Day Booked Oil (2,226 days, Actual 727.4 kSm³) | +12.03% (Mean Abs 14.01%) | +7.73% (11.35%) | +8.39% (788.4 kSm³, Mean Abs 12.93%) | - |

`v0.4.0` (`17.40%` Oil / `3.25 pts` WC) used a feature-pruning preset informed by an earlier run and is kept as a historical ablation. `v0.6.0` (`17.91%` Oil / `3.26 pts` WC) derives all pruning candidates strictly inside pre-cutoff cross-validation (`< 2015-06-01`). It achieves sharper CQR Winkler scores (`1.112` / `0.204` vs. `1.126` / `0.211`), lower standalone CRMP+Koval oil error (`21.76%` vs. `22.99%` at 30d; `21.04%` vs. `25.89%` on `15/9-F-12`; `35.62%` vs. `39.99%` at 90d), and slightly better standalone Koval water cut at 90d (`6.26` vs. `6.36 pts`).

---

## 3. Volve Pre-Cutoff Cross-Validation (`< 2015-06-01`, 3 Expanding Folds)

All design choices, physics parameters, scalers, uptime models, and calibration settings are fit strictly before `2015-06-01` (and before each fold's validation start date inside CV).

- **Locked baseline selections:** `target_mode = median_log1p`, `model_family = blend_all` (50% GRU, 25% TCN, 25% HistGBR), and symmetric CQR+ACI (`aci_gamma = 0.01`, `min_hist = 15`, `max_hist = 60`, causal validation warmup).
- **Rejected calibration variant:** Asymmetric two-sided CQR+ACI was rejected on pre-cutoff Fold 3 OOF because Bonferroni (`alpha / 2`) widened oil bands from `805.1` to `1,142.1 Sm³/d` and degraded oil Winkler from `1.230` to `1.526` (WC Winkler `0.269` to `0.299`).
- **Stage-1 Uptime CV (`../outputs/tables/uptime_cv.csv`, 1,365 calendar OOF rows):**
  - `naive_trailing_60d` (selected): RMSE `32.30 pts`, MAE `23.81 pts`, Brier `0.140`, Bias `-0.47%`
  - `naive_trailing_30d`: RMSE `34.41 pts`, MAE `24.09 pts`, Brier `0.160`, Bias `-1.36%`
  - `hurdle_cls_cond`: RMSE `38.46 pts`, MAE `28.34 pts`, Brier `0.168`, Bias `-1.62%`
  - `direct_hgb_reg`: RMSE `40.13 pts`, MAE `31.38 pts`, Brier `0.179`, Bias `-7.90%`
- **Pre-cutoff feature-group importance (`../outputs/tables/pre_cutoff_cv_importance.csv`):**
  - Oil drop candidates (negative delta means removing the group improved CV error): Field Water Injection (`-0.14%`), Water Cut Dynamics (`-0.01%`), Reservoir Maturity (`-0.004%`).
  - Water cut drop candidates: Field Water Injection (`-0.017 pts`), Downhole Pressure (PDG) (`-0.012 pts`), Cyclic Shut-In/Restart (`-0.008 pts`).

### 30-Day CV Experiments (`../outputs/tables/phase3_cv_experiments.csv`, 3 Seeds, `N = 1,100`)

| Candidate | Oil All (%) | WC All (pts) | Raw Oil Cov (%) | Raw WC Cov (%) | Oil Winkler | WC Winkler | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `joint_v1_baseline` | 18.67 | 3.72 | 63.9 | 68.3 | 1.576 | 0.248 | Retained (7d, 30d) |
| `asym_decoupled_v1` | 19.13 | 3.61 | 69.2 | 64.8 | 1.568 | 0.242 | Failed oil gate |
| `asym_decoupled_v3_crm` | 23.00 | 4.44 | 69.9 | 64.9 | 1.599 | 0.264 | Rejected |
| `asym_decoupled_v3_crm_koval_resid` | 23.01 | 4.39 | 70.4 | 58.9 | 1.602 | 0.268 | Rejected |
| `joint_v3_crm_physics` | 23.10 | 4.39 | 63.7 | 59.5 | 1.585 | 0.268 | Rejected |
| `asym_decoupled_v3_crm_physreg` | 23.31 | 4.48 | 69.7 | 61.2 | 1.607 | 0.274 | Rejected |
| `crmp_koval_physics` (standalone) | 24.80 | 4.41 | 0.0 | 2.5 | 3.094 | 0.441 | Baseline |
| Naive (`anchor_oil`) | 19.31 | 4.19 | - | - | - | - | Baseline |

### 90-Day CV Check (`../outputs/tables/phase3_cv_h90.csv`, `N = 1,101`)

| Candidate | Oil All (%) | WC All (pts) | Oil Winkler | WC Winkler | Decision |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `joint_v3_crm_koval_resid_h90` | 33.19 | 7.88 | 2.859 | 0.626 | Promoted (all 4 metrics) |
| `asym_decoupled_v3_crm_koval_resid_h90` | 33.33 | 8.32 | 2.776 | 0.647 | Runner-up |
| `joint_v1_baseline_h90` | 36.62 | 10.89 | 2.940 | 0.831 | Replaced at 90d |
| `crmp_koval_physics_h90` (standalone) | 38.89 | 9.74 | 7.825 | 0.974 | Baseline |
| Naive (`anchor_oil`) | 38.53 | 10.85 | - | - | Baseline |

---

## 4. Volve Reservoir Physics & Gauge Diagnostics

![Volve Field History and Gauge Audit](../outputs/figures/field_history_and_gauges.png)

- **Gauge health audit and `15/9-F-12` PDG fallback (`../outputs/tables/gauge_health_audit.csv`):** `15/9-F-12` lost its downhole pressure gauge after `2010-10-11` (`912 / 2,798` valid active days, 32.6% uptime), while surface sensors (WHP, WHT, choke) stayed 100% intact. Bounded causal forward-fill plus a `pdg_miss` flag keeps all 2,798 active days. In CRMP, `J_bhp` is automatically set to `0.0` (`tau = 365 d`, `f_F4 = 0.698`, `f_F5 = 0.180`, `r2_liq_train = -0.062`), yielding `21.04%` standalone CRMP oil error on `15/9-F-12`.
- **`15/9-F-5` injector-only handling:** `15/9-F-5` ran as a water injector (`3,146` rows) and converted to an oil producer only on `2016-04-11` (0 pre-cutoff active producer days). It stays in field and per-injector water injection (`FLOW_KIND == "injection"`, zero-filled after conversion) and is excluded from producer modeling across all horizons and uptime datasets.
- **Standalone physics signal on `15/9-F-11` and water cut:** With column-scaled CRMP (`refine_tau = True`) and `allocated_injection` Koval throughput, pre-cutoff CRMP+Koval hits `9.91%` blind oil WAPE on `15/9-F-11` (better than Naive `14.63%`, Rolling DCA `14.22%`, and the ML blend `12.17%`). Standalone Koval also beats Naive on water cut at both 30d (`3.58` vs. `3.97 pts`) and 90d (`6.26` vs. `7.85 pts`).
- **Young-well Koval upper-bound saturation (`../outputs/tables/koval_parameters.csv`):** Under `allocated_injection`, low pre-cutoff cumulative water throughput pushes `15/9-F-1 C` (`W_max = 0.258 Mm³`), `15/9-F-11` (`0.360 Mm³`), and `15/9-F-15 D` (`0.092 Mm³`) to the heterogeneity upper bound (`K = 25.0`). Mature producers `15/9-F-12` (`K = 1.96`, `W_max = 11.81 Mm³`) and `15/9-F-14` (`K = 3.41`, `W_max = 10.71 Mm³`) are well constrained.
- **90-day `koval_residual` water-cut extrapolation:** Pre-cutoff CV promoted `joint_v3_crm_koval_resid` for 90d, which lowered blind oil error to `28.66%` All-5 (`+7.55%` vs. Naive) and `27.22%` Continuous (`+6.39%` vs. Naive). However, blind 90d WC blend error was `9.27 pts` vs. `7.85 pts` Naive because `Q-GRU` extrapolated `koval_residual` during late-life shift (`10.66 pts` All-5, `11.96 pts` Continuous). Tree-based `Q-HistGBR` (`7.10 pts`) and standalone Koval (`6.26 pts`) both beat Naive. The promoted 90d config was kept as-is to avoid test-set tuning.

![CRMP Connectivity Diagnostics](../outputs/figures/crmp_connectivity.png)

---

## 5. Volve Per-Well Blind-Test Tables (`>= 2015-06-01`)

### Step 5 - Raw 30-Day-Ahead Active-Day Comparison (1,724 Well-Days)

| Well | Regime | Oil Naive (%) | Static Arps (%) | Rolling DCA (%) | CRMP+Koval (%) | Q-HistGBR (%) | Q-GRU (%) | Final Blend (%) | WC Naive (pts) | WC Koval (pts) | WC Blend (pts) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | Continuous | 14.6 | 36.2 | 14.2 | 9.9 | 15.6 | 11.5 | 12.2 | 4.1 | 3.7 | 3.2 |
| `15/9-F-12` | Continuous | 16.0 | 59.2 | 14.3 | 21.0 | 12.6 | 12.4 | 11.6 | 2.3 | 1.6 | 1.6 |
| `15/9-F-1 C` | Cyclic | 40.2 | 37.4 | 37.8 | 42.1 | 33.9 | 41.1 | 37.0 | 7.8 | 7.2 | 6.4 |
| `15/9-F-15 D` | Continuous | 20.9 | 48.8 | 20.5 | 25.3 | 20.5 | 19.9 | 19.5 | 5.0 | 5.0 | 4.5 |
| `15/9-F-14` | Continuous | 11.1 | 58.4 | 9.9 | 10.5 | 8.5 | 10.4 | 9.3 | 0.5 | 0.5 | 0.6 |
| MEAN (Continuous) | Continuous | 15.7 | 50.6 | 14.7 | 16.7 | 14.3 | 13.6 | 13.1 | 3.0 | 2.7 | 2.5 |
| MEAN (Cyclic) | Cyclic | 40.2 | 37.4 | 37.8 | 42.1 | 33.9 | 41.1 | 37.0 | 7.8 | 7.2 | 6.4 |
| MEAN (All 5 wells) | All | 20.6 | 48.0 | 19.3 | 21.8 | 18.2 | 19.1 | 17.9 | 4.0 | 3.6 | 3.3 |

![Step 5 Raw P90/P50/P10 Forecast](../outputs/figures/step5_raw_forecast.png)

### Step 6A - Causal CQR + ACI (`aci_gamma = 0.01`, `max_hist = 60`, Symmetric)

| Well | Regime | Oil Cov Raw (%) | Oil Cov CQR (%) | Oil Width Raw -> CQR (Sm³/d) | WC Cov Raw (%) | WC Cov CQR (%) | WC Width Raw -> CQR (pts) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | Continuous | 76.5 | 69.3 | 335.9 -> 659.0 | 40.4 | 77.6 | 5.3 -> 13.2 |
| `15/9-F-12` | Continuous | 74.3 | 75.4 | 113.4 -> 125.5 | 79.1 | 81.4 | 4.3 -> 5.3 |
| `15/9-F-1 C` | Cyclic | 44.3 | 76.3 | 191.8 -> 537.4 | 60.3 | 77.1 | 14.7 -> 22.7 |
| `15/9-F-15 D` | Continuous | 64.5 | 76.8 | 67.2 -> 119.0 | 44.4 | 77.8 | 5.7 -> 20.4 |
| `15/9-F-14` | Continuous | 81.5 | 80.5 | 51.0 -> 59.1 | 100.0 | 75.6 | 4.2 -> 2.1 |
| MEAN (All 5 wells) | All | 68.2 | 75.7 | 151.9 -> 300.0 | 64.8 | 77.9 | 6.8 -> 12.7 |

Symmetric CQR+ACI Winkler scores (`../outputs/tables/cqr_blind_comparison.csv`): Oil `1.112` (vs. `1.126` in `v0.4.0`), WC `0.204` (vs. `0.211` in `v0.4.0`).

![Step 6 CQR+ACI Calibrated Forecast](../outputs/figures/step6_cqr_calibrated.png)

### Step 6B - Active-Day 24h-Equivalent Cumulative Oil vs. Correlated Portfolio MC

| Well | Test Days | Actual (kSm³) | P50 Sum (kSm³) | Naive P90 -> P10 (kSm³) | MC P90 / P50 / P10 (kSm³) | P50 Drift | Width Red. | In Band? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | 460 | 423.5 | 450.0 | 336.9 -> 640.1 | 389.3 / 448.0 / 521.2 | -0.45% | -56.5% | Yes |
| `15/9-F-12` | 435 | 147.9 | 149.6 | 127.8 -> 182.4 | 137.6 / 149.5 / 164.9 | -0.07% | -49.9% | Yes |
| `15/9-F-1 C` | 131 | 35.9 | 44.2 | 23.4 -> 93.8 | 30.9 / 44.3 / 64.5 | +0.09% | -52.2% | Yes |
| `15/9-F-15 D` | 293 | 53.1 | 54.8 | 41.8 -> 76.7 | 47.2 / 54.6 / 64.8 | -0.28% | -49.4% | Yes |
| `15/9-F-14` | 405 | 62.5 | 65.1 | 56.0 -> 80.0 | 60.3 / 65.3 / 72.1 | +0.24% | -50.7% | Yes |
| FIELD TOTAL | 1,724 | 722.9 | 763.6 | 586.0 -> 1,073.0 | 699.5 / 764.8 / 849.1 | +0.15% | -69.3% | Yes (5/5) |

Method: `gaussian_ar1_bias` fit on pre-cutoff `cv_oof_predictions.csv` (`n_sims = 2000`, pooled `gamma = 0.216`, Jensen-centered transient AR(1) plus correlated well-level persistent bias). Forward-chaining rolling 30d / 90d empirical 80% coverage: pre-cutoff OOF `70.0% / 86.4%` (`n = 30 / 22`); blind test `64.1% / 71.4%` (`n = 64 / 56`).

![Step 6 Correlated Portfolio Cumulative MC](../outputs/figures/step6_portfolio_cumulative_mc.png)

### Step 6C - 2-Stage Calendar-Day Booked Oil (All 2,226 Calendar Days)

| Well | Cal Days | Actual (kSm³) | Naive Err (%) | CV-Selected 2-Stage (kSm³) | CV-Selected Err (%) | Shut-In Err (kSm³) | Rate Err (kSm³) | ML Hurdle Err (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | 475 | 420.7 | +10.5% | 448.4 | +6.6% | +1.9 | +25.7 | -6.9% |
| `15/9-F-12` | 475 | 146.7 | +12.9% | 153.5 | +4.7% | +5.3 | +1.5 | -18.1% |
| `15/9-F-14` | 475 | 62.2 | +17.2% | 71.0 | +14.0% | +6.3 | +2.5 | +2.0% |
| `15/9-F-15 D` | 475 | 57.4 | +9.9% | 63.7 | +11.1% | +6.0 | +0.3 | +32.3% |
| `15/9-F-1 C` | 326 | 40.4 | +19.5% | 51.9 | +28.3% | -0.4 | +11.8 | +25.6% |
| FIELD TOTAL | 2,226 | 727.4 | +12.0% | 788.4 | +8.4% | +19.2 | +41.8 | -3.5% (cancellation) |
| MEAN |Well Err| | - | - | 14.0% | - | 12.9% | - | - | 17.0% |

Primary uses pre-cutoff CV-selected `naive_trailing_60d` times `joint_v1_baseline` Stage-2 P50 blend; challenger uses `hurdle_cls_cond` times Stage-2 P50 blend. Reporting mean absolute well error (`12.93%` vs. `14.01%` Naive and `17.00%` ML hurdle) avoids hiding cross-well sign cancellation in the ML hurdle total (`-3.5%`).

![Step 6C Booked Calendar-Day Oil](../outputs/figures/step6c_booked_calendar_oil.png)

### Step 7A - Within-Well Grouped Permutation Importance (`17.91%` Blend P50)

- **Oil drivers (delta MAE in % pts):** Rate & On-Stream (`+0.91% ± 0.19%`), Cyclic Shut-In/Restart (`+0.32% ± 0.06%`), Surface & Choke (`+0.22% ± 0.08%`), Reservoir Maturity (`+0.08% ± 0.02%`), Field Water Injection (`+0.03% ± 0.03%`), Downhole Pressure (PDG) (`-0.04%`), Water Cut Dynamics (`-0.14%`).
- **Water cut drivers (delta MAE in pts):** Water Cut Dynamics (`+0.09 ± 0.02 pts`), Rate & On-Stream (`+0.08 ± 0.01 pts`).

![Step 7A Permutation Importance](../outputs/figures/step7a_permutation_importance.png)

### Step 7B - Multi-Horizon Forecast Decay (`7d` / `30d` / `90d`)

| Horizon | Scope | Config | Feature Set | Oil Naive (%) | CRMP+Koval (%) | Q-HistGBR (%) | Q-GRU (%) | Oil Blend (%) | Blend vs. Naive | WC Naive (pts) | Koval WC (pts) | WC Q-HistGBR (pts) | WC Blend (pts) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 7d | Continuous | `joint_v1_baseline` | `v1_baseline` | 8.6 | 8.3 | 8.2 | 7.9 | 7.5 | +12.4% | 1.5 | 1.4 | 1.5 | 1.3 |
| 7d | All 5 wells | `joint_v1_baseline` | `v1_baseline` | 15.1 | 16.7 | 13.8 | 14.9 | 13.4 | +11.8% | 3.0 | 3.0 | 2.6 | 2.4 |
| 30d | Continuous | `joint_v1_baseline` | `v1_baseline` | 15.7 | 16.7 | 14.3 | 14.3 | 13.5 | +14.0% | 3.0 | 2.7 | 2.5 | 2.5 |
| 30d | All 5 wells | `joint_v1_baseline` | `v1_baseline` | 20.6 | 21.8 | 18.2 | 20.1 | 18.5 | +10.2% | 4.0 | 3.6 | 3.5 | 3.3 |
| 90d | Continuous | `joint_v3_crm_koval_resid` | `v3_crm_physics` | 29.1 | 31.5 | 34.4 | 30.4 | 27.2 | +6.4% | 7.8 | 6.0 | 7.4 | 10.2 |
| 90d | All 5 wells | `joint_v3_crm_koval_resid` | `v3_crm_physics` | 31.0 | 35.6 | 37.2 | 31.2 | 28.7 | +7.6% | 7.9 | 6.3 | 7.1 | 9.3 |

*Training-budget note:* Step 5 (`17.91%` Oil WAPE, `3.26 pts` WC) uses 5 seeds and up to 60 epochs (`patience = 12`, `lr_patience = 5`). Step 7B 30d (`18.47%` Oil WAPE, `3.29 pts` WC) uses 3 seeds and up to 45 epochs (`patience = 10`, `lr_patience = 4`) to match the 7d and 90d budgets.

![Step 7B Multi-Horizon Decay](../outputs/figures/step7b_horizon_decay.png)

### Operational Compute Profile (Colab Pro NVIDIA L4, 22 GB VRAM)

| Model | Params | Train Time (per model) | Blind-Test Inference (1,724 rows) |
| :--- | :---: | :---: | :---: |
| `QuantileGRU` (5 seeds) | 43,142 | 2.2 - 3.5 s | 3.4 - 3.8 ms |
| `QuantileTCN` (5 seeds) | 40,470 | 4.3 - 5.6 s | 7.5 - 7.7 ms |
| `PooledQuantileHistGBR` (6 trees) | - | 5.5 s | 48.8 ms |

---

## 6. Norne + OPM Flow Cross-Field Benchmark

The same analytical physics and probabilistic ML stack is evaluated on the public Norne field (`NORNE_ATW2013.DATA`) against 3D black-oil simulations from OPM Flow. Full per-well records live in [`../outputs/phase3b_norne/PHASE3B_BENCHMARK_HANDOFF.md`](../outputs/phase3b_norne/PHASE3B_BENCHMARK_HANDOFF.md).

### Setup & Data Parity

- **Blind split:** `T_cut = 2005-09-01`, 15 blind monthly steps (`2005-09-01 .. 2006-11-01`).
- **Cohort:** 10 scored producers (6 continuous: `B-2H`, `B-4DH`, `D-1CH`, `D-2H`, `E-1H`, `E-3CH`; 4 intermittent: `B-1H`, `B-3H`, `D-4AH`, `E-2AH`) and 4 excluded post-only/zero-pre-cutoff wells (`B-1AH`, `B-1BH`, `D-3BH`, `K-3H`). `D-1H` is frozen `SHUT` (`max WOPR = 0.0`). `E-3CH` carries its observed `1.01325 bara` floor (Case 2 Step-1 `WBHP = 29.65 bara`).
- **Conservation:** Observed field cumulative oil is `3,450.44 kSm³` (`3450.444592`) across every row of Mode 1 and Mode 2 (`tol = 0.001 kSm³`).
- **Leakage boundary:** Analytical and ML models consume only observed monthly producer and injector rates (never OPM-simulated rates, water cuts, or WBHP). `wconhist_oracle` is WC-only and excluded from oil rankings.

### Mode 1 - 15-Month Open-Loop From `T_cut`

| Case | Oil Cont (6w, %) | Oil Vol-Wtd (10w, %) | WC Cont (6w, pts) | WC All-10 (pts) | Field Cum Err (%) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `wconhist_oracle` (WC-only) | - | - | 13.01 | 12.14 | - | 215.42 |
| `opm_blind_bhp_frozen_inj` | 45.51% | 54.79% | 13.28 | 11.92 | +12.17% | 240.25 |
| `opm_blind_lrat_frozen_inj` | 45.12% | 51.58% | 13.06 | 12.19 | -4.24% | 249.63 |
| `opm_oracle_inj_bhp` | 42.94% | 51.06% | 12.79 | 11.65 | +1.07% | 255.27 |
| `naive_frozen_tcut` | 99.10% | 105.05% | 12.14 | 18.89 | +85.46% | 0.02 |
| `arps_dca_open_loop` | 63.89% | 82.67% | 12.14 | 18.89 | +49.50% | 0.05 |
| `crmp_koval_open_loop_frozen_inj` | 64.90% | 78.99% | 10.01 | 18.28 | +13.01% | 0.35 |
| `crmp_koval_open_loop_oracle_inj` | 65.44% | 79.25% | 9.50 | 17.93 | +6.85% | 0.39 |

*Runtimes come directly from [`../outputs/phase3b_norne/norne_mode1_open_loop_scoreboard.csv`](../outputs/phase3b_norne/norne_mode1_open_loop_scoreboard.csv). OPM Flow ran on 4-rank Colab CPU High-RAM (`215.42 s` history checkpoint plus `24.83 - 39.85 s` restarts). CRMP+Koval, DCA, and Naive ran on local Windows GTX 1650. All 8/8 non-fallback producers converged (`status == 0`, `koval_converged == True`) under column-scaled SLSQP.*

- **Physics vs. operational schedule:** Swapping frozen pre-cutoff injection controls for the true post-`T_cut` injection schedule cuts OPM Flow cumulative oil error from `+12.17%` to `+1.07%`, and CRMP+Koval from `+13.01%` to `+6.85%`.
- **Speed vs. accuracy:** CRMP+Koval (frozen injection) runs in `0.350 s` vs. `240.25 s` for OPM Flow (about `686x` faster). It beats OPM on continuous-well WC (`10.01` vs. `13.28 pts`; oracle inj `9.50` vs. `12.79 pts`), while OPM leads open-loop oil (`45.51%` vs. `64.90%` Cont) and all-10 WC (`11.92` vs. `18.28 pts`).

![Norne Mode 1 Open-Loop OPM vs CRMP+Koval](../outputs/phase3b_norne/norne_mode1_opm_vs_crmp_field_and_wells.png)

### Mode 2 - Rolling Causal Multi-Horizon (`H = 1m` and `H = 3m`, GTX 1650)

Mode 2 Stage-2 oil models train on active-to-active monthly transitions (`oil_actual > 1.0` and `anchor_oil > 1.0`, target clipped to `[-8.5, 2.0]`, neural CRMP features fit before `val_start`). CQR+ACI scores resolved active-to-active transitions causally with `max_oil_cap = 2.5 * max_train_oil_rate` (`17,584 Sm³/d`; max observed `oil_P10_cal = 10,383 Sm³/d`). Monthly Portfolio MC uses pre-cutoff calibrated OOF, excludes shut-ins from residual z-scores, and applies clipped-support Jensen centering (`max |drift| = 2.21%`). All 7 models score identical `10/10` wells for WC (`117` periods at `1m`, `115` at `3m`).

| Horizon | Model | Oil Cont (6w, %) | Active-Only All-10 (%) | WC Cont / All-10 (pts) | Field Cum Err (%) | CQR Oil A2A / Act (%) | CQR WC Cov (%) | MC P90-P10 (kSm³, Drift, In?) | Runtime (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1m | `rolling_naive` | 26.67% | 47.58% | 2.75 / 5.06 | +8.77% | - | - | - | <0.01 |
| 1m | `rolling_dca` | 25.81% | 45.84% | 2.75 / 5.06 | +3.18% | - | - | - | <0.01 |
| 1m | `rolling_crmp_koval` | 42.26% | 58.45% | 3.80 / 5.84 | +8.51% | - | - | - | 0.36 |
| 1m | `Q-HistGBR` | 29.00% | 54.05% | 2.60 / 5.18 | +4.22% | 77.1% / 73.5% | 82.1% | 3,325 - 4,062 (+2.2%, Yes) | 1.38 |
| 1m | `Q-GRU` | 30.67% | 49.40% | 2.61 / 5.06 | +4.31% | 83.5% / 79.5% | 82.9% | 3,139 - 4,056 (-0.5%, Yes) | 6.92 |
| 1m | `Q-TCN` | 31.37% | 57.77% | 2.84 / 4.67 | +11.46% | 83.5% / 77.8% | 87.2% | 3,335 - 4,511 (+1.2%, Yes) | 10.31 |
| 1m | `Blend (50/25/25)` | 29.63% | 51.74% | 2.63 / 4.93 | +6.08% | 80.7% / 76.9% | 85.5% | 3,286 - 4,086 (+0.1%, Yes) | 18.61 |
| 3m | `rolling_naive` | 51.69% | 69.99% | 6.30 / 7.64 | +29.21% | - | - | - | <0.01 |
| 3m | `rolling_dca` | 45.25% | 65.86% | 6.30 / 7.64 | +13.92% | - | - | - | <0.01 |
| 3m | `rolling_crmp_koval` | 53.21% | 69.62% | 7.36 / 8.55 | +1.06% | - | - | - | 0.37 |
| 3m | `Q-HistGBR` | 41.98% | 52.77% | 6.36 / 7.72 | +19.27% | 82.2% / 77.8% | 87.8% | 3,522 - 4,640 (-1.8%, No) | 1.48 |
| 3m | `Q-GRU` | 43.00% | 54.98% | 5.56 / 9.56 | +11.19% | 84.1% / 78.6% | 73.9% | 3,065 - 4,914 (0.0%, Yes) | 4.66 |
| 3m | `Q-TCN` | 48.67% | 59.14% | 6.15 / 10.53 | +20.67% | 81.3% / 75.2% | 81.7% | 3,439 - 5,252 (+1.6%, Yes) | 6.87 |
| 3m | `Blend (50/25/25)` | 43.47% | 54.76% | 5.65 / 9.10 | +15.58% | 80.4% / 75.2% | 80.9% | 3,336 - 4,873 (+0.3%, Yes) | 13.01 |

- **Small-sample boundary:** With only 94 pre-cutoff monthly steps, Rolling DCA leads 1m oil (`25.81%` vs. Blend `29.63%`), while ML leads 3m oil (`Q-HistGBR 41.98%`, Blend `43.47%` Cont vs. DCA `45.25%` / Naive `51.69%`; active-only All-10 `52.77% - 54.76%` vs. `65.86% - 69.99%`) and continuous-well WC at both horizons (`2.60 - 2.63` vs. `2.75 pts` at 1m; `Q-GRU 5.56` / Blend `5.65` vs. `6.30 pts` at 3m). Calibrated Portfolio MC encloses `3,450.44 kSm³` in 7 of 8 runs (4/4 at 1m, 3/4 at 3m) with `73.1% - 80.7%` width reduction.
- **Pre-cutoff 3-fold CV (`../outputs/phase3b_norne/norne_mode2_pre_tcut_cv.csv`, `2004-03 .. 2005-08`, 9 WC wells, 140 / 136 periods):** 1m Cont oil `DCA 21.94%`, `Naive 22.55%`, `Blend 26.82%` (WC Cont: `Q-HistGBR 2.31`, `Blend 2.49` vs. `Naive 2.55 pts`); 3m Cont oil `DCA 35.77%`, `CRMP+Koval 36.15%`, `Blend 38.48%` (WC Cont: `Q-HistGBR 5.51`, `Blend 5.84` vs. `Naive 6.47 pts`).
- **`D-1CH` water-cut recovery:** OPM Flow over-predicts `D-1CH` WC (`77.04%` vs. observed `29.48%`, `47.56 pts` MAE; `wconhist_oracle` `41.29 pts`), whereas CRMP+Koval (frozen inj) gets `4.91 pts` (`27.12%`) and Mode 2 ML gets `4.06 - 4.19 pts` at 1m and `5.64 - 6.60 pts` at 3m (Blend `4.14` / `5.76 pts`).

![Norne Mode 2 Rolling CQR+ACI and Compute Tradeoff](../outputs/phase3b_norne/norne_mode2_rolling_cqr_and_runtime.png)

---

## 7. Assumptions & Known Limitations

- **Unpredictable shut-ins:** Operational choke changes and interventions dominate booked-oil error on intermittent Volve wells (`15/9-F-15 D`: 94.9% shut-in error share; `15/9-F-1 C`: 44.4% actual uptime), which is why trailing 60-day persistence beats tabular GBDT classifiers on uptime. In Norne Mode 1, open-loop models cannot see post-`T_cut` shut-ins (`B-1H` active 2/15 months, `E-2AH` 6/15, `D-4AH` 8/15).
- **0D physics and deck observability limits:** On Volve, `15/9-F-12` lost its PDG after `2010-10-11` (`J_bhp = 0.0`, `r2_liq_train = -0.062`), young wells hit Koval `K = 25.0`, and `F-1 C`, `F-11`, and `F-12` sit on `tau` bounds. On Norne, `WWIRH == 0` requires extracting achieved injection from OPM Case 0 (`WWIT`/`WGIT`, with `C-1H` 600-bara BHP-capped on 78/281 pre-`T_cut` steps); 10-well CRMP mass balance omits roughly 10 abandoned older producers; WAG `Bg = 0.004 rm³/Sm³` linearly approximates 3-phase black-oil gas dissolution; and `E-3CH` carries an atmospheric `1.01325 bara` `WCONHIST` artifact in `NORNE_ATW2013.DATA`.
- **Portfolio MC and Stage-2 scope:** Both daily and monthly Portfolio MC use a Gaussian copula on active-rate residuals only (no shut-in/uptime uncertainty) and estimate persistent bias `gamma` from small block counts (`max_gamma = 0.25`; pooled `0.216` on Volve; 3-month blocks on Norne). Volve `val_oof_predictions.csv` carries mild early-stop optimism into CQR warmup. Step 6C uses an extended shut-in forward-fill fallback on `> 10d` shut-in rows, and Norne Mode 2 handles young-well cold starts (`E-2AH`, `E-3CH`) without a Stage-1 monthly uptime model.
- **90-day water-cut residual extrapolation:** `joint_v3_crm_koval_resid` improves 90d oil cleanly (`28.66%` All-5 / `27.22%` Cont), but `Q-GRU` extrapolates `koval_residual` under late-life shift (`10.66 pts` WC vs. Koval `6.26`, `Q-HistGBR` `7.10`, Naive `7.85`). Bounded residual heads can be tested via pre-cutoff CV in future work.
