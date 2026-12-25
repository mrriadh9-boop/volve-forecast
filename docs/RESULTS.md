# Detailed Results and Benchmark Reference

This document contains the per-well tables, cross-validation logs, metric definitions, and diagnostics behind [README.md](../README.md). All Volve results reflect the v0.7.0 run (standard well features at 7 and 30 days, physics-assisted features at 90 days), and all Norne results reflect the CSV scoreboards in `outputs/norne/`.

---

## 1. Metric Definitions and Accounting Conventions

**Oil Mean Error (%)** (unweighted macro well-mean of per-well WAPE):

$$
\text{Oil Mean Error (\\%)} = \frac{1}{|W|} \sum_{w \in W} \left( \frac{\sum_{i \in w} |y_i - \hat{y}_i|}{\sum_{i \in w} y_i} \times 100 \right) = \frac{1}{|W|} \sum_{w \in W} \left( \frac{\text{MAE}_w}{\bar{y}_w} \times 100 \right)
$$

Every well receives equal weight (`1/5` across all 5 wells, `1/4` across the 4 continuous wells). This is not micro row-mean MAPE or sMAPE. For Volve, the baseline column (`Oil Naive (%)`, labeled **7d median baseline** below) evaluates each well's 7-day trailing active median (`anchor_oil`), matching `src/volve/evaluation.py`, rather than a single-day carry-forward.

**Water Cut Mean Error (pts)** (unweighted macro well-mean MAE in percentage points):

$$
\text{WC Mean Error (pts)} = \frac{1}{|W|} \sum_{w \in W} \left( \frac{100}{N_w} \sum_{i \in w} |w_i - \hat{w}_i| \right)
$$

**Active-Day 24h-Equivalent Oil vs. Calendar-Day Oil:** Active-day cumulative oil sums 24h-normalized deliverability on active producing days (`ON_STREAM_HRS >= 6.0` and `BORE_OIL_VOL > 0`, `1,724` producing well-days, `722.9 kSm³`). Calendar-day oil multiplies predicted uptime by predicted producing-day deliverability across all `2,226` post-cutoff calendar well-days (`727.4 kSm³` actual), with the exact decomposition:

$$
\underbrace{\hat{u}_i \hat{r}_i - u_i r_i}_{\text{Total Calendar-Day Err}} = \underbrace{(\hat{u}_i - u_i)\hat{r}_i}_{\text{Shut-In / Uptime Err}} + \underbrace{u_i(\hat{r}_i - r_i)}_{\text{Active-Day Rate Err}}
$$

**Winkler Interval Score** (lower is sharper and better covered, $\alpha = 0.20$):

$$
S_\alpha(l, u; y) = (u - l) + \frac{2}{\alpha}(l - y)_+ + \frac{2}{\alpha}(y - u)_+
$$

Evaluated in log-space for oil (`log(max(q, 1.0))`) and linear `[0, 1]` space for water cut.

---

## 2. Volve Headline Summary (`v0.7.0`)

Test split: `>= 2015-06-01` (`1,724` producing well-days, `2,226` calendar well-days), 30-day horizon.

| Metric | 7d median baseline (`anchor_oil`) | Ensemble (50/25/25) | 95% Block-Bootstrap CI |
| :--- | :---: | :---: | :---: |
| Oil WAPE — all 5 wells (`1,724` producing well-days) | 20.56% | 17.91% (+2.65 pts vs. baseline) | 15.45% – 21.10% |
| Oil WAPE improvement (7d median baseline − Ensemble, all 5 wells) | — | +2.65 pts | +1.58 – +3.80 pts |
| Oil WAPE — continuous (4 wells) | 15.66% | 13.15% | 11.74% – 14.54% |
| Oil WAPE — cyclic (`15/9-F-1 C`) | 40.17% | 36.96% (HistGBR: 33.87%) | — |
| Water cut MAE — all 5 wells | 3.97 pts | 3.26 pts | 2.85 – 3.73 pts |
| Calibrated oil coverage (target 80%) | — | 75.67% (raw 68.2%, Winkler 1.112) | 71.84% – 79.64% |
| Calibrated water cut coverage (target 80%) | — | 77.89% (raw 64.8%, Winkler 0.204) | 72.92% – 82.12% |
| Active-day cum. oil (actual `722.9 kSm³`) | +10.12% (`796.1`) | +5.63% (`763.6 kSm³`) | +3.45% – +7.90% |
| Correlated Monte Carlo P90–P10 (`kSm³`) | — | 699.5 – 849.1 (P50 `764.8`, drift +0.15%, 5/5 in band, -69.3% width) | — |
| Calendar-day oil (`2,226` calendar well-days, actual `727.4 kSm³`) | +12.03% (mean abs. 14.01%) | +8.39% (`788.4 kSm³`, mean abs. 12.93%) | — |

An earlier ablation (`17.40%` oil / `3.25 pts` water cut) used a feature-pruning preset informed by an earlier run; `v0.7.0` derives all pruning candidates strictly inside pre-cutoff cross-validation (`< 2015-06-01`), achieving sharper Winkler scores (`1.112` / `0.204` vs. `1.126` / `0.211`) and lower standalone CRMP + Koval error (`21.76%` vs. `22.99%` at 30 days; `21.04%` vs. `25.89%` on `15/9-F-12`; `35.62%` vs. `39.99%` at 90 days).

---

## 3. Volve Pre-Cutoff Cross-Validation (`< 2015-06-01`, 3 Expanding Folds)

All design choices, physics parameters, scalers, uptime models, and calibration settings are fit strictly before `2015-06-01` (and before each fold's validation start date inside CV).

- **Locked baseline settings:** Log-ratio median oil target, 3-model ensemble (50% GRU, 25% causal dilated TCN, 25% histogram gradient boosting model), and symmetric CQR + ACI (`aci_gamma = 0.01`, `min_hist = 15`, `max_hist = 60`, causal validation warmup).
- **Rejected calibration variant:** Asymmetric two-sided CQR + ACI was rejected on pre-cutoff Fold 3 out-of-fold predictions because Bonferroni (`alpha / 2`) widened oil bands from `805.1` to `1,142.1 Sm³/d` and degraded oil Winkler from `1.230` to `1.526` (water cut Winkler `0.269` to `0.299`).
- **Uptime model CV ([uptime_cv.csv](../outputs/tables/uptime_cv.csv), `1,365` calendar OOF rows):**
  - Trailing 60-day average uptime (selected): RMSE `32.30 pts`, MAE `23.81 pts`, Brier `0.140`, bias `-0.47%`
  - Trailing 30-day average uptime: RMSE `34.41 pts`, MAE `24.09 pts`, Brier `0.160`, bias `-1.36%`
  - Hurdle classifier + conditional regressor: RMSE `38.46 pts`, MAE `28.34 pts`, Brier `0.168`, bias `-1.62%`
  - Direct gradient boosting regressor: RMSE `40.13 pts`, MAE `31.38 pts`, Brier `0.179`, bias `-7.90%`
- **Pre-cutoff feature-group importance ([pre_cutoff_cv_importance.csv](../outputs/tables/pre_cutoff_cv_importance.csv)):**
  - Oil drop candidates (negative delta means removing the group improved CV error): Field Water Injection (`-0.14%`), Water Cut Dynamics (`-0.01%`), Reservoir Maturity (`-0.004%`).
  - Water cut drop candidates: Field Water Injection (`-0.017 pts`), Downhole Pressure (`-0.012 pts`), Cyclic Shut-In/Restart (`-0.008 pts`).

### 30-Day CV Experiments ([cv_ablation_h30.csv](../outputs/tables/cv_ablation_h30.csv), 3 Seeds, `N = 1,100`)

| Candidate | Oil All (%) | WC All (pts) | Raw Oil Cov (%) | Raw WC Cov (%) | Oil Winkler | WC Winkler | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Baseline ensemble | 18.67 | 3.72 | 63.9 | 68.3 | 1.576 | 0.248 | Retained (7d, 30d) |
| Decoupled pruned ensemble (standard features) | 19.13 | 3.61 | 69.2 | 64.8 | 1.568 | 0.242 | Failed oil gate |
| Decoupled ensemble (CRMP features) | 23.00 | 4.44 | 69.9 | 64.9 | 1.599 | 0.264 | Rejected |
| Decoupled ensemble (CRMP + Koval residual) | 23.01 | 4.39 | 70.4 | 58.9 | 1.602 | 0.268 | Rejected |
| Joint ensemble (CRMP features) | 23.10 | 4.39 | 63.7 | 59.5 | 1.585 | 0.268 | Rejected |
| Decoupled ensemble (CRMP + physics reg.) | 23.31 | 4.48 | 69.7 | 61.2 | 1.607 | 0.274 | Rejected |
| Standalone CRMP + Koval | 24.80 | 4.41 | 0.0 | 2.5 | 3.094 | 0.441 | Baseline |
| 7d median baseline | 19.31 | 4.19 | — | — | — | — | Baseline |

### 90-Day CV Check ([cv_ablation_h90.csv](../outputs/tables/cv_ablation_h90.csv), `N = 1,101`)

| Candidate | Oil All (%) | WC All (pts) | Oil Winkler | WC Winkler | Decision |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Physics-assisted ensemble (joint, Koval residual) | 33.19 | 7.88 | 2.859 | 0.626 | Promoted (all 4 metrics) |
| Physics-assisted ensemble (decoupled, Koval residual) | 33.33 | 8.32 | 2.776 | 0.647 | Runner-up |
| Baseline ensemble (standard features) | 36.62 | 10.89 | 2.940 | 0.831 | Replaced at 90d |
| Standalone CRMP + Koval | 38.89 | 9.74 | 7.825 | 0.974 | Baseline |
| 7d median baseline | 38.53 | 10.85 | — | — | Baseline |

---

## 4. Volve Reservoir Physics and Gauge Diagnostics

![Volve field history and gauge audit](../outputs/figures/field_history_and_gauges.png)

- **Gauge health audit and `15/9-F-12` fallback ([gauge_health_audit.csv](../outputs/tables/gauge_health_audit.csv)):** `15/9-F-12` lost its downhole pressure gauge after `2010-10-11` (`912 / 2,798` valid active days, `32.6%` uptime), while surface sensors (WHP, WHT, choke) stayed 100% intact. Bounded causal forward-fill plus a missing-gauge flag keeps all `2,798` active days. In CRMP, `J_bhp` is automatically set to `0.0` (`tau = 365 d`, `f_F4 = 0.698`, `f_F5 = 0.180`, liquid fit `R² = -0.062`), yielding `21.04%` standalone CRMP oil error on `15/9-F-12`.
- **`15/9-F-5` injector-only handling:** `15/9-F-5` ran as a water injector (`3,146` rows) and converted to an oil producer on `2016-04-11` (0 pre-cutoff active producer days). It stays in field and per-injector water injection (`FLOW_KIND == "injection"`, zero-filled after conversion) and is excluded from producer modeling across all horizons and uptime datasets.
- **Standalone physics signal on `15/9-F-11` and water cut:** With column-scaled CRMP (refined time constants) and allocated-injection Koval throughput, pre-cutoff CRMP + Koval hits `9.91%` oil WAPE on `15/9-F-11` (better than the 7d median baseline `14.63%`, rolling DCA `14.22%`, and the ensemble `12.17%`). Standalone Koval also beats the 7d median baseline on water cut at both 30 days (`3.58` vs. `3.97 pts`) and 90 days (`6.26` vs. `7.85 pts`).
- **Young-well Koval upper-bound saturation ([koval_parameters.csv](../outputs/tables/koval_parameters.csv)):** Under allocated-injection throughput, low pre-cutoff cumulative water pushes `15/9-F-1 C` (`W_max = 0.258 Mm³`), `15/9-F-11` (`0.360 Mm³`), and `15/9-F-15 D` (`0.092 Mm³`) to the heterogeneity upper bound (`K = 25.0`). Mature producers `15/9-F-12` (`K = 1.96`, `W_max = 11.81 Mm³`) and `15/9-F-14` (`K = 3.41`, `W_max = 10.71 Mm³`) are well constrained.
- **90-day water-cut residual extrapolation:** Pre-cutoff CV promoted the physics-assisted ensemble for 90 days, which lowered oil error to `28.66%` across all 5 wells (`+7.55%` vs. baseline) and `27.22%` on continuous wells (`+6.39%` vs. baseline). However, 90-day water cut ensemble error was `9.27 pts` versus `7.85 pts` baseline because the GRU head extrapolated the Koval residual during late-life shift (`10.66 pts` all 5 wells, `11.96 pts` continuous). The histogram gradient boosting model (`7.10 pts`) and standalone Koval (`6.26 pts`) both beat the baseline. The promoted 90-day configuration was kept unchanged to avoid test-set tuning.

![CRMP connectivity diagnostics](../outputs/figures/crmp_connectivity.png)

---

## 5. Volve Per-Well Test Results (`>= 2015-06-01`)

### 30-day per-well accuracy (`1,724` producing well-days)

| Well | Regime | Oil 7d Median (%) | Static Arps (%) | Rolling DCA (%) | CRMP+Koval (%) | HistGBR (%) | GRU (%) | Ensemble (%) | WC 7d Median (pts) | WC Koval (pts) | WC Ensemble (pts) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | Continuous | 14.6 | 36.2 | 14.2 | 9.9 | 15.6 | 11.5 | 12.2 | 4.1 | 3.7 | 3.2 |
| `15/9-F-12` | Continuous | 16.0 | 59.2 | 14.3 | 21.0 | 12.6 | 12.4 | 11.6 | 2.3 | 1.6 | 1.6 |
| `15/9-F-1 C` | Cyclic | 40.2 | 37.4 | 37.8 | 42.1 | 33.9 | 41.1 | 37.0 | 7.8 | 7.2 | 6.4 |
| `15/9-F-15 D` | Continuous | 20.9 | 48.8 | 20.5 | 25.3 | 20.5 | 19.9 | 19.5 | 5.0 | 5.0 | 4.5 |
| `15/9-F-14` | Continuous | 11.1 | 58.4 | 9.9 | 10.5 | 8.5 | 10.4 | 9.3 | 0.5 | 0.5 | 0.6 |
| MEAN (Continuous) | Continuous | 15.7 | 50.6 | 14.7 | 16.7 | 14.3 | 13.6 | 13.1 | 3.0 | 2.7 | 2.5 |
| MEAN (Cyclic) | Cyclic | 40.2 | 37.4 | 37.8 | 42.1 | 33.9 | 41.1 | 37.0 | 7.8 | 7.2 | 6.4 |
| MEAN (All 5 wells) | All | 20.6 | 48.0 | 19.3 | 21.8 | 18.2 | 19.1 | 17.9 | 4.0 | 3.6 | 3.3 |

### Prediction interval calibration (`aci_gamma = 0.01`, `max_hist = 60`, symmetric)

| Well | Regime | Oil Cov Raw (%) | Oil Cov Cal (%) | Oil Width Raw -> Cal (Sm³/d) | WC Cov Raw (%) | WC Cov Cal (%) | WC Width Raw -> Cal (pts) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | Continuous | 76.5 | 69.3 | 335.9 -> 659.0 | 40.4 | 77.6 | 5.3 -> 13.2 |
| `15/9-F-12` | Continuous | 74.3 | 75.4 | 113.4 -> 125.5 | 79.1 | 81.4 | 4.3 -> 5.3 |
| `15/9-F-1 C` | Cyclic | 44.3 | 76.3 | 191.8 -> 537.4 | 60.3 | 77.1 | 14.7 -> 22.7 |
| `15/9-F-15 D` | Continuous | 64.5 | 76.8 | 67.2 -> 119.0 | 44.4 | 77.8 | 5.7 -> 20.4 |
| `15/9-F-14` | Continuous | 81.5 | 80.5 | 51.0 -> 59.1 | 100.0 | 75.6 | 4.2 -> 2.1 |
| MEAN (All 5 wells) | All | 68.2 | 75.7 | 151.9 -> 300.0 | 64.8 | 77.9 | 6.8 -> 12.7 |

Symmetric CQR + ACI Winkler scores ([cqr_blind_comparison.csv](../outputs/tables/cqr_blind_comparison.csv)): Oil `1.112`, water cut `0.204`.

![Calibrated 30-day 80% prediction intervals for all 5 Volve wells](../outputs/figures/cqr_intervals.png)

### Cumulative field oil (Monte Carlo)

| Well | Producing Days | Actual (`kSm³`) | P50 Sum (`kSm³`) | Daily Sum P90–P10 (`kSm³`) | MC P90 / P50 / P10 (`kSm³`) | P50 Drift | Width Red. | In Band? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | 460 | 423.5 | 450.0 | 336.9 – 640.1 | 389.3 / 448.0 / 521.2 | -0.45% | -56.5% | Yes |
| `15/9-F-12` | 435 | 147.9 | 149.6 | 127.8 – 182.4 | 137.6 / 149.5 / 164.9 | -0.07% | -49.9% | Yes |
| `15/9-F-1 C` | 131 | 35.9 | 44.2 | 23.4 – 93.8 | 30.9 / 44.3 / 64.5 | +0.09% | -52.2% | Yes |
| `15/9-F-15 D` | 293 | 53.1 | 54.8 | 41.8 – 76.7 | 47.2 / 54.6 / 64.8 | -0.28% | -49.4% | Yes |
| `15/9-F-14` | 405 | 62.5 | 65.1 | 56.0 – 80.0 | 60.3 / 65.3 / 72.1 | +0.24% | -50.7% | Yes |
| FIELD TOTAL | 1,724 | 722.9 | 763.6 | 586.0 – 1,073.0 | 699.5 / 764.8 / 849.1 | +0.15% | -69.3% | Yes (5/5) |

The simulation draws 2,000 correlated multi-well paths with AR(1) error persistence and a well-level persistent bias term (`pooled gamma = 0.216`), fitted strictly on pre-cutoff cross-validation residuals. Forward-chaining rolling 30-day and 90-day empirical 80% coverage: pre-cutoff OOF `70.0% / 86.4%` (`n = 30 / 22`); test split `64.1% / 71.4%` (`n = 64 / 56`). Source tables: [portfolio_mc.csv](../outputs/tables/portfolio_mc.csv), [portfolio_mc_oof_validation.csv](../outputs/tables/portfolio_mc_oof_validation.csv), [portfolio_mc_test_rolling.csv](../outputs/tables/portfolio_mc_test_rolling.csv).

![Correlated Monte Carlo cumulative active-day field oil](../outputs/figures/cumulative_mc.png)

### Calendar-day oil and uptime breakdown (`2,226` calendar well-days)

| Well | Cal. Days | Actual (`kSm³`) | 7d Median Err (%) | 2-Stage (`kSm³`) | 2-Stage Err (%) | Shut-In Err (`kSm³`) | Rate Err (`kSm³`) | ML Hurdle Err (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | 475 | 420.7 | +10.5% | 448.4 | +6.6% | +1.9 | +25.7 | -6.9% |
| `15/9-F-12` | 475 | 146.7 | +12.9% | 153.5 | +4.7% | +5.3 | +1.5 | -18.1% |
| `15/9-F-14` | 475 | 62.2 | +17.2% | 71.0 | +14.0% | +6.3 | +2.5 | +2.0% |
| `15/9-F-15 D` | 475 | 57.4 | +9.9% | 63.7 | +11.1% | +6.0 | +0.3 | +32.3% |
| `15/9-F-1 C` | 326 | 40.4 | +19.5% | 51.9 | +28.3% | -0.4 | +11.8 | +25.6% |
| FIELD TOTAL | 2,226 | 727.4 | +12.0% | 788.4 | +8.4% | +19.2 | +41.8 | -3.5% (cancellation) |
| MEAN \|Well Err\| | — | — | 14.0% | — | 12.9% | — | — | 17.0% |

The primary 2-stage forecast multiplies the pre-cutoff CV-selected trailing 60-day average uptime by the ensemble's producing-day oil P50 prediction. The challenger multiplies the ML hurdle uptime model by the same rate forecast. Mean absolute well error (`12.93%` vs. `14.01%` baseline and `17.00%` ML hurdle) prevents cross-well sign cancellation from masking errors in the ML hurdle total (`-3.5%`). Source table: [calendar_oil_summary.csv](../outputs/tables/calendar_oil_summary.csv).

![Calendar-day oil and shut-in vs. rate error breakdown](../outputs/figures/calendar_oil.png)

### Feature importance (`17.91%` ensemble oil WAPE)

Within-well grouped permutation importance ([permutation_importance.csv](../outputs/tables/permutation_importance.csv)):

- **Oil drivers (delta MAE in % pts):** Rate & On-Stream (`+0.91% ± 0.19%`), Cyclic Shut-In/Restart (`+0.32% ± 0.06%`), Surface & Choke (`+0.22% ± 0.08%`), Reservoir Maturity (`+0.08% ± 0.02%`), Field Water Injection (`+0.03% ± 0.03%`), Downhole Pressure (`-0.04%`), Water Cut Dynamics (`-0.14%`).
- **Water cut drivers (delta MAE in pts):** Water Cut Dynamics (`+0.09 ± 0.02 pts`), Rate & On-Stream (`+0.08 ± 0.01 pts`).

![Within-well grouped permutation importance](../outputs/figures/permutation_importance.png)

### Multi-horizon accuracy (7, 30, and 90 days)

| Horizon | Scope | Oil 7d Median (%) | CRMP+Koval (%) | HistGBR (%) | GRU (%) | Ensemble (%) | vs. 7d Median | WC 7d Median (pts) | Koval WC (pts) | HistGBR WC (pts) | Ensemble WC (pts) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 7d | Continuous | 8.6 | 8.3 | 8.2 | 7.9 | 7.5 | +12.4% | 1.5 | 1.4 | 1.5 | 1.3 |
| 7d | All 5 wells | 15.1 | 16.7 | 13.8 | 14.9 | 13.4 | +11.8% | 3.0 | 3.0 | 2.6 | 2.4 |
| 30d | Continuous | 15.7 | 16.7 | 14.3 | 14.3 | 13.5 | +14.0% | 3.0 | 2.7 | 2.5 | 2.5 |
| 30d | All 5 wells | 20.6 | 21.8 | 18.2 | 20.1 | 18.5 | +10.2% | 4.0 | 3.6 | 3.5 | 3.3 |
| 90d | Continuous | 29.1 | 31.5 | 34.4 | 30.4 | 27.2 | +6.4% | 7.8 | 6.0 | 7.4 | 10.2 |
| 90d | All 5 wells | 31.0 | 35.6 | 37.2 | 31.2 | 28.7 | +7.6% | 7.9 | 6.3 | 7.1 | 9.3 |

*Training-budget note:* The headline 30-day accuracy (`17.91%` oil WAPE, `3.26 pts` water cut) uses 5 seeds and up to 60 epochs (`patience = 12`, `lr_patience = 5`). The multi-horizon comparison table ([horizon_benchmark.csv](../outputs/tables/horizon_benchmark.csv)) uses 3 seeds and up to 45 epochs (`patience = 10`, `lr_patience = 4`) across 7, 30, and 90 days. Standard well features are used at 7 and 30 days; CRMP and Koval features are added at 90 days based on pre-cutoff cross-validation.

![Multi-horizon oil and water cut error decay across all 5 wells](../outputs/figures/horizon_decay.png)

### Operational compute profile (Colab Pro NVIDIA L4, 22 GB VRAM)

| Model | Params | Train Time (per model) | Inference (`1,724` rows) |
| :--- | :---: | :---: | :---: |
| Quantile GRU (5 seeds) | 43,142 | 2.2 – 3.5 s | 3.4 – 3.8 ms |
| Quantile TCN (5 seeds) | 40,470 | 4.3 – 5.6 s | 7.5 – 7.7 ms |
| Histogram gradient boosting (6 quantile trees) | — | 5.5 s | 48.8 ms |

---

## 6. Norne and OPM Flow Cross-Field Benchmark

The same analytical physics and probabilistic ML workflow is evaluated on the public Norne field (`NORNE_ATW2013.DATA`) against 3D black-oil simulations from OPM Flow. Full CSV tables live in [open_loop_scoreboard.csv](../outputs/norne/open_loop_scoreboard.csv), [rolling_scoreboard.csv](../outputs/norne/rolling_scoreboard.csv), and [per_well_comparison.csv](../outputs/norne/per_well_comparison.csv).

### Setup and History-Match Disclosure

- **Test split:** September 2005 cutoff (`2005-09-01`), 15 monthly steps (`2005-09-01` to `2006-11-01`).
- **Cohort:** 10 scored producers (6 continuous: `B-2H`, `B-4DH`, `D-1CH`, `D-2H`, `E-1H`, `E-3CH`; 4 intermittent: `B-1H`, `B-3H`, `D-4AH`, `E-2AH`) and 4 excluded post-only or zero-pre-cutoff wells (`B-1AH`, `B-1BH`, `D-3BH`, `K-3H`). `D-1H` is frozen shut (`max WOPR = 0.0`). `E-3CH` carries its observed `1.01325 bara` bottom-hole pressure floor.
- **Conservation:** Observed field cumulative oil is `3,450.44 kSm³` (`3450.444592`) across every row of both benchmark modes (`tol = 0.001 kSm³`).
- **OPM Flow history-match disclosure:** Post-cutoff producers switch from `WCONHIST` to predictive `WCONPROD` bottom-hole pressure control with frozen injection. However, the public `NORNE_ATW2013.DATA` reservoir model is manually history-matched to 1997–2006 field history and therefore likely incorporates test-period information. Analytical and ML models consume only observed monthly producer and injector rates, never OPM-simulated rates, water cuts, or bottom-hole pressures.

### Mode 1 — 15-Month Open-Loop From September 2005

| Case | Oil Cont (6w, %) | Oil Vol-Wtd (10w, %) | WC Cont (6w, pts) | WC All-10 (pts) | Field Cum. Err (%) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| OPM history-matched (WC only) | — | — | 13.01 | 12.14 | — | 215.42 |
| OPM Flow (BHP, frozen inj) | 45.51% | 54.79% | 13.28 | 11.92 | +12.17% | 240.25 |
| OPM Flow (LRAT, frozen inj) | 45.12% | 51.58% | 13.06 | 12.19 | -4.24% | 249.63 |
| OPM Flow (BHP, actual inj) | 42.94% | 51.06% | 12.79 | 11.65 | +1.07% | 255.27 |
| Last observed value | 99.10% | 105.05% | 12.14 | 18.89 | +85.46% | 0.02 |
| Arps DCA | 63.89% | 82.67% | 12.14 | 18.89 | +49.50% | 0.05 |
| CRMP + Koval (frozen inj) | 64.90% | 78.99% | 10.01 | 18.28 | +13.01% | 0.35 |
| CRMP + Koval (actual inj) | 65.44% | 79.25% | 9.50 | 17.93 | +6.85% | 0.39 |

*Runtimes come from [open_loop_scoreboard.csv](../outputs/norne/open_loop_scoreboard.csv). OPM Flow ran on 4-rank Colab CPU High-RAM (`215.42 s` history checkpoint plus `24.83–39.85 s` restarts). CRMP + Koval, DCA, and last observed ran locally. All 8/8 non-fallback producers converged under column-scaled SLSQP.*

- **Physics vs. injection schedule:** Replacing frozen pre-cutoff injection controls with the actual post-cutoff injection schedule drops OPM Flow cumulative field oil error from `+12.17%` to `+1.07%`, and CRMP + Koval from `+13.01%` to `+6.85%`.
- **Speed vs. accuracy:** CRMP + Koval (frozen injection) runs in `0.350 s` versus `240.25 s` for OPM Flow (about `686x` faster). It lowers continuous-well water cut error (`10.01` vs. `13.28 pts`; actual injection `9.50` vs. `12.79 pts`), while OPM Flow leads open-loop oil (`45.51%` vs. `64.90%`) and all-10 water cut (`11.92` vs. `18.28 pts`).

![Norne open-loop OPM Flow vs CRMP + Koval comparison](../outputs/norne/open_loop_opm_vs_crmp.png)

### Mode 2 — Rolling Monthly Multi-Horizon (1-Month and 3-Month)

Oil models train strictly on active-to-active monthly transitions (`oil_actual > 1.0` and `anchor_oil > 1.0 Sm³/d`, log-delta clipped to `[-8.5, 2.0]`, neural CRMP features fit before the validation split). Online CQR + ACI scores resolved active-to-active transitions causally with an upper cap of `2.5 × max_train_oil_rate` (`17,584 Sm³/d`; max observed upper bound `10,383 Sm³/d`). Monthly Monte Carlo bands use pre-cutoff calibrated out-of-fold residuals, exclude shut-ins from residual z-scores, and apply clipped-support Jensen centering (`max |drift| = 2.21%`). All 7 models score identical `10/10` wells for water cut (`117` periods at 1 month, `115` at 3 months).

| Horizon | Model | Oil Cont (6w, %) | Active-Only All-10 (%) | WC Cont / All-10 (pts) | Field Cum. Err (%) | CQR Oil A2A / Act (%) | CQR WC Cov (%) | MC P90–P10 (`kSm³`, Drift, In?) | Runtime (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1m | Last observed value | 26.67% | 47.58% | 2.75 / 5.06 | +8.77% | — | — | — | <0.01 |
| 1m | Rolling DCA | 25.81% | 45.84% | 2.75 / 5.06 | +3.18% | — | — | — | <0.01 |
| 1m | Rolling CRMP + Koval | 42.26% | 58.45% | 3.80 / 5.84 | +8.51% | — | — | — | 0.36 |
| 1m | HistGBR | 29.00% | 54.05% | 2.60 / 5.18 | +4.22% | 77.1% / 73.5% | 82.1% | 3,325 – 4,062 (+2.2%, Yes) | 1.38 |
| 1m | GRU | 30.67% | 49.40% | 2.61 / 5.06 | +4.31% | 83.5% / 79.5% | 82.9% | 3,139 – 4,056 (-0.5%, Yes) | 6.92 |
| 1m | TCN | 31.37% | 57.77% | 2.84 / 4.67 | +11.46% | 83.5% / 77.8% | 87.2% | 3,335 – 4,511 (+1.2%, Yes) | 10.31 |
| 1m | Ensemble (50/25/25) | 29.63% | 51.74% | 2.63 / 4.93 | +6.08% | 80.7% / 76.9% | 85.5% | 3,286 – 4,086 (+0.1%, Yes) | 18.61 |
| 3m | Last observed value | 51.69% | 69.99% | 6.30 / 7.64 | +29.21% | — | — | — | <0.01 |
| 3m | Rolling DCA | 45.25% | 65.86% | 6.30 / 7.64 | +13.92% | — | — | — | <0.01 |
| 3m | Rolling CRMP + Koval | 53.21% | 69.62% | 7.36 / 8.55 | +1.06% | — | — | — | 0.37 |
| 3m | HistGBR | 41.98% | 52.77% | 6.36 / 7.72 | +19.27% | 82.2% / 77.8% | 87.8% | 3,522 – 4,640 (-1.8%, No) | 1.48 |
| 3m | GRU | 43.00% | 54.98% | 5.56 / 9.56 | +11.19% | 84.1% / 78.6% | 73.9% | 3,065 – 4,914 (0.0%, Yes) | 4.66 |
| 3m | TCN | 48.67% | 59.14% | 6.15 / 10.53 | +20.67% | 81.3% / 75.2% | 81.7% | 3,439 – 5,252 (+1.6%, Yes) | 6.87 |
| 3m | Ensemble (50/25/25) | 43.47% | 54.76% | 5.65 / 9.10 | +15.58% | 80.4% / 75.2% | 80.9% | 3,336 – 4,873 (+0.3%, Yes) | 13.01 |

- **Small-sample boundary:** With only 94 pre-cutoff monthly training steps, rolling DCA leads 1-month oil (`25.81%` vs. ensemble `29.63%`), while ML leads 3-month oil (HistGBR `41.98%`, ensemble `43.47%` vs. DCA `45.25%` and last observed `51.69%`; active-only all-10 `52.77%–54.76%` vs. `65.86%–69.99%`) and continuous-well water cut at both horizons (`2.60–2.63` vs. `2.75 pts` at 1 month; GRU `5.56` and ensemble `5.65` vs. `6.30 pts` at 3 months). Calibrated Monte Carlo bands enclose `3,450.44 kSm³` in 7 of 8 runs (4/4 at 1 month, 3/4 at 3 months) with `73.1%–80.7%` width reduction.
- **Pre-cutoff 3-fold CV ([rolling_cv_scoreboard.csv](../outputs/norne/rolling_cv_scoreboard.csv), `2004-03` to `2005-08`, 9 WC wells, `140 / 136` periods):** 1-month continuous oil: DCA `21.94%`, last observed `22.55%`, ensemble `26.82%` (water cut: HistGBR `2.31`, ensemble `2.49` vs. last observed `2.55 pts`). 3-month continuous oil: DCA `35.77%`, CRMP + Koval `36.15%`, ensemble `38.48%` (water cut: HistGBR `5.51`, ensemble `5.84` vs. last observed `6.47 pts`).
- **`D-1CH` water-cut recovery:** OPM Flow over-predicts `D-1CH` water cut (`77.04%` vs. observed `29.48%`, `47.56 pts` MAE; history-matched run `41.29 pts`), whereas CRMP + Koval (frozen injection) gets `4.91 pts` (`27.12%`) and rolling monthly ML gets `4.06–4.19 pts` at 1 month and `5.64–6.60 pts` at 3 months (ensemble `4.14` / `5.76 pts`).

![Norne rolling monthly comparison, portfolio MC ranges, and runtime tradeoff](../outputs/norne/rolling_cqr_and_runtime.png)

---

## 7. Assumptions and Known Limitations

- **Unpredictable shut-ins:** Operational choke changes and interventions dominate calendar-day oil error on intermittent Volve wells (`15/9-F-15 D`: `94.9%` shut-in error share; `15/9-F-1 C`: `44.4%` actual uptime), which is why trailing 60-day average uptime beats tree-based classifiers. In Norne Mode 1, open-loop models cannot see post-cutoff shut-ins (`B-1H` active 2/15 months, `E-2AH` 6/15, `D-4AH` 8/15).
- **0D physics and deck observability limits:** On Volve, `15/9-F-12` lost its downhole pressure gauge after `2010-10-11` (`J_bhp = 0.0`, liquid fit `R² = -0.062`), young wells hit Koval `K = 25.0`, and `F-1 C`, `F-11`, and `F-12` sit on `tau` bounds. On Norne, zero historical water injection rates in the schedule require extracting achieved injection from the OPM history run (`WWIT`/`WGIT`, with `C-1H` capped at 600 bara on 78/281 pre-cutoff steps); the 10-well CRMP mass balance omits roughly 10 abandoned older producers; the linear gas equivalence factor (`Bg = 0.004 rm³/Sm³`) approximates 3-phase black-oil gas dissolution; and `E-3CH` carries an atmospheric `1.01325 bara` floor in `NORNE_ATW2013.DATA`.
- **Monte Carlo and calendar-day oil scope:** Both daily and monthly Monte Carlo simulations apply a Gaussian copula to active-rate residuals only (excluding shut-in uncertainty) and estimate persistent bias `gamma` from small block counts (`max_gamma = 0.25`; pooled `0.216` on Volve; 3-month blocks on Norne). Pre-cutoff validation out-of-fold predictions used for CQR warmup carry mild early-stopping optimism. Calendar-day oil uses an extended forward-fill fallback on shut-ins longer than 10 days, and Norne Mode 2 handles young-well cold starts (`E-2AH`, `E-3CH`) without a separate monthly uptime model.
- **90-day water-cut residual extrapolation:** The physics-assisted ensemble improves 90-day oil error (`28.66%` all 5 wells, `27.22%` continuous), but the GRU head extrapolates the Koval residual under late-life shift (`10.66 pts` vs. Koval `6.26`, HistGBR `7.10`, and 7d median baseline `7.85`). Bounded residual heads can be tested via pre-cutoff CV in future work.
