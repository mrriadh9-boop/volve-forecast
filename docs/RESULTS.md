# Detailed Results and Benchmark Reference

[Docs Index](README.md) · [Custom Field](CUSTOM_FIELD.md) · [Architecture](ARCHITECTURE.md) · [Decisions](DECISIONS.md) · [Project README](../README.md)

This document contains the per-well tables, cross-validation logs, metric definitions, and diagnostics behind [README.md](../README.md).

## Contents

1. [Metric Definitions and Accounting Conventions](#1-metric-definitions-and-accounting-conventions)
2. [Volve Headline Summary (`v0.8.0`)](#2-volve-headline-summary-v080)
3. [Volve Pre-Cutoff Cross-Validation (`< 2015-06-01`, 3 Expanding Folds)](#3-volve-pre-cutoff-cross-validation--2015-06-01-3-expanding-folds)
4. [Volve Reservoir Physics and Gauge Diagnostics](#4-volve-reservoir-physics-and-gauge-diagnostics)
5. [Volve Per-Well Test Results (`>= 2015-06-01`)](#5-volve-per-well-test-results--2015-06-01)
6. [Norne and OPM Flow Cross-Field Benchmark](#6-norne-and-opm-flow-cross-field-benchmark)
7. [Egg Model Twin Experiment and Chronos-3 Scaling (`v0.9.0`)](#7-egg-model-twin-experiment-and-chronos-3-scaling-v090)
8. [Counterfactual Waterflood Optimization Verified in 3D OPM Flow (`v1.0.0`)](#8-counterfactual-waterflood-optimization-verified-in-3d-opm-flow-v100)
9. [Assumptions and Known Limitations](#9-assumptions-and-known-limitations)

## Benchmark Scope Matrix

| Benchmark | Provenance | Cadence & Split | Scope | Primary Artifacts |
| :--- | :---: | :--- | :--- | :--- |
| Volve | `v0.8.0` | Daily, blind `>= 2015-06-01` (5 producers) | 7/30/90d ML + physics, CQR+ACI, active & calendar MC, 5-origin backtest | `outputs/tables/`, `outputs/figures/` |
| Norne | `v0.8.0` | Monthly, blind `>= 2005-09-01` (10 producers) | 15m open-loop OPM Flow vs. CRMP+Koval; 1m/3m rolling ML & DCA | `outputs/norne/` |
| Egg + Chronos-3 | `v0.9.0` | 10-day, `T_cut = 2160d` (4 producers) | Uncontaminated 3D twin experiment (Mode 1 & 2) + zero-shot Chronos-3 | `outputs/egg/`, [foundation_challenger.csv](../outputs/tables/foundation_challenger.csv) |
| Egg Opt | `v1.0.0` | 10-day, `T_cut = 1440d / 2160d` (8 injectors) | Bootstrap CRMP + Gentil WOR optimization graded in 3D OPM Flow (12 runs) | [egg_opt_scoreboard.csv](../outputs/egg/egg_opt_scoreboard.csv) |

Frozen Volve outputs (`outputs/tables/`, `outputs/figures/`) come from the `v0.8.0` run (standard well features at 7 and 30 days, bounded `±0.15` Koval-residual physics-assisted features with `[0.25, 0.25, 0.50]` water-cut blend weights at 90 days). Egg Model and Chronos-3 outputs come from `v0.9.0`, counterfactual optimization outputs from `v1.0.0`, and Norne results reflect the CSV scoreboards in `outputs/norne/`.

**Reconciliation notes**

- **Bootstrap files:** `bootstrap_cis.csv` (30-day evaluation run) and `horizon_bootstrap_cis.csv` (horizon run) resample independently; their 30-day estimates differ by about `0.004%` (e.g. `+2.21` vs. `+2.22` pts margin rounds differently in the tables below).
- **`v0.7.0` to `v0.8.0` at 90 days:** the bounded Koval-residual head cut water-cut MAE from `9.27` to `7.33 pts` but raised 90-day oil WAPE from `28.66%` to `29.20%` (`+0.54 pts`). It is an exploratory configuration introduced after `v0.7.0` lost on water cut, and both 90-day paired 95% CIs straddle zero.
- **Calendar-day Monte Carlo:** the P50 (`798.5 kSm³`) is `+0.8%` above the deterministic two-stage forecast (`792.0 kSm³`, `+8.9%` vs. actual) and `+9.8%` above actual booked oil (`727.4 kSm³`).
- **5-origin backtest:** 2 origins (`2014-09`, `2015-03`) overlap pre-cutoff CV windows, 1 (`2014-03`) is an independent pre-cutoff origin, and 2 (`2015-06`, `2015-12`) are halves of the `>= 2015-06-01` blind window.
- **Chronos-3 row counts and units:** Volve foundation rows use `n = 1,767` active blind well-days, versus `1,724` in `test_scoreboard.csv` and `1,672` under the stricter mask; foundation Winkler scores are in linear `Sm³/d`, whereas Volve calibration Winkler scores are in log-space for oil, so the two are not comparable.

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

**Oil MASE** (`compute_well_mase`): scale-free mean absolute scaled error computed per well as the forecast MAE divided by the in-sample 1-day-ahead naive MAE (`seasonal_lag = 1`) on pre-cutoff training rows. Because the denominator measures 1-day step changes while forecasts target 7-, 30-, and 90-day horizons, `MASE > 1.0` at 30 days (`1.55`) or 90 days (`3.07`) does not mean the model trails the 30-day or 90-day trailing-median horizon baseline.

---

## 2. Volve Headline Summary (`v0.8.0`)

Test split: `>= 2015-06-01` (`1,724` producing well-days, `2,226` calendar well-days), 30-day horizon.

| Metric | 7d median baseline (`anchor_oil`) | Ensemble (50/25/25) | 95% Block-Bootstrap CI |
| :--- | :---: | :---: | :---: |
| Oil WAPE — all 5 wells (`1,724` producing well-days) | 20.56% | 18.35% (+2.21 pts vs. baseline) | 15.98% – 21.48% |
| Oil WAPE improvement (7d median baseline − Ensemble, all 5 wells) | — | +2.21 pts | +0.98 – +3.54 pts |
| Oil WAPE — continuous (4 wells) | 15.66% | 13.16% | 11.84% – 14.56% |
| Oil WAPE — cyclic (`15/9-F-1 C`) | 40.17% | 39.09% (HistGBR: 37.87%) | — |
| Water cut MAE — all 5 wells | 3.97 pts | 3.25 pts | 2.84 – 3.70 pts |
| Calibrated oil coverage (target 80%) | — | 76.58% (raw 68.0%, Winkler 1.122) | 72.19% – 81.13% |
| Calibrated water cut coverage (target 80%) | — | 79.01% (raw 68.7%, Winkler 0.192) | 74.35% – 83.83% |
| Active-day cum. oil (actual `722.9 kSm³`) | +10.12% (`796.1`) | +6.00% (`766.3 kSm³`) | +3.81% – +8.30% |
| Correlated Monte Carlo P90–P10 (`kSm³`, active-day) | — | 696.9 – 858.8 (P50 `767.9`, drift +0.20%, 5/5 in band, -68.1% width) | — |
| Calendar-day oil (`2,226` calendar well-days, actual `727.4 kSm³`) | +12.03% (mean abs. 14.01%) | +8.88% (`792.0 kSm³`, mean abs. 14.13%) | — |
| Coupled Calendar-Day MC (`moving_block_uptime`, `kSm³`) | — | 689.0 – 919.7 (P50 `798.5`, drift +0.82%, 4/5 in band) | — |

`v0.8.0` unifies the 5-seed / 60-epoch training budget across 7, 30, and 90 days with pre-instantiation seeding, quarantines the verified `15/9-F-12` May 24–25, 2008 `+8,000 Sm³` water-spike rows (`BORE_WAT_VOL`, `wat_24h`, and `water_cut` masked to `NaN`), derives all pruning specs and `max_hist = 90` strictly inside pre-cutoff CV (`< 2015-06-01`), promotes a bounded `±0.15` Koval-residual head with `[0.25, 0.25, 0.50]` water-cut blend weights at 90 days, and adds coupled calendar-day MC plus a 5-origin expanding backtest.

---

## 3. Volve Pre-Cutoff Cross-Validation (`< 2015-06-01`, 3 Expanding Folds)

All design choices, physics parameters, scalers, uptime models, and calibration settings are fit strictly before `2015-06-01` (and before each fold's validation start date inside CV).

- **Locked baseline settings:** Log-ratio median oil target, 3-model ensemble (50% GRU, 25% causal dilated TCN, 25% histogram gradient boosting model), and symmetric CQR + ACI (`aci_gamma = 0.01`, `min_hist = 15`, `max_hist = 90`, causal validation warmup).
- **Rejected calibration variant:** Asymmetric two-sided CQR + ACI was rejected on pre-cutoff Fold 3 out-of-fold predictions because Bonferroni (`alpha / 2`) widened oil bands from `805.1` to `1,142.1 Sm³/d` and degraded oil Winkler from `1.230` to `1.526` (water cut Winkler `0.269` to `0.299`).
- **Uptime model CV ([uptime_cv.csv](../outputs/tables/uptime_cv.csv), `1,365` calendar OOF rows):**
  - Trailing 60-day average uptime (selected): RMSE `32.30 pts`, MAE `23.81 pts`, Brier `0.140`, bias `-0.47%`
  - Trailing 30-day average uptime: RMSE `34.41 pts`, MAE `24.09 pts`, Brier `0.160`, bias `-1.36%`
  - Hurdle classifier + conditional regressor: RMSE `38.46 pts`, MAE `28.34 pts`, Brier `0.168`, bias `-1.62%`
  - Direct gradient boosting regressor: RMSE `40.13 pts`, MAE `31.38 pts`, Brier `0.179`, bias `-7.90%`
- **Pre-cutoff feature-group importance ([pre_cutoff_cv_importance.csv](../outputs/tables/pre_cutoff_cv_importance.csv)):**
  - Oil drop candidates (negative delta means removing the group improved CV error): Field Water Injection (`-0.018%`).
  - Water cut drop candidates: Field Water Injection (`-0.022 pts`).

### 30-Day CV Experiments ([cv_ablation_h30.csv](../outputs/tables/cv_ablation_h30.csv), 5 Seeds, `N = 1,100`)

| Candidate | Oil All (%) | WC All (pts) | Raw Oil Cov (%) | Raw WC Cov (%) | Oil Winkler | WC Winkler | Decision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Baseline ensemble (`joint_v1_baseline`) | 18.29 | 3.71 | 66.9 | 67.4 | 1.551 | 0.250 | Retained (7d, 30d) |
| Decoupled pruned ensemble (`asym_decoupled_v1`) | 18.63 | 3.67 | 70.9 | 66.5 | 1.547 | 0.243 | Failed oil gate |
| Decoupled ensemble (`asym_decoupled_v3_crm`) | 23.98 | 4.52 | 67.4 | 62.8 | 1.583 | 0.262 | Rejected |
| Decoupled ensemble (`asym_decoupled_v3_crm_koval_resid`) | 24.00 | 4.44 | 66.7 | 61.6 | 1.586 | 0.264 | Rejected |
| Decoupled ensemble (`asym_decoupled_v3_crm_physreg`) | 24.07 | 4.51 | 66.9 | 64.4 | 1.590 | 0.262 | Rejected |
| Joint ensemble (`joint_v3_crm_physics`) | 25.46 | 4.29 | 60.6 | 61.9 | 1.630 | 0.267 | Rejected |
| Standalone CRMP + Koval | 24.81 | 4.41 | 0.0 | 2.5 | 3.095 | 0.441 | Baseline |
| 7d median baseline | 19.31 | 4.19 | — | — | — | — | Baseline |

### 90-Day CV Check ([cv_ablation_h90.csv](../outputs/tables/cv_ablation_h90.csv), `N = 1,101`)

| Candidate | WC Mode (Bound) | WC Weights | Oil All (%) | WC All (pts) | Oil Winkler | WC Winkler | Decision |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `decoupled_v3_bounded_gbr50_h90` | `koval_residual_bounded` (`±0.15`) | `[0.25, 0.25, 0.5]` | 32.64 | 7.78 | 2.800 | 0.632 | Promoted (combined Winkler gate) |
| `joint_v3_bounded_d10_h90` | `koval_residual_bounded` (`±0.10`) | `[0.50, 0.25, 0.25]` | 33.44 | 7.91 | 2.792 | 0.662 | Candidate |
| `joint_v3_bounded_d15_h90` | `koval_residual_bounded` (`±0.15`) | `[0.50, 0.25, 0.25]` | 33.53 | 7.82 | 2.820 | 0.642 | Candidate |
| `joint_v3_crm_koval_resid_h90` | `koval_residual` (unbounded) | `[0.50, 0.25, 0.25]` | 34.05 | 7.94 | 2.866 | 0.623 | Unbounded incumbent |
| `joint_v3_bounded_d20_h90` | `koval_residual_bounded` (`±0.20`) | `[0.50, 0.25, 0.25]` | 34.35 | 8.03 | 2.811 | 0.647 | Candidate |
| `joint_v1_baseline_h90` | `anchor_delta` | `[0.50, 0.25, 0.25]` | 37.28 | 11.25 | 2.998 | 0.854 | Replaced at 90d |
| `crmp_koval_physics_h90` | — | — | 38.90 | 9.74 | 7.834 | 0.974 | Baseline |

`decoupled_v3_bounded_gbr50_h90` beats `joint_v1_baseline_h90` on all 4 metrics and clears the bounded WC gate against unbounded incumbent `joint_v3_crm_koval_resid_h90` on oil WAPE (`32.64%` vs. `34.05%`), WC MAE (`7.78` vs. `7.94 pts`), oil Winkler (`2.800` vs. `2.866`), combined Winkler (`5.958` vs. `5.981`), and raw WC Winkler tolerance (`0.632` vs. `0.623`, `+0.009 <= +0.02`).

---

## 4. Volve Reservoir Physics and Gauge Diagnostics

![Volve field history and gauge audit](../outputs/figures/field_history_and_gauges.png)

- **Gauge health audit and `15/9-F-12` fallback ([gauge_health_audit.csv](../outputs/tables/gauge_health_audit.csv)):** `15/9-F-12` lost its downhole pressure gauge after `2010-10-11` (`912 / 2,798` valid active days, `32.6%` uptime), while surface sensors (WHP, WHT, choke) stayed 100% intact. Bounded causal forward-fill plus a missing-gauge flag keeps all `2,798` active days. In CRMP, `J_bhp` is automatically set to `0.0` (`tau = 365 d`, `f_F4 = 0.718`, `f_F5 = 0.161`, liquid fit `R² = -0.053`), yielding `21.11%` standalone CRMP oil error on `15/9-F-12`.
- **`15/9-F-12` May 2008 water-spike quarantine:** Two verified `+8,000 Sm³` sensor spikes on `15/9-F-12` (`2008-05-24`: `8,019.72 Sm³`; `2008-05-25`: `8,019.74 Sm³`, vs. `19.71` and `19.77 Sm³` on adjacent days) are quarantined via `KNOWN_WATER_ANOMALY_ROWS` in `src/volve/data.py`, masking `BORE_WAT_VOL`, `wat_24h`, and `water_cut` to `NaN` while preserving the rows and `oil_24h`. Downstream builders propagate `NaN` water rates cleanly without contributing `+8,020 Sm³` to cumulative liquid or introducing `NaN` training targets.
- **`15/9-F-5` injector-only handling:** `15/9-F-5` ran as a water injector (`3,146` rows) and converted to an oil producer on `2016-04-11` (0 pre-cutoff active producer days). It stays in field and per-injector water injection (`FLOW_KIND == "injection"`, zero-filled after conversion) and is excluded from producer modeling across all horizons and uptime datasets.
- **Standalone physics signal on `15/9-F-11` and water cut:** With column-scaled CRMP (refined time constants) and allocated-injection Koval throughput, pre-cutoff CRMP + Koval hits `9.91%` oil WAPE on `15/9-F-11` (better than the 7d median baseline `14.63%`, rolling DCA `14.22%`, and the ensemble `12.10%`). Standalone Koval also beats the 7d median baseline on water cut at both 30 days (`3.58` vs. `3.97 pts`) and 90 days (`6.26` vs. `7.85 pts`).
- **Young-well Koval upper-bound saturation ([koval_parameters.csv](../outputs/tables/koval_parameters.csv)):** Under allocated-injection throughput, low pre-cutoff cumulative water pushes `15/9-F-1 C` (`W_max = 0.258 Mm³`), `15/9-F-11` (`0.359 Mm³`), and `15/9-F-15 D` (`0.092 Mm³`) to the heterogeneity upper bound (`K = 25.0`). Mature producers `15/9-F-12` (`K = 1.96`, `W_max = 11.84 Mm³`) and `15/9-F-14` (`K = 3.42`, `W_max = 10.69 Mm³`) are well constrained.
- **Bounded 90-day water-cut residual outcome:** In `v0.8.0`, clamping the 90-day Koval residual to `±0.15` (`tanh` head in neural models and symmetric clip in `invert_predictions`) with `[0.25, 0.25, 0.50]` GBR-heavy water-cut blend weights cuts 90-day all-5 water-cut error from `9.27 pts` (`v0.7.0`) to `7.33 pts` vs. `7.85 pts` baseline (GRU `7.60 pts`, HistGBR `7.37 pts`, standalone Koval `6.26 pts`). Oil WAPE at 90 days is `29.20%` vs. `31.00%` baseline (continuous `27.45%` vs. `29.08%`).

![CRMP connectivity diagnostics](../outputs/figures/crmp_connectivity.png)

---

## 5. Volve Per-Well Test Results (`>= 2015-06-01`)

### 30-day per-well accuracy (`1,724` producing well-days)

| Well | Regime | Oil 7d Median (%) | Static Arps (%) | Rolling DCA (%) | CRMP+Koval (%) | HistGBR (%) | GRU (%) | Ensemble (%) | Oil MASE | WC 7d Median (pts) | WC Koval (pts) | WC Ensemble (pts) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | Continuous | 14.6 | 36.2 | 14.2 | 9.9 | 17.0 | 11.1 | 12.1 | 1.91 | 4.1 | 3.7 | 3.3 |
| `15/9-F-12` | Continuous | 16.0 | 59.2 | 14.3 | 21.1 | 12.4 | 12.0 | 11.6 | 0.38 | 2.3 | 1.6 | 1.4 |
| `15/9-F-1 C` | Cyclic | 40.2 | 37.4 | 37.8 | 42.1 | 37.9 | 40.5 | 39.1 | 2.45 | 7.8 | 7.2 | 6.4 |
| `15/9-F-15 D` | Continuous | 20.9 | 48.8 | 20.5 | 25.3 | 22.7 | 19.3 | 19.6 | 2.87 | 5.0 | 5.0 | 4.5 |
| `15/9-F-14` | Continuous | 11.1 | 58.4 | 9.9 | 10.6 | 8.8 | 9.9 | 9.3 | 0.15 | 0.5 | 0.5 | 0.6 |
| MEAN (Continuous) | Continuous | 15.7 | 50.6 | 14.7 | 16.7 | 15.2 | 13.1 | 13.2 | 1.33 | 3.0 | 2.7 | 2.5 |
| MEAN (Cyclic) | Cyclic | 40.2 | 37.4 | 37.8 | 42.1 | 37.9 | 40.5 | 39.1 | 2.45 | 7.8 | 7.2 | 6.4 |
| MEAN (All 5 wells) | All | 20.6 | 48.0 | 19.3 | 21.8 | 19.7 | 18.6 | 18.3 | 1.55 | 4.0 | 3.6 | 3.2 |

### Prediction interval calibration (`aci_gamma = 0.01`, `max_hist = 90`, symmetric)

| Well | Regime | Oil Cov Raw (%) | Oil Cov Cal (%) | Oil Width Raw -> Cal (Sm³/d) | WC Cov Raw (%) | WC Cov Cal (%) | WC Width Raw -> Cal (pts) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | Continuous | 77.8 | 75.4 | 364.8 -> 696.6 | 42.6 | 81.5 | 5.4 -> 13.5 |
| `15/9-F-12` | Continuous | 72.0 | 75.6 | 111.3 -> 124.8 | 88.5 | 82.3 | 5.3 -> 5.1 |
| `15/9-F-1 C` | Cyclic | 49.6 | 74.0 | 209.6 -> 551.0 | 64.9 | 77.9 | 15.8 -> 22.6 |
| `15/9-F-15 D` | Continuous | 58.4 | 76.8 | 62.6 -> 133.8 | 47.4 | 77.8 | 6.1 -> 19.6 |
| `15/9-F-14` | Continuous | 82.5 | 81.0 | 48.9 -> 54.7 | 100.0 | 75.6 | 4.5 -> 2.3 |
| MEAN (All 5 wells) | All | 68.0 | 76.6 | 159.5 -> 312.2 | 68.7 | 79.0 | 7.4 -> 12.6 |

Symmetric CQR + ACI Winkler scores ([cqr_blind_comparison.csv](../outputs/tables/cqr_blind_comparison.csv)): Oil `1.122`, water cut `0.192`.

![Calibrated 30-day 80% prediction intervals for all 5 Volve wells](../outputs/figures/cqr_intervals.png)

### Cumulative field oil (Monte Carlo, active-day)

| Well | Producing Days | Actual (`kSm³`) | P50 Sum (`kSm³`) | Daily Sum P90–P10 (`kSm³`) | MC P90 / P50 / P10 (`kSm³`) | P50 Drift | Width Red. | In Band? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | 460 | 423.5 | 450.6 | 332.1 – 652.5 | 384.5 / 448.0 / 529.9 | -0.58% | -54.6% | Yes |
| `15/9-F-12` | 435 | 147.9 | 149.7 | 128.3 – 182.5 | 138.1 / 149.6 / 164.9 | -0.09% | -50.7% | Yes |
| `15/9-F-1 C` | 131 | 35.9 | 45.1 | 23.7 – 95.8 | 31.3 / 45.1 / 65.8 | +0.08% | -52.2% | Yes |
| `15/9-F-15 D` | 293 | 53.1 | 55.3 | 40.6 – 79.7 | 46.5 / 55.1 / 66.4 | -0.36% | -49.4% | Yes |
| `15/9-F-14` | 405 | 62.5 | 65.6 | 56.3 – 78.4 | 60.7 / 65.7 / 71.8 | +0.07% | -49.7% | Yes |
| FIELD TOTAL | 1,724 | 722.9 | 766.3 | 580.8 – 1,089.1 | 696.9 / 767.9 / 858.8 | +0.20% | -68.1% | Yes (5/5) |

The simulation draws 2,000 correlated multi-well paths with AR(1) error persistence and a well-level persistent bias term (`pooled gamma = 0.218`), fitted strictly on pre-cutoff cross-validation residuals. Forward-chaining rolling 30-day and 90-day empirical 80% coverage: pre-cutoff OOF `70.0% / 81.8%` (`n = 30 / 22`); test split `68.8% / 64.3%` (`n = 64 / 56`). Source tables: [portfolio_mc.csv](../outputs/tables/portfolio_mc.csv), [portfolio_mc_oof_validation.csv](../outputs/tables/portfolio_mc_oof_validation.csv), [portfolio_mc_test_rolling.csv](../outputs/tables/portfolio_mc_test_rolling.csv).

![Correlated Monte Carlo cumulative active-day field oil](../outputs/figures/cumulative_mc.png)

### Calendar-day oil and uptime breakdown (`2,226` calendar well-days)

| Well | Cal. Days | Actual (`kSm³`) | 7d Median Err (%) | 2-Stage (`kSm³`) | 2-Stage Err (%) | Shut-In Err (`kSm³`) | Rate Err (`kSm³`) | ML Hurdle Err (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | 475 | 420.7 | +10.5% | 448.9 | +6.7% | +1.8 | +26.4 | -6.8% |
| `15/9-F-12` | 475 | 146.7 | +12.9% | 153.7 | +4.8% | +5.3 | +1.7 | -18.1% |
| `15/9-F-14` | 475 | 62.2 | +17.2% | 71.6 | +15.1% | +6.4 | +3.0 | +3.0% |
| `15/9-F-15 D` | 475 | 57.4 | +9.9% | 64.7 | +12.7% | +6.4 | +0.9 | +34.1% |
| `15/9-F-1 C` | 326 | 40.4 | +19.5% | 53.1 | +31.4% | -0.4 | +13.1 | +27.5% |
| FIELD TOTAL | 2,226 | 727.4 | +12.0% | 792.0 | +8.9% | +19.6 | +45.0 | -3.1% (cancellation) |
| MEAN \|Well Err\| | — | — | 14.0% | — | 14.1% | — | — | 17.9% |

The primary 2-stage forecast multiplies the pre-cutoff CV-selected trailing 60-day average uptime by the ensemble's producing-day oil P50 prediction. The challenger multiplies the ML hurdle uptime model by the same rate forecast. Mean absolute well error (`14.13%` vs. `14.01%` baseline and `17.88%` ML hurdle) prevents cross-well sign cancellation from masking errors in the ML hurdle total (`-3.1%`). Source table: [calendar_oil_summary.csv](../outputs/tables/calendar_oil_summary.csv).

![Calendar-day oil and shut-in vs. rate error breakdown](../outputs/figures/calendar_oil.png)

### Coupled calendar-day Monte Carlo (`moving_block_uptime + gaussian_ar1_bias`)

| Well | Cal. Days | Actual Booked (`kSm³`) | Det. 2-Stage (`kSm³`) | MC P90 / P50 / P10 (`kSm³`) | P50 Drift | In Band? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | 475 | 420.7 | 448.9 | 376.8 / 446.9 / 530.8 | -0.45% | Yes |
| `15/9-F-12` | 475 | 146.7 | 153.7 | 141.2 / 154.5 / 171.0 | +0.53% | Yes |
| `15/9-F-14` | 475 | 62.2 | 71.6 | 65.4 / 71.7 / 79.2 | +0.11% | No |
| `15/9-F-15 D` | 475 | 57.4 | 64.7 | 39.2 / 67.4 / 91.4 | +4.26% | Yes |
| `15/9-F-1 C` | 326 | 40.4 | 53.1 | 8.5 / 51.8 / 110.5 | -2.49% | Yes |
| FIELD TOTAL | 2,226 | 727.4 | 792.0 | 689.0 / 798.5 / 919.7 | +0.82% | Yes (4/5) |

Well `15/9-F-14` falls below P90 (`62.2` vs. `65.4 kSm³`) after its test-period uptime dropped from `96.3%` (pre-cutoff trailing 60-day average) to `84.7%`. Rolling 30-day / 90-day coverage ([calendar_portfolio_mc_oof_validation.csv](../outputs/tables/calendar_portfolio_mc_oof_validation.csv), [calendar_portfolio_mc_test_rolling.csv](../outputs/tables/calendar_portfolio_mc_test_rolling.csv)):

| Split | Uptime Method | Window | N | MC Cov 80 (%) | Width (`kSm³`) | Winkler (`kSm³`) | Mean P50 Drift (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pre-cutoff OOF | `markov_turnaround` | 30d / 90d | 30 / 22 | 50.0% / 59.1% | 38.9 / 91.4 | 117.3 / 132.6 | -3.16% / -0.06% |
| Pre-cutoff OOF | `moving_block_uptime` | 30d / 90d | 30 / 22 | 50.0% / 72.7% | 40.8 / 98.4 | 114.8 / 120.6 | -2.87% / +0.44% |
| Blind test | `markov_turnaround` | 30d / 90d | 64 / 56 | 68.8% / 60.7% | 19.5 / 42.8 | 36.6 / 60.6 | -0.52% / +0.13% |
| Blind test | `moving_block_uptime` | 30d / 90d | 64 / 56 | 68.8% / 67.9% | 20.0 / 47.5 | 36.8 / 60.1 | -0.49% / +0.12% |

### Feature importance (`18.35%` ensemble oil WAPE)

Within-well grouped permutation importance ([permutation_importance.csv](../outputs/tables/permutation_importance.csv)):

- **Oil drivers (delta MAE in % pts):** Rate & On-Stream (`+0.87% ± 0.16%`), Cyclic Shut-In/Restart (`+0.51% ± 0.07%`), Surface & Choke (`+0.21% ± 0.09%`), Downhole Pressure (`+0.04% ± 0.02%`), Reservoir Maturity (`+0.04% ± 0.01%`), Field Water Injection (`+0.03% ± 0.03%`), Water Cut Dynamics (`-0.17% ± 0.03%`).
- **Water cut drivers (delta MAE in pts):** Water Cut Dynamics (`+0.11 ± 0.02 pts`), Rate & On-Stream (`+0.07 ± 0.01 pts`).

![Within-well grouped permutation importance](../outputs/figures/permutation_importance.png)

### Multi-horizon accuracy (7, 30, and 90 days)

| Horizon | Scope | Oil 7d Median (%) | CRMP+Koval (%) | HistGBR (%) | GRU (%) | Ensemble (%) | vs. 7d Median | Oil MASE | WC 7d Median (pts) | Koval WC (pts) | HistGBR WC (pts) | Ensemble WC (pts) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 7d | Continuous | 8.6 | 8.4 | 8.1 | 8.3 | 7.6 | +11.7% | 0.78 | 1.5 | 1.4 | 1.6 | 1.3 |
| 7d | All 5 wells | 15.1 | 16.7 | 13.7 | 15.6 | 13.5 | +11.2% | 1.13 | 3.0 | 3.0 | 2.4 | 2.3 |
| 30d | Continuous | 15.7 | 16.7 | 15.2 | 13.1 | 13.2 | +15.9% | 1.33 | 3.0 | 2.7 | 2.8 | 2.5 |
| 30d | All 5 wells | 20.6 | 21.8 | 19.7 | 18.6 | 18.3 | +10.8% | 1.55 | 4.0 | 3.6 | 3.7 | 3.2 |
| 90d | Continuous | 29.1 | 31.6 | 31.0 | 30.5 | 27.4 | +5.6% | 3.19 | 7.8 | 6.0 | 7.8 | 7.7 |
| 90d | All 5 wells | 31.0 | 35.6 | 32.8 | 32.0 | 29.2 | +5.8% | 3.07 | 7.9 | 6.3 | 7.4 | 7.3 |

*Training-budget note:* All three horizons in [horizon_benchmark.csv](../outputs/tables/horizon_benchmark.csv) share a unified 5-seed / 60-epoch training budget (`patience = 12`, `lr_patience = 5`) with pre-instantiation seeding. Standard well features are used at 7 and 30 days; bounded `±0.15` Koval-residual physics-assisted features with `[0.25, 0.25, 0.50]` water-cut blend weights are routed at 90 days based on pre-cutoff cross-validation.

![Multi-horizon oil and water cut error decay across all 5 wells](../outputs/figures/horizon_decay.png)

### Multi-horizon paired bootstrap 95% CIs ([horizon_bootstrap_cis.csv](../outputs/tables/horizon_bootstrap_cis.csv), 1,000 blocks, `block_days = 7`)

| Horizon | Scope | Oil Margin (% pts, 95% CI) | WC Margin (pts, 95% CI) |
| :--- | :--- | :---: | :---: |
| 7d | All 5 wells | +1.69 (+0.06 to +3.08) | +0.73 (+0.57 to +0.89) |
| 7d | Continuous | +1.00 (+0.42 to +1.57) | +0.14 (+0.07 to +0.22) |
| 30d | All 5 wells | +2.22 (+0.98 to +3.47) | +0.72 (+0.46 to +0.98) |
| 30d | Continuous | +2.49 (+1.68 to +3.34) | +0.55 (+0.40 to +0.68) |
| 90d | All 5 wells | +1.80 (-0.02 to +3.36) | +0.52 (-0.16 to +1.26) |
| 90d | Continuous | +1.63 (-0.13 to +3.24) | +0.06 (-0.75 to +1.01) |

### Multi-origin expanding backtest ([multi_origin_backtest.csv](../outputs/tables/multi_origin_backtest.csv))

| Origin Start | Eval End | Wells | Rows | Oil 7d Med (%) | Oil Ens (%) | Margin (% pts) | Oil MASE | WC 7d Med (pts) | WC Ens (pts) | WC Margin (pts) | Oil Cov Cal (%) | WC Cov Cal (%) | In CV? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2014-03-01` | `2014-06-01` | 4 | 337 | 16.28 | 15.38 | +0.89 | 0.90 | 1.09 | 1.03 | +0.06 | 73.5 | 82.2 | No |
| `2014-09-01` | `2014-12-01` | 5 | 424 | 9.57 | 9.25 | +0.32 | 0.84 | 2.03 | 1.79 | +0.24 | 77.6 | 82.9 | Yes |
| `2015-03-01` | `2015-06-01` | 5 | 399 | 16.06 | 16.45 | -0.39 | 2.48 | 4.02 | 3.60 | +0.42 | 84.8 | 78.3 | Yes |
| `2015-06-01` | `2015-12-01` | 5 | 727 | 21.80 | 19.77 | +2.02 | 2.06 | 4.36 | 3.41 | +0.95 | 75.3 | 79.3 | No |
| `2015-12-01` | `2016-09-17` | 5 | 997 | 19.50 | 16.78 | +2.73 | 1.17 | 3.75 | 3.08 | +0.68 | 74.9 | 75.4 | No |

Summary across 5 expanding origins: `4/5` oil wins (`3/3` outside CV windows), `5/5` water-cut wins, `77.2%` mean calibrated oil coverage, and `79.6%` mean calibrated water-cut coverage.

### Operational compute profile (Colab Pro NVIDIA L4, 22 GB VRAM)

| Model | Params | Train Time (per model) | Inference (`1,724` rows) |
| :--- | :---: | :---: | :---: |
| Quantile GRU (5 seeds) | 43,142 | 2.8 – 3.4 s | 3.4 – 3.7 ms |
| Quantile TCN (5 seeds) | 40,470 | 4.4 – 5.5 s | 7.6 – 7.8 ms |
| Histogram gradient boosting (6 quantile trees) | — | 5.5 s | 48.9 ms |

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

## 7. Egg Model Twin Experiment and Chronos-3 Scaling (`v0.9.0`)

To eliminate the Norne history-match caveat, `v0.9.0` introduces an uncontaminated 3D OPM Flow twin experiment on the TU Delft Egg Model (`Egg_Model_Data_Files_v2`, Jansen et al., 2014, [doi:10.4121/uuid:916c86cd-3558-4672-829a-105c62985ab2](https://doi.org/10.4121/uuid:916c86cd-3558-4672-829a-105c62985ab2)). Realization `0` (`mDARCY.INC`) acts as hidden truth under an excited 8-injector schedule (`360` completed report steps `10..3600` at `10`-day cadence, `T_cut = 2160` days, blind window `2170..3600`). Realizations `1..20` form the prior ensemble. Observed field cumulative oil across the blind window is **33.118 kSm³** (`33.1 kSm³`), conserved across every Mode 1 and Mode 2 scoreboard row (`span = 0.00e+00`).

Source CSVs live under `outputs/egg/` and [foundation_challenger.csv](../outputs/tables/foundation_challenger.csv).

### Mode 1 — Open-Loop from `T_cut = 2160` ([egg_mode1_scoreboard.csv](../outputs/egg/egg_mode1_scoreboard.csv))

| Case | Oil WAPE (%) | Vol-Wtd Oil WAPE (%) | WC MAE (pts) | Field Cum. Oil Err (%) | Cov 80% (Oil / WC) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| OPM Prior (N=20) | 55.3% | 57.6% | 1.10 | -10.2% | 75.0% / 52.6% | 1.77 s |
| OPM Pre-T_cut Posterior (N=20) | 35.3% | 38.0% | 1.28 | -11.0% | 8.3% / 10.4% | 2.52 s |
| OPM Oracle-Geology | 7.1% | 7.7% | 0.83 | +1.4% | 0.0% / 0.0% | 1.32 s |
| OPM Prior + Oracle Inj | 59.6% | 60.3% | 1.11 | -8.1% | 75.0% / 51.6% | 1.79 s |
| CRMP + Koval | 83.3% | 67.5% | 2.79 | -67.5% | — | 0.27 s |
| Arps DCA | 38.4% | 35.1% | 2.28 | -35.1% | — | 0.02 s |
| Last-30d Median | 46.2% | 49.3% | 2.31 | +47.9% | — | 0.02 s |

- **Runtime accounting:** Mode 1 OPM table runtimes (`1.32–2.52 s`) measure ensemble aggregation and scoring over cached OPM summaries; upstream single-rank OPM Flow simulations on Colab CPU High-RAM took `149.3 s` (Oracle-Geology) and `208.1–229.2 s` per 3,600-day realization (~20 min parallelized across 4 workers for `N = 20`).
- **Posterior ESS degeneracy ([egg_posterior_weights.csv](../outputs/egg/egg_posterior_weights.csv)):** Pre-`T_cut` likelihood weighting lowers macro oil WAPE from **55.3%** (prior) to **35.3%** (posterior), versus **7.1%** with oracle geology. However, weight concentrates sharply (`ESS = 1.85`): `r05` (`0.696`), `r02` (`0.234`), `r13` (`0.049`), and `r17` (`0.017`) absorb `99.6%` of total mass, collapsing ensemble spread and driving raw posterior coverage down to `8.3% / 10.4%`.
- **High water-cut error amplification (Koval):** Because the mature Egg waterflood operates near high water cut, small errors in predicted `wc_frac` are amplified into large relative oil-rate errors in `CRMP + Koval` (`83.3%` Mode 1, `48.1%` / `74.9%` Mode 2), whereas observed-only decline/ML models directly anchor oil rate.

![Egg Model Mode 1 open-loop diagnostics](../outputs/egg/egg_open_loop_diagnostics.png)

### Mode 2 — Full Blind Rolling Scoreboard ([egg_mode2_scoreboard.csv](../outputs/egg/egg_mode2_scoreboard.csv))

| Horizon | Model | Oil WAPE (%) | Vol-Wtd Oil (%) | WC MAE (pts) | Field Cum. Oil Err | Oil Cov 80% | WC Cov 80% | Oil Winkler | WC Winkler |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| H=30d | Last-30d Median | 4.0% | 4.1% | 0.97 | +2.2% | 90.5% | 100.0% | 1.38 | 0.085 |
| H=30d | Rolling DCA | 6.5% | 6.7% | 0.86 | -1.6% | 76.7% | 100.0% | 1.80 | 0.084 |
| H=30d | Rolling CRMP+Koval | 48.1% | 31.3% | 1.60 | -30.0% | 20.7% | 100.0% | 15.82 | 0.083 |
| H=30d | Q-HistGBR | 4.2% | 4.0% | 1.00 | -2.1% | 58.5% | 77.4% | 1.85 | 0.046 |
| H=30d | Q-GRU | 8.1% | 7.3% | 1.09 | +1.4% | 95.3% | 90.5% | 2.48 | 0.052 |
| H=30d | Q-TCN | 10.7% | 9.8% | 1.04 | -4.7% | 84.5% | 73.1% | 2.51 | 0.051 |
| H=30d | Ensemble (50/25/25) CQR+ACI | 6.6% | 6.2% | 0.97 | -1.1% | 87.5% | 79.7% | 1.82 | 0.047 |
| H=90d | Last-30d Median | 7.8% | 8.2% | 0.99 | +5.7% | 72.6% | 100.0% | 2.02 | 0.085 |
| H=90d | Rolling DCA | 9.5% | 9.8% | 0.87 | -2.2% | 56.8% | 100.0% | 2.65 | 0.083 |
| H=90d | Rolling CRMP+Koval | 74.9% | 52.4% | 2.67 | -52.2% | 9.2% | 96.4% | 27.54 | 0.073 |
| H=90d | Q-HistGBR | 6.6% | 6.9% | 1.01 | -4.1% | 30.9% | 78.3% | 3.26 | 0.046 |
| H=90d | Q-GRU | 15.8% | 15.6% | 1.16 | -6.4% | 99.1% | 76.0% | 5.91 | 0.050 |
| H=90d | Q-TCN | 20.7% | 19.7% | 1.37 | -12.6% | 67.0% | 72.4% | 5.55 | 0.057 |
| H=90d | Ensemble (50/25/25) CQR+ACI | 13.4% | 13.3% | 1.07 | -7.8% | 86.5% | 80.6% | 4.32 | 0.047 |
| H=90d | OPM Quarterly Open-Loop (10-90d avg) | 38.7% | 40.8% | 1.36 | -9.5% | 17.0% | 9.9% | 16.87 | 0.111 |

### Exact `H=90d` Matched Parity (`n = 64` rows, `3.608 kSm³`, [egg_mode2_h90_exact_parity.csv](../outputs/egg/egg_mode2_h90_exact_parity.csv))

| Model | Oil WAPE (%) | Vol-Wtd Oil (%) | WC MAE (pts) | Field Cum. Oil Err | Oil Cov 80% | WC Cov 80% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Last-30d Median | 7.2% | 7.5% | 0.88 | +5.5% | 76.6% | 100.0% |
| Rolling DCA | 9.1% | 9.3% | 0.91 | -2.7% | 64.1% | 100.0% |
| Rolling CRMP+Koval | 76.3% | 54.3% | 2.58 | -54.2% | 6.2% | 98.4% |
| Q-HistGBR | 6.5% | 6.9% | 0.95 | -4.3% | 32.8% | 82.8% |
| Q-GRU | 15.8% | 16.0% | 1.14 | -5.6% | 100.0% | 76.6% |
| Q-TCN | 20.9% | 20.7% | 1.33 | -12.2% | 70.3% | 73.4% |
| Ensemble (50/25/25) CQR+ACI | 13.6% | 13.9% | 1.04 | -7.3% | 85.9% | 81.2% |
| OPM Rolling 90d Posterior (exact H=90d) | 38.5% | 40.6% | 1.18 | -9.6% | 17.2% | 9.4% |

### Pre-Cutoff 3-Fold Expanding CV Summary ([egg_mode2_cv.csv](../outputs/egg/egg_mode2_cv.csv))

| Horizon | Model | Mean Oil WAPE (%) | Mean WC MAE (pts) |
| :--- | :--- | :---: | :---: |
| H=30d | Q-HistGBR | 5.0% | 1.07 |
| H=30d | Ensemble (raw) | 5.5% | 1.09 |
| H=30d | Last-30d Median | 5.8% | 1.12 |
| H=30d | Q-GRU | 6.9% | 1.29 |
| H=30d | Q-TCN | 8.1% | 1.14 |
| H=90d | Q-HistGBR | 8.6% | 1.31 |
| H=90d | Last-30d Median | 13.4% | 1.59 |
| H=90d | Ensemble (raw) | 16.9% | 1.39 |
| H=90d | Q-TCN | 20.6% | 1.76 |
| H=90d | Q-GRU | 23.8% | 1.38 |

### Correlated AR(1) Portfolio MC ([egg_portfolio_mc.csv](../outputs/egg/egg_portfolio_mc.csv))

| Horizon | MC P90–P10 (`kSm³`) | MC P50 (`kSm³`) | Naive Sum P90–P10 (`kSm³`) | Width Reduction | Mean AR(1) `phi` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| H=30d | 32.0–33.5 | 32.7 | 28.0–37.4 | 84.3% | 0.644 |
| H=90d | 26.9–34.2 | 30.4 | 19.3–42.1 | 67.7% | 0.893 |

![Egg Model Mode 2 diagnostics](../outputs/egg/egg_mode2_diagnostics.png)

### Zero-Shot Chronos-3 Scaling Study ([foundation_challenger.csv](../outputs/tables/foundation_challenger.csv), 20 Rows)

All models ran strictly with `future_df=None`, regular frequency enforcement (`10D` Egg, `D` Volve), and `keep_final_step_only=True`.

| Benchmark | Model | Params | Horizon | Rows | Oil WAPE (%) | Vol-Wtd Oil (%) | WC MAE (pts) | Oil Cov 80% | WC Cov 80% | Runtime |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `egg_mode2` | `chronos-3-tiny` | 25M | 30d | 576 | 4.2% | 3.9% | 0.92 | 87.8% | 86.8% | 31.5 s |
| `egg_mode2` | `chronos-3-mini` | 46M | 30d | 576 | 3.9% | 3.6% | 0.87 | 90.3% | 91.1% | — |
| `egg_mode2` | `chronos-3-small` | 156M | 30d | 576 | 3.7% | 3.6% | 0.87 | 91.5% | 87.7% | 51.6 s |
| `egg_mode2` | `chronos-3-base` | 473M | 30d | 576 | 4.7% | 4.2% | 0.86 | 79.3% | 88.4% | 82.6 s |
| `egg_mode2` | `chronos-3-large` | 1500M | 30d | 576 | 3.6% | 3.6% | 0.86 | 88.2% | 88.9% | 113.3 s |
| `egg_mode2` | `chronos-3-tiny` | 25M | 90d | 576 | 6.4% | 6.4% | 0.97 | 80.4% | 91.0% | 32.0 s |
| `egg_mode2` | `chronos-3-mini` | 46M | 90d | 576 | 6.5% | 6.6% | 0.90 | 82.3% | 91.0% | — |
| `egg_mode2` | `chronos-3-small` | 156M | 90d | 576 | 6.7% | 6.8% | 0.90 | 85.6% | 92.7% | 52.7 s |
| `egg_mode2` | `chronos-3-base` | 473M | 90d | 576 | 8.4% | 7.7% | 0.87 | 66.8% | 92.4% | 84.9 s |
| `egg_mode2` | `chronos-3-large` | 1500M | 90d | 576 | 6.6% | 6.7% | 0.87 | 79.2% | 92.0% | 116.5 s |
| `volve_blind` | `chronos-3-tiny` | 25M | 30d | 1767 | 22.3% | 14.9% | 4.10 | 90.7% | 90.5% | 157.2 s |
| `volve_blind` | `chronos-3-mini` | 46M | 30d | 1767 | 21.6% | 13.8% | 4.41 | 92.4% | 88.5% | — |
| `volve_blind` | `chronos-3-small` | 156M | 30d | 1767 | 21.0% | 13.5% | 4.21 | 91.4% | 91.2% | 251.6 s |
| `volve_blind` | `chronos-3-base` | 473M | 30d | 1767 | 20.3% | 13.5% | 4.03 | 89.0% | 90.5% | 409.2 s |
| `volve_blind` | `chronos-3-large` | 1500M | 30d | 1767 | 19.7% | 13.4% | 4.12 | 89.0% | 90.1% | 811.0 s |
| `volve_blind` | `chronos-3-tiny` | 25M | 90d | 1767 | 30.9% | 26.8% | 7.49 | 91.9% | 90.0% | 158.3 s |
| `volve_blind` | `chronos-3-mini` | 46M | 90d | 1767 | 29.6% | 24.9% | 7.99 | 91.7% | 88.4% | — |
| `volve_blind` | `chronos-3-small` | 156M | 90d | 1767 | 28.6% | 24.4% | 7.80 | 92.2% | 88.4% | 253.1 s |
| `volve_blind` | `chronos-3-base` | 473M | 90d | 1767 | 27.1% | 23.7% | 7.62 | 91.0% | 89.2% | 450.8 s |
| `volve_blind` | `chronos-3-large` | 1500M | 90d | 1767 | 27.1% | 24.6% | 7.75 | 90.5% | 88.2% | 958.9 s |

![Chronos-3 zero-shot scaling on Egg Model and Volve](../outputs/egg/foundation_scaling.png)

---

## 8. Counterfactual Waterflood Optimization Verified in 3D OPM Flow (`v1.0.0`)

To test whether a fast, strictly pre-cutoff analytical surrogate can recommend actionable waterflood injection reallocations that improve true 3D reservoir performance, `v1.0.0` introduces `src/volve/optimize.py` (`WaterfloodSurrogateEnsemble` + `optimize_waterflood_allocation`) and verifies every policy independently inside 3D OPM Flow (`flow 2026.10`) on Egg Model `Realization 0`.

### Experimental Setup and Strict Causality Controls

- **Zero-leakage surrogate fit:** Fit exclusively on noisy pre-`T_cut` observed producer and injector series (`seed = 2026`), combining a step-aware CRMP (`tau_j in [5, 180] d`, `f_ij >= 0`, `sum_j f_ij <= 1.0`) with a **state-anchored Gentil (2005) power-law WOR** fractional-flow model (`WOR(t) = alpha_j * W_j(t)^beta_j`, anchored exactly at the trailing 30-day `T_cut` liquid rate and water cut) across a 32-member chronological Bayesian block-weighted bootstrap ensemble.
- **Constraints & objective:** Per-injector bounds `40 <= I_i <= 120 Sm³/d`. Sweep reallocation policies enforce exact voidage maintenance (`VRR=1`: `sum_i I_i(k) == Q_base`, where `Q_base = 645.60 Sm³/d` at `T_cut = 2160d` and `638.47 Sm³/d` at `T_cut = 1440d`), while the NPV policy relaxes equality (`sum_i I_i <= Q_base`) with water disposal cost ratio `c_w = 0.05` (`V = N_p - 0.05 * W_p`). Risk-adjusted policies maximize `(1 - lambda) * E[V] + lambda * CVaR_0.10[V]` (`lambda = 0.5`).
- **Pre-`T_cut` deck verification & conservation:** Every generated Eclipse `.DATA` deck passes `verify_counterfactual_deck_causality(...)` before running `flow`, confirming byte-identical pre-`T_cut` schedules, zero post-`T_cut` history-match keywords, and exact feasibility. Across all 12 3D OPM Flow runs, pre-`T_cut` cumulative oil drift is `0.000 kSm³` (`464.232 kSm³` at `2160d`; `430.421 kSm³` at `1440d`).

### 3D OPM Flow Counterfactual Scoreboard ([egg_opt_scoreboard.csv](../outputs/egg/egg_opt_scoreboard.csv), 12 Rows)

| Cutoff | Policy | OPM Oil (`kSm³`) | Delta Oil (`kSm³`) | Delta Oil (`%`) | OPM Water (`kSm³`) | Water Delta (`%`) | NPV Proxy (`kSm³`) | Delta NPV (`kSm³`) | Surr. Oil Mean (`kSm³`) | Surr. Delta (`kSm³`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `2160d` | Frozen Pre-`T_cut` | 33.59 | 0.00 | 0.00% | 896.09 | 0.00% | -11.22 | 0.00 | 33.02 | 0.00 |
| `2160d` | Equal Allocation | 33.21 | -0.37 | -1.12% | 896.46 | +0.04% | -11.61 | -0.39 | 32.96 | -0.06 |
| `2160d` | CRMP+Gentil Deterministic Opt (`point, VRR=1, K=1`) | 33.72 | +0.13 | +0.39% | 895.96 | -0.01% | -11.08 | +0.14 | 34.86 | +1.85 |
| `2160d` | **CRMP+Gentil P90-Aware Opt (`lambda=0.5, VRR=1, K=1`)** | **34.02** | **+0.43** | **+1.27%** | 895.66 | -0.05% | -10.77 | +0.45 | 34.85 | +1.84 |
| `2160d` | CRMP+Gentil P90-Aware Staged Opt (`lambda=0.5, VRR=1, K=4`) | 33.96 | +0.37 | +1.11% | 895.72 | -0.04% | -10.83 | +0.39 | 34.84 | +1.83 |
| `2160d` | CRMP+Gentil P90-Aware NPV Opt (`lambda=0.5, c_w=0.05, K=1`) | 20.17 | -13.42 | -39.95% | 440.67 | -50.82% | -1.87 | **+9.35** | 20.88 | -12.13 |
| `1440d` | Frozen Pre-`T_cut` | 65.02 | 0.00 | 0.00% | 1,314.09 | 0.00% | -0.69 | 0.00 | 52.83 | 0.00 |
| `1440d` | Equal Allocation | 66.15 | +1.14 | +1.75% | 1,312.95 | -0.09% | 0.51 | +1.19 | 52.64 | -0.19 |
| `1440d` | CRMP+Gentil Deterministic Opt (`point, VRR=1, K=1`) | 66.21 | +1.19 | +1.83% | 1,312.90 | -0.09% | 0.56 | +1.25 | 57.05 | +4.22 |
| `1440d` | CRMP+Gentil P90-Aware Opt (`lambda=0.5, VRR=1, K=1`) | 66.21 | +1.19 | +1.83% | 1,312.90 | -0.09% | 0.56 | +1.25 | 57.05 | +4.22 |
| `1440d` | **CRMP+Gentil P90-Aware Staged Opt (`lambda=0.5, VRR=1, K=4`)** | **66.31** | **+1.29** | **+1.98%** | 1,312.80 | -0.10% | 0.67 | +1.35 | 56.99 | +4.16 |
| `1440d` | CRMP+Gentil P90-Aware NPV Opt (`lambda=0.5, c_w=0.05, K=1`) | 45.26 | -19.76 | -30.39% | 645.99 | -50.84% | 12.96 | **+13.65** | 38.18 | -14.64 |

### Schedule Reallocation & Surrogate-vs-OPM Findings ([egg_opt_schedules.csv](../outputs/egg/egg_opt_schedules.csv), [egg_opt_connectivity.csv](../outputs/egg/egg_opt_connectivity.csv))

- **Reallocation mechanics (`T_cut = 2160d`):** Bootstrap CRMP identifies strong connectivity from `INJECT4/5/6` into lower-water-cut `PROD2` (`wc_0 = 92.6%`, `f_INJECT6 = 0.971`, `f_INJECT5 = 0.742`, `f_INJECT4 = 0.670`), while `INJECT1/2/3` primarily feed mature high-WC wells (`PROD1` `96.9%`, `PROD4` `95.2%`). Both deterministic and P90-aware `VRR=1` optimizers push `INJECT4/5/6` to `120.0 Sm³/d` and cut `INJECT1/2/3` to `40.0 Sm³/d`.
- **P90-CVaR risk hedging payoff:** Where the deterministic point optimizer allocates aggressively to `INJECT8` (`120.0 Sm³/d`) and cuts `INJECT7` (`45.6 Sm³/d`) for `+0.39%` (`+0.13 kSm³`) OPM oil, the P90-aware CVaR optimizer hedges parameter uncertainty across both (`INJECT7 = 92.7 Sm³/d`, `INJECT8 = 72.9 Sm³/d`) and delivers **`+1.27%` (`+0.43 kSm³`)** OPM oil—more than triple the deterministic gain. At `T_cut = 1440d`, staged `K=4` control achieves **`+1.98%` (`+1.29 kSm³`)** OPM oil.
- **Economic water-throttling (`c_w = 0.05`):** Relaxing `VRR=1` equality pins all 8 injectors to `40.0 Sm³/d` (`320.0 Sm³/d` total), cutting produced water by **`-50.8%`** at both cutoffs (`-50.82%` at `2160d`, `-50.84%` at `1440d`) and lifting NPV proxy by **`+9.35 kSm³`** (`2160d`) and **`+13.65 kSm³`** (`1440d`).
- **Surrogate accuracy and 0D-vs-3D magnitude caveat:** State-anchored Gentil WOR predicts 4-year frozen baseline oil within ~1.7% (`33.02` vs. `33.59 kSm³` at `2160d`), eliminating the `-67.5%` unanchored Koval bias from `v0.9.0`. However, the 0D surrogate overstates `VRR=1` incremental oil (`+1.84` vs. `+0.43 kSm³` at `2160d`; `+4.16` vs. `+1.29 kSm³` at `1440d`) because a lumped tank cannot resolve 3D flow-path re-routing or channelized sweep efficiency. Use fast 0D optimization as a candidate generator, then verify every schedule in a 3D simulator.

![Egg Model 3D OPM Flow counterfactual waterflood optimization](../outputs/egg/egg_opt_diagnostics.png)

---

## 9. Assumptions and Known Limitations

- **Unpredictable shut-ins:** Operational choke changes and interventions dominate calendar-day oil error on intermittent Volve wells (`15/9-F-15 D`: `87.7%` shut-in error share; `15/9-F-1 C`: `44.4%` actual uptime), which is why trailing 60-day average uptime beats tree-based classifiers. In Norne Mode 1, open-loop models cannot see post-cutoff shut-ins (`B-1H` active 2/15 months, `E-2AH` 6/15, `D-4AH` 8/15).
- **0D physics and deck observability limits:** On Volve, `15/9-F-12` lost its downhole pressure gauge after `2010-10-11` (`J_bhp = 0.0`, liquid fit `R² = -0.053`), verified `+8,000 Sm³` water spikes on `2008-05-24` / `2008-05-25` are masked to `NaN`, young wells hit Koval `K = 25.0`, and `F-1 C`, `F-11`, and `F-12` sit on `tau` bounds. On Norne:
  - Zero historical water injection rates in the schedule require extracting achieved injection from the OPM history run (`WWIT`/`WGIT`, with `C-1H` capped at 600 bara on 78/281 pre-cutoff steps).
  - The 10-well CRMP mass balance omits roughly 10 abandoned older producers.
  - The linear gas equivalence factor (`Bg = 0.004 rm³/Sm³`) approximates 3-phase black-oil gas dissolution.
  - `E-3CH` carries an atmospheric `1.01325 bara` floor in `NORNE_ATW2013.DATA`.
- **Monte Carlo and calendar-day oil scope:** Active-day Monte Carlo simulations (Volve and Norne) apply a Gaussian copula to active-rate residuals only (`max_gamma = 0.25`; pooled `0.218` on Volve; 3-month blocks on Norne). Coupled calendar-day Monte Carlo on Volve adds joint 14-day uptime residual blocks and a persistent well-level uptime-error term (`moving_block_uptime`), enclosing `4/5` wells (`15/9-F-14` falls below P90 after an unobserved uptime drop from `96.3%` to `84.7%`). Pre-cutoff validation out-of-fold predictions used for CQR warmup carry mild early-stopping optimism. Calendar-day oil uses an extended forward-fill fallback on shut-ins longer than 10 days, and Norne Mode 2 handles young-well cold starts (`E-2AH`, `E-3CH`) without a separate monthly uptime model.
- **90-day statistical uncertainty and cyclic-well seed sensitivity:** At 90 days, the promoted bounded `±0.15` Koval-residual / `[0.25, 0.25, 0.50]` GBR-heavy configuration improves both oil WAPE (`29.20%` vs. `31.00%`) and water-cut MAE (`7.33` vs. `7.85 pts`), though paired 95% block-bootstrap CIs straddle zero (`-0.02` to `+3.36` pts oil; `-0.16` to `+1.26` pts water cut). Cyclic well `15/9-F-1 C` remains sensitive to initialization variance under deterministic seeding (`39.09%` 30-day oil WAPE).
