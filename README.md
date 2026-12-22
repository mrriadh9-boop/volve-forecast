# Equinor Volve Oil & Water Cut Forecasting (`v0.3.0`)

Zero-leakage, multi-well probabilistic forecasting (**P90 / P50 / P10**) for the **Equinor Volve field** (North Sea, 2008–2016), combining sequence deep learning (**Quantile GRU** + **Causal Dilated TCN**), tabular gradient boosting (**Pooled Quantile HistGBR**), strictly causal **Conformalized Quantile Regression with Adaptive Conformal Inference (CQR + ACI)**, a **2-Stage Calendar-Day Production Hurdle Model** (booked oil accounting), and **Correlated Portfolio Cumulative Monte Carlo** (`gaussian_ar1_bias`).

All feature engineering, target formulations, decoupled/pruning/monotonic ablations, uptime predictors, model/blend weights, calibration hyperparameters, and residual correlation/drift parameters were selected strictly via **pre-cutoff cross-validation (`< 2015-06-01`)**. The blind test set (**`>= 2015-06-01`, 1,724 active well-days / 2,226 calendar well-days**) was evaluated only after locking choices.

---

## Key Blind-Test Results (`>= 2015-06-01`, 30-Day Horizon)

| Metric | Naive Baseline | `v0.2.0` Blend (GTX 1650) | **`v0.3.0` Blend (Colab L4, `50/25/25`)** | 95% Block-Bootstrap CI |
| :--- | :---: | :---: | :---: | :---: |
| **Oil Mean Error — All 5 Wells** *(1,724 active days)* | 20.6% | 18.1% | **17.82%** *(+2.74 pts vs. Naive)* | 15.40% – 20.90% |
| **Oil Mean Error — Continuous (4 wells)** | 15.7% | 13.3% | **13.15%** | 11.75% – 14.55% |
| **Oil Mean Error — Cyclic (`15/9-F-1 C`)** | 40.2% | 37.3% | **36.51%** *(standalone HistGBR: 33.87%)* | — |
| **Water Cut Mean Error — All 5 Wells** | 3.97 pts | 3.25 pts | **3.30 pts** | 2.89 – 3.78 pts |
| **CQR + ACI Oil Coverage** *(target 80%)* | — | 76.0% *(raw 65.2%)* | **75.76%** *(raw 67.6%, width 299.2 Sm³/d)* | 71.78% – 79.59% |
| **CQR + ACI WC Coverage** *(target 80%)* | — | 81.4% *(raw 62.5%)* | **78.00%** *(raw 64.6%, width 12.8 pts)* | 72.96% – 82.47% |
| **Active-Day Cum Oil** *(Actual 722.9 kSm³)* | +10.1% *(796.1)* | +5.6% *(763.2)* | **+5.48%** *(762.5 kSm³)* | +3.30% – +7.74% |
| **Correlated Portfolio MC `P90–P10`** *(kSm³)* | — | — | **696.6 – 853.0** *(P50_mc `764.8`, Actual `722.9` **IN**, 5/5 wells IN, `-67.7%` vs. naive sum)* | — |
| **Calendar-Day Booked Oil** *(2,226 days, Actual 727.4 kSm³)* | +12.0% *(MEAN \|Err\| `14.0%`)* | — | **CV-Selected 2-Stage: +8.2%** *(MEAN \|Err\| **`12.6%`**)* | — |

---

## Metric Definitions & Accounting Conventions

- **Oil Mean Error (%)** *(unweighted macro well-mean of per-well WAPE)*:
  $$\text{Oil Mean Error (\%)} = \frac{1}{|W|} \sum_{w \in W} \left( \frac{\sum_{i \in w} |y_i - \hat{y}_i|}{\sum_{i \in w} y_i} \times 100 \right) = \frac{1}{|W|} \sum_{w \in W} \left( \frac{\text{MAE}_w}{\bar{y}_w} \times 100 \right)$$
  Every well receives **equal weight** (`1/5` for All 5 wells, `1/4` for Continuous). This is *not* micro row-mean MAPE or sMAPE.
- **Water Cut Mean Error (pts)** *(unweighted macro well-mean MAE in percentage points)*:
  $$\text{WC Mean Error (pts)} = \frac{1}{|W|} \sum_{w \in W} \left( \frac{100}{N_w} \sum_{i \in w} |w_i - \hat{w}_i| \right)$$
- **Active-Day 24h-Equivalent (Step 6B) vs. Calendar-Day Booked Oil (Step 6C):** Step 6B sums 24h-normalized deliverability (`oil_24h`) on active days (`ON_STREAM_HRS >= 6.0` and `BORE_OIL_VOL > 0`, 1,724 rows, `722.9 kSm³`). Step 6C multiplies Stage-1 predicted uptime by Stage-2 deliverability across ALL 2,226 post-cutoff calendar days (`727.4 kSm³` booked), with exact algebraic decomposition:
  $$\underbrace{\hat{u}_i \hat{r}_i - u_i r_i}_{\text{Total Booked Err}} = \underbrace{(\hat{u}_i - u_i)\hat{r}_i}_{\text{Shut-In / Uptime Err}} + \underbrace{u_i(\hat{r}_i - r_i)}_{\text{Active-Day Rate Err}}$$
- **Winkler Interval Score** *(lower is sharper and better covered, $\alpha = 0.20$)*:
  $$S_\alpha(l, u; y) = (u - l) + \frac{2}{\alpha}(l - y)_+ + \frac{2}{\alpha}(y - u)_+$$
  Evaluated in log-space for oil (`log(max(q, 1.0))`) and linear `[0, 1]` space for water cut.

---

## Engineering Decisions That Matter

1. **Gauge Health Audit & `15/9-F-12` PDG Fallback**
   - Automated audit (`outputs/tables/gauge_health_audit.csv`) caught a permanent downhole pressure gauge (PDG) failure in **`15/9-F-12`** (`912 / 2,798` valid active days, last valid reading `2010-10-11`). Bounded causal forward-fill + `pdg_miss` flag + intact surface sensors (`WHP`, `WHT`, `Choke`) retain all 2,798 active days.
2. **Explicit `15/9-F-5` Injector-to-Producer Exclusion**
   - `15/9-F-5` operated as a water injector (`3,146` rows) and converted to oil production only on `2016-04-11` (`0` pre-cutoff active days). Retained in field water injection (`field_wi_30d`), explicitly excluded from producer modeling across all horizons and uptime datasets.
3. **Strict Zero-Leakage Protocol (Verified by 56 `pytest` Tests)**
   - Every sequence and uptime window satisfies `win_end_date == target_date - H` and lag gaps lie strictly in `[H, H + 10]` (with causal forward-fill fallback on `> 10d` shut-ins for calendar-day Stage-2 inference).
   - Scalers, sample weights, well-regime thresholds, Stage-1 uptime models, and Portfolio MC residual correlation/AR(1)/persistent-bias (`phi`, `R`, `gamma`) fit exclusively pre-cutoff (`< 2015-06-01`).
   - Full non-crossing quantiles enforced (`0 <= P90 <= P50 <= P10`, water cut in `[0, 1]`), plus optional softplus-parameterized monotonic neural heads.
4. **Jensen-Centered Correlated Portfolio MC (`gaussian_ar1_bias`, Phase 2.1 Hotfix)**
   - Exact split-lognormal Jensen centering (`_split_lognormal_log_shift`) eliminates upward `+0.5 * sigma^2` mean inflation when summing daily log-space forecasts over 460 days (`P50_mc` tracks `P50_daily_sum` within **`+0.30%`** field total and `[-0.36%, +0.23%]` per well).
   - Pre-cutoff 90-day OOF block analysis detects excess multi-quarter persistent bias variance beyond pure AR(1) (`pooled gamma = 0.231`), yielding a calibrated 460-day portfolio envelope (`696.6 – 853.0 kSm³`, **`67.7%` narrower** than the naive perfectly-correlated daily-sum envelope).
5. **Compute & Reproducibility Hygiene**
   - SHA-256-keyed `RollingCausalDCABaseline.predict_cached(...)` (`models/rolling_dca_cache.pkl`) cuts `--skip-train` eval from `~73 s` down to `< 10 s`.
   - Atomic `--resume` / `--sync-dir` checkpointing mirrors Colab Pro L4 artifacts to Google Drive in real time.

![Volve Field History and Gauge Audit](outputs/figures/field_history_and_gauges.png)

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml              # GitHub Actions CI (Ubuntu, Python 3.12, CPU PyTorch + pytest)
├── .gitignore
├── pyproject.toml                        # v0.3.0
├── requirements.txt
├── README.md
├── PHASE1_HANDOFF.md                     # v0.2.0 audit verification & hardening handoff
├── PHASE2_BUILD_READY.md                 # v0.3.0-dev build & Colab L4 launch guide
├── PHASE2_HANDOFF.md                     # Auto-generated Colab Pro L4 v0.3.0 report
├── PHASE2_1_HOTFIX.md                    # Phase 2.1 MC & Step 6C post-processing hotfix report
├── notebooks/
│   └── colab_phase2_runner.ipynb         # Self-contained Colab Pro L4 runner (with local SSD staging)
├── data/raw/                             # Place Volve production data.xlsx here (gitignored)
├── models/                               # Cached .pt checkpoints, scalers, GBR, DCA cache, OOF CSVs (gitignored)
├── outputs/
│   ├── tables/                           # Verified CSV scoreboards, CV logs, Step 6C, Portfolio MC
│   └── figures/                          # Publication-quality PNG figures (Agg backend, 160 DPI)
├── src/volve/
│   ├── config.py                         # Typed configs, splits, seeds, PRUNING_PRESETS
│   ├── data.py                           # Excel loader, field WI, gauge audit, 24h normalization
│   ├── features.py                       # Causal H-day builders, target slices, calendar Stage-2 dataset
│   ├── uptime.py                         # Workstream 2B: causal uptime dataset, Stage-1 hurdle & Step 6C
│   ├── models.py                         # Joint & SingleTarget GRU/TCN (monotonic option), HistGBR, DCA cache
│   ├── calibration.py                    # Causal CQR+ACI + Jensen-centered correlated Portfolio MC
│   ├── evaluation.py                     # Pre-cutoff Phase 1/2 CV, scoreboards, Step 7A/7B, handoff generator
│   ├── plotting.py                       # Non-blocking matplotlib figures (incl. 3-panel Portfolio MC)
│   └── cli.py                            # Unified CLI (`python -m volve.cli`)
└── tests/
    ├── test_leakage.py                   # Synthetic CI-safe leakage suite + real-data 1,724 count
    ├── test_calibration.py               # CQR+ACI causality, MC ordering/determinism/no-inflation/no-leakage
    ├── test_models_and_features.py       # Joint & single-target monotonic heads, pruning, DCA cache
    └── test_uptime.py                    # Calendar-day uptime causality & exact error decomposition
```

---

## Data Attribution & Quickstart

**Data source:** Equinor **Volve Data Village** (Equinor Open Data License). Place `Volve production data.xlsx` in `data/raw/Volve production data.xlsx`.

```powershell
# Install & run tests
python -m pip install -e . --no-deps --no-build-isolation
python -m pytest -v

# Full Phase 2 pipeline (heavy CV + 5-seed training recommended on Colab Pro L4)
python -u -m volve.cli --steps phase2_cv phase2_train eval calibrate portfolio_mc step7a step7b --resume

# Fast isolated smoke check on local GPU (outputs_smoke/ & models_smoke/)
python -u -m volve.cli --steps phase2_cv phase2_train eval calibrate portfolio_mc step7a step7b --smoke --resume

# Cached post-processing only (no retraining)
python -u -m volve.cli --steps step6c portfolio_mc --skip-train
```

**Useful flags:** `--skip-train`, `--smoke`, `--resume`, `--sync-dir DIR`, `--output-dir DIR`, `--models-dir DIR`, `--show`, `--amp`, `--device {auto,cuda,cpu}`, `--data-path PATH`.

---

## Pre-Cutoff CV Summary (`< 2015-06-01`, 3 Expanding Folds)

- **Phase 1 Selections (Retained):** `target_mode = median_log1p`, `feature_set = v1_baseline`, `model_family = blend_all` (`50% GRU / 25% TCN / 25% HistGBR`), `asymmetric = False` (Symmetric CQR+ACI).
- **Phase 2A Ablation (`outputs/tables/phase2_cv_experiments.csv`, 3 seeds):**
  - `joint_v1` baseline: Oil **`18.64%`**, WC `3.74 pts`, Raw Oil Cov `62.2%`, Raw WC Cov `67.0%`, Oil Winkler `1.585`.
  - **Key takeaway:** `decoupled_prune_moderate_monotonic` achieved the **lowest Oil WAPE (`18.59%`)**, **best Oil Winkler (`1.517`)**, **best `15/9-F-1 C` (`23.84%`)**, and **dramatically higher raw OOF coverage (`62.2% -> 74.3%` Oil / `67.0% -> 77.5%` WC)** before CQR calibration! However, WC MAE regressed slightly (`3.74 -> 3.96 pts`), so the strict composite promotion gate retained `joint_v1` (re-tuning `max_hist = 60`, `aci_gamma = 0.01`, `causal_val_warmup = True`).
- **Phase 2B Stage-1 Uptime CV (`outputs/tables/uptime_cv.csv`, 1,365 calendar OOF rows):**
  - **`naive_trailing_60d`** won cleanly (`RMSE = 32.30 pts`, `MAE = 23.81 pts`, `Brier = 0.140`, `Bias = -0.47%`), beating `naive_trailing_30d` (`34.41 pts`), `hurdle_cls_cond` (`38.46 pts`), and `direct_hgb_reg` (`40.13 pts`). Promoted `uptime_model_selected = "naive_trailing_60d"` in `selected_config.json`.

---

## Verified Blind-Test Tables (`>= 2015-06-01`)

### Step 5 — Raw 30-Day-Ahead Active-Day Comparison (1,724 Well-Days)

| Well | Regime | Oil Naive (%) | Static Arps (%) | Rolling DCA (%) | Q-HistGBR (%) | Q-GRU (%) | **Final Blend (%)** | WC Naive (pts) | **WC Blend (pts)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | Continuous | 14.6 | 36.2 | 14.2 | 15.6 | 11.3 | **12.0** | 4.1 | **3.3** |
| `15/9-F-12` | Continuous | 16.0 | 59.2 | 14.3 | 12.6 | 12.8 | **11.6** | 2.3 | **1.6** |
| `15/9-F-1 C` | Cyclic | 40.2 | 37.4 | 37.8 | 33.9 | 39.2 | **36.5** | 7.8 | **6.4** |
| `15/9-F-15 D` | Continuous | 20.9 | 48.8 | 20.5 | 20.5 | 19.7 | **19.5** | 5.0 | **4.6** |
| `15/9-F-14` | Continuous | 11.1 | 58.4 | 9.9 | 8.5 | 10.5 | **9.4** | 0.5 | **0.6** |
| **MEAN (Continuous)** | Continuous | 15.7 | 50.6 | 14.7 | 14.3 | 13.6 | **13.1** | 3.0 | **2.5** |
| **MEAN (Cyclic)** | Cyclic | 40.2 | 37.4 | 37.8 | 33.9 | 39.2 | **36.5** | 7.8 | **6.4** |
| **MEAN (All 5 wells)** | All | 20.6 | 48.0 | 19.3 | 18.2 | 18.7 | **17.8** | 4.0 | **3.3** |

![Step 5 Raw P90/P50/P10 Forecast](outputs/figures/step5_raw_forecast.png)

### Step 6A — Causal CQR + ACI (`aci_gamma=0.01`, `max_hist=60`, Symmetric)

| Well | Regime | Oil Cov Raw (%) | **Oil Cov CQR (%)** | Oil Width Raw → CQR (Sm³/d) | WC Cov Raw (%) | **WC Cov CQR (%)** | WC Width Raw → CQR (pts) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | Continuous | 75.0 | **70.2** | 334.7 → 651.2 | 42.8 | **77.4** | 5.4 → 12.9 |
| `15/9-F-12` | Continuous | 74.3 | **74.9** | 114.1 → 127.0 | 75.2 | **81.4** | 4.2 → 5.6 |
| `15/9-F-1 C` | Cyclic | 43.5 | **76.3** | 193.1 → 539.9 | 60.3 | **77.9** | 14.6 → 22.7 |
| `15/9-F-15 D` | Continuous | 63.8 | **76.8** | 68.0 → 117.8 | 45.4 | **77.8** | 5.7 → 20.4 |
| `15/9-F-14` | Continuous | 81.5 | **80.5** | 51.9 → 60.1 | 99.3 | **75.6** | 4.2 → 2.1 |
| **MEAN (All 5 wells)** | All | 67.6 | **75.8** | 152.3 → 299.2 | 64.6 | **78.0** | 6.8 → 12.8 |

![Step 6 CQR+ACI Calibrated Forecast](outputs/figures/step6_cqr_calibrated.png)

### Step 6B — Active-Day 24h-Eq Cumulative Oil vs. Workstream 2C Correlated Portfolio MC

| Well | Test Days | Actual (kSm³) | P50 Sum (kSm³) | Naive P90 → P10 (kSm³) | **MC `P90 / P50 / P10` (kSm³)** | P50 Drift | Width Red. | In Band? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | 460 | 423.5 | 448.8 | 338.4 → 638.0 | **384.7 / 447.2 / 527.2** | -0.36% | -52.4% | Yes |
| `15/9-F-12` | 435 | 147.9 | 149.9 | 128.1 → 183.3 | **137.8 / 149.8 / 165.7** | -0.07% | -49.5% | Yes |
| `15/9-F-1 C` | 131 | 35.9 | 43.9 | 23.4 → 94.2 | **30.6 / 44.0 / 64.6** | +0.23% | -51.9% | Yes |
| `15/9-F-15 D` | 293 | 53.1 | 54.7 | 42.1 → 76.6 | **47.1 / 54.7 / 64.8** | -0.14% | -48.5% | Yes |
| `15/9-F-14` | 405 | 62.5 | 65.2 | 56.1 → 80.5 | **60.3 / 65.4 / 72.4** | +0.23% | -50.1% | Yes |
| **FIELD TOTAL** | **1,724** | **722.9** | **762.5** | 588.2 → 1,072.5 | **696.6 / 764.8 / 853.0** | **+0.30%** | **-67.7%** | **Yes (5/5)** |

*Method: `gaussian_ar1_bias` (strictly pre-cutoff `cv_oof_predictions.csv`, `n_sims=2000`, `pooled gamma = 0.231`, Jensen-centered transient AR(1) + correlated well-level persistent bias factor). Rolling 30d / 90d empirical 80% coverage:* **Pre-cutoff OOF:** `77.1%` / `92.6%` (`n=35/27`); **Blind Test:** `60.9%` / `69.6%` (`n=64/56`).

![Step 6 Correlated Portfolio Cumulative MC](outputs/figures/step6_portfolio_cumulative_mc.png)

### Step 6C — 2-Stage Calendar-Day Booked Oil (All 2,226 Calendar Days, Exact Decomposition)

| Well | Cal Days | Actual (kSm³) | Naive Err (%) | **CV-Selected 2-Stage (kSm³)** | **CV-Selected Err (%)** | Shut-In Err (kSm³) | Rate Err (kSm³) | ML Hurdle Err (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | 475 | 420.7 | +10.5% | **447.2** | **+6.3%** | +1.9 | +24.5 | -7.2% |
| `15/9-F-12` | 475 | 146.7 | +12.9% | **153.9** | **+4.9%** | +5.4 | +1.9 | -17.9% |
| `15/9-F-14` | 475 | 62.2 | +17.2% | **71.1** | **+14.2%** | +6.3 | +2.5 | +2.2% |
| `15/9-F-15 D` | 475 | 57.4 | +9.9% | **63.7** | **+11.0%** | +6.0 | +0.3 | +32.3% |
| `15/9-F-1 C` | 326 | 40.4 | +19.5% | **51.1** | **+26.5%** | -0.7 | +11.4 | +23.8% |
| **FIELD TOTAL** | **2,226** | **727.4** | +12.0% | **787.0** | **+8.2%** | +18.9 | +40.7 | -3.7% *(cancellation)* |
| **MEAN \|Well Err\|** | — | — | 14.0% | — | **12.6%** | — | — | 16.7% |

*Primary = CV-selected `naive_trailing_60d` × Stage-2 P50 Blend; Challenger = `hurdle_cls_cond` × Stage-2 P50 Blend. Reporting `MEAN |Well Err|` prevents offsetting errors (`F-11`/`F-12` under-forecast vs. `F-15 D`/`F-1 C` over-forecast) from masking poor per-well uptime ML performance.*

### Step 7A — Within-Well Grouped Permutation Importance (`17.82%` Blend P50)

- **Top Oil drivers (ΔMAE % pts):** **Rate & On-Stream (`+0.73% ± 0.19%`)**, **Cyclic Shut-In/Restart (`+0.36% ± 0.05%`)**, **Surface & Choke (`+0.26% ± 0.08%`)**.
- **Top Water Cut driver (ΔMAE pts):** **Water Cut Dynamics (`+0.07 ± 0.01 pts`)**.
- **Residual negative deltas:** `Water Cut Dynamics` (`-0.16%`) on Oil; `Cyclic Shut-In/Restart` (`-0.02 pts`), `Surface & Choke` (`-0.02 pts`) on WC (reduced vs. `v0.2.0`'s `-0.25%` / `-0.04 pts`).

![Step 7A Permutation Importance](outputs/figures/step7a_permutation_importance.png)

### Step 7B — Multi-Horizon Forecast Decay (`7d` / `30d` / `90d`, 3 Seeds, `15/9-F-5` Excluded)

| Horizon | Scope | Test Rows | Oil Naive (%) | Oil Q-HistGBR (%) | Oil Q-GRU (%) | **Oil Blend (%)** | **Blend vs. Naive** | WC Naive (pts) | **WC Blend (pts)** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **7d** | Continuous | 1,598 | 8.6 | 8.2 | 8.7 | **7.8** | **+9.3%** | 1.5 | **1.3** |
| **7d** | All 5 wells | 1,694 | 15.1 | 13.8 | 16.6 | **13.7** | **+9.3%** | 3.0 | **2.4** |
| **30d** | Continuous | 1,593 | 15.7 | 14.3 | 14.3 | **13.5** | **+13.9%** | 3.0 | **2.5** |
| **30d** | All 5 wells | 1,724 | 20.6 | 18.2 | 20.1 | **18.5** | **+10.0%** | 4.0 | **3.3** |
| **90d** | Continuous | 1,587 | 29.1 | 35.1 | 23.8 | **24.3** | **+16.4%** | 7.8 | **5.9** |
| **90d** | All 5 wells | 1,672 | 31.0 | 35.9 | 27.3 | **27.0** | **+12.9%** | 7.9 | **6.2** |

![Step 7B Multi-Horizon Decay](outputs/figures/step7b_horizon_decay.png)

### Operational Compute Profile (Colab Pro NVIDIA L4, 22 GB VRAM)

| Model | Params | Train Time (per model) | Blind-Test Inference (1,724 rows) |
| :--- | :---: | :---: | :---: |
| `QuantileMultiWellGRU` (×5 seeds) | 43,142 | 2.2 – 3.2 s | **3.4 – 3.9 ms** |
| `PooledQuantileHistGBR` (6 quantile trees) | — | 4.4 s | **57.6 ms** |
| `QuantileMultiWellTCN` (×5 seeds) | 40,470 | 5.0 – 5.9 s | **7.6 – 7.7 ms** |

*Automated verification & CI:* **`56 passed` locally** (`python -m pytest -v`) and **`54 passed, 2 skipped` in CI mode** (`VOLVE_SKIP_REAL_DATA=1`, only the 2 real-Excel-gated tests skipped).

---

## Limitations & Phase 3 Roadmap

- **Unpredictable operational shut-ins:** Human choke/intervention schedules dominate calendar-day booked-oil error on intermittent wells (`15/9-F-15 D`: 95.2% shut-in error share; `15/9-F-1 C`: 44.4% actual uptime), explaining why simple trailing 60-day persistence beats tabular GBDT classifiers on uptime.
- **Rolling 30d/90d blind-test MC coverage:** While the 460-day cumulative portfolio envelope captures `Actual` cleanly (`5/5` wells in band), blind-test rolling 30d/90d intervals under-cover (`60.9%` / `69.6%` vs. 80% target) compared to pre-cutoff OOF (`77.1%` / `92.6%`) due to tighter mid-test daily CQR scales and persistent rate over-prediction.
- **Phase 3 (Next):** Physics-informed Capacitance-Resistance Modeling (CRM) / injector-producer connectivity coupling and reservoir simulation benchmarks (OPM Flow).
