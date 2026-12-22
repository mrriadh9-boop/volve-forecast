# Equinor Volve Oil & Water Cut Forecasting

Zero-leakage, multi-well probabilistic forecasting (**P90 / P50 / P10**) for the **Equinor Volve field** (North Sea, 2008–2016), combining sequence deep learning (**Quantile GRU** + **Causal Dilated TCN**), tabular gradient boosting (**Pooled Quantile HistGBR**), and strictly causal **Conformalized Quantile Regression with Adaptive Conformal Inference (CQR + ACI)**.

All feature engineering, target formulations, model/blend weights, and calibration hyperparameters were selected strictly via **3-fold expanding-window pre-cutoff cross-validation (`< 2015-06-01`)**. The blind test set (**`>= 2015-06-01`, 1,724 well-days**) was evaluated only after locking choices.

---

## Key Blind-Test Results (`>= 2015-06-01`, 1,724 Well-Days, 30-Day Horizon)

| Metric | Naive Baseline | Prior 5-Seed GRU Baseline | Final CV-Selected Blend (`50% GRU / 25% TCN / 25% HistGBR`) | 95% Block-Bootstrap CI |
| :--- | :---: | :---: | :---: | :---: |
| **Oil Mean Error — All 5 Wells** | 20.6% | 19.3% | **18.1%** *(+2.5 pts vs. Naive)* | 15.7% – 21.2% |
| **Oil Mean Error — Continuous (4 wells)** | 15.7% | 13.7% | **13.3%** | 12.0% – 14.7% |
| **Oil Mean Error — Cyclic (`15/9-F-1 C`)** | 40.2% | 41.9% | **37.3%** *(first sequence-inclusive blend to beat Naive; standalone HistGBR: 33.9%)* | — |
| **Water Cut Mean Error — All 5 Wells** | 4.0 pts | 3.4 pts | **3.25 pts** | 2.84 – 3.70 pts |
| **CQR + ACI Oil Coverage** *(target 80%)* | — | 74.6% *(raw 61.8%)* | **76.0%** *(raw 65.2%)* | 70.9% – 80.7% |
| **CQR + ACI WC Coverage** *(target 80%)* | — | 76.0% *(raw 65.5%)* | **81.4%** *(raw 62.5%, width 12.0 pts)* | 76.5% – 85.7% |
| **Field Cumulative Oil Error** *(Actual 722.9 kSm³)* | +10.1% *(796.1 kSm³)* | +5.8% *(765.1 kSm³)* | **+5.6%** *(763.2 kSm³)* | +3.3% – +7.9% |

---

## Metric Definitions & Accounting Conventions

- **Oil Mean Error (%)** *(unweighted macro well-mean of per-well WAPE)*:
  $$\text{Oil Mean Error (\%)} = \frac{1}{|W|} \sum_{w \in W} \left( \frac{\sum_{i \in w} |y_i - \hat{y}_i|}{\sum_{i \in w} y_i} \times 100 \right) = \frac{1}{|W|} \sum_{w \in W} \left( \frac{\text{MAE}_w}{\bar{y}_w} \times 100 \right)$$
  Every well receives **equal weight** (`1/5` for All 5 wells, `1/4` for Continuous), so high-rate `15/9-F-11` (`423.5 kSm³`) does not drown out cyclic `15/9-F-1 C` (`35.9 kSm³`). This is *not* micro row-mean MAPE or sMAPE.
- **Water Cut Mean Error (pts)** *(unweighted macro well-mean MAE in percentage points)*:
  $$\text{WC Mean Error (pts)} = \frac{1}{|W|} \sum_{w \in W} \left( \frac{100}{N_w} \sum_{i \in w} |w_i - \hat{w}_i| \right)$$
- **Active-Day 24h-Equivalent Deliverability Rollup vs. Booked Calendar-Day Production:** Step 6B sums daily 24h-normalized deliverability rates (`oil_24h`, active days with `ON_STREAM_HRS >= 6.0` and `BORE_OIL_VOL > 0`). This measures *reservoir rate forecasting accuracy* across active well-days rather than booked calendar-day cumulative oil (which multiplies by downtime / partial-stream hours).
- **Winkler Interval Score** *(lower is sharper and better covered, $\alpha = 0.20$)*:
  $$S_\alpha(l, u; y) = (u - l) + \frac{2}{\alpha}(l - y)_+ + \frac{2}{\alpha}(y - u)_+$$
  Evaluated in log-space for oil (`log(max(q, 1.0))`) and linear `[0, 1]` space for water cut.

---

## Engineering Decisions That Matter

1. **Gauge Health Audit & `15/9-F-12` PDG Fallback**
   - Automated audit (`outputs/tables/gauge_health_audit.csv`) caught a permanent downhole pressure gauge (PDG) failure in **`15/9-F-12`**: only **912 / 2,798** active days (**32.6%**) have valid `AVG_DOWNHOLE_PRESSURE > 0` (last valid reading: `2010-10-11`).
   - Rather than discarding 1,886 days of oil history, the pipeline uses bounded causal forward-fill with an explicit `pdg_miss` indicator paired with 100%-intact surface sensors (`WHP`, `WHT`, `Choke`), keeping all 2,798 active days.
2. **Explicit `15/9-F-5` Injector-to-Producer Exclusion**
   - `15/9-F-5` operated as a water injector (`3,146` rows) and converted to oil production only on `2016-04-11` (`0` pre-cutoff active days, `128` post-cutoff). It is **retained in the field water injection aggregate (`field_wi_30d`)** but **explicitly excluded from producer modeling** across all horizons (`7d`, `30d`, `90d`).
3. **24h-Equivalent Rate Normalization & Shut-In Handling**
   - Exploratory single-well baselines showed raw daily volumes mix partial-stream days with full 24h production. Normalizing active days (`ON_STREAM_HRS >= 6.0` and `BORE_OIL_VOL > 0`) to **Sm³/24h** separates reservoir deliverability from surface downtime.
   - Pre-cutoff shut-in rates (`< 2015-06-01`) classify **`15/9-F-1 C`** (`32.1%` shut-in) as **Cyclic** and the remaining 4 producers (`4.1%–11.6%`) as **Continuous**. Post-cutoff, `15/9-F-1 C` escalates to **`54.6%`** and `15/9-F-15 D` shifts from **`11.6%` to `32.8%`** — motivating adaptive uncertainty bands.
4. **Strict Zero-Leakage Protocol (Verified by `pytest`)**
   - Every sequence window satisfies `win_end_date == target_date - H` and lag gaps lie strictly in `[H, H + 10]`.
   - Scalers, sample weights, and well-regime thresholds fit exclusively on pre-cutoff training data.
   - Causal CQR + ACI updates only from resolved outcomes with `target_date <= current_date - H`. Pre-test warmup uses strictly **out-of-sample Fold 3 validation residuals (`< 2015-06-01`)**, never in-sample training residuals.
   - Full non-crossing quantiles enforced (`0 <= P90 <= P50 <= P10`, water cut in `[0, 1]`).
5. **Local GPU Profiling (GTX 1650, 4 GB VRAM)**
   - Micro-benchmarking exposed a **63× cuDNN deterministic backward slowdown** on dilated `Conv1d`/TCN (`24.86 s/epoch` vs. `0.396 s/epoch` non-deterministic). `train_torch_model` keeps `cudnn.deterministic=True` for GRU and switches it off only inside `Conv1d` training (restored in a `finally` block).
   - GPU-resident `torch.randperm` batching on ~14 MB tensors is **31% faster** than CPU `DataLoader(pin_memory=True)` (`0.243 s/epoch` vs. `0.353 s/epoch` at `batch_size=128`); `DataLoader` remains available via `use_gpu_cache=False`. AMP (FP16) was slower than FP32 on Turing GTX 1650 for small sequences, so FP32 is the default.

![Volve Field History and Gauge Audit](outputs/figures/field_history_and_gauges.png)

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml          # GitHub Actions CI (Ubuntu, Python 3.12, CPU PyTorch + pytest)
├── .gitignore
├── pyproject.toml                    # v0.2.0
├── requirements.txt
├── README.md
├── PHASE1_HANDOFF.md                 # v0.2.0 audit verification & hardening handoff report
├── data/
│   └── raw/                          # Place Volve production data.xlsx here (gitignored)
├── models/                           # Cached .pt checkpoints, scalers, GBR & OOF val residuals (gitignored)
├── outputs/
│   ├── tables/                       # Verified CSV scoreboards, CV logs, bootstrap CIs, audit
│   └── figures/                      # Publication-quality PNG figures (Agg backend, 160 DPI)
├── src/volve/
│   ├── config.py                     # Typed configs, splits, seeds, dynamic feature groups
│   ├── data.py                       # Excel loader, field WI, gauge audit, 24h normalization
│   ├── features.py                   # Causal H-day sequence/tabular builders, targets, PreCutoffScaler
│   ├── models.py                     # QuantileGRU, QuantileTCN, PooledQuantileHistGBR, Static Arps, Rolling Causal DCA, Blender
│   ├── calibration.py                # Strictly causal Sym/Asym CQR + ACI with non-crossing guard & cum oil
│   ├── evaluation.py                 # 3-fold pre-cutoff CV, scoreboards, bootstrap CIs, Step 7A (Blend+GRU) & 7B
│   ├── plotting.py                   # Non-blocking matplotlib figures (--show optional)
│   └── cli.py                        # Unified CLI entrypoint (`python -m volve.cli`)
└── tests/
    ├── test_leakage.py               # Synthetic CI-safe leakage suite + real-data 1,724 test count
    ├── test_calibration.py           # Sym/Asym causal CQR+ACI no-peek, one-sided tail isolation, non-crossing, cum oil
    └── test_models_and_features.py   # Shapes, FP32 pinball loss, round-trip, Rolling DCA causality, cuDNN restore
```

---

## Data Attribution & Quickstart

**Data source:** Equinor **Volve Data Village** (released under Equinor Open Data License).
Download `Volve production data.xlsx` and place it in:
```text
data/raw/Volve production data.xlsx
```

**Install & run tests** (Python 3.12, PyTorch CUDA recommended):
```powershell
python -m pip install --user -e . --no-deps --no-build-isolation
python -m pytest -v
```

**Run full pipeline end-to-end** (`audit -> cv -> train -> eval -> calibrate -> step7a -> step7b`):
```powershell
python -u -m volve.cli --steps all
```

**Fast cached-checkpoint evaluation** (no retraining):
```powershell
python -u -m volve.cli --steps eval calibrate step7a --skip-train
```

**Pre-cutoff Rolling DCA & Sym vs. Asym CQR OOF gate check** (`< 2015-06-01`):
```powershell
python -u -m volve.cli --steps cqr_oof --skip-train
```

**Useful flags:** `--show` (display matplotlib windows), `--amp` (CUDA FP16 forward with FP32 pinball loss), `--device {auto,cuda,cpu}`, `--data-path PATH`.

---

## Pre-Cutoff 3-Fold Expanding CV Summary (`< 2015-06-01`)

Per-well `train / val` counts logged in `outputs/tables/cv_fold_summary.csv` and `cv_experiments.csv`:

| Well | Fold 1 (`2014-09..12`) | Fold 2 (`2014-12..2015-03`) | Fold 3 (`2015-03..06`) |
| :--- | :---: | :---: | :---: |
| `15/9-F-1 C` *(thin early history)* | 60 / 78 | 138 / 30 | 168 / 35 |
| `15/9-F-15 D` *(thin early history)* | 155 / 81 | 236 / 33 | 269 / 90 |
| `15/9-F-11` | 333 / 90 | 423 / 88 | 511 / 92 |
| `15/9-F-12` | 2,038 / 85 | 2,123 / 36 | 2,159 / 90 |
| `15/9-F-14` | 1,933 / 90 | 2,023 / 90 | 2,113 / 92 |

**Experiment decisions made strictly pre-cutoff:**
1. **Exp 1 — Target Formulation:** `median_log1p` (Oil `18.93%`, WC **`3.78 pts`**) edged `median_log` (`18.90%`, `3.90 pts`) and `last_log1p` (`19.01%`, `3.79 pts`) on the composite objective → **Selected `median_log1p`**.
2. **Exp 2 — Feature Engineering:** `v1_baseline` (`18.93%`, `3.78 pts`) beat `v2_physics` (`20.01%`, `4.06 pts`) overall despite `v2_physics` improving `15/9-F-15 D` (`11.04%` vs. `12.36%`) → **Kept `v1_baseline`** (avoiding overfitting on thin early histories).
3. **Exp 3 — Model Diversity & Blending:** `blend_gru50_tcn25_gbr25` (**`18.55%`**, `3.75 pts`, `F-1 C = 24.70%`) outperformed every single family (`GRU: 18.93%`, `TCN: 19.03%`, `HistGBR: 19.97%`) and 2-way blends → **Selected 3-way blend (`0.50 / 0.25 / 0.25`)**.
4. **Exp 4 — Causal CQR + ACI Tuning:** Grid search on Fold 3 OOF (`399` rows) with Fold 1+2 OOF warmup selected **`aci_gamma=0.01`, `min_hist=15`, `max_hist=90`, `causal_val_warmup=True`, `asymmetric=False`** (Oil Cov `78.2%` vs. `68.9%` cold-start; WC Cov `75.7%` vs. `73.8%` cold-start). Phase 1 added a two-sided `asymmetric=True` (`alpha/2` per side) ablation on pre-cutoff Fold 3 OOF (`warm=F1+2`, `outputs/tables/cqr_oof_comparison.csv`): Symmetric (`Oil Cov 78.1%`, `W=805.1 Sm³/d`, `Winkler=1.230`) outperformed Asymmetric (`Oil Cov 78.9%`, `W=1,142.1 Sm³/d`, `Winkler=1.526`) due to Bonferroni tail inflation on the March 2015 `15/9-F-11` ramp-up, so **Symmetric CQR was retained** by the pre-cutoff promotion gate.
5. **Pre-Cutoff Rolling Causal DCA Baseline (`outputs/tables/rolling_dca_cv.csv`):** Re-anchored rolling hyperbolic DCA (`0 <= b <= 1`, `365` active days, extrapolated from `anchor_oil` over `target_date - win_end_date`) improved pre-cutoff CV oil error from **`42.27%`** (Static Peak-Anchored Arps) to **`19.18%`** (slightly beating Naive `19.31%`).

---

## Verified Blind-Test Tables (`>= 2015-06-01`, 1,724 Well-Days)

### Step 5 — Raw 30-Day-Ahead Model Comparison

| Well | Regime | Oil Naive (%) | Oil Static Arps (%) | **Oil Rolling DCA (%)** | Oil Q-HistGBR (%) | Oil Q-GRU (%) | **Oil Final Blend (%)** | WC Naive (pts) | WC Q-HistGBR (pts) | WC Q-GRU (pts) | **WC Final Blend (pts)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | Continuous | 14.6 | 36.2 | 14.2 | 15.6 | 11.6 | **12.0** | 4.1 | 3.2 | 3.3 | **3.2** |
| `15/9-F-12` | Continuous | 16.0 | 59.2 | 14.3 | 12.6 | 12.4 | **11.6** | 2.3 | 1.5 | 1.4 | **1.4** |
| `15/9-F-1 C` | Cyclic | 40.2 | 37.4 | 37.8 | 33.9 | 40.9 | **37.3** | 7.8 | 7.3 | 6.3 | **6.5** |
| `15/9-F-15 D` | Continuous | 20.9 | 48.8 | 20.5 | 20.5 | 20.0 | **19.6** | 5.0 | 4.9 | 4.5 | **4.5** |
| `15/9-F-14` | Continuous | 11.1 | 58.4 | 9.9 | 8.5 | 11.7 | **9.9** | 0.5 | 0.6 | 0.7 | **0.6** |
| **MEAN (Continuous)** | Continuous | 15.7 | 50.6 | 14.7 | 14.3 | 13.9 | **13.3** | 3.0 | 2.5 | 2.5 | **2.4** |
| **MEAN (Cyclic)** | Cyclic | 40.2 | 37.4 | 37.8 | 33.9 | 40.9 | **37.3** | 7.8 | 7.3 | 6.3 | **6.5** |
| **MEAN (All 5 wells)** | All | 20.6 | 48.0 | 19.3 | 18.2 | 19.3 | **18.1** | 4.0 | 3.5 | 3.2 | **3.2** |

*Note: `Static Arps` extrapolates open-loop from the historical 30-day rolling peak without re-anchoring to `t - H`. `Rolling Causal DCA` fits bounded hyperbolic decline (`0 <= b <= 1`) on the last 365 active days `<= win_end_date` and anchors to `anchor_oil`, making it strictly apples-to-apples with Naive and ML models.*

![Step 5 Raw P90/P50/P10 Forecast](outputs/figures/step5_raw_forecast.png)

### Step 6A — Causal CQR + ACI Interval Calibration (Target = 80%, Symmetric Retained)

| Well | Regime | Oil Cov Raw (%) | **Oil Cov CQR (%)** | Oil Width Raw → CQR (Sm³/d) | WC Cov Raw (%) | **WC Cov CQR (%)** | WC Width Raw → CQR (pts) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | Continuous | 73.3 | **72.8** | 318.4 → 703.8 | 36.7 | **81.7** | 4.8 → 14.3 |
| `15/9-F-12` | Continuous | 73.6 | **75.4** | 113.3 → 126.5 | 79.8 | **83.4** | 4.3 → 4.8 |
| `15/9-F-1 C` | Cyclic | 45.0 | **74.8** | 195.7 → 550.1 | 54.2 | **79.4** | 13.7 → 22.5 |
| `15/9-F-15 D` | Continuous | 58.4 | **77.1** | 64.1 → 134.6 | 41.6 | **80.2** | 4.9 → 16.4 |
| `15/9-F-14` | Continuous | 75.6 | **80.0** | 47.9 → 60.4 | 100.0 | **82.0** | 3.9 → 2.1 |
| **MEAN (All 5 wells)** | All | 65.2 | **76.0** | 147.9 → 315.1 | 62.5 | **81.4** | 6.3 → 12.0 |

*Post-hoc blind-test diagnostic (`outputs/tables/cqr_blind_comparison.csv`):* Asymmetric two-sided CQR (`alpha/2` per side) reduces mean oil width (`315.1 → 260.3 Sm³/d`) and Oil Winkler (`1.141 → 1.074`), **but** lowers Oil Cov (`76.0% → 72.0%`; `15/9-F-11: 72.8% → 67.0%`) and raises `15/9-F-11` June 1 max P10 (`3,888 → 4,277 Sm³/d`). Consistent with the pre-cutoff Fold 3 OOF gate, Symmetric CQR remains active in v0.2.0.

![Step 6 CQR+ACI Calibrated Forecast](outputs/figures/step6_cqr_calibrated.png)

### Step 6B — Active-Day 24h-Equivalent Cumulative Oil

| Well | Regime | Test Days | Actual (kSm³) | Actual (kbbl) | Naive (kSm³) | Naive Err (%) | **P50 Blend (kSm³)** | **P50 Err (%)** | Sum P90 → P10 (kSm³)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | Continuous | 460 | 423.5 | 2,663.9 | 466.6 | +10.2% | **447.5** | **+5.7%** | 325.1 → 648.9 |
| `15/9-F-12` | Continuous | 435 | 147.9 | 930.3 | 162.0 | +9.5% | **150.1** | **+1.5%** | 127.9 → 183.0 |
| `15/9-F-1 C` | Cyclic | 131 | 35.9 | 225.8 | 44.7 | +24.6% | **44.6** | **+24.2%** | 23.4 → 95.5 |
| `15/9-F-15 D` | Continuous | 293 | 53.1 | 333.9 | 55.4 | +4.4% | **55.0** | **+3.5%** | 41.1 → 80.5 |
| `15/9-F-14` | Continuous | 405 | 62.5 | 393.3 | 67.4 | +7.7% | **66.0** | **+5.6%** | 56.3 → 80.7 |
| **FIELD TOTAL** | All | **1,724** | **722.9** | **4,547.1** | 796.1 | +10.1% | **763.2** | **+5.6%** | 573.8 → 1,088.6 |

*\*Daily quantile sums assume perfectly correlated extremes across all days (conservative envelope, not scenario-correlated P90/P10).*

### Step 7A — Within-Well Grouped Permutation Importance (Final 3-Way Blend P50)

Shuffling each feature group strictly within well across all 3 blend components (`50% GRU + 25% TCN + 25% HistGBR`, `outputs/tables/step7a_importance.csv`) confirms the ensemble relies on temporal cues rather than well-ID memorization:
- **Top Oil drivers (ΔMAE % pts):** **Rate & On-Stream (`+0.75% ± 0.17%`)**, **Cyclic Shut-In/Restart (`+0.65% ± 0.06%`)**, **Surface & Choke (`+0.37% ± 0.09%`)**.
- **Top Water Cut driver (ΔMAE pts):** **Water Cut Dynamics (`+0.09 ± 0.02 pts`)**.
- **Cross-task interference signals logged for Phase 2** *(kept untouched in v0.2.0)*: `Water Cut Dynamics` (`-0.25% ± 0.05%`) and `Downhole Pressure (PDG)` (`-0.07% ± 0.03%`) slightly reduce Oil error when permuted; `Surface & Choke` (`-0.04 ± 0.01 pts`) slightly reduces WC error — motivating decoupled Oil/WC neural architectures in Phase 2. Companion 5-seed GRU-only results remain in `outputs/tables/step7a_importance_gru.csv`.

![Step 7A Permutation Importance](outputs/figures/step7a_permutation_importance.png)

### Step 7B — Multi-Horizon Forecast Decay (`7d` / `30d` / `90d`, `15/9-F-5` Excluded)

| Horizon | Scope | Test Rows | Oil Naive (%) | Oil Q-HistGBR (%) | Oil Q-GRU (%) | **Oil Blend (%)** | **Blend vs. Naive** | WC Naive (pts) | **WC Blend (pts)** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **7d** | Continuous | 1,598 | 8.6 | 8.2 | 9.0 | **7.9** | **+8.5%** | 1.5 | **1.3** |
| **7d** | All 5 wells | 1,694 | 15.1 | 13.8 | 17.3 | **13.9** | **+8.5%** | 3.0 | **2.3** |
| **30d** | Continuous | 1,593 | 15.7 | 14.3 | 13.9 | **13.3** | **+15.0%** | 3.0 | **2.5** |
| **30d** | All 5 wells | 1,724 | 20.6 | 18.2 | 19.5 | **18.2** | **+11.6%** | 4.0 | **3.3** |
| **90d** | Continuous | 1,587 | 29.1 | 35.1 | 25.0 | **25.2** | **+13.2%** | 7.8 | **5.8** |
| **90d** | All 5 wells | 1,672 | 31.0 | 35.9 | 28.5 | **27.9** | **+9.9%** | 7.9 | **6.2** |

*Footnote: Step 7B trains **3 seeds (`42–44`, max 45 epochs)** per horizon for fast multi-horizon benchmarking, vs. Step 5's **5 seeds (`42–46`, max 60 epochs)** — explaining the minor 30-day difference (`18.2%` vs. `18.1%`).*

![Step 7B Multi-Horizon Decay](outputs/figures/step7b_horizon_decay.png)

### Operational Compute Profile (NVIDIA GeForce GTX 1650, 4 GB VRAM)

| Model | Params | Train Time (per model) | Blind-Test Inference (1,724 rows) |
| :--- | :---: | :---: | :---: |
| `QuantileMultiWellGRU` (×5 seeds) | 43,142 | 5.2 – 6.3 s | **11.9 – 18.2 ms** |
| `PooledQuantileHistGBR` (6 quantile trees) | — | 4.9 s | **75.7 ms** |
| `QuantileMultiWellTCN` (×5 seeds) | 40,470 | 7.6 – 9.4 s | **12.5 – 26.1 ms** *(down from 7.6–7.8 s; max diff `3.58e-7`)* |

*Automated verification & CI:* **`32 passed` locally** (`python -m pytest -v`) and **`30 passed, 2 skipped` in CI mode** (`VOLVE_SKIP_REAL_DATA=1`, where only the 2 real-Excel-gated checks skip and all 13 synthetic leakage tests pass). Configured in `.github/workflows/ci.yml` (Ubuntu, Python 3.12, CPU-only PyTorch).

---

## Limitations & Engineering Next Steps

- **Unpredictable operational shut-ins:** `15/9-F-1 C` (`54.6%` post-cutoff shut-in) and late-life `15/9-F-15 D` (`32.8%`) are governed by human choke/intervention schedules not present in historical sensors; CQR+ACI absorbs this variance via wider uncertainty bands (e.g., `15/9-F-1 C` oil width `550 Sm³/d`), rather than pretending to predict unscheduled shutdowns.
- **Single-field generalization:** All 5 producers share one Brent-like turbidite reservoir (`Volve`). Transferring to other fields requires field-normalized dimensionless features and cross-field validation.
- **Next engineering upgrades (Phase 2):**
  - **Decoupled Oil / Water Cut neural architectures** to eliminate cross-task interference observed in Step 7A (`Water Cut Dynamics` `-0.25%` on Oil; `Surface & Choke` `-0.04 pts` on WC).
  - **Signed/calibrated asymmetric tail methods** (e.g., adaptive split-conformal without Bonferroni `alpha/2` log-space inflation) to tighten `15/9-F-11` bands while maintaining 80% coverage.
  - Integrate **physics-informed constraints** (material-balance voidage replacement, Vogel/IPR drawdown coupling, monotonic water-cut drift priors) and **correlated Monte Carlo trajectories** for portfolio P90/P50/P10 cumulative oil.
  - Evaluate **per-well adaptive shrinkage** or **hierarchical Bayesian pooling** to help thin-history wells like `15/9-F-1 C` in early-life forecasts.
