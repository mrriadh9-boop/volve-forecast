# Equinor Volve & Norne Oil & Water Cut Forecasting (`v0.5.0`)

Zero-leakage, multi-well probabilistic forecasting (**P90 / P50 / P10**) for the **Equinor Volve field** (North Sea, 2008–2016 — locked **`v0.4.0` baseline**) and a cross-field **Norne + OPM Flow** 3D black-oil reservoir simulation benchmark (**`v0.5.0`, Stop Line 2**), combining **asymmetric decoupled** sequence deep learning (**Quantile GRU** + **Causal Dilated TCN**), tabular gradient boosting (**Pooled Quantile HistGBR**), strictly causal **Capacitance-Resistance Modeling (CRMP)** + **Koval Fractional-Flow** reservoir physics, **Conformalized Quantile Regression with Adaptive Conformal Inference (CQR + ACI)**, a **2-Stage Calendar-Day Production Hurdle Model** (booked oil accounting), and **Correlated Portfolio Cumulative Monte Carlo** (`gaussian_ar1_bias`).

All feature engineering, target formulations, asymmetric decoupled/pruning/monotonic ablations, CRMP/Koval physics parameters, horizon-routing rules (`asym_decoupled_v1` at `H <= 30`, `joint_v3_crm_physics` at `H = 90`), uptime predictors, calibration hyperparameters, and residual correlation/drift parameters were selected strictly via **pre-cutoff cross-validation (`< 2015-06-01`)**. The blind test set (**`>= 2015-06-01`, 1,724 active well-days / 2,226 calendar well-days**) was evaluated only after locking choices.

---

## Key Blind-Test Results (`>= 2015-06-01`, 30-Day Horizon)

| Metric | Naive Baseline | `v0.3.0` (`joint_v1`) | **`v0.4.0` (`asym_decoupled_v1`, `50/25/25`)** | 95% Block-Bootstrap CI |
| :--- | :---: | :---: | :---: | :---: |
| **Oil Mean Error — All 5 Wells** *(1,724 active days)* | 20.56% | 17.82% | **17.40%** *(+3.17 pts vs. Naive)* | 14.94% – 20.38% |
| **Oil Mean Error — Continuous (4 wells)** | 15.66% | 13.15% | **12.86%** | 11.43% – 14.35% |
| **Oil Mean Error — Cyclic (`15/9-F-1 C`)** | 40.17% | 36.51% | **35.54%** *(standalone HistGBR: 34.01%)* | — |
| **Water Cut Mean Error — All 5 Wells** | 3.97 pts | 3.30 pts | **3.25 pts** | 2.83 – 3.70 pts |
| **CQR + ACI Oil Coverage** *(target 80%)* | — | 75.76% *(raw 67.6%, width 299.2)* | **75.77%** *(raw 78.9%, width 285.7 Sm³/d)* | 71.29% – 80.30% |
| **CQR + ACI WC Coverage** *(target 80%)* | — | 78.00% *(raw 64.6%, width 12.8)* | **78.48%** *(raw 63.2%, width 13.7 pts)* | 73.21% – 83.45% |
| **Active-Day Cum Oil** *(Actual 722.9 kSm³)* | +10.12% *(796.1)* | +5.48% *(762.5)* | **+5.14%** *(760.1 kSm³)* | +3.00% – +7.30% |
| **Correlated Portfolio MC `P90–P10`** *(kSm³)* | — | 696.6 – 853.0 *(-67.7% W)* | **700.5 – 833.0** *(P50_mc `759.6`, drift **`-0.07%`**, Actual `722.9` **IN**, 5/5 wells IN, **`-71.7%`** vs. naive sum)* | — |
| **Calendar-Day Booked Oil** *(2,226 days, Actual 727.4 kSm³)* | +12.03% *(MEAN \|Err\| `14.01%`)* | +8.19% *(MEAN \|Err\| `12.58%`)* | **+7.73%** *(783.6 kSm³, MEAN \|Err\| **`11.35%`**)* | — |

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
   - Automated audit (`outputs/tables/gauge_health_audit.csv`) caught a permanent downhole pressure gauge (PDG) failure in **`15/9-F-12`** (`912 / 2,798` valid active days, last valid reading `2010-10-11`). Bounded causal forward-fill + `pdg_miss` flag + intact surface sensors (`WHP`, `WHT`, `Choke`) retain all 2,798 active days; CRMP sets `J_bhp = 0.0` automatically on PDG-deficient history.
2. **Explicit `15/9-F-5` Injector-to-Producer Exclusion**
   - `15/9-F-5` operated as a water injector (`3,146` rows) and converted to oil production only on `2016-04-11` (`0` pre-cutoff active days). Retained in field and per-injector water injection (`FLOW_KIND == "injection"`, zero-filled post-conversion), explicitly excluded from producer modeling across all horizons and uptime datasets.
3. **Asymmetric Decoupled Heads (`asym_decoupled_v1`) & Pre-Cutoff `H=90` Horizon Routing**
   - For `H <= 30`, Oil and Water Cut are trained as decoupled heads: Oil uses `prune_moderate` (dropping noisy WC Dynamics & PDG) + softplus monotonic quantiles (`mono=True`), while WC uses full unpruned features (`none`) + unconstrained quantiles (`mono=False`).
   - For `H = 90`, `evaluate_h90_promotion_gate()` routes Step 7B to `joint_v3_crm_physics` strictly from pre-cutoff `phase3_cv_h90.csv` (all 4 metrics beat `joint_v1_baseline_h90`).
4. **Strict Zero-Leakage Protocol (Verified by 65 `pytest` Tests)**
   - Every sequence and uptime window satisfies `win_end_date == target_date - H` and lag gaps lie strictly in `[H, H + 10]` (with causal forward-fill fallback on `> 10d` shut-ins for calendar-day Stage-2 inference).
   - Scalers, sample weights, well-regime thresholds, CRMP & Koval physics models (re-fit per CV fold `< fold_val_start`), Stage-1 uptime models, and Portfolio MC residual correlation/AR(1)/persistent-bias (`phi`, `R`, `gamma`) fit exclusively pre-cutoff (`< 2015-06-01`).
   - Full non-crossing quantiles enforced (`0 <= P90 <= P50 <= P10`, water cut in `[0, 1]`).
5. **Jensen-Centered Correlated Portfolio MC (`gaussian_ar1_bias`)**
   - Exact split-lognormal Jensen centering (`_split_lognormal_log_shift`) eliminates upward `+0.5 * sigma^2` mean inflation over 460 days (`P50_mc` tracks `P50_daily_sum` within **`-0.07%`** field total and `[-0.64%, +0.07%]` per well).
   - Pre-cutoff 90-day OOF block analysis estimates `pooled gamma = 0.200`, yielding a calibrated 460-day portfolio envelope (`700.5 – 833.0 kSm³`, **`71.7%` narrower** than the naive daily-sum envelope).
6. **Compute & Reproducibility Hygiene**
   - SHA-256-keyed `RollingCausalDCABaseline.predict_cached(...)`, `scikit-learn==1.8.0` alignment between Colab Pro L4 and local Windows, atomic `--resume` / `--sync-dir` checkpointing, and targeted Step 7B `--horizons` / `--merge-existing` execution.

![Volve Field History and Gauge Audit](outputs/figures/field_history_and_gauges.png)

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml              # GitHub Actions CI (Ubuntu, Python 3.12, CPU PyTorch + pytest)
├── .gitignore
├── pyproject.toml                        # v0.5.0
├── requirements.txt
├── README.md
├── PROJECT_STATE.md                      # Compact living project state ledger (<= 150 lines)
├── PHASE1_HANDOFF.md                     # v0.2.0 audit verification & hardening handoff
├── PHASE2_BUILD_READY.md                 # v0.3.0-dev build & Colab L4 launch guide
├── PHASE2_HANDOFF.md                     # Auto-generated Colab Pro L4 v0.3.0 report
├── PHASE2_1_HOTFIX.md                    # Phase 2.1 MC & Step 6C post-processing hotfix report
├── PHASE3A_BUILD_READY.md                # v0.4.0-dev CRMP/Koval build & pre-flight physics preview
├── PHASE3A_HANDOFF.md                    # Auto-generated Colab Pro L4 v0.4.0 (Phase 3A.1) report
├── PHASE3B_FEASIBILITY.md                # Phase 3B Gate 0 feasibility & data/deck audit
├── phase3b_colab_feasibility_report.md   # Colab CPU High-RAM OPM Flow + Norne feasibility report
├── notebooks/
│   ├── colab_phase2_runner.ipynb         # Phase 2 Colab Pro L4 runner
│   ├── colab_phase3a_runner.ipynb        # Phase 3A + 3A.1 Hotfix Resume Colab Pro L4 runner
│   ├── colab_phase3b_feasibility.ipynb   # Phase 3B Gate 0 OPM Flow feasibility notebook
│   └── colab_phase3b_norne_opm.ipynb     # Phase 3B-A1 Norne OPM Flow blind-restart runner
├── data/raw/                             # Place Volve production data.xlsx here (gitignored)
├── models/                               # Cached .pt checkpoints, scalers, GBR, CRMP/Koval, DCA cache (gitignored)
├── outputs/
│   ├── tables/                           # Locked v0.4.0 Volve CSV scoreboards, CV logs, CRMP/Koval, Step 6C, MC, Step 7B
│   ├── figures/                          # Locked v0.4.0 Volve PNG figures (Agg backend, 160 DPI)
│   └── phase3b_norne/                    # v0.5.0 Norne OPM + Mode 1/Mode 2 CSVs, PNGs & handoff reports
├── src/volve/
│   ├── config.py                         # Typed configs, splits, seeds, PRUNING_PRESETS, horizon routing
│   ├── data.py                           # Excel loader, field WI, gauge audit, 24h normalization
│   ├── physics.py                        # Causal CRMP mass-balance solver & Koval fractional-flow baseline
│   ├── features.py                       # Causal H-day builders (v1/v2/v3_crm_physics), slices, Stage-2 cal
│   ├── uptime.py                         # Causal uptime dataset, Stage-1 hurdle & Step 6C exact decomposition
│   ├── models.py                         # Joint & SingleTarget GRU/TCN (monotonic option), HistGBR, DCA cache
│   ├── calibration.py                    # Causal CQR+ACI + Jensen-centered correlated Portfolio MC
│   ├── evaluation.py                     # Pre-cutoff Phase 1/2/3A CV, H=90 gate, Step 7A/7B, handoff report
│   ├── plotting.py                       # Non-blocking matplotlib figures (incl. CRMP, Step 6C, Portfolio MC)
│   ├── opm_norne.py                      # Pure-Python Norne OPM blind-restart deck builder & scoreboard
│   ├── norne_benchmark.py                # Norne Mode 1 (open-loop) & Mode 2 (rolling causal ML) benchmark
│   └── cli.py                            # Unified CLI (`python -m volve.cli`)
└── tests/
    ├── test_leakage.py                   # Synthetic CI-safe leakage suite + real-data 1,724 count
    ├── test_calibration.py               # CQR+ACI causality, MC ordering/determinism/no-inflation/no-leakage
    ├── test_models_and_features.py       # Joint & single-target monotonic heads, pruning, DCA cache
    ├── test_uptime.py                    # Calendar-day uptime causality, Step 6C rate shift & exact identity
    ├── test_physics.py                   # CRMP recovery/constraints, Koval bounds, v3 leakage, H=90 routing
    ├── test_opm_norne.py                 # Norne schedule parsing, blind decks, conservation & stratification
    └── test_norne_benchmark.py           # Norne causal alignment, active-period oil mask, CQR delay & MC
```

---

## Data Attribution & Quickstart

**Data source:** Equinor **Volve Data Village** (Equinor Open Data License). Place `Volve production data.xlsx` in `data/raw/Volve production data.xlsx`.

```powershell
# Install & run tests
python -m pip install -e . --no-deps --no-build-isolation
python -m pytest -v

# Full Phase 3A pipeline (heavy CV + 5-seed training recommended on Colab Pro L4)
python -u -m volve.cli --steps physics phase3_cv phase3_train eval calibrate portfolio_mc step7a step7b handoff --resume

# Fast isolated smoke check on local GPU (outputs_smoke/ & models_smoke/)
python -u -m volve.cli --steps physics phase3_cv phase3_train eval calibrate portfolio_mc step7a step7b --smoke --resume

# Cached post-processing & targeted H=90 refresh (no full retrain)
python -u -m volve.cli --steps phase3_train --skip-train
python -u -m volve.cli --steps step7b --skip-train --horizons 90 --merge-existing --resume
python -u -m volve.cli --steps handoff --skip-train

# Cross-field Norne Mode 1 + Mode 2 benchmark (re-runs from cached outputs/phase3b_norne/ panels)
python -m volve.norne_benchmark
```

**Useful flags:** `--skip-train`, `--smoke`, `--resume`, `--horizons H [H ...]`, `--merge-existing`, `--sync-dir DIR`, `--output-dir DIR`, `--models-dir DIR`, `--show`, `--amp`, `--device {auto,cuda,cpu}`, `--data-path PATH`.

---

## Pre-Cutoff CV Summary (`< 2015-06-01`, 3 Expanding Folds)

- **Phase 1 Selections (Retained):** `target_mode = median_log1p`, `model_family = blend_all` (`50% GRU / 25% TCN / 25% HistGBR`), `asymmetric = False` (Symmetric CQR+ACI, `aci_gamma = 0.01`, `min_hist = 15`, `max_hist = 60`, `causal_val_warmup = True`).
- **Phase 2B Stage-1 Uptime CV (`outputs/tables/uptime_cv.csv`, 1,365 calendar OOF rows):**
  - **`naive_trailing_60d`** won cleanly (`RMSE = 32.30 pts`, `MAE = 23.81 pts`, `Brier = 0.140`, `Bias = -0.47%`), beating `naive_trailing_30d` (`34.41 pts`), `hurdle_cls_cond` (`38.46 pts`), and `direct_hgb_reg` (`40.13 pts`).
- **Phase 3A `H=30` Ablation (`outputs/tables/phase3_cv_experiments.csv`, 3 seeds, per-fold CRMP+Koval refit `< fold_val_start`):**
  - `joint_v1_baseline`: Oil `18.81%`, WC `3.73 pts`, Raw Cov `62.0% / 68.5%`, OilWk `1.584`, WCWk `0.248`.
  - **`asym_decoupled_v1` *(PROMOTED)*:** Oil **`18.75%`**, WC **`3.65 pts`**, Raw Cov **`73.8%` / `62.8%`**, OilWk **`1.518`**, WCWk **`0.243`** — beat `joint_v1_baseline` on all 4 gates.
  - `joint_v3_crm_physics`: Oil `24.31%`, WC `4.69 pts`; `asym_decoupled_v3_crm`: Oil `25.87%`, WC `4.60 pts`; `asym_decoupled_v3_crm_physreg`: Oil `26.33%`, WC `4.77 pts` (standalone CRMP+Koval `25.81%` / `4.60 pts`).
- **Phase 3A Dedicated `H=90` Check (`outputs/tables/phase3_cv_h90.csv`, `N=1,101`):**
  - `joint_v1_baseline_h90`: Oil `36.66%`, WC `10.88 pts`, OilWk `2.943`, WCWk `0.830` (Naive `38.53%` / `10.85 pts`; standalone CRMP+Koval `39.00%` / `10.36 pts`).
  - **`joint_v3_crm_physics_h90` *(PROMOTED FOR H=90)*:** Oil **`32.62%`**, WC **`8.78 pts`**, OilWk **`2.809`**, WCWk **`0.710`** — beat `joint_v1_baseline_h90` on all 4 gates.

---

## Reservoir Physics Diagnostics & Findings (CRMP + Koval)

![CRMP Connectivity Diagnostics](outputs/figures/crmp_connectivity.png)

- **Strong standalone physics signal on `15/9-F-11` & Water Cut:** Pre-cutoff CRMP+Koval achieves **`9.22%`** blind Oil WAPE on the largest producer `15/9-F-11` (beating Naive `14.63%`, Rolling DCA `14.22%`, and even the ML Blend `11.63%`). Standalone Koval also beats Naive on Water Cut across both horizons (`3.51` vs `3.97 pts` at `H=30`, `6.36` vs `7.85 pts` at `H=90`).
- **Why `v3_crm_physics` lost at `H=30` (`15/9-F-12` PDG fallback):** Permanent PDG failure on `15/9-F-12` post-`2010-10-11` forces `J_bhp = 0.0` (`tau = 365 d`, `f_F4 = 0.784`, `f_F5 = 0.093`, `r2_liq_train = -0.079`), producing `25.89%` standalone CRMP Oil error on F-12 and degrading neural `H=30` CV (`24.31%` vs `18.75%`).
- **Young-well Koval upper-bound saturation:** Both `15/9-F-11` (`W_max = 0.906 Mm³`) and `15/9-F-15 D` (`W_max = 0.093 Mm³`) saturate the Koval heterogeneity upper bound (`K_val = 25.0`) pre-cutoff due to limited cumulative water throughput prior to `2015-06-01`.
- **Transparent `H=90` blind-test Water Cut finding (Zero-Leakage Discipline):** Pre-cutoff `phase3_cv_h90.csv` cleanly promoted `joint_v3_crm_physics` for `H=90`, cutting blind Oil error to **`28.02%` All-5 (`+9.60%` vs. Naive)** and **`26.13%` Cont (`+10.14%` vs. Naive)**. However, blind `H=90` WC Blend registered **`8.12 pts` vs. `7.85 pts` Naive** because neural `Q-GRU` extrapolated Koval features under late-life regime shift (`8.84 pts`), whereas `Q-HistGBR` (**`6.65 pts`**) and standalone Koval (**`6.36 pts`**) beat Naive by `1.2–1.5 pts`. We **did not** re-tune or revert `H=90` based on the blind test, preserving strict zero-leakage integrity.

---

## Verified Blind-Test Tables (`>= 2015-06-01`)

### Step 5 — Raw 30-Day-Ahead Active-Day Comparison (1,724 Well-Days)

| Well | Regime | Oil Naive (%) | Static Arps (%) | Rolling DCA (%) | CRMP+Koval (%) | Q-HistGBR (%) | Q-GRU (%) | **Final Blend (%)** | WC Naive (pts) | WC Koval (pts) | **WC Blend (pts)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | Continuous | 14.6 | 36.2 | 14.2 | **9.2** | 19.7 | 10.4 | **11.6** | 4.1 | 3.3 | **3.3** |
| `15/9-F-12` | Continuous | 16.0 | 59.2 | 14.3 | 25.9 | 12.6 | 11.9 | **11.4** | 2.3 | 2.1 | **1.4** |
| `15/9-F-1 C` | Cyclic | 40.2 | 37.4 | 37.8 | 42.5 | 34.0 | 38.3 | **35.5** | 7.8 | 7.1 | **6.4** |
| `15/9-F-15 D` | Continuous | 20.9 | 48.8 | 20.5 | 26.1 | 20.5 | 18.7 | **19.0** | 5.0 | 4.6 | **4.5** |
| `15/9-F-14` | Continuous | 11.1 | 58.4 | 9.9 | 11.2 | 9.1 | 9.9 | **9.4** | 0.5 | 0.5 | **0.6** |
| **MEAN (Continuous)** | Continuous | 15.7 | 50.6 | 14.7 | 18.1 | 15.5 | 12.7 | **12.9** | 3.0 | 2.6 | **2.5** |
| **MEAN (Cyclic)** | Cyclic | 40.2 | 37.4 | 37.8 | 42.5 | 34.0 | 38.3 | **35.5** | 7.8 | 7.1 | **6.4** |
| **MEAN (All 5 wells)** | All | 20.6 | 48.0 | 19.3 | 23.0 | 19.2 | 17.8 | **17.4** | 4.0 | 3.5 | **3.2** |

![Step 5 Raw P90/P50/P10 Forecast](outputs/figures/step5_raw_forecast.png)

### Step 6A — Causal CQR + ACI (`aci_gamma=0.01`, `max_hist=60`, Symmetric)

| Well | Regime | Oil Cov Raw (%) | **Oil Cov CQR (%)** | Oil Width Raw → CQR (Sm³/d) | WC Cov Raw (%) | **WC Cov CQR (%)** | WC Width Raw → CQR (pts) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | Continuous | 93.5 | **70.4** | 521.7 → 612.1 | 34.8 | **78.7** | 4.7 → 14.1 |
| `15/9-F-12` | Continuous | 83.9 | **74.7** | 156.6 → 130.0 | 80.0 | **81.4** | 4.4 → 4.8 |
| `15/9-F-1 C` | Cyclic | 46.6 | **74.0** | 202.2 → 477.0 | 61.1 | **75.6** | 14.1 → 22.4 |
| `15/9-F-15 D` | Continuous | 78.2 | **79.2** | 87.3 → 149.8 | 41.3 | **77.5** | 4.6 → 25.2 |
| `15/9-F-14` | Continuous | 92.6 | **80.5** | 62.9 → 59.7 | 99.0 | **79.3** | 3.5 → 2.1 |
| **MEAN (All 5 wells)** | All | 78.9 | **75.8** | 206.1 → 285.7 | 63.2 | **78.5** | 6.3 → 13.7 |

![Step 6 CQR+ACI Calibrated Forecast](outputs/figures/step6_cqr_calibrated.png)

### Step 6B — Active-Day 24h-Eq Cumulative Oil vs. Correlated Portfolio MC

| Well | Test Days | Actual (kSm³) | P50 Sum (kSm³) | Naive P90 → P10 (kSm³) | **MC `P90 / P50 / P10` (kSm³)** | P50 Drift | Width Red. | In Band? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | 460 | 423.5 | 448.0 | 340.5 → 622.1 | **394.0 / 445.1 / 506.7** | -0.64% | -60.0% | Yes |
| `15/9-F-12` | 435 | 147.9 | 150.3 | 126.8 → 183.4 | **137.7 / 150.0 / 165.5** | -0.19% | -50.8% | Yes |
| `15/9-F-1 C` | 131 | 35.9 | 43.0 | 23.0 → 85.5 | **30.5 / 43.0 / 60.4** | +0.03% | -52.1% | Yes |
| `15/9-F-15 D` | 293 | 53.1 | 54.0 | 38.0 → 81.9 | **44.8 / 53.8 / 65.8** | -0.33% | -52.2% | Yes |
| `15/9-F-14` | 405 | 62.5 | 64.8 | 54.7 → 78.9 | **59.5 / 64.9 / 71.4** | +0.07% | -50.8% | Yes |
| **FIELD TOTAL** | **1,724** | **722.9** | **760.1** | 583.1 → 1,051.8 | **700.5 / 759.6 / 833.0** | **-0.07%** | **-71.7%** | **Yes (5/5)** |

*Method: `gaussian_ar1_bias` (strictly pre-cutoff `cv_oof_predictions.csv`, `n_sims=2000`, `pooled gamma = 0.200`, Jensen-centered transient AR(1) + correlated well-level persistent bias factor). Rolling 30d / 90d empirical 80% coverage:* **Pre-cutoff OOF:** `77.1%` / `92.6%` (`n=35/27`); **Blind Test:** `68.8%` / `75.0%` (`n=64/56`).

![Step 6 Correlated Portfolio Cumulative MC](outputs/figures/step6_portfolio_cumulative_mc.png)

### Step 6C — 2-Stage Calendar-Day Booked Oil (All 2,226 Calendar Days, Exact Decomposition)

| Well | Cal Days | Actual (kSm³) | Naive Err (%) | **CV-Selected 2-Stage (kSm³)** | **CV-Selected Err (%)** | Shut-In Err (kSm³) | Rate Err (kSm³) | ML Hurdle Err (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | 475 | 420.7 | +10.5% | **446.6** | **+6.1%** | +2.1 | +23.7 | -7.3% |
| `15/9-F-12` | 475 | 146.7 | +12.9% | **154.1** | **+5.1%** | +5.2 | +2.2 | -17.8% |
| `15/9-F-14` | 475 | 62.2 | +17.2% | **70.6** | **+13.5%** | +6.2 | +2.1 | +1.5% |
| `15/9-F-15 D` | 475 | 57.4 | +9.9% | **62.6** | **+9.1%** | +5.7 | -0.5 | +29.6% |
| `15/9-F-1 C` | 326 | 40.4 | +19.5% | **49.7** | **+23.0%** | -1.3 | +10.6 | +18.8% |
| **FIELD TOTAL** | **2,226** | **727.4** | +12.0% | **783.6** | **+7.7%** | +17.9 | +38.3 | -4.3% *(cancellation)* |
| **MEAN \|Well Err\|** | — | — | 14.0% | — | **11.4%** | — | — | 15.0% |

*Primary = CV-selected `naive_trailing_60d` × `asym_decoupled_v1` Stage-2 P50 Blend; Challenger = `hurdle_cls_cond` × Stage-2 P50 Blend. Reporting `MEAN |Well Err|` prevents cross-well sign cancellation (`11.35%` vs. `12.58%` in `v0.3.0` and `14.01%` Naive).*

![Step 6C Booked Calendar-Day Oil](outputs/figures/step6c_booked_calendar_oil.png)

### Step 7A — Within-Well Grouped Permutation Importance (`17.40%` Blend P50)

- **Top Oil drivers (ΔMAE % pts):** **Rate & On-Stream (`+0.56% ± 0.15%`)**, **Surface & Choke (`+0.26% ± 0.07%`)**, **Field Water Injection (`+0.09% ± 0.02%`)**. `Downhole Pressure (PDG)` and `Water Cut Dynamics` are `0.00%` by construction (`prune_moderate` drops both from the decoupled Oil head).
- **Top Water Cut drivers (ΔMAE pts):** **Water Cut Dynamics (`+0.15 ± 0.03 pts`)**, **Rate & On-Stream (`+0.07 ± 0.01 pts`)**.

![Step 7A Permutation Importance](outputs/figures/step7a_permutation_importance.png)

### Step 7B — Multi-Horizon Forecast Decay (`7d` / `30d` / `90d`, Pre-Cutoff Horizon Routing)

| Horizon | Scope | Config | Feature Set | Oil Naive (%) | CRMP+Koval (%) | Q-HistGBR (%) | Q-GRU (%) | **Oil Blend (%)** | **Blend vs. Naive** | WC Naive (pts) | Koval WC (pts) | WC Q-HistGBR (pts) | **WC Blend (pts)** |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **7d** | Continuous | `asym_decoupled_v1` | `v1_baseline` | 8.6 | 8.6 | 7.8 | 7.5 | **7.2** | **+16.3%** | 1.5 | 1.4 | 1.5 | **1.3** |
| **7d** | All 5 wells | `asym_decoupled_v1` | `v1_baseline` | 15.1 | 16.9 | 13.7 | 14.5 | **13.8** | **+9.0%** | 3.0 | 3.0 | 2.6 | **2.2** |
| **30d** | Continuous | `asym_decoupled_v1` | `v1_baseline` | 15.7 | 18.1 | 15.5 | 13.4 | **13.5** | **+13.9%** | 3.0 | 2.6 | 2.5 | **2.5** |
| **30d** | All 5 wells | `asym_decoupled_v1` | `v1_baseline` | 20.6 | 23.0 | 19.2 | 18.0 | **18.0** | **+12.3%** | 4.0 | 3.5 | 3.5 | **3.3** |
| **90d** | Continuous | `joint_v3_crm_physics` | `v3_crm_physics` | 29.1 | 36.7 | 36.8 | 26.1 | **26.1** | **+10.1%** | 7.8 | **6.1** | 6.5 | 8.5 |
| **90d** | All 5 wells | `joint_v3_crm_physics` | `v3_crm_physics` | 31.0 | 40.0 | 38.1 | 28.2 | **28.0** | **+9.6%** | 7.9 | **6.4** | 6.6 | 8.1 |

![Step 7B Multi-Horizon Decay](outputs/figures/step7b_horizon_decay.png)

### Operational Compute Profile (Colab Pro NVIDIA L4, 22 GB VRAM)

| Model | Params | Train Time (per model) | Blind-Test Inference (1,724 rows) |
| :--- | :---: | :---: | :---: |
| `SingleGRU_oil` (×5 seeds) | 42,243 | 2.1 – 3.8 s | **4.4 – 5.5 ms** |
| `SingleGRU_wc` (×5 seeds) | 43,043 | 2.5 – 2.7 s | **4.6 – 5.2 ms** |
| `SingleTCN_oil` (×5 seeds) | 39,571 | 3.9 – 7.0 s | **9.0 – 12.1 ms** |
| `SingleTCN_wc` (×5 seeds) | 40,371 | 6.0 – 10.6 s | **9.0 – 10.3 ms** |
| `PooledQuantileHistGBR` (6 quantile trees) | — | 5.5 s | **62.4 ms** |

*Automated verification & CI (`v0.5.0`):* **`83 passed` locally** (`python -m pytest -v`: 65 Volve + 12 Norne OPM + 6 Norne benchmark tests) and **`81 passed, 2 skipped` in CI mode** (`VOLVE_SKIP_REAL_DATA=1`, only the 2 real-Excel-gated tests skipped).

---

## Cross-Field Generalization & 3D Simulator Benchmark — Norne + OPM Flow (`v0.5.0`)

To test whether the same zero-leakage analytical physics and probabilistic ML stack generalizes beyond Volve — and to benchmark it directly against a **3D black-oil reservoir simulator (OPM Flow)** — **`v0.5.0` (Stop Line 2)** evaluates the public **Norne** field dataset (`NORNE_ATW2013.DATA`) under strict observed-history parity. Full tables and audit logs live in [`outputs/phase3b_norne/PHASE3B_BENCHMARK_HANDOFF.md`](outputs/phase3b_norne/PHASE3B_BENCHMARK_HANDOFF.md).

### Cohort, Zero-Leakage & Conservation Parity
- **Blind Split:** `T_cut = 2005-09-01`, `15` blind monthly steps (`2005-09-01 .. 2006-11-01`).
- **Cohort:** `10` scored producers (`6` continuous: `B-2H`, `B-4DH`, `D-1CH`, `D-2H`, `E-1H`, `E-3CH`; `4` intermittent: `B-1H`, `B-3H`, `D-4AH`, `E-2AH`); **`4` excluded post-only/zero-pre-cutoff wells** (`B-1AH`, `B-1BH`, `D-3BH`, `K-3H`).
- **Exact Ground-Truth Conservation:** **`field_cum_oil_obs_ksm3 = 3,450.44 kSm³`** (`3450.4446`) verified across **every row** of Mode 1 and Mode 2 (`tol = 0.001 kSm³`).
- **Zero-Leakage Boundary:** Analytical and ML models consume **only** observed monthly producer/injector rates (never OPM-simulated oil rates, water cuts, or WBHP). `wconhist_oracle` is WC-only and excluded from oil rankings.

### Mode 1 — 15-Month Open-Loop from `T_cut` (Direct OPM Flow Parity)

| Case | Oil Cont (6w, %) | Oil Vol-Wtd (10w, %) | WC Cont (6w, pts) | WC All-10 (pts) | Field Cum Err (%) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `wconhist_oracle` *(WC-only)* | — | — | 13.01 | 12.15 | — | 298.72 |
| `opm_blind_bhp_frozen_inj` | 45.31% | 54.79% | 13.28 | 11.93 | +12.17% | 327.08 |
| `opm_blind_lrat_frozen_inj` | 44.97% | 51.60% | 13.06 | 12.20 | -4.26% | 328.06 |
| `opm_oracle_inj_bhp` | **42.75%** | **51.04%** | 12.80 | **11.67** | **+1.15%** | 329.69 |
| `naive_frozen_tcut` | 98.80% | 105.05% | 12.14 | 18.87 | +85.46% | 0.02 |
| `arps_dca_open_loop` | 63.67% | 82.67% | 12.14 | 18.87 | +49.50% | 0.05 |
| `crmp_koval_open_loop_frozen_inj` | 60.64% | 77.07% | **10.76** | 18.59 | +14.90% | **0.26** |
| `crmp_koval_open_loop_oracle_inj` | 60.44% | 74.58% | **10.61** | 18.41 | +6.59% | 0.30 |

*Runtimes pulled verbatim from [`outputs/phase3b_norne/norne_mode1_open_loop_scoreboard.csv`](outputs/phase3b_norne/norne_mode1_open_loop_scoreboard.csv): OPM Flow reflects 4-rank CPU High-RAM Colab (`298.72 s` history checkpoint + `28.36–30.97 s` restarts); CRMP+Koval/DCA/Naive reflect local Windows GTX 1650.*

- **Physics vs. Operational Schedule Split:** Replacing frozen pre-cutoff injection controls with the true post-`T_cut` injection schedule cuts OPM Flow cumulative oil error from **`+12.17%` to `+1.15%`** (and CRMP+Koval from `+14.90%` to `+6.59%`), isolating schedule uncertainty from reservoir physics.
- **Speed vs. Accuracy Tradeoff:** `CRMP+Koval Frozen` runs in **`0.262 s` vs. `327.08 s`** for OPM Flow (**`~1,246×` faster**), beats OPM on **continuous-well WC (`10.76` vs. `13.28 pts`)**, while OPM Flow leads open-loop oil (`45.31%` vs. `60.64%` Cont) and all-10 WC (`11.93` vs. `18.59 pts`).

![Norne Mode 1 Open-Loop OPM vs CRMP+Koval](outputs/phase3b_norne/norne_mode1_opm_vs_crmp_field_and_wells.png)

### Mode 2 — Rolling Causal Multi-Horizon (`H=1m` & `H=3m`, Blind Test, GTX 1650)

> *Stage-2 Active-Transition Note (Phase 3B-A2.1):* Mode 2 Stage-2 oil models are trained strictly on active-to-active monthly rate transitions (`oil_actual > 1.0` and `anchor_oil > 1.0` Sm³/d, matching Volve Stage-2 parity and eliminating all `+6..+8` zero-anchor target spikes), while blind evaluation scores all `15` months × `10` wells (conserving `field_cum_oil_obs_ksm3 = 3,450.44 kSm³`) and reports both active-month and full-calendar CQR+ACI coverage.

| Horizon | Model | Oil Cont (6w, %) | Active-Only All-10 (%) | WC Cont / All-10 (pts) | Field Cum Err (%) | CQR Oil Act / Cal Cov (%) | CQR WC Cov (%) | MC `P90–P10` (kSm³, In?) | Runtime (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H=1m`** | `rolling_naive` | 26.72% | 47.53% | 2.75 / 5.65 | +8.77% | — | — | — | 0.01 |
| **`H=1m`** | `rolling_dca` | **25.84%** | **45.75%** | 2.75 / 5.65 | **+3.18%** | — | — | — | 0.01 |
| **`H=1m`** | `rolling_crmp_koval` | 27.70% | 61.42% | 3.81 / 6.46 | -3.89% | — | — | — | 0.23 |
| **`H=1m`** | `Q-HistGBR` | 31.79% | 57.62% | 2.65 / 5.17 | +13.77% | 76.9% / 60.0% | 80.3% | 3,530–4,388 (No) | 1.25 |
| **`H=1m`** | `Q-GRU` | 29.53% | 58.05% | 2.67 / 5.05 | +5.99% | 84.6% / 66.0% | 85.5% | **3,164–4,120 (Yes)** | 7.04 |
| **`H=1m`** | `Q-TCN` | 31.19% | 55.83% | 3.11 / **4.76** | +12.11% | 81.2% / 63.3% | 88.9% | **3,299–4,667 (Yes)** | 8.20 |
| **`H=1m`** | **`Blend (50/25/25)`** | 29.80% | 54.99% | **2.62** / 4.88 | +9.46% | **81.2% / 63.3%** | **86.3%** | **3,301–4,315 (Yes)** | 16.50 |
| **`H=3m`** | `rolling_naive` | 51.55% | 69.87% | 6.31 / 15.89 | +29.21% | — | — | — | 0.01 |
| **`H=3m`** | `rolling_dca` | 45.16% | 65.78% | 6.31 / 15.89 | +13.92% | — | — | — | 0.01 |
| **`H=3m`** | `rolling_crmp_koval` | 44.08% | 63.48% | 7.44 / 17.07 | **-6.59%** | — | — | — | 0.28 |
| **`H=3m`** | `Q-HistGBR` | **43.77%** | **54.59%** | 6.11 / **7.61** | +22.86% | 85.5% / 66.7% | 87.0% | **3,131–4,433 (Yes)** | 1.38 |
| **`H=3m`** | `Q-GRU` | 44.71% | 56.53% | **5.14** / 9.30 | +12.41% | 85.5% / 66.7% | 77.4% | **2,515–4,664 (Yes)** | 4.42 |
| **`H=3m`** | `Q-TCN` | 49.39% | 59.80% | 7.73 / 13.55 | +26.03% | 85.5% / 66.7% | 84.3% | **2,869–5,158 (Yes)** | 9.52 |
| **`H=3m`** | **`Blend (50/25/25)`** | 44.95% | 56.27% | 5.83 / 9.72 | +18.43% | **84.6% / 66.0%** | **80.0%** | **2,800–4,558 (Yes)** | 15.33 |

- **Honest Small-Sample Boundary:** With only `94` pre-cutoff monthly steps, **Rolling DCA leads `H=1m` oil (`25.84%` vs. Blend `29.80%`)**, while **ML wins water cut at both horizons (`4.76–5.17` vs. `5.65 pts` All-10 at `H=1m`; `Q-HistGBR/Q-GRU/Blend` `7.61–9.72` vs. `15.89 pts` All-10 at `H=3m`, with `Q-TCN` `13.55 pts`)**, **overtakes Naive/DCA on `H=3m` active oil (`54.6–56.3%` vs. `65.8–69.9%` active-only All-10; `Q-HistGBR` `43.77%` Cont)**, and delivers **calibrated intervals (`7/8` Portfolio MC bands enclosing actual `3,450.44 kSm³`: `4/4` at `H=3m`, `3/4` at `H=1m`)**.
- **Pre-Cutoff 3-Fold CV (`2004-03 .. 2005-08`, `< T_cut`):** `H=1m` Cont Oil `Q-GRU 27.28%`, `Blend 28.04%` vs. `Naive 22.84%` (WC `Q-HistGBR 4.37` / `Blend 4.49` vs. `Naive 4.78 pts`); `H=3m` Cont Oil `Q-TCN 43.04%`, `Blend 44.09%` vs. `Naive 42.83%` (WC `Q-HistGBR 12.60` / `Blend 13.03` vs. `Naive 13.67 pts`).
- **`D-1CH` Water-Cut Recovery:** OPM Flow over-predicts `D-1CH` WC (`77.04%` vs. observed `29.49%`, **`47.56 pts`** MAE; `wconhist_oracle` `41.28 pts`), whereas data-driven **`CRMP+Koval Frozen` (`4.98 pts`, `26.81%`)** and Mode 2 ML (**`4.09–4.23 pts` at `H=1m`**, **`5.31–6.54 pts` at `H=3m`**, Blend `4.17` / `5.75 pts`) recover the observed water-cut trajectory directly from history.

![Norne Mode 2 Rolling CQR+ACI and Compute Tradeoff](outputs/phase3b_norne/norne_mode2_rolling_cqr_and_runtime.png)

---

## Limitations & Optional Future Roadmap

- **Unpredictable operational shut-ins:** Human choke/intervention schedules dominate calendar-day booked-oil error on intermittent Volve wells (`15/9-F-15 D`: 92.5% shut-in error share; `15/9-F-1 C`: 44.4% actual uptime), explaining why simple trailing 60-day persistence beats tabular GBDT classifiers on uptime. In Norne Mode 1, open-loop models (`OPM`, `CRMP+Koval`, `Arps DCA`, `Naive`) have zero visibility into post-`T_cut` shut-ins (`B-1H` active 2/15 mo, `E-2AH` 6/15 mo, `D-4AH` 8/15 mo).
- **`H=90` neural Water Cut extrapolation (Volve):** While `joint_v3_crm_physics` improves blind `H=90` Oil cleanly (`28.02%` All-5 / `26.13%` Cont), `Q-GRU` extrapolates Koval features under late-life shift (`8.84 pts` WC vs. Koval `6.36` / GBR `6.65` / Naive `7.85`). Future work can test Koval-residual parameterization or bounded WC heads strictly via pre-cutoff CV.
- **Norne monthly sample size & WAG approximation:** Only `109` monthly steps (`94` pre-cutoff) exist; young wells (`E-2AH`, `E-3CH`) require fallbacks, and `tot_inj_rate = winj_rate + 0.004 * ginj_rate` approximates ~250 bar gas FVF without full EOS PVT coupling.
- **Optional Future Work (Post-Stop Line 2):** Phase 3B Track B — Volve subsurface well-log petrophysics (`.las`/`.dlis`) integration for `15/9-F-14`, `15/9-F-4`, and `15/9-F-5`.
