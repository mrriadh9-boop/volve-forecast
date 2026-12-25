# Equinor Volve & Norne Oil & Water Cut Forecasting (`v0.6.0`)

Zero-leakage, multi-well probabilistic forecasting (**P90 / P50 / P10**) for the **Equinor Volve field** (North Sea, 2008–2016 — **100% zero-snooping canonical `v0.6.0` baseline**) and a cross-field **Norne + OPM Flow** 3D black-oil reservoir simulation benchmark (**`v0.5.1`, Stop Line 2 hardened after Zero-Trust Audits Waves 1–4**), combining multi-well sequence deep learning (**Quantile GRU** + **Causal Dilated TCN**), tabular gradient boosting (**Pooled Quantile HistGBR**), strictly causal O(1) column-scaled **Capacitance-Resistance Modeling (CRMP, `refine_tau=True`)** + **Allocated-Injection Koval Fractional-Flow** reservoir physics, **Conformalized Quantile Regression with Adaptive Conformal Inference (CQR + ACI)**, a **2-Stage Calendar-Day Production Hurdle Model** (booked oil accounting), and **Strictly Causal Clipped-Support Jensen-Centered Correlated Portfolio Cumulative Monte Carlo** (`gaussian_ar1_bias`).

All feature engineering, `cv_derived` pruning diagnostics (`pre_cutoff_cv_importance.csv`), target formulations, CRMP/Koval physics parameters, horizon-routing rules (`joint_v1_baseline` at `H <= 30`, `joint_v3_crm_koval_resid` at `H = 90`), uptime predictors, calibration hyperparameters, and residual correlation/drift parameters (`causal_only=True`) were selected strictly via **pre-cutoff cross-validation (`< 2015-06-01`)**, retiring audit findings **`W2-H1`** and **`W2-M1`**. The blind test set (**`>= 2015-06-01`, 1,724 active well-days / 2,226 calendar well-days**) was evaluated only after locking choices.

---

## Key Blind-Test Results (`>= 2015-06-01`, 30-Day Horizon)

| Metric | Naive Baseline | `v0.4.0` *(Phase-1-Informed Ablation)* | **`v0.6.0` (`joint_v1_baseline`, `50/25/25`, Zero-Snooping)** | `v0.6.0` 95% Block-Bootstrap CI |
| :--- | :---: | :---: | :---: | :---: |
| **Oil Mean Error — All 5 Wells** *(1,724 active days)* | 20.56% | 17.40% | **17.91%** *(+2.65 pts vs. Naive)* | 15.45% – 21.10% |
| **Oil Mean Error — Continuous (4 wells)** | 15.66% | 12.86% | **13.15%** | 11.74% – 14.54% |
| **Oil Mean Error — Cyclic (`15/9-F-1 C`)** | 40.17% | 35.54% | **36.96%** *(standalone HistGBR: 33.87%)* | — |
| **Water Cut Mean Error — All 5 Wells** | 3.97 pts | 3.25 pts | **3.26 pts** | 2.85 – 3.73 pts |
| **CQR + ACI Oil Coverage** *(target 80%)* | — | 75.77% *(Winkler `1.126`, W `285.7`)* | **75.67%** *(raw 68.2%, W `300.0 Sm³/d`, **Winkler `1.112`**)* | 71.84% – 79.64% |
| **CQR + ACI WC Coverage** *(target 80%)* | — | 78.48% *(Winkler `0.211`, W `13.7`)* | **77.89%** *(raw 64.8%, W `12.7 pts`, **Winkler `0.204`**)* | 72.92% – 82.12% |
| **Active-Day Cum Oil** *(Actual 722.9 kSm³)* | +10.12% *(796.1)* | +5.14% *(760.1)* | **+5.63%** *(763.6 kSm³)* | +3.45% – +7.90% |
| **Correlated Portfolio MC `P90–P10`** *(kSm³)* | — | 700.5 – 833.0 *(-71.7% W, -0.07% drift)* | **699.5 – 849.1** *(P50_mc `764.8`, drift **`+0.15%`**, Actual `722.9` **IN**, 5/5 wells IN, **`-69.3%`** vs. naive sum)* | — |
| **Calendar-Day Booked Oil** *(2,226 days, Actual 727.4 kSm³)* | +12.03% *(MEAN \|Err\| `14.01%`)* | +7.73% *(11.35%)* | **+8.39%** *(788.4 kSm³, MEAN \|Err\| **`12.93%`**)* | — |

> **Canonical vs. Ablation Comparison (`v0.6.0` vs. `v0.4.0`):** `v0.4.0` (`17.40%` Oil / `3.25 pts` WC) is retained as a historical **Phase-1-informed `prune_moderate` ablation**. **`v0.6.0` (`17.91%` Oil / `3.26 pts` WC)** is the **100% zero-snooping canonical Volve baseline** (retiring `W2-H1` and `W2-M1`), delivering sharper CQR Winkler scores (**`1.112 / 0.204`** vs. `1.126 / 0.211`), stronger standalone CRMP+Koval physics (**`21.76%`** vs. `22.99%` at `H=30`; **`21.04%`** vs. `25.89%` on `15/9-F-12`; **`35.62%`** vs. `39.99%` at `H=90`, `-4.37%`), and better `H=90` standalone Koval WC (**`6.26`** vs. `6.36 pts`). At `H=90`, `joint_v3_crm_koval_resid` was promoted strictly on pre-cutoff CV (`33.19% / 7.88 pts` vs. `36.62% / 10.89 pts`) and cut blind Oil error to **`28.66%` (`+7.55%` vs. Naive)**, while neural `Q-GRU` extrapolated `koval_residual` under late-life regime shift (`10.66 pts` WC vs. tree `Q-HistGBR 7.10` and Koval `6.26 pts`) — reported transparently without post-hoc revert.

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
3. **Zero-Snooping Pre-Cutoff CV & `H=90` Horizon Routing (`W2-H1` Retired)**
   - Feature-pruning diagnostics (`cv_derived`, exported to `pre_cutoff_cv_importance.csv`) are computed strictly inside pre-cutoff CV (`< 2015-06-01`). At `H <= 30`, `joint_v1_baseline` (`feature_set=v1_baseline`, `wc_target_mode=anchor_delta`, unpruned joint heads) beat `cv_derived` `asym_decoupled_v1` on CV Oil (`18.67%` vs. `19.13%`) and was retained as canonical.
   - At `H = 90`, `evaluate_h90_promotion_gate()` routes Step 7B to `joint_v3_crm_koval_resid` (`v3_crm_physics` + `koval_residual` WC target) strictly from pre-cutoff `phase3_cv_h90.csv` (all 4 metrics beat `joint_v1_baseline_h90`).
4. **Strict Zero-Leakage Protocol (Verified by 112 `pytest` Tests)**
   - Every sequence and uptime window satisfies `win_end_date == target_date - H` and lag gaps lie strictly in `[H, H + 10]` (with causal forward-fill fallback on `> 10d` shut-ins for calendar-day Stage-2 inference).
   - Scalers, sample weights, well-regime thresholds, CRMP (`refine_tau=True`) & Koval (`allocated_injection`) physics models (re-fit per CV fold `< fold_val_start`), Stage-1 uptime models, and Portfolio MC residual correlation/AR(1)/persistent-bias (`phi`, `R`, `gamma`) fit exclusively pre-cutoff (`< 2015-06-01`).
   - Full non-crossing quantiles enforced (`0 <= P90 <= P50 <= P10`, water cut in `[0, 1]`).
5. **Strictly Causal Jensen-Centered Correlated Portfolio MC (`gaussian_ar1_bias`, `W2-M1` Retired)**
   - `validate_portfolio_mc_calibration(..., causal_only=True)` enforces forward-chaining correlation fits (`target_date < window_start`) with zero future-row fallback.
   - Exact split-lognormal Jensen centering (`_split_lognormal_log_shift`) eliminates upward `+0.5 * sigma^2` mean inflation over 460 days (`P50_mc` tracks `P50_daily_sum` within **`+0.15%`** field total and `[-0.45%, +0.24%]` per well).
   - Pre-cutoff 90-day OOF block analysis estimates `pooled gamma = 0.216`, yielding a calibrated 460-day portfolio envelope (`699.5 – 849.1 kSm³`, **`69.3%` narrower** than the naive daily-sum envelope).
6. **Compute & Reproducibility Hygiene**
   - SHA-256-keyed `RollingCausalDCABaseline.predict_cached(...)`, `scikit-learn==1.8.0` alignment between Colab Pro L4 and local Windows, atomic `--resume` / `--sync-dir` checkpointing, and targeted Step 7B `--horizons` / `--merge-existing` execution.

![Volve Field History and Gauge Audit](outputs/figures/field_history_and_gauges.png)

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml              # GitHub Actions CI (Ubuntu, Python 3.12, CPU PyTorch + pytest)
├── .gitignore
├── pyproject.toml                        # v0.6.0
├── requirements.txt
├── README.md
├── PROJECT_STATE.md                      # Compact living project state ledger (<= 150 lines)
├── PHASE1_HANDOFF.md                     # v0.2.0 audit verification & hardening handoff
├── PHASE2_BUILD_READY.md                 # v0.3.0-dev build & Colab L4 launch guide
├── PHASE2_HANDOFF.md                     # Auto-generated Colab Pro L4 v0.3.0 report
├── PHASE2_1_HOTFIX.md                    # Phase 2.1 MC & Step 6C post-processing hotfix report
├── PHASE3A_BUILD_READY.md                # v0.4.0-dev CRMP/Koval build & pre-flight physics preview
├── PHASE3A_HANDOFF.md                    # Auto-generated Volve v0.6.0 canonical handoff report
├── PHASE3B_FEASIBILITY.md                # Phase 3B Gate 0 feasibility & data/deck audit
├── phase3b_colab_feasibility_report.md   # Colab CPU High-RAM OPM Flow + Norne feasibility report
├── notebooks/
│   ├── colab_phase2_runner.ipynb         # Phase 2 Colab Pro L4 runner
│   ├── colab_phase3a_runner.ipynb        # Phase 3A + 3A.1 Hotfix Resume Colab Pro L4 runner
│   ├── colab_phase3b_feasibility.ipynb   # Phase 3B Gate 0 OPM Flow feasibility notebook
│   ├── colab_phase3b_norne_opm.ipynb     # Phase 3B-A1 Norne OPM Flow blind-restart runner
│   ├── colab_v060_cv_runner.ipynb        # v0.6.0 strictly pre-cutoff (< 2015-06-01) CV & cv_derived runner
│   └── colab_v060_train_runner.ipynb     # v0.6.0 Gate-B hydrated production train/eval/handoff runner
├── data/raw/                             # Place Volve production data.xlsx here (gitignored)
├── models/                               # Cached .pt checkpoints, scalers, GBR, CRMP/Koval, DCA cache (gitignored)
├── outputs/
│   ├── tables/                           # Canonical v0.6.0 Volve CSV scoreboards, CV logs, CRMP/Koval, Step 6C, MC, Step 7B
│   ├── figures/                          # Canonical v0.6.0 Volve PNG figures (Agg backend, 160 DPI)
│   └── phase3b_norne/                    # v0.5.1 Norne OPM + Mode 1/Mode 2 CSVs, PNGs & handoff reports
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

# Full v0.6.0 Volve pipeline (heavy CV + 5-seed training recommended on Colab Pro L4)
python -u -m volve.cli --steps physics phase3_cv phase3_train eval calibrate portfolio_mc step7a step7b handoff --crmp-refine-tau --koval-throughput-mode allocated_injection --koval-k-ridge 0.0 --resume

# Fast isolated smoke check on local GPU (outputs_smoke/ & models_smoke/)
python -u -m volve.cli --steps physics phase3_cv phase3_train eval calibrate portfolio_mc step7a step7b --smoke --resume

# Cached post-processing & targeted H=90 refresh (no full retrain)
python -u -m volve.cli --steps phase3_train --skip-train
python -u -m volve.cli --steps step7b --skip-train --horizons 90 --merge-existing --resume
python -u -m volve.cli --steps handoff --skip-train

# Cross-field Norne Mode 1 + Mode 2 benchmark (re-runs from cached outputs/phase3b_norne/ panels)
python -m volve.norne_benchmark
```

**Useful flags:** `--skip-train`, `--smoke`, `--resume`, `--horizons H [H ...]`, `--merge-existing`, `--sync-dir DIR`, `--output-dir DIR`, `--models-dir DIR`, `--crmp-refine-tau` / `--no-crmp-refine-tau`, `--koval-throughput-mode {produced_liquid,allocated_injection}`, `--koval-k-ridge FLOAT`, `--show`, `--amp`, `--device {auto,cuda,cpu}`, `--data-path PATH`.

---

## Pre-Cutoff CV Summary (`< 2015-06-01`, 3 Expanding Folds)

- **Phase 1 Selections (Retained):** `target_mode = median_log1p`, `model_family = blend_all` (`50% GRU / 25% TCN / 25% HistGBR`), `asymmetric = False` (Symmetric CQR+ACI, `aci_gamma = 0.01`, `min_hist = 15`, `max_hist = 60`, `causal_val_warmup = True`).
- **Phase 2B Stage-1 Uptime CV (`outputs/tables/uptime_cv.csv`, 1,365 calendar OOF rows):**
  - **`naive_trailing_60d`** won cleanly (`RMSE = 32.30 pts`, `MAE = 23.81 pts`, `Brier = 0.140`, `Bias = -0.47%`), beating `naive_trailing_30d` (`34.41 pts`), `hurdle_cls_cond` (`38.46 pts`), and `direct_hgb_reg` (`40.13 pts`).
- **`v0.6.0` Zero-Snooping Feature Importance (`outputs/tables/pre_cutoff_cv_importance.csv`):**
  - Strictly pre-cutoff CV drops for Oil: `Field Water Injection` (`-0.14%`), `Water Cut Dynamics` (`-0.01%`), `Reservoir Maturity` (`-0.004%`); for WC: `Field Water Injection` (`-0.017 pts`), `Downhole Pressure (PDG)` (`-0.012 pts`), `Cyclic Shut-In/Restart` (`-0.008 pts`).
- **`v0.6.0` `H=30` Ablation (`outputs/tables/phase3_cv_experiments.csv`, 3 seeds, per-fold O(1) CRMP `refine_tau` + `allocated_injection` Koval refit `< fold_val_start`):**
  - **`joint_v1_baseline` *(RETAINED — CANONICAL)*:** Oil **`18.67%`**, WC **`3.72 pts`**, Raw Cov **`63.9%` / `68.3%`**, OilWk **`1.576`**, WCWk **`0.248`**.
  - `asym_decoupled_v1` (`cv_derived` Oil pruning + `mono=True`): Oil `19.13%`, WC `3.61 pts`, Raw Cov `69.2% / 64.8%`, OilWk `1.568`, WCWk `0.242` *(failed Oil gate)*.
  - `asym_decoupled_v3_crm`: Oil `23.00%`, WC `4.44 pts`; `asym_decoupled_v3_crm_koval_resid`: Oil `23.01%`, WC `4.39 pts`; `joint_v3_crm_physics`: Oil `23.10%`, WC `4.39 pts`; `asym_decoupled_v3_crm_physreg`: Oil `23.31%`, WC `4.48 pts` (standalone CRMP+Koval `24.80%` / `4.41 pts`).
- **`v0.6.0` Dedicated `H=90` Check (`outputs/tables/phase3_cv_h90.csv`, `N=1,101`):**
  - `joint_v1_baseline_h90`: Oil `36.62%`, WC `10.89 pts`, OilWk `2.940`, WCWk `0.831` (Naive `38.53%` / `10.85 pts`; standalone CRMP+Koval `38.89%` / `9.74 pts`).
  - `asym_decoupled_v3_crm_koval_resid_h90`: Oil `33.33%`, WC `8.32 pts`, OilWk `2.776`, WCWk `0.647`.
  - **`joint_v3_crm_koval_resid_h90` *(PROMOTED FOR H=90)*:** Oil **`33.19%`**, WC **`7.88 pts`**, OilWk **`2.859`**, WCWk **`0.626`** — beat `joint_v1_baseline_h90` on all 4 gates.

---

## Reservoir Physics Diagnostics & Findings (CRMP + Koval)

![CRMP Connectivity Diagnostics](outputs/figures/crmp_connectivity.png)

- **Strong standalone physics signal on `15/9-F-11`, `H=90`, & Water Cut:** With O(1) column-scaled CRMP (`refine_tau=True`) and `allocated_injection` Koval throughput, pre-cutoff CRMP+Koval achieves **`9.91%`** blind Oil WAPE on the largest producer `15/9-F-11` (beating Naive `14.63%`, Rolling DCA `14.22%`, and even the ML Blend `12.17%`), cuts `H=30` standalone Oil error from `22.99%` (`v0.4.0`) to **`21.76%`**, and cuts `H=90` standalone Oil error from `39.99%` (`v0.4.0`) to **`35.62%` (`-4.37%`)**. Standalone Koval also beats Naive on Water Cut across both horizons (`3.58` vs. `3.97 pts` at `H=30`, **`6.26`** vs. `7.85 pts` at `H=90`).
- **Why `v3_crm_physics` lost at `H=30` (`15/9-F-12` PDG fallback):** Permanent PDG failure on `15/9-F-12` post-`2010-10-11` forces `J_bhp = 0.0` (`tau = 365 d`, `f_F4 = 0.698`, `f_F5 = 0.180`, `r2_liq_train = -0.062`), yielding **`21.04%`** standalone CRMP Oil error on F-12 (improved `-4.85%` vs. `v0.4.0`'s `25.89%`, though still degrading neural `H=30` CV at `23.10%` vs. `18.67%`).
- **Young-well Koval upper-bound saturation:** Under `allocated_injection` throughput, `15/9-F-1 C` (`W_max = 0.258 Mm³`), `15/9-F-11` (`W_max = 0.360 Mm³`), and `15/9-F-15 D` (`W_max = 0.092 Mm³`) saturate the Koval heterogeneity upper bound (`K_val = 25.0`) pre-cutoff due to low cumulative water throughput prior to `2015-06-01`, while mature `15/9-F-12` (`K = 1.96`) and `15/9-F-14` (`K = 3.41`) are well-constrained.
- **Transparent `H=90` `koval_residual` blind-test Water Cut finding (Zero-Leakage Discipline):** Pre-cutoff `phase3_cv_h90.csv` cleanly promoted `joint_v3_crm_koval_resid` for `H=90`, cutting blind Oil error to **`28.66%` All-5 (`+7.55%` vs. Naive)** and **`27.22%` Cont (`+6.39%` vs. Naive)**. However, blind `H=90` WC Blend registered **`9.27 pts` vs. `7.85 pts` Naive** because neural `Q-GRU` extrapolated `koval_residual` under late-life regime shift (**`10.66 pts`** All-5 / `11.96 pts` Cont), whereas tree-based `Q-HistGBR` (**`7.10 pts`**) and standalone Koval (**`6.26 pts`**) beat Naive by `0.75–1.60 pts`. We **did not** re-tune or revert `H=90` based on the blind test, preserving strict zero-leakage integrity.

---

## Verified Blind-Test Tables (`>= 2015-06-01`)

### Step 5 — Raw 30-Day-Ahead Active-Day Comparison (1,724 Well-Days)

| Well | Regime | Oil Naive (%) | Static Arps (%) | Rolling DCA (%) | CRMP+Koval (%) | Q-HistGBR (%) | Q-GRU (%) | **Final Blend (%)** | WC Naive (pts) | WC Koval (pts) | **WC Blend (pts)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | Continuous | 14.6 | 36.2 | 14.2 | **9.9** | 15.6 | 11.5 | **12.2** | 4.1 | 3.7 | **3.2** |
| `15/9-F-12` | Continuous | 16.0 | 59.2 | 14.3 | 21.0 | 12.6 | 12.4 | **11.6** | 2.3 | 1.6 | **1.6** |
| `15/9-F-1 C` | Cyclic | 40.2 | 37.4 | 37.8 | 42.1 | 33.9 | 41.1 | **37.0** | 7.8 | 7.2 | **6.4** |
| `15/9-F-15 D` | Continuous | 20.9 | 48.8 | 20.5 | 25.3 | 20.5 | 19.9 | **19.5** | 5.0 | 5.0 | **4.5** |
| `15/9-F-14` | Continuous | 11.1 | 58.4 | 9.9 | 10.5 | 8.5 | 10.4 | **9.3** | 0.5 | 0.5 | **0.6** |
| **MEAN (Continuous)** | Continuous | 15.7 | 50.6 | 14.7 | 16.7 | 14.3 | 13.6 | **13.1** | 3.0 | 2.7 | **2.5** |
| **MEAN (Cyclic)** | Cyclic | 40.2 | 37.4 | 37.8 | 42.1 | 33.9 | 41.1 | **37.0** | 7.8 | 7.2 | **6.4** |
| **MEAN (All 5 wells)** | All | 20.6 | 48.0 | 19.3 | 21.8 | 18.2 | 19.1 | **17.9** | 4.0 | 3.6 | **3.3** |

![Step 5 Raw P90/P50/P10 Forecast](outputs/figures/step5_raw_forecast.png)

### Step 6A — Causal CQR + ACI (`aci_gamma=0.01`, `max_hist=60`, Symmetric)

| Well | Regime | Oil Cov Raw (%) | **Oil Cov CQR (%)** | Oil Width Raw → CQR (Sm³/d) | WC Cov Raw (%) | **WC Cov CQR (%)** | WC Width Raw → CQR (pts) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | Continuous | 76.5 | **69.3** | 335.9 → 659.0 | 40.4 | **77.6** | 5.3 → 13.2 |
| `15/9-F-12` | Continuous | 74.3 | **75.4** | 113.4 → 125.5 | 79.1 | **81.4** | 4.3 → 5.3 |
| `15/9-F-1 C` | Cyclic | 44.3 | **76.3** | 191.8 → 537.4 | 60.3 | **77.1** | 14.7 → 22.7 |
| `15/9-F-15 D` | Continuous | 64.5 | **76.8** | 67.2 → 119.0 | 44.4 | **77.8** | 5.7 → 20.4 |
| `15/9-F-14` | Continuous | 81.5 | **80.5** | 51.0 → 59.1 | 100.0 | **75.6** | 4.2 → 2.1 |
| **MEAN (All 5 wells)** | All | 68.2 | **75.7** | 151.9 → 300.0 | 64.8 | **77.9** | 6.8 → 12.7 |

*Symmetric CQR+ACI Winkler scores (`cqr_blind_comparison.csv`): Oil **`1.112`** (vs. `1.126` in `v0.4.0`), WC **`0.204`** (vs. `0.211` in `v0.4.0`).*

![Step 6 CQR+ACI Calibrated Forecast](outputs/figures/step6_cqr_calibrated.png)

### Step 6B — Active-Day 24h-Eq Cumulative Oil vs. Correlated Portfolio MC

| Well | Test Days | Actual (kSm³) | P50 Sum (kSm³) | Naive P90 → P10 (kSm³) | **MC `P90 / P50 / P10` (kSm³)** | P50 Drift | Width Red. | In Band? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | 460 | 423.5 | 450.0 | 336.9 → 640.1 | **389.3 / 448.0 / 521.2** | -0.45% | -56.5% | Yes |
| `15/9-F-12` | 435 | 147.9 | 149.6 | 127.8 → 182.4 | **137.6 / 149.5 / 164.9** | -0.07% | -49.9% | Yes |
| `15/9-F-1 C` | 131 | 35.9 | 44.2 | 23.4 → 93.8 | **30.9 / 44.3 / 64.5** | +0.09% | -52.2% | Yes |
| `15/9-F-15 D` | 293 | 53.1 | 54.8 | 41.8 → 76.7 | **47.2 / 54.6 / 64.8** | -0.28% | -49.4% | Yes |
| `15/9-F-14` | 405 | 62.5 | 65.1 | 56.0 → 80.0 | **60.3 / 65.3 / 72.1** | +0.24% | -50.7% | Yes |
| **FIELD TOTAL** | **1,724** | **722.9** | **763.6** | 586.0 → 1,073.0 | **699.5 / 764.8 / 849.1** | **+0.15%** | **-69.3%** | **Yes (5/5)** |

*Method: `gaussian_ar1_bias` (strictly pre-cutoff `cv_oof_predictions.csv`, `n_sims=2000`, `pooled gamma = 0.216`, Jensen-centered transient AR(1) + correlated well-level persistent bias factor). Rolling 30d / 90d empirical 80% coverage:* **Pre-cutoff Causal OOF (`causal_only=True`):** `70.0%` / `86.4%` (`n=30/22`); **Blind Test:** `64.1%` / `71.4%` (`n=64/56`).

![Step 6 Correlated Portfolio Cumulative MC](outputs/figures/step6_portfolio_cumulative_mc.png)

### Step 6C — 2-Stage Calendar-Day Booked Oil (All 2,226 Calendar Days, Exact Decomposition)

| Well | Cal Days | Actual (kSm³) | Naive Err (%) | **CV-Selected 2-Stage (kSm³)** | **CV-Selected Err (%)** | Shut-In Err (kSm³) | Rate Err (kSm³) | ML Hurdle Err (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | 475 | 420.7 | +10.5% | **448.4** | **+6.6%** | +1.9 | +25.7 | -6.9% |
| `15/9-F-12` | 475 | 146.7 | +12.9% | **153.5** | **+4.7%** | +5.3 | +1.5 | -18.1% |
| `15/9-F-14` | 475 | 62.2 | +17.2% | **71.0** | **+14.0%** | +6.3 | +2.5 | +2.0% |
| `15/9-F-15 D` | 475 | 57.4 | +9.9% | **63.7** | **+11.1%** | +6.0 | +0.3 | +32.3% |
| `15/9-F-1 C` | 326 | 40.4 | +19.5% | **51.9** | **+28.3%** | -0.4 | +11.8 | +25.6% |
| **FIELD TOTAL** | **2,226** | **727.4** | +12.0% | **788.4** | **+8.4%** | +19.2 | +41.8 | -3.5% *(cancellation)* |
| **MEAN \|Well Err\|** | — | — | 14.0% | — | **12.9%** | — | — | 17.0% |

*Primary = CV-selected `naive_trailing_60d` × `joint_v1_baseline` Stage-2 P50 Blend; Challenger = `hurdle_cls_cond` × Stage-2 P50 Blend. Reporting `MEAN |Well Err|` prevents cross-well sign cancellation (`12.93%` vs. `14.01%` Naive and `17.00%` ML Hurdle).*

![Step 6C Booked Calendar-Day Oil](outputs/figures/step6c_booked_calendar_oil.png)

### Step 7A — Within-Well Grouped Permutation Importance (`17.91%` Blend P50)

- **Top Oil drivers (ΔMAE % pts):** **Rate & On-Stream (`+0.91% ± 0.19%`)**, **Cyclic Shut-In/Restart (`+0.32% ± 0.06%`)**, **Surface & Choke (`+0.22% ± 0.08%`)**, **Reservoir Maturity (`+0.08% ± 0.02%`)**, **Field Water Injection (`+0.03% ± 0.03%`)**. (`Downhole Pressure (PDG)`: `-0.04%`, `Water Cut Dynamics`: `-0.14%`.)
- **Top Water Cut drivers (ΔMAE pts):** **Water Cut Dynamics (`+0.09 ± 0.02 pts`)**, **Rate & On-Stream (`+0.08 ± 0.01 pts`)**.

![Step 7A Permutation Importance](outputs/figures/step7a_permutation_importance.png)

### Step 7B — Multi-Horizon Forecast Decay (`7d` / `30d` / `90d`, Pre-Cutoff Horizon Routing)

| Horizon | Scope | Config | Feature Set | Oil Naive (%) | CRMP+Koval (%) | Q-HistGBR (%) | Q-GRU (%) | **Oil Blend (%)** | **Blend vs. Naive** | WC Naive (pts) | Koval WC (pts) | WC Q-HistGBR (pts) | **WC Blend (pts)** |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **7d** | Continuous | `joint_v1_baseline` | `v1_baseline` | 8.6 | 8.3 | 8.2 | 7.9 | **7.5** | **+12.4%** | 1.5 | 1.4 | 1.5 | **1.3** |
| **7d** | All 5 wells | `joint_v1_baseline` | `v1_baseline` | 15.1 | 16.7 | 13.8 | 14.9 | **13.4** | **+11.8%** | 3.0 | 3.0 | 2.6 | **2.4** |
| **30d** | Continuous | `joint_v1_baseline` | `v1_baseline` | 15.7 | 16.7 | 14.3 | 14.3 | **13.5** | **+14.0%** | 3.0 | 2.7 | 2.5 | **2.5** |
| **30d** | All 5 wells | `joint_v1_baseline` | `v1_baseline` | 20.6 | 21.8 | 18.2 | 20.1 | **18.5** | **+10.2%** | 4.0 | 3.6 | 3.5 | **3.3** |
| **90d** | Continuous | `joint_v3_crm_koval_resid` | `v3_crm_physics` | 29.1 | 31.5 | 34.4 | 30.4 | **27.2** | **+6.4%** | 7.8 | **6.0** | 7.4 | 10.2 |
| **90d** | All 5 wells | `joint_v3_crm_koval_resid` | `v3_crm_physics` | 31.0 | 35.6 | 37.2 | 31.2 | **28.7** | **+7.6%** | 7.9 | **6.3** | **7.1** | 9.3 |

*Training-budget note (`W2-L9`):* Step 5 (`17.91%` Oil WAPE, `3.26 pts` WC) uses **5 seeds / 60 max epochs** (`patience=12`, `lr_patience=5`); Step 7B `H=30d` (`18.47%` Oil WAPE, `3.29 pts` WC) uses **3 seeds / 45 max epochs** (`patience=10`, `lr_patience=4`) for uniform cross-horizon parity across `7d`/`30d`/`90d`.

![Step 7B Multi-Horizon Decay](outputs/figures/step7b_horizon_decay.png)

### Operational Compute Profile (Colab Pro NVIDIA L4, 22 GB VRAM)

| Model | Params | Train Time (per model) | Blind-Test Inference (1,724 rows) |
| :--- | :---: | :---: | :---: |
| `QuantileGRU` (×5 seeds) | 43,142 | 2.2 – 3.5 s | **3.4 – 3.8 ms** |
| `QuantileTCN` (×5 seeds) | 40,470 | 4.3 – 5.6 s | **7.5 – 7.7 ms** |
| `PooledQuantileHistGBR` (6 trees) | — | 5.5 s | **48.8 ms** |

*Automated verification & CI (`v0.6.0`):* **`112 passed` locally** (`python -m pytest -v`) and **`110 passed, 2 skipped` in CI mode** (`VOLVE_SKIP_REAL_DATA=1`, only the 2 real-Excel-gated tests in `tests/test_leakage.py` skipped).

---

## Cross-Field Generalization & 3D Simulator Benchmark — Norne + OPM Flow (`v0.5.1`)

To test whether the same zero-leakage analytical physics and probabilistic ML stack generalizes beyond Volve — and to benchmark it directly against a **3D black-oil reservoir simulator (OPM Flow)** — **`v0.5.1` (Stop Line 2, hardened across Sprints A–C)** evaluates the public **Norne** field dataset (`NORNE_ATW2013.DATA`) under strict observed-history parity. Full tables and audit logs live in [`outputs/phase3b_norne/PHASE3B_BENCHMARK_HANDOFF.md`](outputs/phase3b_norne/PHASE3B_BENCHMARK_HANDOFF.md).

### Cohort, Zero-Leakage & Conservation Parity
- **Blind Split:** `T_cut = 2005-09-01`, `15` blind monthly steps (`2005-09-01 .. 2006-11-01`).
- **Cohort:** `10` scored producers (`6` continuous: `B-2H`, `B-4DH`, `D-1CH`, `D-2H`, `E-1H`, `E-3CH`; `4` intermittent: `B-1H`, `B-3H`, `D-4AH`, `E-2AH`); **`4` excluded post-only/zero-pre-cutoff wells** (`B-1AH`, `B-1BH`, `D-3BH`, `K-3H`). `D-1H` is explicitly frozen `SHUT` (`max WOPR = 0.0`); `E-3CH` uses its observed `1.01325 bara` floor (Case 2 Step-1 `WBHP = 29.65 bara`).
- **Exact Ground-Truth Conservation:** **`field_cum_oil_obs_ksm3 = 3,450.44 kSm³`** (`3450.444592`) verified across **every row** of Mode 1 and Mode 2 (`tol = 0.001 kSm³`).
- **Zero-Leakage Boundary:** Analytical and ML models consume **only** observed monthly producer/injector rates (never OPM-simulated oil rates, water cuts, or WBHP). `wconhist_oracle` is WC-only and excluded from oil rankings. Case 3 Step-1 (`2005-09-14`) oracle injection matches `HIST` (`F-1H: 9392.15 vs. 9392.15`, `F-4H: 30.19 vs. 30.19`).

### Mode 1 — 15-Month Open-Loop from `T_cut` (Direct OPM Flow Parity)

| Case | Oil Cont (6w, %) | Oil Vol-Wtd (10w, %) | WC Cont (6w, pts) | WC All-10 (pts) | Field Cum Err (%) | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `wconhist_oracle` *(WC-only)* | — | — | 13.01 | 12.14 | — | 215.42 |
| `opm_blind_bhp_frozen_inj` | 45.51% | 54.79% | 13.28 | 11.92 | +12.17% | 240.25 |
| `opm_blind_lrat_frozen_inj` | 45.12% | 51.58% | 13.06 | 12.19 | -4.24% | 249.63 |
| `opm_oracle_inj_bhp` | **42.94%** | **51.06%** | 12.79 | **11.65** | **+1.07%** | 255.27 |
| `naive_frozen_tcut` | 99.10% | 105.05% | 12.14 | 18.89 | +85.46% | 0.02 |
| `arps_dca_open_loop` | 63.89% | 82.67% | 12.14 | 18.89 | +49.50% | 0.05 |
| `crmp_koval_open_loop_frozen_inj` | 64.90% | 78.99% | **10.01** | 18.28 | +13.01% | **0.35** |
| `crmp_koval_open_loop_oracle_inj` | 65.44% | 79.25% | **9.50** | 17.93 | +6.85% | 0.39 |

*Runtimes pulled verbatim from [`outputs/phase3b_norne/norne_mode1_open_loop_scoreboard.csv`](outputs/phase3b_norne/norne_mode1_open_loop_scoreboard.csv): OPM Flow reflects Sprint B 4-rank CPU High-RAM Colab (`215.42 s` history checkpoint + `24.83–39.85 s` restarts); CRMP+Koval/DCA/Naive reflect local Windows GTX 1650. All 8/8 non-fallback producers converged (`status == 0`, `koval_converged == True`) with differentiated `f_ij` weights after column-scaled SLSQP (`W3-B2`/`W4-04`).*

- **Physics vs. Operational Schedule Split:** Replacing frozen pre-cutoff injection controls with the true post-`T_cut` injection schedule cuts OPM Flow cumulative oil error from **`+12.17%` to `+1.07%`** (and CRMP+Koval from `+13.01%` to `+6.85%`), isolating schedule uncertainty from reservoir physics.
- **Speed vs. Accuracy Tradeoff:** `CRMP+Koval Frozen` runs in **`0.350 s` vs. `240.25 s`** for OPM Flow (**`~686×` faster**), beats OPM on **continuous-well WC (`10.01` vs. `13.28 pts`; oracle inj `9.50` vs. `12.79 pts`)**, while OPM Flow leads open-loop oil (`45.51%` vs. `64.90%` Cont) and all-10 WC (`11.92` vs. `18.28 pts`).

![Norne Mode 1 Open-Loop OPM vs CRMP+Koval](outputs/phase3b_norne/norne_mode1_opm_vs_crmp_field_and_wells.png)

### Mode 2 — Rolling Causal Multi-Horizon (`H=1m` & `H=3m`, Blind Test, GTX 1650)

> *Sprint C Hardening (`v0.5.1`):* Mode 2 Stage-2 oil models train strictly on active-to-active monthly transitions (`oil_actual > 1.0` & `anchor_oil > 1.0`, target clipped `[-8.5, 2.0]`, `val_start`-fit neural CRMP features); CQR+ACI scores resolved active-to-active transitions causally with `max_oil_cap = 2.5 × max_train_oil_rate` (`17,584 Sm³/d`; max observed `oil_P10_cal = 10,383 Sm³/d`); monthly Portfolio MC uses pre-cutoff calibrated OOF, excludes shut-ins from `_z`, and applies clipped-support Jensen centering (`max |drift| = 2.21%`); **all 7 models score identical `n_wc_scored_wells = 10` (`117` periods at `H=1m`, `115` at `H=3m`)**.

| Horizon | Model | Oil Cont (6w, %) | Active-Only All-10 (%) | WC Cont / All-10 (pts) | Field Cum Err (%) | CQR Oil A2A / Act (%) | CQR WC Cov (%) | MC `P90–P10` (kSm³, Drift, In?) | Runtime (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`H=1m`** | `rolling_naive` | 26.67% | 47.58% | 2.75 / 5.06 | +8.77% | — | — | — | <0.01 |
| **`H=1m`** | `rolling_dca` | **25.81%** | **45.84%** | 2.75 / 5.06 | **+3.18%** | — | — | — | <0.01 |
| **`H=1m`** | `rolling_crmp_koval` | 42.26% | 58.45% | 3.80 / 5.84 | +8.51% | — | — | — | 0.36 |
| **`H=1m`** | `Q-HistGBR` | 29.00% | 54.05% | **2.60** / 5.18 | +4.22% | 77.1% / 73.5% | 82.1% | **3,325–4,062** (`+2.2%`, Yes) | 1.38 |
| **`H=1m`** | `Q-GRU` | 30.67% | 49.40% | 2.61 / 5.06 | +4.31% | 83.5% / 79.5% | 82.9% | **3,139–4,056** (`-0.5%`, Yes) | 6.92 |
| **`H=1m`** | `Q-TCN` | 31.37% | 57.77% | 2.84 / **4.67** | +11.46% | 83.5% / 77.8% | 87.2% | **3,335–4,511** (`+1.2%`, Yes) | 10.31 |
| **`H=1m`** | **`Blend (50/25/25)`** | 29.63% | 51.74% | 2.63 / 4.93 | +6.08% | **80.7% / 76.9%** | **85.5%** | **3,286–4,086** (`+0.1%`, Yes) | 18.61 |
| **`H=3m`** | `rolling_naive` | 51.69% | 69.99% | 6.30 / **7.64** | +29.21% | — | — | — | <0.01 |
| **`H=3m`** | `rolling_dca` | 45.25% | 65.86% | 6.30 / **7.64** | +13.92% | — | — | — | <0.01 |
| **`H=3m`** | `rolling_crmp_koval` | 53.21% | 69.62% | 7.36 / 8.55 | **+1.06%** | — | — | — | 0.37 |
| **`H=3m`** | `Q-HistGBR` | **41.98%** | **52.77%** | 6.36 / 7.72 | +19.27% | 82.2% / 77.8% | 87.8% | 3,522–4,640 (`-1.8%`, No) | 1.48 |
| **`H=3m`** | `Q-GRU` | 43.00% | 54.98% | **5.56** / 9.56 | +11.19% | 84.1% / 78.6% | 73.9% | **3,065–4,914** (`0.0%`, Yes) | 4.66 |
| **`H=3m`** | `Q-TCN` | 48.67% | 59.14% | 6.15 / 10.53 | +20.67% | 81.3% / 75.2% | 81.7% | **3,439–5,252** (`+1.6%`, Yes) | 6.87 |
| **`H=3m`** | **`Blend (50/25/25)`** | 43.47% | 54.76% | 5.65 / 9.10 | +15.58% | **80.4% / 75.2%** | **80.9%** | **3,336–4,873** (`+0.3%`, Yes) | 13.01 |

- **Honest Small-Sample Boundary:** With only `94` pre-cutoff monthly steps, **Rolling DCA leads `H=1m` oil (`25.81%` vs. Blend `29.63%`)**, while **ML leads `H=3m` oil (`Q-HistGBR 41.98%`, `Blend 43.47%` Cont vs. `DCA 45.25%` / `Naive 51.69%`; active-only All-10 `52.77–54.76%` vs. `65.86–69.99%`)** and **continuous-well WC at both horizons (`2.60–2.63` vs. `2.75 pts` at `H=1m`; `Q-GRU 5.56` / `Blend 5.65` vs. `6.30 pts` at `H=3m`)**. Once `W3-H2` restores WC parity (`10/10` wells, `115/115` periods), `rolling_naive`/`rolling_dca` `H=3m` All-10 WC drops from the inflated `15.89 pts` to **`7.64 pts`** (matching `Q-HistGBR 7.72 pts`, ahead of `Blend 9.10 pts`). Calibrated intervals enclose **`3,450.44 kSm³` in `7/8` Portfolio MC runs** (`4/4` at `H=1m`, `3/4` at `H=3m`, genuine `73.1–80.7%` width reduction).
- **Pre-Cutoff 3-Fold CV (`2004-03 .. 2005-08`, CV-window regimes, `9` WC wells / `140` & `136` periods):** `H=1m` Cont Oil `DCA 21.94%`, `Naive 22.55%`, `Blend 26.82%` (`WC Cont`: `Q-HistGBR 2.31`, `Blend 2.49` vs. `Naive 2.55 pts`); `H=3m` Cont Oil `DCA 35.77%`, `CRMP+Koval 36.15%`, `Blend 38.48%` (`WC Cont`: `Q-HistGBR 5.51`, `Blend 5.84` vs. `Naive 6.47 pts`).
- **`D-1CH` Water-Cut Recovery:** OPM Flow over-predicts `D-1CH` WC (`77.04%` vs. observed `29.48%`, **`47.56 pts`** MAE; `wconhist_oracle` `41.29 pts`), whereas data-driven **`CRMP+Koval Frozen` (`4.91 pts`, `27.12%`)** and Mode 2 ML (**`4.06–4.19 pts` at `H=1m`**, **`5.64–6.60 pts` at `H=3m`**, Blend `4.14` / `5.76 pts`) recover the observed water-cut trajectory directly from history.

![Norne Mode 2 Rolling CQR+ACI and Compute Tradeoff](outputs/phase3b_norne/norne_mode2_rolling_cqr_and_runtime.png)

---

## Methodological Disclosures & Known Scientific Limitations

1. **Retired Audit Findings — `W2-H1` & `W2-M1` (CLOSED in `v0.6.0`):**
   - **`W2-H1` *(Volve `PRUNING_PRESETS` provenance)* — RETIRED:** `v0.6.0` derives feature-group pruning strictly inside pre-cutoff CV (`pre_cutoff_cv_importance.csv` / `cv_derived`). Unpruned `joint_v1_baseline` (`17.91%` Oil / `3.26 pts` WC) beat `cv_derived` `asym_decoupled_v1` on pre-cutoff CV Oil (`18.67%` vs. `19.13%`) and is now the **100% zero-snooping canonical Volve baseline** (`v0.4.0` `asym_decoupled_v1` is preserved as a historical Phase-1-informed ablation).
   - **`W2-M1` *(Portfolio MC OOF validation causality)* — RETIRED:** `validate_portfolio_mc_calibration(..., causal_only=True)` enforces strictly forward-chaining correlation fits (`target_date < window_start`) with zero future-row fallback (`30d/90d` causal OOF cov `70.0% / 86.4%`, `n=30/22`).
2. **Step 5 vs. Step 7B `H=30d` Training-Budget Footnote (`W2-L9`):** Step 5 (`17.91%` Oil / `3.26 pts` WC) trains 5 seeds for up to 60 epochs (`patience=12`), whereas Step 7B `H=30d` (`18.47%` / `3.29 pts`) trains 3 seeds for up to 45 epochs (`patience=10`) to match `7d` and `90d` budgets identically.
3. **0D Physics & Deck Observability Limits:** On Volve, `15/9-F-12` suffered permanent PDG failure post-`2010-10-11` (`J_bhp = 0.0`, `r2_liq_train = -0.062`), young wells saturate Koval `K = 25.0` under `allocated_injection` (`F-1 C`, `F-11`, `F-15 D`), and `F-1 C`/`F-11`/`F-12` sit on `tau_bounds`. On Norne, `WWIRH == 0` requires extracting achieved injection from OPM `Case 0` (`WWIT`/`WGIT`, with `C-1H` 600-bara BHP-capped on `78/281` pre-`T_cut` steps); 10-well CRMP mass-balance (`sum_j f_ij <= 1.0`) omits ~10 abandoned older producers; WAG `Bg = 0.004 rm³/Sm³` linearly approximates 3-phase black-oil gas dissolution; and `E-3CH` carries an atmospheric `1.01325 bara` `WCONHIST` artifact in `NORNE_ATW2013.DATA`.
4. **Portfolio MC & Stage-2 Scope Assumptions:** Both daily and monthly Portfolio MC use a Gaussian copula on **active-rate-only** residuals (omitting shut-in/uptime uncertainty) and estimate persistent bias `gamma` from small block counts (`max_gamma = 0.25`; `pooled gamma = 0.216` on Volve; 3-month blocks on Norne). Volve `val_oof_predictions.csv` carries mild early-stop optimism into CQR warmup, Step 6C invokes the extended shut-in fallback on `> 10d` shut-in calendar rows, and Norne Mode 2 handles young-well cold starts (`E-2AH`, `E-3CH`) without a Stage-1 monthly uptime model.

---

## Limitations & Optional Future Roadmap

- **Unpredictable operational shut-ins:** Human choke/intervention schedules dominate calendar-day booked-oil error on intermittent Volve wells (`15/9-F-15 D`: 94.9% shut-in error share; `15/9-F-1 C`: 44.4% actual uptime), explaining why simple trailing 60-day persistence beats tabular GBDT classifiers on uptime. In Norne Mode 1, open-loop models (`OPM`, `CRMP+Koval`, `Arps DCA`, `Naive`) have zero visibility into post-`T_cut` shut-ins (`B-1H` active 2/15 mo, `E-2AH` 6/15 mo, `D-4AH` 8/15 mo).
- **`H=90` neural `koval_residual` Water Cut extrapolation (Volve):** While `joint_v3_crm_koval_resid` improves blind `H=90` Oil cleanly (`28.66%` All-5 / `27.22%` Cont), neural `Q-GRU` extrapolates `koval_residual` under late-life shift (`10.66 pts` WC vs. Koval **`6.26`**, `Q-HistGBR` **`7.10`**, and Naive `7.85`). Future work can test bounded/clamped residual WC heads strictly via pre-cutoff CV.
- **Norne monthly sample size & WAG approximation:** Only `109` monthly steps (`94` pre-cutoff) exist; young wells (`E-2AH`, `E-3CH`) require fallbacks, and `tot_inj_rate = winj_rate + 0.004 * ginj_rate` approximates ~250 bar gas FVF without full EOS PVT coupling.
- **Optional Future Work (Post-Stop Line 2):** Phase 3B Track B — Volve subsurface well-log petrophysics (`.las`/`.dlis`) integration for `15/9-F-14`, `15/9-F-4`, and `15/9-F-5`.
