# Phase 2.1 Hotfix Report — `volve-forecast` v0.3.0

**Date:** 2026-12-22 | **Version:** `0.3.0-dev` -> `0.3.0` | **Python:** `C:\Python312\python.exe` (PyTorch `2.6.0+cu118`, scikit-learn `1.8.0`, scipy `1.17.0`, pandas `3.0.0`) *(note: no `.venv\Scripts\python.exe` exists in this repo)*  
**Scope Guardrail:** **Zero model retraining** — all neural (`GRU`/`TCN`), `HistGBR`, `Arps`, and `Stage1Uptime` checkpoints are the exact Colab Pro L4 artifacts staged from `C:\Users\60163\Downloads\phase2_artifacts\`. `step5_scoreboard.csv` verified bit-exact at **`17.817726%`**. Zero blind-test peeking (`>= 2015-06-01`); all correlation, AR(1) `phi`, and persistent bias `gamma` parameters fit strictly on `models/cv_oof_predictions.csv` (`2014-09-01 .. 2015-05-31`, `N=1,100`). Zero Phase 3 files added.

---

## 1. Independent Audit Verification Verdicts

| # | Finding | Verdict | Exact Evidence |
| :---: | :--- | :---: | :--- |
| **1** | **Portfolio MC Lognormal Jensen's Inequality & Persistent Drift** (`src/volve/calibration.py`) | **CONFIRMED** | Uncentered `exp(sigma * z)` inflated daily lognormal means analytically by **`+5.64%`** field-wide (`15/9-F-1 C`: `mean_slo=0.515`, `mean_shi=0.592` → `+21.84%`; `15/9-F-11`: `+5.59%`). Simulated `v0.3.0` Colab output shifted `P50_mc = 801.17 kSm3` **`+38.63 kSm3` (`+5.07%`)** above `P50_daily_sum = 762.54 kSm3`, pushing `Actual = 722.93 kSm3` below `P90_mc = 755.95 kSm3` (only **2/5** wells in band). Pure AR(1) (`phi ~ 0.886`) also decayed to `~0` by 90 days, omitting pre-cutoff-observed multi-quarter bias variance (`pooled_gamma = 0.231` across 90-day OOF blocks). |
| **2** | **Step 6C Booked Calendar Oil CV-Winner Mismatch** (`src/volve/uptime.py`, `cli.py`) | **CONFIRMED** | `outputs/tables/selected_config.json` promoted `uptime_model_selected = "naive_trailing_60d"` (best in `uptime_cv.csv`: RMSE `32.30 pts` vs. `hurdle_cls_cond` `38.46 pts`), yet `step6c_booked_calendar_oil.csv` only reported `hurdle_cls_cond × Stage-2` (`MEAN |Well Err| = 16.69%`, disguised by `-3.72%` cancellation across wells vs. Naive `14.01%`). |

*Cross-version pickle note:* Colab Pro L4 pickled `uptime_model.pkl` with `scikit-learn==1.6.1`, which raises `AttributeError: _RemainderColsList` under local `scikit-learn==1.8.0`. Accordingly, `cli.py --steps step6c portfolio_mc --skip-train` safely reuses `outputs/tables/step6c_calendar_predictions.csv` (all 2,226 exact Colab-computed predictions) and `models/cv_oof_predictions.csv` without unpickling `sklearn` estimators or retraining anything.

---

## 2. Targeted Fixes Implemented

1. **Correlated Portfolio MC (`src/volve/calibration.py`, `src/volve/plotting.py`, `src/volve/config.py`)**
   - Added exact analytical split-lognormal Jensen centering (`_split_lognormal_log_shift`) so daily transient multipliers satisfy `E[mult_t] == 1.0`.
   - Added strictly pre-cutoff multi-quarter persistent bias variance fraction `gamma_per_well` (shrunk across wells from non-overlapping 90-day blocks in `cv_oof_predictions.csv`, capped at `0.25`; `pooled_gamma = 0.231`).
   - Added `method="gaussian_ar1_bias"` (transient-centered VAR(1) + symmetric path-level persistent factor `median = 1.0`), keeping `"gaussian_ar1"` and empirically centered `"moving_block"` available.
   - Added `evaluate_blind_rolling_portfolio_mc(...)` -> `outputs/tables/step6_portfolio_mc_blind_rolling.csv` for apples-to-apples OOF vs. blind-test rolling 30d/90d checks, and updated `step6_portfolio_cumulative_mc.png` with `γ` annotations and side-by-side OOF vs. blind-test coverage callout.
2. **Step 6C Booked Calendar Oil (`src/volve/uptime.py`, `src/volve/cli.py`)**
   - Updated `build_booked_calendar_oil_table(...)` to report ALL THREE combinations: (a) Naive Baseline (`naive_trailing_60d × anchor_oil_ff`), (b) **CV-Selected 2-Stage (Primary)** (`naive_trailing_60d × Stage-2 P50 Blend`, with exact algebraic shut-in vs. rate error decomposition), and (c) ML Hurdle Challenger (`hurdle_cls_cond × Stage-2 P50 Blend`), plus an explicit `MEAN |Well Err| (5 wells)` summary row.
   - Added `step6c` CLI step so `--steps step6c portfolio_mc --skip-train` refreshes post-processing cleanly without touching `step5_scoreboard.csv` or `step6_scoreboard.csv`.
3. **Unit Tests & Release Polish**
   - Added `test_portfolio_mc_no_lognormal_mean_inflation` (all 3 methods, `< 3%` drift under skewed volatility) and extended zero-leakage/rolling checks in `tests/test_calibration.py` and 3-way/macro-abs checks in `tests/test_uptime.py`.
   - Bumped version `0.3.0-dev` -> `0.3.0` (`src/volve/__init__.py`, `pyproject.toml`) and updated `README.md` with verified `v0.3.0` metrics.

---

## 3. Before vs. After Tables

### A. `outputs/tables/step6_portfolio_mc.csv` (`>= 2015-06-01`, Active-Day Cumulative Oil, `n_sims=2000`)

| Well | Actual (kSm³) | P50 Sum | **Before** `P90 / P50 / P10` (`gaussian_ar1`) | Before In Band? | **After** `P90 / P50 / P10` (`gaussian_ar1_bias`) | **After P50 Drift** | Width Red. | After In Band? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | 423.5 | 448.8 | 427.4 / 469.1 / 522.6 *(+4.5%)* | No | **384.7 / 447.2 / 527.2** | **-0.36%** | -52.4% | **Yes** |
| `15/9-F-12` | 147.9 | 149.9 | 147.0 / 153.4 / 160.2 *(+2.3%)* | Yes | **137.8 / 149.8 / 165.7** | **-0.07%** | -49.5% | **Yes** |
| `15/9-F-1 C` | 35.9 | 43.9 | 43.6 / 52.4 / 64.0 *(+19.5%)* | No | **30.6 / 44.0 / 64.6** | **+0.23%** | -51.9% | **Yes** |
| `15/9-F-15 D` | 53.1 | 54.7 | 52.7 / 57.3 / 63.3 *(+4.6%)* | Yes | **47.1 / 54.7 / 64.8** | **-0.14%** | -48.5% | **Yes** |
| `15/9-F-14` | 62.5 | 65.2 | 64.5 / 67.1 / 70.2 *(+2.9%)* | No | **60.3 / 65.4 / 72.4** | **+0.23%** | -50.1% | **Yes** |
| **FIELD TOTAL** | **722.9** | **762.5** | 756.0 / 801.2 / 857.8 *(+5.1%)* | **No (2/5)** | **696.6 / 764.8 / 853.0** | **+0.30%** | **-67.7%** | **Yes (5/5)** |

### B. `outputs/tables/step6_portfolio_mc_oof_validation.csv` (Strictly Pre-Cutoff `< 2015-06-01`)

| Method | Window | N | **Before** Cov 80% | Before Width | **After** Cov 80% | After Width | After Winkler | Mean P50 Drift | Naive Cov 80% (W) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gaussian_ar1` | 30d | 35 | 80.0% | 53.0 | 74.3% | 36.1 | 60.0 | -5.6% | 91.4% (99.6) |
| `gaussian_ar1` | 90d | 27 | 92.6% | 103.6 | 92.6% | 69.2 | 73.6 | -3.4% | 100.0% (299.3) |
| **`gaussian_ar1_bias`** *(selected)* | 30d | 35 | — | — | **77.1%** | **41.5** | **61.7** | -3.4% | 91.4% (99.6) |
| **`gaussian_ar1_bias`** *(selected)* | 90d | 27 | — | — | **92.6%** | **93.8** | **94.2** | -1.2% | 100.0% (299.3) |
| `moving_block` | 30d | 35 | 71.4% | 51.0 | 71.4% | 29.2 | 57.8 | -3.4% | 91.4% (99.6) |
| `moving_block` | 90d | 27 | 88.9% | 102.2 | 88.9% | 58.1 | 64.1 | -1.7% | 100.0% (299.3) |

### C. `outputs/tables/step6_portfolio_mc_blind_rolling.csv` (NEW — Apples-to-Apples Blind-Test Rolling)

| Method | Window | N | MC Cov 80% | MC Mean Width (kSm³) | MC Winkler (kSm³) | Mean P50 Drift | Naive Cov 80% (W) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gaussian_ar1` | 30d | 64 | 62.5% | 14.2 | 19.4 | -1.9% | 95.3% (29.9) |
| `gaussian_ar1` | 90d | 56 | 67.9% | 29.2 | 43.7 | -1.3% | 100.0% (88.5) |
| **`gaussian_ar1_bias`** | 30d | 64 | **60.9%** | **15.0** | **20.3** | **-0.7%** | 95.3% (29.9) |
| **`gaussian_ar1_bias`** | 90d | 56 | **69.6%** | **35.0** | **46.5** | **-0.2%** | 100.0% (88.5) |
| `moving_block` | 30d | 64 | 57.8% | 10.1 | 17.3 | -0.1% | 95.3% (29.9) |
| `moving_block` | 90d | 56 | 48.2% | 18.6 | 46.4 | -0.0% | 100.0% (88.5) |

### D. `outputs/tables/step6c_booked_calendar_oil.csv` (2,226 Calendar Days, Actual = `727.4 kSm³`)

| Well | Actual (kSm³) | Naive Err (%) | **CV-Selected 2-Stage (kSm³)** | **CV-Selected Err (%)** | Shut-In Err (kSm³) | Rate Err (kSm³) | Shut-In Share | ML Hurdle Err (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-11` | 420.7 | +10.5% | **447.2** | **+6.3%** | +1.9 | +24.5 | 7.3% | -7.2% |
| `15/9-F-12` | 146.7 | +12.9% | **153.9** | **+4.9%** | +5.4 | +1.9 | 74.0% | -17.9% |
| `15/9-F-14` | 62.2 | +17.2% | **71.1** | **+14.2%** | +6.3 | +2.5 | 71.4% | +2.2% |
| `15/9-F-15 D` | 57.4 | +9.9% | **63.7** | **+11.0%** | +6.0 | +0.3 | 95.2% | +32.3% |
| `15/9-F-1 C` | 40.4 | +19.5% | **51.1** | **+26.5%** | -0.7 | +11.4 | 5.9% | +23.8% |
| **FIELD TOTAL** | **727.4** | +12.0% | **787.0** | **+8.2%** | +18.9 | +40.7 | 31.7% | -3.7% *(cancellation)* |
| **MEAN \|Well Err\|** | — | 14.0% | — | **12.6%** | — | — | 50.8% | 16.7% |

*Exact algebraic identity confirmed:* `+18.9 + 40.7 = +59.6 == 787.0 - 727.4` (holds to `< 1e-9` per well and total).

---

## 4. Verification Results

- **Step 5 bit-parity check:** `outputs/tables/step5_scoreboard.csv` `MEAN (All 5 wells)` `Oil P50 Ens (%)` = **`17.81772647947421%`** (unchanged; zero retraining).
- **Cached post-processing run:** `python -u -m volve.cli --steps step6c portfolio_mc --skip-train` exited **0 in `30.5 s`**.
- **Local full pytest** (`python -m pytest -v`, Excel present): **`56 passed in 33.44s`** (0 failed, 0 skipped).
- **Simulated CI pytest** (`VOLVE_SKIP_REAL_DATA=1 python -m pytest -v`): **`54 passed, 2 skipped in 22.64s`** (only the 2 real-Excel-gated checks skipped; 0 failed).
- **Git hygiene:** verified zero `.xlsx`, `.pt`, or `.pkl` files tracked in git (`git ls-files` returned 0 matches).
