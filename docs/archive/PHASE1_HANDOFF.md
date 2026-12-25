# Phase 1 Handoff Report — `volve-forecast` v0.2.0 Hardening & CI Readiness

**Date:** 2026-12-22 | **Version:** `0.1.0` -> `0.2.0` | **Hardware:** NVIDIA GeForce GTX 1650 (4 GB VRAM), Windows Python 3.12.3, PyTorch 2.6.0+cu118  
**Scope Guardrail:** No cached `models/` checkpoints were retrained; `data/raw/Volve production data.xlsx` was kept untouched; zero Phase 2 work was started; all calibration/baseline selections were locked strictly on pre-cutoff data (`< 2015-06-01`).

---

## Section 1 — Independent Audit Verification Matrix (Claims 1–6)

| # | Audit Claim | Verdict | Exact Evidence (`file:line` & Verified Metrics) | Phase 1 Action |
| :---: | :--- | :---: | :--- | :--- |
| 1 | Symmetric log-space CQR blowup on `15/9-F-11` | **TRUE** | `src/volve/calibration.py:45-55` (`_compute_cqr_scores` line 49: `so = np.maximum(log_lo_o - log_y_o, log_y_o - log_hi_o)`) & `calibration.py:192-199` (applies `q_o_eff` symmetrically to `llo - q_o_eff` and `lhi + q_o_eff`). `outputs/tables/step6_scoreboard.csv:2`: `15/9-F-11` widens `318.43 -> 703.83 Sm3/d` (`+121.0%`) while coverage drops `73.26% -> 72.83%` (`-0.43 pts`). `step6_predictions.csv`: `oil_P10_cal` spikes to `3,888.29 Sm3/d` on `2015-06-01` (vs. actual `1,682.83`, raw P10 `2,093.94`) due to March 2015 ramp-up warmup (`s_hi` up to `+0.739`, `q80(s_sym)=+0.519`) and April–May 2016 one-sided downside misses (`100.0%` / `74.2%` lower, `0.0%` upper) inflating June 2016 `P10_cal` to `1,427.2 Sm3/d`. | Implemented `asymmetric: bool = True` two-sided CQR+ACI + unit tests + pre-cutoff Fold 3 OOF promotion gate. Kept `asymmetric=False` in production (see Section 2). |
| 2 | Static peak-anchored Arps strawman baseline | **TRUE** | `src/volve/models.py:502-537` (`PeakAnchoredArpsBaseline`): fits one curve `(t0, qi, D)` from the historical 30-day rolling peak (`lines 517-528`) strictly `< cutoff_date`; `predict()` (`lines 531-537`) extrapolates open-loop without re-anchoring to `win_end_date` (`t - H`). `outputs/tables/step5_scoreboard.csv:9`: `47.99%` All-5 (`50.63%` Continuous) vs. anchored Naive (`20.56%`) and Blend (`18.09%`). Pre-cutoff CV: Static Arps `42.27%` vs. Naive `19.31%` vs. Rolling Causal DCA `19.18%`. | Added `RollingCausalDCABaseline` (365 active-day bounded hyperbolic, anchored at `win_end_date`), kept `PeakAnchoredArpsBaseline` for continuity, added `Oil Rolling DCA (%)` to Step 5. |
| 3 | TCN deterministic eval latency bug | **TRUE** | `src/volve/models.py:215-216, 348-350` (`train_torch_model`) disables `cudnn.deterministic` during `Conv1d` training and restores `True` in `finally:`. `predict_torch_model` (`models.py:367-387`) left `cudnn.deterministic = True` ON during `Conv1d` inference. `outputs/tables/operational_metrics.csv:7-11`: `QuantileTCN` took `7,611.6–7,835.0 ms` per seed vs. `11.3–15.5 ms` for `QuantileGRU`. | Updated `predict_torch_model` to temporarily disable `cudnn.deterministic` for `Conv1d` on CUDA and restore the prior value in `finally:`. Verified `max_abs_diff = 3.58e-7` across all 5 cached seeds. |
| 4 | CI blind spot in `tests/test_leakage.py` | **TRUE** | `tests/test_leakage.py:17-24`: `volve_data` called `pytest.skip(...)` when `RAW_EXCEL` was missing; all 13 parametrized tests (`lines 27-159`) depended on it, `.gitignore:21` ignores `data/raw/*.xlsx`, and no `.github/workflows/ci.yml` existed. | Added deterministic 4-well synthetic fixture (`SYN-F-11`, `SYN-F-12` PDG failure, `SYN-F-1 C` cyclic, `15/9-F-5` injector->producer), kept real-data checks gated on `RAW_EXCEL` / `VOLVE_SKIP_REAL_DATA`, added `.github/workflows/ci.yml`. |
| 5 | Step 7A scope & negative permutation deltas | **TRUE** *(filename: `step7a_importance.csv`, not `step7a_permutation_importance.csv`)* | `src/volve/cli.py:562-573` & `evaluation.py:775-846` evaluated only `artifacts["gru_models"]` (`Baseline Oil Err = 19.309%`, not Blend `18.092%`). `outputs/tables/step7a_importance.csv` (now saved as `step7a_importance_gru.csv`) showed negative deltas: Oil PDG `-0.197%`, Oil WC `-0.291%`; WC Surface/Choke `-0.048 pts`, WC Cyclic `-0.027 pts`, WC PDG `-0.007 pts`, WC Field WI `-0.006 pts`. | Added `run_blend_permutation_importance` evaluating the full `50/25/25` blend (`step7a_importance.csv`, `step7a_permutation_importance.png`) alongside companion `step7a_importance_gru.csv`. No features dropped. |
| 6 | Reporting & metric precision gaps | **PARTIALLY TRUE** *(4/4 gaps confirmed; exact doc location clarified)* | Formula: `evaluation.py:66-79, 124-154, 162-179, 806-811, 991-1002` uses **unweighted macro well-mean of per-well WAPE** for Oil (%) and **unweighted macro well-mean MAE** for WC (pts), previously undocumented in `README.md`. `cv_experiments.csv:2-23`: `oil_cyclic_pct` is all-null because `15/9-F-1 C` pre-fold `shut_in_30d_lag` was `0.000`, `0.092`, `0.136` (< `0.15` threshold) before Folds 1–3, reaching `0.207` only by `2015-06-01`. `cv_experiments.csv:15-22`: `Exp4_CQR_ACI` had identical rows for `min_hist=15,20,25` when `warm=True` (all wells already had `>= 78` Fold 1+2 rows). `evaluation_package/00_PROJECT_EVALUATION_REPORT.md:24` inaccurately wrote `*(first model to beat Naive)*` despite Q-HistGBR (`33.87%`) & Arps (`37.42%`) beating Naive (`40.17%`); `README.md:15` wrote `*(beats Naive by 2.9 pts)*`. Step 7B (`evaluation.py:895,941`, `config.py:64`) uses 3 seeds (`42–44`, 45 ep) vs. Step 5's 5 seeds (`42–46`, 60 ep). | Added explicit metric formulas + active-day vs. calendar-day note + `15/9-F-1 C` phrasing + Step 7B seed footnote to `README.md`; cleaned `cv_experiments.csv` (deduped inert `warm=True` `min_hist` rows, added `cv_note` column, updated `run_pre_cutoff_cv`). |

---

## Section 2 — Before vs. After Metrics

### A. TCN Inference Latency & Numerical Parity (5 Cached Seeds, 1,724 Blind-Test Rows, GTX 1650)

| Metric | Before (v0.1.0) | After (v0.2.0) | Parity / Notes |
| :--- | :---: | :---: | :--- |
| `QuantileTCN` seed 42–46 (`operational_metrics.csv`) | `7,611.6 – 7,835.0 ms` | **`12.5 – 26.1 ms`** | **~300–600× faster** (`cudnn.deterministic` restored in `finally:`) |
| Standalone 5-seed parity test (`det` vs. `fixed`) | `8,227.4 – 9,792.2 ms` | **`12.76 – 21.36 ms`** | Overall `max_abs_diff = 3.58e-7` (`allclose(1e-5) == True`) |
| `QuantileGRU` seed 42–46 | `11.3 – 15.5 ms` | `11.9 – 18.2 ms` | Unchanged |
| `PooledQuantileHistGBR` (6 trees) | `76.7 ms` | `75.7 ms` | Unchanged |
| `--skip-train` wall time (`eval calibrate step7a`) | `61.0 s` | `78.4 s` pipeline (`82.88 s` wall) | Includes **new** full 3-way Blend Step 7A + GRU companion + post-hoc CQR cmp + Rolling DCA loop (`eval calibrate` alone: `68.8 s` / `73.23 s` wall) |

### B. Raw P50 Parity & Static Arps vs. Rolling Causal DCA (`>= 2015-06-01`, 1,724 Well-Days)

| Metric | Static Arps | **Rolling Causal DCA** | Naive | Final 3-Way Blend (v0.1.0 -> v0.2.0) |
| :--- | :---: | :---: | :---: | :---: |
| **Pre-Cutoff CV (`2014-09..2015-06`, N=1,100)** | 42.27% | **19.18%** *(hyp, 365d, `win_end`)* | 19.31% | 18.55% *(Exp 3 CV)* |
| **Blind Test — Oil All 5 (%)** | 47.99% | **19.35%** | 20.56% | **18.09% -> 18.09%** *(exact parity)* |
| **Blind Test — Oil Continuous (%)** | 50.63% | **14.74%** | 15.66% | **13.29% -> 13.29%** *(exact parity)* |
| **Blind Test — `15/9-F-1 C` (%)** | 37.42% | **37.79%** | 40.17% | **37.29% -> 37.29%** *(exact parity)* |
| **Blind Test — WC All 5 (pts)** | — | — | 3.97 | **3.25 -> 3.25** *(exact parity)* |
| **Field Active-Day Cum Oil Error (%)** | — | — | +10.12% | **+5.57% -> +5.57%** *(763.2 kSm3)* |

*Rolling DCA per-well blind-test Oil WAPE:* `F-11 = 14.2%`, `F-12 = 14.3%`, `F-1 C = 37.8%`, `F-15 D = 20.5%`, `F-14 = 9.9%`.

### C. Symmetric vs. Asymmetric Two-Sided Causal CQR + ACI

| Split | Mode | Oil Cov (%) | Oil Width (Sm3/d) | Oil Winkler (log) | F-11 Cov (%) | F-11 Width (Sm3/d) | F-11 Max P10 (Sm3/d) | WC Cov (%) | WC Width (pts) | WC Winkler |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fold 3 OOF (3-seed, warm=F1+2)** *(gate)* | **Symmetric** | **78.1** | **805.1** | **1.230** | 100.0 | **3,140.2** | **6,452.4** | **74.7** | **19.0** | **0.269** |
| **Fold 3 OOF (3-seed, warm=F1+2)** *(gate)* | Asymmetric | 78.9 | 1,142.1 | 1.526 | 100.0 | 3,255.9 | 7,228.2 | 73.9 | 19.5 | 0.299 |
| Fold 3 OOF (3-seed, cold) | Symmetric | 68.9 | 575.6 | 1.439 | 57.6 | 2,016.7 | 5,630.6 | 73.4 | 12.9 | 0.233 |
| Fold 3 OOF (3-seed, cold) | Asymmetric | 67.6 | 470.8 | 1.447 | 57.6 | 1,516.5 | 5,230.5 | 67.3 | 10.3 | 0.236 |
| Fold 3 OOF (5-seed, cold) | Symmetric | 70.5 | 591.4 | 1.354 | 54.3 | 2,102.1 | 5,999.3 | 70.6 | 11.6 | 0.223 |
| Fold 3 OOF (5-seed, cold) | Asymmetric | 71.1 | 480.2 | 1.329 | 54.3 | 1,580.9 | 5,547.9 | 70.4 | 9.9 | 0.223 |
| *Blind Test (>= 2015-06-01, post-hoc)* | **Symmetric** *(active)* | **76.0** | 315.1 | 1.141 | **72.8** | 703.8 | **3,888.3** | **81.4** | 12.0 | **0.189** |
| *Blind Test (>= 2015-06-01, post-hoc)* | Asymmetric | 72.0 | **260.3** | **1.074** | 67.0 | **596.4** | 4,277.4 | 79.7 | **11.1** | 0.191 |

**Gate Decision:** `asymmetric=False` retained in `outputs/tables/selected_config.json` because two-sided `alpha/2` Bonferroni splitting widened Fold 3 OOF oil bands (`805.1 -> 1,142.1 Sm3/d`) and degraded Winkler (`1.230 -> 1.526`) and WC coverage (`74.7% -> 73.9%`). Blind-test diagnostic confirms the same tail trade-off (`Oil Cov 76.0% -> 72.0%`, `F-11 Max P10 3,888.3 -> 4,277.4 Sm3/d`) despite narrower mean width.

### D. Step 7A Within-Well Grouped Permutation Importance — Final Blend vs. 5-Seed GRU Only

| Feature Group | Blend ΔOil (%) | Blend ΔWC (pts) | GRU ΔOil (%) | GRU ΔWC (pts) |
| :--- | :---: | :---: | :---: | :---: |
| **Rate & On-Stream** | **`+0.75 ± 0.17`** | `+0.03 ± 0.01` | `+0.34 ± 0.15` | `+0.04 ± 0.01` |
| **Cyclic Shut-In/Restart** | **`+0.65 ± 0.06`** | `-0.01 ± 0.01` | **`+1.05 ± 0.12`** | `-0.03 ± 0.02` |
| **Surface & Choke** | **`+0.37 ± 0.09`** | `-0.04 ± 0.01` | **`+0.50 ± 0.15`** | `-0.05 ± 0.01` |
| Reservoir Maturity | `+0.09 ± 0.02` | `+0.01 ± 0.00` | `+0.06 ± 0.00` | `+0.03 ± 0.00` |
| Field Water Injection | `+0.01 ± 0.03` | `-0.01 ± 0.00` | `+0.07 ± 0.01` | `-0.01 ± 0.00` |
| Downhole Pressure (PDG) | `-0.07 ± 0.03` | `-0.01 ± 0.00` | `-0.20 ± 0.05` | `-0.01 ± 0.00` |
| Water Cut Dynamics | `-0.25 ± 0.05` | **`+0.09 ± 0.02`** | `-0.29 ± 0.08` | **`+0.12 ± 0.03`** |

*Baseline errors:* Final 3-Way Blend = `18.09%` Oil / `3.25 pts` WC; 5-Seed GRU Only = `19.31%` Oil / `3.24 pts` WC. Negative deltas persist (smaller magnitude in Blend), supporting decoupled Oil/WC neural heads in Phase 2.

---

## Section 3 — Pytest Verification & Modified/Added Files

- **Local full run** (`python -m pytest -v`, Excel present): **`32 passed in 22.05s`** (0 failed, 0 skipped).
- **Simulated CI run** (`VOLVE_SKIP_REAL_DATA=1 python -m pytest -v`): **`30 passed, 2 skipped in 17.55s`** — all **13 synthetic leakage tests**, all **9 calibration tests**, and all **8 model/feature tests** passed; only the 2 real-Excel-gated checks (`test_real_data_future_perturbation_invariance`, `test_exact_baseline_blind_test_count`) skipped.

**Modified files:**
- `src/volve/__init__.py`, `pyproject.toml` (version bump `0.1.0 -> 0.2.0`)
- `src/volve/config.py` (`CalibrationConfig.asymmetric`, `_GROUP_MAP_TAB`, `get_feature_groups(..., tab_names=...)`)
- `src/volve/models.py` (TCN `cudnn.deterministic` inference fix + `RollingCausalDCABaseline`)
- `src/volve/calibration.py` (`asymmetric` two-sided CQR+ACI + `_compute_asymmetric_cqr_scores`)
- `src/volve/evaluation.py` (`summarize_cqr_dataframe`, `compare_cqr_modes`, `run_pre_cutoff_cqr_and_dca_checks`, `run_blend_permutation_importance`, CV dedup/notes fixes)
- `src/volve/plotting.py` (dynamic `model_label` in `plot_step7a_importance`)
- `src/volve/cli.py` (`cqr_oof` step, Rolling DCA in Step 5, `operational_metrics.csv` timing refresh, `cqr_blind_comparison.csv`, Blend + GRU Step 7A)
- `tests/test_leakage.py`, `tests/test_calibration.py`, `tests/test_models_and_features.py`
- `.gitignore` (added `models/*.csv`), `README.md`
- Regenerated outputs: `outputs/tables/{step5_predictions,step5_scoreboard,step6_predictions,step6_scoreboard,step6_cumulative,bootstrap_cis,operational_metrics,cv_experiments,step7a_importance,selected_config}.{csv,json}` and `outputs/figures/{step5_raw_forecast,step6_cqr_calibrated,step7a_permutation_importance}.png`

**Added files:**
- `.github/workflows/ci.yml`
- `outputs/tables/rolling_dca_cv.csv`
- `outputs/tables/cqr_oof_comparison.csv`
- `outputs/tables/cqr_blind_comparison.csv`
- `outputs/tables/step7a_importance_gru.csv`
- `PHASE1_HANDOFF.md`

---

## Section 4 — Git Readiness Check

- **Git CLI:** `git version 2.56.1.windows.2`
- **Repository initialized (`.git` exists):** `False` (ready for `git init` when desired)
- **`.gitignore` artifact audit:** **16 / 16** sensitive/binary/runtime files covered (**0 uncovered**):
  - `data/raw/Volve production data.xlsx`
  - `models/arps_baseline.pkl`, `models/gbr_h30.pkl`, `models/scalers_h30.pkl`
  - `models/gru_h30_seed42..46.pt`, `models/tcn_h30_seed42..46.pt`
  - `models/val_oof_predictions.csv`, `models/manifest.json`
