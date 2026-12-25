# Phase 3A Build-Ready Handoff — `volve-forecast` v0.4.0-dev (Reservoir Physics Hybrid)

**Date:** 2026-12-22 | **Version:** `0.3.0` -> `0.4.0-dev` | **Local Environment:** NVIDIA GeForce GTX 1650 (4 GB VRAM), Windows Python 3.12.3, PyTorch `2.6.0+cu118`, `scikit-learn==1.8.0`, `scipy==1.17.0`, `pandas==3.0.0` *(no `.venv`)*  
**Scope Guardrail:** Zero full multi-fold multi-seed Phase 3A CV sweeps executed locally. Zero Phase 3B work started (no OPM Flow / Norne / external well-log downloads). All `v0.3.0` artifacts in `outputs/` and `models/` remain **100% untouched**.

---

## 1. New & Updated Modules, Classes, Functions & CLI Steps

### Version & Hygiene
- `pyproject.toml`, `src/volve/__init__.py`: bumped version `0.3.0` -> `0.4.0-dev`.
- `.gitignore`: added `models/phase3_cv_ckpt/` and `phase3a_artifacts.zip`.

### Workstream 3A-1 — Strictly Causal Capacitance-Resistance Model (CRMP)
- `src/volve/physics.py` (**NEW**):
  - `injector_short_tag(well)` / `get_injector_wells(inj_df)`: stable column tag/discovery helpers (`15/9-F-4` -> `F4`, `15/9-F-5` -> `F5`).
  - `build_per_injector_daily(raw_df)`: filters strictly on `FLOW_KIND == "injection"` (zero producer-row leakage), builds daily aligned injector matrix zero-filled on shut-ins and post-conversion (`15/9-F-5` after `2016-04-11`), with causal `7d`, `30d`, and `60d` rolling means.
  - `_crm_exp_filter(arr, tau)`: exact discrete Sayarpour (2009) causal exponential filter via `scipy.signal.lfilter`, run across the full pre-cutoff injection calendar so infill wells (`F-11`, `F-1 C`, `F-15 D`) enter an energized waterflood.
  - `CRMPModel`: 2-stage solver strictly on `< fit_cutoff`:
    - **Stage 1:** Multi-start bounded `scipy.optimize.least_squares` per producer (`tau_j in [5.0, 365.0]` days, `f_ij in [0.0, 1.0]`, PDG-gated `J_j in [0.0, 50.0]` forcing `J_j = 0.0` on `15/9-F-12` post-2010-10-11 PDG failure).
    - **Stage 2:** Coupled bounded `SLSQP` (with Euclidean capped-simplex safety projection) enforcing column mass-balance `sum_j f_ij <= 1.0` per injector.
    - Exports `outputs/tables/crmp_parameters.csv` (`producer`, `tau_days`, `f_F4`, `f_F5`, `sum_f_j`, `J_bhp`, `fit_cutoff`, `r2_liq_train`) and `.save()` / `.load()`.
- `src/volve/plotting.py`:
  - Added `plot_crmp_connectivity(...)` -> `outputs/figures/crmp_connectivity.png` (2-panel allocation heatmap with column sums + drainage time constant bars annotated with `J_bhp` / `PDG fallback` and `R²_liq_train`).
  - Extended `plot_step7b_horizons(...)` to plot `Oil CRMP+Koval (%)` and `WC Koval (pts)` when present.

### Workstream 3A-2 — State-Anchored Koval Fractional-Flow Physics Baseline
- `src/volve/physics.py`:
  - `KovalFractionalFlowModel`: bounded per-well Koval model (`K_val in [1.05, 25.0]`, `V_p > 0`) fit strictly `< fit_cutoff` against cumulative liquid throughput `W_liq(t)`, with exact analytical state inverse `koval_invert_td(wc, K_val)`. Exports `outputs/tables/koval_parameters.csv`.
  - `compute_crmp_features(...)`: strictly causal per-well daily series (`crm_eff_inj`, `crm_vrr_30d`, `crm_q_liq_pred`, `koval_wc_at_t`, `koval_wc_pred`, `koval_wc_delta`, `koval_wc_resid`, `crm_q_oil_pred`, `crm_log_oil_ratio`).
  - `predict_crmp_koval_baseline(...)`: row-level standalone **CRMP + Koval Physics Baseline** (`q_oil_phys = crm_q_liq_pred * (1 - koval_wc_pred)`) holding `win_end_date` 30d injection and BHP constant over `[lag_date, target_date]`.

### Workstream 3A-3 — `v3_crm_physics`, Asymmetric Decoupled Config, Soft WC Reg & Phase 3A CV
- `src/volve/config.py`:
  - Extended `FeatureConfig.feature_set` to support `"v3_crm_physics"` (`"v1_baseline"` and `"v2_physics"` remain 100% reproducible).
  - Extended `ModelConfig` with backward-compatible optional per-target fields (`oil_pruning_preset`, `wc_pruning_preset`, `oil_monotonic_quantiles`, `wc_monotonic_quantiles`, `wc_physics_reg_weight`, `wc_physics_drop_tol`) and `resolved_*()` helpers.
  - Registered `"Reservoir Physics (CRMP+Koval)"` feature group for Step 7A permutation importance.
- `src/volve/features.py`:
  - Added `V3_CRM_SEQ_NAMES` (4 channels), `V3_CRM_STATIC_NAMES` (5 channels), and `V3_CRM_TAB_COLS` (5 channels).
  - Extended `build_target_feature_slices(...)` with independent `oil_pruning_preset` / `wc_pruning_preset`.
  - Extended `build_horizon_dataset(...)` and `build_calendar_stage2_dataset(...)` for `feature_set="v3_crm_physics"` with strict guardrail raising `ValueError` if neither pre-fitted models nor `physics_fit_cutoff` are supplied.
- `src/volve/models.py`:
  - Extended `train_torch_model(...)` with optional soft WC-drop physics penalty (`wc_physics_reg_weight`, `wc_physics_drop_tol`, `target_kind`; default `0.0` leaves `v0.3.0` bit-identical).
- `src/volve/evaluation.py` & `src/volve/cli.py`:
  - New CLI `--steps`: `physics`, `phase3_cv`, `phase3_train` (all `v0.2.0` / `v0.3.0` steps preserved).
  - Added `run_phase3_cv(...)`: strictly re-fits CRMP + Koval `< fold_val_start` inside EACH CV fold, evaluates standalone `CRMP+Koval` + 5 ML variants (`joint_v1_baseline`, `joint_v3_crm_physics`, `asym_decoupled_v1`, `asym_decoupled_v3_crm`, `asym_decoupled_v3_crm_physreg`) with atomic `--resume` checkpoints under `models/phase3_cv_ckpt/`, runs a dedicated **`H=90` pre-cutoff CV check** (`outputs/tables/phase3_cv_h90.csv`), and promotes a candidate to `selected_config.json` only if it improves Oil WAPE or composite `Oil + 2*WC` without degrading Winkler score.
  - Dual-cutoff training hygiene: `v3_crm_physics` feature extraction fits CRMP+Koval strictly `< val_start` (`2015-03-01`), while standalone Step 5 / Step 7B physics baselines and exported diagnostic CSV/PNG fit strictly `< test_cutoff` (`2015-06-01`).
  - Integrated standalone `Oil CRMP+Koval (%)` and `WC Koval (pts)` into Step 5 (`step5_scoreboard.csv`, `step5_predictions.csv`) and Step 7B (`step7b_horizons.csv`, `step7b_horizon_decay.png`).
  - Added `generate_phase3a_handoff_report(...)` for automatic `PHASE3A_HANDOFF.md` generation on Colab.
  - Recorded `sklearn_version`, per-target pruning/monotonicity, and `wc_physics_reg_weight` in `models/manifest.json`.

### Workstream 3A-4 — Colab Pro L4 Packaging, `scikit-learn` Pin & Synthetic CI Tests
- `notebooks/colab_phase2_runner.ipynb`: pinned `scikit-learn==1.8.0` to match local Windows pickles (CSV-cached fallbacks retained).
- `notebooks/colab_phase3a_runner.ipynb` (**NEW**): 21-cell nbformat 4.5 notebook (10 code -> markdown analysis pairs + intro/conclusion) with `scikit-learn==1.8.0` pin, Drive SSD staging, pre-flight `pytest`, `--steps physics`, `phase3_cv --resume --sync-dir`, `phase3_train --resume --sync-dir`, `eval calibrate portfolio_mc --skip-train`, `step7a step7b --skip-train --resume --sync-dir`, `PHASE3A_HANDOFF.md` + atomic `phase3a_artifacts.zip` export, and optional `AUTO_DISCONNECT`.
- `tests/test_physics.py` (**NEW**): 7 comprehensive CI-safe synthetic tests covering per-injector isolation/smoothing, synthetic 2-injector / 3-producer CRMP recovery, coupled column mass balance & PDG failure fallback, Koval bounds/monotonicity/recovery, strict bit-for-bit future-perturbation zero-leakage invariance, asymmetric decoupled Oil/WC slices + forward parity + `wc_physics_reg_weight`, and CSV/PNG diagnostics export.

---

## 2. Verification Summary (Local GTX 1650 & Simulated CI)

### Pytest Suites (100% Pass)
| Mode | Command | Result |
| :--- | :--- | :--- |
| **Local Full (Excel present)** | `python -m pytest -v` | **`63 passed in 39.82s`** (0 failed, 0 skipped) |
| **Simulated CI (No Excel)** | `$env:VOLVE_SKIP_REAL_DATA="1"; python -m pytest -v; Remove-Item Env:VOLVE_SKIP_REAL_DATA` | **`61 passed, 2 skipped in 32.76s`** (only the 2 real-Excel checks in `test_leakage.py` skipped; all 7 `test_physics.py` tests passed) |

### Isolated Local `--smoke` End-to-End Check (Cleaned Up After Verification)
- Command: `python -u -m volve.cli --steps physics phase3_cv phase3_train eval calibrate portfolio_mc step7a step7b --smoke --resume`
- **Exit code 0 in `142.4s` pipeline time** (100% isolated under `outputs_smoke/` and `models_smoke/`, removed afterward).
- Verified generation of all 22 CSV/JSON tables, all 6 PNG figures (including `crmp_connectivity.png`), `crmp_koval_baseline.pkl`, `phase3_cv_ckpt/*.pkl`, `step7b_ckpt_H*.csv`, and `manifest.json`.
- **Notebook validation:** both `notebooks/colab_phase2_runner.ipynb` (19 cells, 9 code→md pairs) and `notebooks/colab_phase3a_runner.ipynb` (21 cells, 10 code→md pairs) verified valid nbformat 4.5 JSON with `scikit-learn==1.8.0` pinned.

---

## 3. Pre-Cutoff Volve Physics Sanity Preview (`< 2015-06-01`, Zero Blind-Test Access)

### CRMP Connectivity (`outputs/tables/crmp_parameters.csv`)
| Producer | `tau_days` | `f_F4` | `f_F5` | `sum_f_j` | `J_bhp` | `fit_cutoff` | `r2_liq_train` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-1 C` | 5.0 | 0.000 | 0.140 | 0.140 | 23.05 | `2015-06-01` | +0.016 |
| `15/9-F-11` | 365.0 | 0.006 | 0.106 | 0.112 | 22.88 | `2015-06-01` | +0.223 |
| `15/9-F-12` | 365.0 | 0.784 | 0.093 | 0.877 | **0.00** *(PDG fallback)* | `2015-06-01` | -0.079 |
| `15/9-F-14` | 256.1 | 0.210 | 0.622 | 0.832 | 21.54 | `2015-06-01` | +0.362 |
| `15/9-F-15 D` | 50.1 | 0.000 | 0.039 | 0.039 | 0.45 | `2015-06-01` | +0.671 |
| **Column Sum** | — | **1.000** | **1.000** | — | — | — | — |

### Koval Fractional Flow (`outputs/tables/koval_parameters.csv`)
| Producer | `K_val` | `V_p_mm3` | `W_max_mm3` | `wc_mae_train_pts` | `fit_cutoff` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `15/9-F-1 C` | 11.95 | 0.445 | 0.222 | 5.71 | `2015-06-01` |
| `15/9-F-11` | 25.00 | 7.759 | 0.906 | 6.02 | `2015-06-01` |
| `15/9-F-12` | 2.64 | 4.761 | 10.754 | 8.98 | `2015-06-01` |
| `15/9-F-14` | 4.15 | 4.294 | 9.763 | 3.67 | `2015-06-01` |
| `15/9-F-15 D` | 25.00 | 1.829 | 0.093 | 1.27 | `2015-06-01` |

**Early Signal from Smoke Check (Not Final — Full 3-Fold 3-Seed CV Runs on Colab L4):**
- **Standalone Physics (`H=30d`, `>= 2015-06-01`):** Beats Naive on Water Cut across **all 5 wells** (`3.51 pts` vs. `3.97 pts`, `-11.5%`) and on `15/9-F-11` Oil (`9.22%` vs. `14.63%`).
- **Pre-Cutoff `H=90d` Fold 3 Check (1-fold, 3-epoch smoke):** `joint_v3_crm_physics_h90` beat `joint_v1_baseline_h90` on Oil (**`31.93%`** vs. `33.74%`, Naive `38.54%`), Water Cut (**`6.68 pts`** vs. `11.83 pts`, Naive `11.11 pts`), Oil Winkler (**`2.822`** vs. `2.865`), and WC Winkler (**`0.492`** vs. `0.668`).

---

## 4. Estimated Colab Pro L4 Runtime & Launch Guide

**Estimated L4 runtime:** **~15–22 minutes total**
- `physics` (pre-cutoff CRMP + Koval + plot): `~10–15 s`
- `phase3_cv` (3 folds × 3 seeds × 5 `H=30` variants + 2 `H=90` checks + per-fold CRMP/Koval refit + uptime CV): `~9–13 min`
- `phase3_train` (5-seed production ensemble + GBR + DCA cache + physics + uptime): `~2–3 min`
- `eval calibrate portfolio_mc --skip-train`: `~1 min`
- `step7a step7b --skip-train` (7d / 30d / 90d + standalone CRMP+Koval): `~3–5 min`

### 3-Step Launch Guide
1. **Stage repo & data on Google Drive (`MyDrive/volve_forecast/`):**
   - Keep `Volve production data.xlsx` in `/content/drive/MyDrive/volve_forecast/`.
   - Push this repo to GitHub (and set `REPO_URL` in Cell 2) **or** upload updated `volve_repo.zip` (excluding `data/raw/*.xlsx`, `models/`, `outputs/`).
2. **Run `notebooks/colab_phase3a_runner.ipynb` on an L4 GPU runtime:**
   - Select **Runtime → Change runtime type → L4 GPU**, optionally set `AUTO_DISCONNECT = True` in the final cell, and click **Runtime → Run all**.
   - Atomic checkpoints mirror to `MyDrive/volve_forecast/phase3a_checkpoints/` so any interrupted session resumes automatically via `--resume`.
3. **Retrieve & inspect `phase3a_artifacts.zip`:**
   - Download `MyDrive/volve_forecast/phase3a_artifacts.zip`, extract into the local repo, review `PHASE3A_HANDOFF.md` vs. `v0.3.0`, and run `python -m pytest -v` locally before considering Phase 3B.
