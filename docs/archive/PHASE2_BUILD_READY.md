# Phase 2 Build-Ready Handoff — `volve-forecast` v0.3.0-dev

**Date:** 2026-12-22 | **Version:** `0.2.0` -> `0.3.0-dev` | **Local Hardware:** NVIDIA GeForce GTX 1650 (4 GB VRAM), Windows Python 3.12.3, PyTorch 2.6.0+cu118  
**Scope Guardrail:** Zero full multi-fold multi-seed Phase 2 sweeps executed locally. All `v0.2.0` artifacts in `outputs/` and `models/` (including `outputs/tables/selected_config.json`) remain **completely untouched**. Zero Phase 3 (CRM / OPM Flow) code added.

---

## 1. New & Updated Modules, Classes, Functions & CLI Flags

### Version & Hygiene
- `src/volve/__init__.py`, `pyproject.toml`: bumped to `0.3.0-dev`.
- `.gitignore`: added `outputs_smoke/`, `models_smoke/`, `models/phase2_cv_ckpt/`, `models/step7b_ckpt_*.csv`, `phase2_artifacts.zip`.

### Workstream 2A — Decoupled Oil vs. Water Cut + Target-Specific Pruning
- `src/volve/config.py`:
  - Extended `ModelConfig`: `decoupled_targets: bool = False`, `pruning_preset: str = "none"`, `monotonic_quantiles: bool = False`.
  - Extended `CalibrationConfig`: `mc_n_sims: int = 2000`, `mc_seed: int = 42`, `mc_method: str = "gaussian_ar1"`, `mc_block_days: int = 14`.
  - Added `PRUNING_PRESETS` (`"none"`, `"prune_light"`, `"prune_moderate"`, `"prune_aggressive"`) grounded in Phase 1 Step 7A blend permutation importance.
- `src/volve/features.py`:
  - Added `TargetFeatureSlice`, `build_target_feature_slices(...)` (always preserving leading well one-hot columns & `well_id`), and `slice_features_for_target(...)`.
  - Added `build_calendar_stage2_dataset(...)` for strictly causal uniform Stage-2 inference on ALL calendar days (bit-for-bit parity with `build_horizon_dataset` on active days with `lag_gap <= H + 10`; forward-filled anchor fallback when `t - H` falls inside an extended `> 10d` shut-in).
- `src/volve/models.py`:
  - Added `_apply_monotonic_quantiles(...)` implementing `(p50 - softplus(d_lo), p50, p50 + softplus(d_hi))` for strict forward-pass non-crossing.
  - Added `SingleTargetQuantileGRU` and `SingleTargetQuantileTCN` (outputting `(B, n_q)`, optional `monotonic_quantiles: bool = False`), registered in `MODEL_REGISTRY`. Existing `MultiWellGRU`, `QuantileMultiWellGRU`, `QuantileMultiWellTCN` remain unchanged.
  - Extended `train_torch_model(...)` to train both `(N,)` single-target and `(N, 2)` joint-target tensors.
  - Extended `PooledQuantileHistGBR.fit(...)` with optional `oil_feature_cols` / `wc_feature_cols` (backward-compatible with `v0.2.0` pickles).

### Workstream 2B — 2-Stage Calendar-Day Production Hurdle Model
- `src/volve/uptime.py` (**NEW**):
  - `UPTIME_FEATURE_COLS`, `CalendarUptimeDataset`, `build_calendar_uptime_dataset(...)` covering ALL calendar days (including shut-ins where `ON_STREAM_HRS < 6` or `BORE_OIL_VOL == 0`), asserting `win_end_date == target_date - horizon_days` and excluding `15/9-F-5` from producers while retaining it in field WI.
  - `Stage1UptimePredictor` supporting `"naive_trailing_30d"`, `"naive_trailing_60d"`, `"hurdle_cls_cond"` (`HistGradientBoostingClassifier` × conditional active uptime), and `"direct_hgb_reg"` (bounded `HistGradientBoostingRegressor`), with atomic `.save()` / `.load()`.
  - `run_uptime_pre_cutoff_cv(...)` evaluating all 4 variants on expanding pre-cutoff CV (`< 2015-06-01`) -> `outputs/tables/uptime_cv.csv`.
  - `build_booked_calendar_oil_table(...)` producing `outputs/tables/step6c_booked_calendar_oil.csv` with the exact algebraic decomposition:
    `(u_hat * r_hat - u * r) == (u_hat - u) * r_hat + u * (r_hat - r)`.
  - Existing active-day `outputs/tables/step6_cumulative.csv` remains intact for direct `v0.2.0` vs. `v0.3.0` comparison.

### Workstream 2C — Correlated Portfolio Cumulative P90 / P50 / P10
- `src/volve/calibration.py`:
  - Added `ResidualCorrelationModel`, `fit_residual_correlation_model(...)` (shrunk per-well AR(1) `phi` + shrunk PSD-projected cross-well residual correlation matrix strictly `< cutoff_date`).
  - Added `simulate_correlated_cumulative_oil(..., n_sims=2000, seed=42, method="gaussian_ar1"|"moving_block")` -> `outputs/tables/step6_portfolio_mc.csv`.
  - Added `validate_portfolio_mc_calibration(...)` evaluating empirical 80% coverage on pre-cutoff OOF rolling 30d & 90d cumulative windows (leave-window-out) -> `outputs/tables/step6_portfolio_mc_oof_validation.csv`.
- `src/volve/plotting.py`:
  - Added `plot_step6_portfolio_cumulative_mc(...)` (3-panel cumulative trajectory fan, final distribution histogram, and cross-well residual correlation heatmap) -> `outputs/figures/step6_portfolio_cumulative_mc.png`.

### Workstream 2D — DCA Caching, Atomic `--resume` CLI & Colab Pro L4 Notebook
- `src/volve/models.py`:
  - Added `RollingCausalDCABaseline._dca_fingerprint(...)` (SHA-256) and `predict_cached(..., cache_path)` storing `models/rolling_dca_cache.pkl` atomically.
- `src/volve/evaluation.py`:
  - Added atomic helpers: `atomic_write_json`, `atomic_save_csv`, `atomic_save_joblib`, `atomic_save_torch_checkpoint`, `sync_artifact`, `hydrate_artifact`.
  - Added `predict_bundle_quantiles(...)` supporting both joint (`v0.2.0`) and decoupled+pruned (`v0.3.0`) bundles.
  - Added `run_phase2_cv(...)` running Workstream 2A ablation grid + pre-cutoff promotion gate + Fold 3 CQR+ACI re-check + saving `models/cv_oof_predictions.csv` (strictly `< 2015-06-01`) + Workstream 2B `uptime_cv.csv`.
  - Extended `run_blend_permutation_importance`, `run_permutation_importance`, and `run_horizon_benchmark` (with atomic per-horizon `--resume` checkpoints) for decoupled+pruned models.
  - Added `generate_phase2_handoff_report(...)` to auto-generate `PHASE2_HANDOFF.md` at the end of the Colab run.
- `src/volve/cli.py`:
  - New `--steps` choices: `phase2_cv`, `phase2_train`, `portfolio_mc` (all legacy steps preserved).
  - New CLI flags: `--smoke` (1 fold, 1 seed, 3 epochs, auto-isolated to `outputs_smoke/` & `models_smoke/`), `--resume` (atomic checkpoint reuse), `--sync-dir` (real-time Drive mirror), `--output-dir`, `--models-dir`.
  - Fixed `portfolio_mc` OOF source priority so `models/cv_oof_predictions.csv` (full 3-fold 9-month pre-cutoff OOF) is always preferred over `models/val_oof_predictions.csv` (single-fold 3-month OOF), even during chained in-memory runs.
- `notebooks/colab_phase2_runner.ipynb` (**NEW**):
  - 19 cells (9 code -> markdown analysis pairs + intro/conclusion), valid nbformat v4.5 JSON.
  - Detects GPU/VRAM (`L4`/`A100`/`T4`), mounts Drive, stages repo on local SSD (`/content/volve_work/repo` via `REPO_URL` git clone/pull OR `volve_repo.zip` fallback), copies Excel to local SSD, runs `pytest`, executes `phase2_cv`, `phase2_train`, `eval calibrate portfolio_mc`, `step7a step7b` with `--resume --sync-dir`, generates `PHASE2_HANDOFF.md`, exports `phase2_artifacts.zip` atomically to Drive, and includes an optional `AUTO_DISCONNECT` `runtime.unassign()` cell.

---

## 2. Verification Summary (Local GTX 1650 & Simulated CI)

### Pytest Suites (100% Pass)
| Mode | Command | Result |
| :--- | :--- | :--- |
| **Local Full (Excel present)** | `python -m pytest -v` | **`52 passed in 24.26s`** (0 failed, 0 skipped) |
| **Simulated CI (No Excel)** | `VOLVE_SKIP_REAL_DATA=1 python -m pytest -v` | **`50 passed, 2 skipped in 19.12s`** (only the 2 real-Excel-gated checks skipped) |

New CI-safe unit tests added (+20 tests over `v0.2.0`'s 32):
- `tests/test_models_and_features.py`: single-target GRU/TCN shapes & strict forward-pass monotonic non-crossing before sorting, train & checkpoint reload parity, all 4 pruning presets + `PooledQuantileHistGBR` target-column compatibility, `RollingCausalDCABaseline` cache round-trip & invalidation.
- `tests/test_uptime.py` (**NEW**): calendar-day uptime causality & `15/9-F-5` exclusion, future-perturbation invariance across all raw columns, calendar Stage-2 exact parity on active days & future-perturbation invariance, Stage-1 hurdle/reg predictors & exact algebraic booked-oil error decomposition.
- `tests/test_calibration.py`: correlated portfolio MC ordering (`P90_mc <= P50_mc <= P10_mc`), strictly narrower than naive daily sums, bit-for-bit seed determinism, zero post-cutoff residual leakage (raises on overlap; post-cutoff actual mutation invariant), rolling 30d/90d OOF validation.

### Local `--smoke` End-to-End Check (GTX 1650, Isolated & Cleaned Up)
- `python -m volve.cli --steps phase2_cv phase2_train eval calibrate portfolio_mc step7a step7b --smoke --resume`:
  - **Exit code 0 in `94.5 s` pipeline time** (100% isolated under `outputs_smoke/` and `models_smoke/`, removed after verification).
  - Verified creation of all 18 CSV tables, 5 PNG figures (including `step6_portfolio_cumulative_mc.png`), `rolling_dca_cache.pkl`, `uptime_model.pkl`, `cv_oof_predictions.csv`, `phase2_cv_ckpt/*.pkl`, and `step7b_ckpt_H*.csv`.
  - Exact Step 6C booked-oil check on all 2,226 post-cutoff calendar days (`Actual Booked = 727.4 kSm3` vs. `722.9 kSm3` active-day subset).
- `python -m volve.cli --steps eval --skip-train --smoke --models-dir models_smoke --output-dir outputs_smoke`:
  - **Pipeline time `9.6 s`** (down from `~73 s` in `v0.2.0`; Rolling DCA cache hit takes `< 50 ms`).
- `python -m volve.cli --steps portfolio_mc --skip-train --smoke --models-dir models_smoke --output-dir outputs_smoke`:
  - **Pipeline time `6.1 s`**; confirmed `cv_oof_predictions.csv` is selected over `val_oof_predictions.csv`.
- **Notebook validation:** `notebooks/colab_phase2_runner.ipynb` validated (`nbformat=4`, 19 cells, 9/9 code -> markdown pairs).
- **`v0.2.0` preservation:** `outputs/tables/selected_config.json` verified untouched (`blend_gru50_tcn25_gbr25`, `asymmetric: false`).

> **Note for Colab L4 Review (`PHASE2_HANDOFF.md`):** On the 1-fold 3-epoch smoke run, `moving_block` narrowed the portfolio envelope sharply (91% reduction) and exponentiating asymmetric right-skewed log scales shifted `P50_mc` slightly above `P50_daily_sum`. On the full 3-fold 9-month `cv_oof_predictions.csv` L4 run, check `step6_portfolio_mc_oof_validation.csv` for empirical 30d/90d 80% coverage before adopting blind-test `P90_mc..P10_mc`.

---

## 3. Exact 3-Step Guide to Run Phase 2 on Google Colab Pro L4

1. **Upload data & repo to Google Drive (`MyDrive/volve_forecast/`):**
   - Upload `data/raw/Volve production data.xlsx` to `/content/drive/MyDrive/volve_forecast/Volve production data.xlsx`.
   - Either push this repo to GitHub (and paste the URL into `REPO_URL` in Cell 2), **or** zip the repo (excluding `data/raw/*.xlsx`, `models/`, `outputs/`) as `volve_repo.zip` and upload it to `/content/drive/MyDrive/volve_forecast/volve_repo.zip`.
2. **Launch `notebooks/colab_phase2_runner.ipynb` on an L4 GPU runtime:**
   - Open `notebooks/colab_phase2_runner.ipynb` in Google Colab, select **Runtime → Change runtime type → L4 GPU** (22 GB VRAM / 53 GB RAM), optionally set `AUTO_DISCONNECT = True` in the final cell to protect CCUs, and click **Runtime → Run all**.
   - **Estimated L4 runtime:** **~12–18 minutes total** (~5–8 min `phase2_cv`, ~2–3 min `phase2_train`, ~1 min `eval calibrate portfolio_mc`, ~4–6 min `step7a step7b`). Atomic checkpoints mirror to Drive in real time, so rerunning after any interruption picks up automatically via `--resume`.
3. **Retrieve results & complete Phase 2:**
   - Download `/content/drive/MyDrive/volve_forecast/phase2_artifacts.zip` (contains `models/`, `outputs/`, and auto-generated `PHASE2_HANDOFF.md`), extract into the local repository, review `PHASE2_HANDOFF.md` vs. `PHASE1_HANDOFF.md`, and run `python -m pytest -v` locally before moving to Phase 3.
