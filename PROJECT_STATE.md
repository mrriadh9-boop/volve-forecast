# `volve-forecast` — Living Project State Ledger

> **Updated:** 2026-12-22 | **Active Branch:** `phase3a-crm-physics` (`v0.4.0-dev`, Phase 3A.1 hotfix) | **Active `outputs/` Baseline:** `v0.3.0` (`91a414e`)

## 1. Repo & Environment
- **Git & Versions:** `origin` = `github.com/mrriadh9-boop/volve-forecast.git`; branches: `phase3a-crm-physics` *(active, `v0.4.0-dev`, Conditional Hold hotfix)*, `main` (`91a414e`, `v0.3.0`), `phase2-v0.3.0` (`443b07e`); tags: `v0.2.0` (`03b0ac0`), `v0.3.0` (`91a414e`). Do **not** merge to `main` or tag `v0.4.0` until Phase 3A.1 Colab L4 H=90 finishes.
- **Local Machine:** Windows, `C:\Python312\python.exe` (Python 3.12.3, **no `.venv`**), PyTorch `2.6.0+cu118`, `scikit-learn==1.8.0`, `scipy==1.17.0`, `pandas==3.0.0`, NVIDIA GTX 1650 (4 GB VRAM).
- **Colab Pro L4:** 22 GB VRAM; `scikit-learn==1.8.0` pinned in `notebooks/colab_phase2_runner.ipynb` & `colab_phase3a_runner.ipynb` (all 5 `phase3a_artifacts/models/*.pkl` verified clean on local Windows `sklearn==1.8.0`; CSV-cached fallbacks kept).
- **Pytest Counts:** Local full (`python -m pytest -v`, Excel present) = **`65 passed`** (`v0.4.0-dev` Ph 3A.1; Ph 3A = `63`, `v0.3.0` = `56`, `v0.2.0` = `32`); CI mode (`VOLVE_SKIP_REAL_DATA=1` / `.github/workflows/ci.yml`) = **`63 passed, 2 skipped`** (only the 2 real-Excel checks in `tests/test_leakage.py` skipped).

## 2. Non-Negotiable Guardrails
- **Blind Test Cutoff (`>= 2015-06-01`):** `1,724` active well-days / `2,226` calendar well-days across 5 producers (val split `2015-03-01 .. 2015-05-31`). Every sequence/uptime row enforces `win_end_date == target_date - H` and lag gap in `[H, H + 10]` (causal forward-fill fallback on `> 10d` shut-ins for Stage-2 calendar inference). Scalers, regimes, physics (`CRMP`/`Koval`), uptime, CQR+ACI, and MC (`phi`, `R`, `gamma`) fit strictly `< 2015-06-01` (or `< val_start` inside CV/training).
- **`15/9-F-5` Injector-Only Rule:** Water injector (`3,146` rows) converted to producer on `2016-04-11` (`0` pre-cutoff active days); retained in field/per-injector water injection (`FLOW_KIND == "injection"`, zero-filled post-conversion), explicitly excluded from producer modeling across all horizons (`7d`/`30d`/`90d`) and uptime datasets. (`15/9-F-12` PDG failed after `2010-10-11` -> surface fallback + `pdg_miss` + CRMP `J_bhp = 0.0`.)
- **Macro Metric Definitions:**
  - *Oil Mean Error (%)* = unweighted macro well-mean of per-well WAPE: `(1/|W|) * sum_w (sum |y - y_hat| / sum y * 100)` (`1/5` per well; not micro MAPE/sMAPE).
  - *WC Mean Error (pts)* = unweighted macro well-mean MAE in percentage points: `(1/|W|) * sum_w (100/N_w * sum |w - w_hat|)`.
  - *Booked Calendar Oil (Step 6C):* exact identity `(u_hat*r_hat - u*r) = (u_hat - u)*r_hat + u*(r_hat - r)`; always report `MEAN |Well Err|` to prevent cross-well sign cancellation. Non-crossing quantiles enforced (`0 <= P90 <= P50 <= P10`, `WC in [0, 1]`).
- **Zero-Leakage CV & Horizon Routing Gates:** Candidates promote strictly on 3-fold expanding pre-cutoff CV (`< 2015-06-01`, `N=1,100` active OOF / `1,365` uptime OOF). `H=90` routing in Step 7B is driven strictly by `phase3_cv_h90.csv` (all 4 metrics: Oil, WC, Oil Winkler, WC Winkler must beat `joint_v1_baseline_h90`), never blind-test metrics.
- **`.gitignore` Hygiene:** Never track `data/raw/*.xlsx|xls|csv`, `models/*.pt|pth|pkl|joblib|npz|csv`, `models/manifest.json`, `outputs_smoke/`, `models_smoke/`, `models/*_cv_ckpt/`, `models/step7b_ckpt_*.csv`, `phase2_artifacts*/`, or `phase3a_artifacts*/`.

## 3. Compact Version Scoreboard
| Version | Compute & Scope | Oil All-5 / Cont / F-1 C | WC All-5 | CQR Oil / WC Cov | Cum Oil / MC / Booked 6C | Pytest (Loc/CI) |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| `v0.1.0` | GTX 1650; modular `src/volve/`, `blend_all` `50/25/25` | `18.09% / 13.29% / 37.29%` | `3.25 pts` | `76.0% / 81.4%` | Active `+5.57%` (`763.2 kSm3`) | `24 / —` |
| `v0.2.0` | GTX 1650; Phase 1 audit, Rolling DCA (`19.35%`), TCN fix, CI *(no retrain)* | `18.09% / 13.29% / 37.29%` | `3.25 pts` | `76.0% / 81.4%` | Active `+5.57%` (`763.2 kSm3`) | `32 / 30+2` |
| `v0.3.0` | Colab L4 + Ph 2.1 *(active local `outputs/`)*; `joint_v1`, `gaussian_ar1_bias` | `17.82% / 13.15% / 36.51%` *(Naive `20.56%`)* | `3.30 pts` *(Naive `3.97`)* | `75.76% / 78.00%` *(raw `67.6`/`64.6`)* | Active `+5.48%` (`762.5` vs `722.9`); MC `696.6–853.0` (5/5 IN, `-67.7%` W); 6C `+8.19%`, `MEAN\|Err\|` `12.58%` | `56 / 54+2` |
| **`v0.4.0-dev` (Ph 3A.1)** | **Colab L4 (`phase3a_artifacts/`) + hotfix; `asym_decoupled_v1` (`H<=30`) + `joint_v3_crm_physics` (`H=90`)** | **`17.40% / 12.86% / 35.54%`** | **`3.25 pts`** | **`75.77% / 78.48%`** | Active `+5.14%` (`760.1` vs `722.9`); MC **`700.5–833.0`** (5/5 IN, `-71.7%` W, `-0.07%` drift); 6C *(local `--skip-train`)* **`+7.73%`** (`783.6`), `MEAN\|Err\|` **`11.35%`** | **`65 / 63+2`** |

- **Phase 3A Pre-Cutoff CV Winners (`< 2015-06-01`):**
  - `H=30` (`phase3_cv_experiments.csv`): **`asym_decoupled_v1`** (`v1_baseline`, `decoupled=True`, Oil `prune_moderate` + `mono=True`, WC `none` + `mono=False`) beat `joint_v1_baseline` on all 4 gates (`18.75%` vs `18.81%` Oil, `3.65` vs `3.73 pts` WC, OilWk `1.518` vs `1.584`, WCWk `0.243` vs `0.248`).
  - `H=90` (`phase3_cv_h90.csv`, `N=1,101`): **`joint_v3_crm_physics`** beat `joint_v1_baseline_h90` on all 4 gates (`32.62%` vs `36.66%` Oil, `8.78` vs `10.88 pts` WC, OilWk `2.809` vs `2.943`, WCWk `0.710` vs `0.830`; Naive `38.53%`/`10.85 pts`; standalone CRMP+Koval `39.00%`/`10.36 pts`).
- **Key Phase 3A.1 Hotfix Numbers (Verified Locally on `phase3a_artifacts/models` into isolated `outputs_smoke/`):**
  - **Step 6C (freshly regenerated, diff vs exact identity = `1.42e-14`):** Actual `727.41 kSm3` -> CV-Selected `783.62` (`+7.73%`; `+17.94` shut-in + `+38.27` rate, down `-2.39 kSm3` vs stale `v0.3.0` `+40.66`); `MEAN |Well Err| = 11.35%` (vs `v0.3.0` `12.58%`, Naive `14.01%`, ML Hurdle `15.02%`); `step6c_booked_calendar_oil.png` created.
  - **Step 7B (prior Colab L4 vs. smoke H=90):** Prior `asym_decoupled_v1` Blend Oil `7d/30d/90d` = `13.78% / 18.04% / 30.01%` (WC `2.23 / 3.34 / 5.86 pts`, `H=90` Q-HistGBR collapsed to `35.43%`). Isolated 1-seed/3-ep smoke `H=90` routed to `joint_v3_crm_physics` improved Blend Oil to `27.68%` (`25.62%` Cont) vs `31.00%` Naive; full 3-seed/45-ep L4 re-run pending.
  - **OOF MC Refresh:** `phase3_train` now explicitly refreshes `step6_portfolio_mc_oof_validation.csv` from `cv_oof_predictions.csv` (`gaussian_ar1_bias` 30d/90d cov `77.1%`/`92.6%`, width `41.45`/`90.69 kSm3` vs Naive `97.06`/`290.34`).

## 4. Locked Decisions & Rejected Experiments
- **Asymmetric Two-Sided CQR+ACI — REJECTED (`asymmetric=False` locked):** Pre-cutoff Fold 3 OOF Bonferroni `alpha/2` widened Oil bands (`805.1 -> 1,142.1 Sm3/d`) and degraded Oil Winkler (`1.230 -> 1.526`).
- **Stage-1 Uptime — `naive_trailing_60d` LOCKED:** Won pre-cutoff CV (`RMSE 32.30`, `MAE 23.81`, `Brier 0.140`); blind Step 6C with `asym_decoupled_v1` confirms `MEAN |Well Err| = 11.35%` vs ML Hurdle `15.02%`.
- **Portfolio MC — Jensen Centering + `gaussian_ar1_bias` LOCKED:** Uncentered `gaussian_ar1` inflated lognormal means `+5.64%`; analytical shift + pre-cutoff `gamma` cut Phase 3A blind drift to `-0.07%` (`5/5` wells + field IN band, `-71.7%` width).
- **Phase 3A.1 Conditional Hold Fixes — IMPLEMENTED:** (1) Removed unconditional `--skip-train` stale CSV bypass in `_run_step6c()`, wired Step 6C + `step6c_booked_calendar_oil.png` + OOF MC refresh into `phase3_train` (full & `--skip-train`). (2) Added `evaluate_h90_promotion_gate()`, `resolve_horizon_config()`, `Config`/`Feature_Set` columns, `--horizons` + `--merge-existing` flags, and `handoff` step so `H in {7, 30}` routes to `asym_decoupled_v1` and `H=90` routes to `joint_v3_crm_physics` strictly from `phase3_cv_h90.csv`.
- **TCN `cudnn.deterministic` Inference Fix — LOCKED:** Cuts GTX 1650 inference `~300–600x` (`12.5–26.1 ms`; `7.6–7.7 ms` on L4) with `max_abs_diff = 3.58e-7`.

## 5. Role & Compute Routing
- **Gemini (Top Orchestrator):** Architecture, research strategy, audit/promotion gates, phase specs, `v0.4.0` sign-off.
- **Antigravity — Neon Extra High + Helium High (Executor):** Code, tests, local smoke/post-processing, artifact packaging, git hygiene, docs.
- **Local Laptop (Windows GTX 1650, `C:\Python312\python.exe`):** Builds, `pytest`, isolated `--smoke` checks, cached `--skip-train` post-processing.
- **Colab Pro L4 (Primary account, `scikit-learn==1.8.0`):** Heavy CV sweeps, 5-seed training, Step 7B multi-horizon runs, atomic `--resume` / `--sync-dir`.
- **2nd Colab Account:** Reserved strictly for **Phase 3B (OPM Flow)** reservoir simulation workloads.
- **Workflow Reminder:** Update `PROJECT_STATE.md` (`<= 150` lines) at every phase handoff or hotfix.

## 6. Current Active Step & Watch-Items
- **Active Step (Conditional Hold — Ready for Fast L4 Resume):** Pull `phase3a-crm-physics` on Colab L4 and execute the **Phase 3A.1 Hotfix Resume** cell in `notebooks/colab_phase3a_runner.ipynb` (`~2–3 min`, zero retrain of `phase3_cv` or 5-seed `H=30`). Download updated `phase3a_artifacts.zip`, verify `step6c_booked_calendar_oil.csv` + `step7b_horizons.csv` (`H=90` `joint_v3_crm_physics`), then request Top-Orchestrator sign-off to merge to `main` and tag `v0.4.0`.
- **Watch — `15/9-F-12` CRMP `r2_liq_train = -0.079`:** Post-`2010-10-11` PDG failure forces `J_bhp = 0.0` (`tau=365d`, `f_F4=0.784`, `f_F5=0.093`); monitor F-12 error under `H=90` `joint_v3_crm_physics`.
- **Watch — Young-Well Koval `K_val = 25.0` Bound:** `15/9-F-11` & `15/9-F-15 D` hit upper bound pre-cutoff; verify `H=90` WC (`WC Blend (pts)`) improves on the full 3-seed/45-ep L4 run.
- **Next Phase (Phase 3B — Not Started):** Volve subsurface integration + **OPM Flow (`Norne`)** reservoir simulation benchmark on the reserved 2nd Colab account.
