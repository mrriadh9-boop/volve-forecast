# `volve-forecast` — Living Project State Ledger

> **Updated:** 2026-12-22 | **Active Branch:** `phase3b-subsurface-opm` | **Active `outputs/` Baseline:** `v0.4.0`

## 1. Repo & Environment
- **Git & Versions:** `origin` = `github.com/mrriadh9-boop/volve-forecast.git`; branches: `phase3b-subsurface-opm` *(active Gate 0, off `v0.4.0`)*, `main` (`v0.4.0`), `phase3a-crm-physics` *(merged)*, `phase2-v0.3.0` (`443b07e`); tags: `v0.2.0` (`03b0ac0`), `v0.3.0` (`91a414e`), **`v0.4.0`** *(Phase 3A + 3A.1 release)*.
- **Local Machine:** Windows, `C:\Python312\python.exe` (Python 3.12.3, **no `.venv`**), PyTorch `2.6.0+cu118`, `scikit-learn==1.8.0`, `scipy==1.17.0`, `pandas==3.0.0`, NVIDIA GTX 1650 (4 GB VRAM).
- **Colab Pro L4:** 22 GB VRAM; `scikit-learn==1.8.0` pinned in `notebooks/colab_phase2_runner.ipynb` & `colab_phase3a_runner.ipynb` (CSV-cached fallbacks kept; final `v0.4.0` artifacts unpacked from `phase3a_artifacts (1).zip`).
- **Pytest Counts:** Local full (`python -m pytest -v`, Excel present) = **`77 passed`** *(65 `v0.4.0` + 12 `test_opm_norne.py`)*; CI mode (`VOLVE_SKIP_REAL_DATA=1` / `.github/workflows/ci.yml`) = **`75 passed, 2 skipped`** (only the 2 real-Excel checks in `tests/test_leakage.py` skipped).

## 2. Non-Negotiable Guardrails
- **Blind Test Cutoff (`>= 2015-06-01`):** `1,724` active well-days / `2,226` calendar well-days across 5 producers (val split `2015-03-01 .. 2015-05-31`). Every sequence/uptime row enforces `win_end_date == target_date - H` and lag gap in `[H, H + 10]` (causal forward-fill fallback on `> 10d` shut-ins for Stage-2 calendar inference). Scalers, regimes, physics (`CRMP`/`Koval`), uptime, CQR+ACI, and MC (`phi`, `R`, `gamma`) fit strictly `< 2015-06-01` (or `< val_start` inside CV/training).
- **`15/9-F-5` Injector-Only Rule:** Water injector (`3,146` rows) converted to producer on `2016-04-11` (`0` pre-cutoff active days); retained in field/per-injector water injection (`FLOW_KIND == "injection"`, zero-filled post-conversion), explicitly excluded from producer modeling across all horizons (`7d`/`30d`/`90d`) and uptime datasets. (`15/9-F-12` PDG failed after `2010-10-11` -> surface fallback + `pdg_miss` + CRMP `J_bhp = 0.0`.)
- **Macro Metric Definitions:**
  - *Oil Mean Error (%)* = unweighted macro well-mean of per-well WAPE: `(1/|W|) * sum_w (sum |y - y_hat| / sum y * 100)` (`1/5` per well; not micro MAPE/sMAPE).
  - *WC Mean Error (pts)* = unweighted macro well-mean MAE in percentage points: `(1/|W|) * sum_w (100/N_w * sum |w - w_hat|)`.
  - *Booked Calendar Oil (Step 6C):* exact identity `(u_hat*r_hat - u*r) = (u_hat - u)*r_hat + u*(r_hat - r)`; always report `MEAN |Well Err|` to prevent cross-well sign cancellation. Non-crossing quantiles enforced (`0 <= P90 <= P50 <= P10`, `WC in [0, 1]`).
- **Zero-Leakage CV & Horizon Routing Gates:** Candidates promote strictly on 3-fold expanding pre-cutoff CV (`< 2015-06-01`, `N=1,100` active OOF / `1,365` uptime OOF). `H=90` routing in Step 7B is driven strictly by `phase3_cv_h90.csv` (all 4 metrics: Oil, WC, Oil Winkler, WC Winkler must beat `joint_v1_baseline_h90`), never blind-test metrics.
- **`.gitignore` Hygiene:** Never track `data/raw/*.xlsx|xls|csv`, `data/subsurface/`, `data/norne/`, `*.las|LAS|dlis|DLIS`, `*.DATA` *(except `!tests/**/*.DATA`)*, `*.EGRID|INIT|UNSMRY|SMSPEC|UNRST|PRT|DBG|RFT|RSSPEC`, `models/*.pt|pth|pkl|joblib|npz|csv`, `models/manifest.json`, `outputs_smoke/`, `outputs_phase3b_smoke/`, `models_smoke/`, `models/*_cv_ckpt/`, `models/step7b_ckpt_*.csv`, `phase2_artifacts*/`, `phase3a_artifacts*/`, `phase3b_artifacts*/`, `phase3b_*artifacts*/`, or `phase3b_*artifacts*.zip`.

## 3. Compact Version Scoreboard
| Version | Compute & Scope | Oil All-5 / Cont / F-1 C | WC All-5 | CQR Oil / WC Cov | Cum Oil / MC / Booked 6C / Step 7B | Pytest (Loc/CI) |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| `v0.1.0` | GTX 1650; modular `src/volve/`, `blend_all` `50/25/25` | `18.09% / 13.29% / 37.29%` | `3.25 pts` | `76.0% / 81.4%` | Active `+5.57%` (`763.2 kSm3`) | `24 / —` |
| `v0.2.0` | GTX 1650; Phase 1 audit, Rolling DCA (`19.35%`), TCN fix, CI *(no retrain)* | `18.09% / 13.29% / 37.29%` | `3.25 pts` | `76.0% / 81.4%` | Active `+5.57%` (`763.2 kSm3`) | `32 / 30+2` |
| `v0.3.0` | Colab L4 + Ph 2.1; `joint_v1`, `gaussian_ar1_bias` | `17.82% / 13.15% / 36.51%` *(Naive `20.56%`)* | `3.30 pts` *(Naive `3.97`)* | `75.76% / 78.00%` *(raw `67.6`/`64.6`)* | Active `+5.48%` (`762.5`); MC `696.6–853.0` (5/5 IN, `-67.7%` W); 6C `+8.19%` (`12.58%`); 7B Oil `13.7/18.5/27.0%`, WC `2.4/3.3/6.2` | `56 / 54+2` |
| **`v0.4.0`** | **Colab L4 Ph 3A + 3A.1 *(active `outputs/`)*; `asym_decoupled_v1` (`H<=30`) + `joint_v3_crm_physics` (`H=90`)** | **`17.40% / 12.86% / 35.54%`** | **`3.25 pts`** | **`75.77% / 78.48%`** *(raw `78.9`/`63.2`)* | Active **`+5.14%`** (`760.1`); MC **`700.5–833.0`** (5/5 IN, `-71.7%` W, `-0.07%` drift); 6C **`+7.73%`** (`11.35%`); 7B Oil `13.78/18.04/28.02%`, WC `2.23/3.34/8.12` | **`65 / 63+2`** |

- **`v0.4.0` Locked `selected_config.json`:** `target_mode=median_log1p`, `model_label=blend_gru50_tcn25_gbr25_asym_decoupled_v1` (`50/25/25`), `feature_set=v1_baseline`, `decoupled_targets=True`, `oil_pruning_preset=prune_moderate`, `oil_monotonic_quantiles=True`, `wc_pruning_preset=none`, `wc_monotonic_quantiles=False`, `aci_gamma=0.01`, `min_hist=15`, `max_hist=60`, `causal_val_warmup=True`, `asymmetric=False`, `uptime_model_selected=naive_trailing_60d`, `h90_config_label=joint_v3_crm_physics`, `h90_feature_set=v3_crm_physics`.
- **Pre-Cutoff CV Gates (`< 2015-06-01`):**
  - `H=30` (`phase3_cv_experiments.csv`): `asym_decoupled_v1` beat `joint_v1_baseline` on all 4 gates (`18.75%` vs `18.81%` Oil, `3.65` vs `3.73 pts` WC, OilWk `1.518` vs `1.584`, WCWk `0.243` vs `0.248`).
  - `H=90` (`phase3_cv_h90.csv`, `N=1,101`): `joint_v3_crm_physics` beat `joint_v1_baseline_h90` on all 4 gates (`32.62%` vs `36.66%` Oil, `8.78` vs `10.88 pts` WC, OilWk `2.809` vs `2.943`, WCWk `0.710` vs `0.830`).
- **Blind-Test Highlights:** Step 6C `783.62` vs `727.41 kSm3` (`+7.73%`; `+17.94` shut-in + `+38.27` rate; `MEAN |Well Err| = 11.35%` vs Naive `14.01%`, ML Hurdle `15.02%`; exact identity diff `4.26e-14`/`8.53e-14`); Step 6B MC `pooled_gamma=0.200`, blind rolling 30d/90d cov `68.8%`/`75.0%` (OOF `77.1%`/`92.6%`); Step 7B `H=90` Oil `28.02%` All-5 (`+9.60%` vs Naive) and `26.13%` Cont (`+10.14%` vs Naive).

## 4. Locked Decisions & Rejected Experiments
- **`asym_decoupled_v1` (`H<=30`) — LOCKED:** Decoupled Oil (`prune_moderate` + softplus `monotonic=True`) and WC (`none` + unconstrained `monotonic=False`) beat `joint_v1_baseline` on all 4 pre-cutoff CV gates and set new blind-test bests across Steps 5, 6A, 6B, and 6C.
- **Pre-Cutoff `H=90` `joint_v3_crm_physics` Routing — LOCKED (No Post-Hoc Revert):** Promoted strictly via `phase3_cv_h90.csv` (all 4 metrics). Improved blind `H=90` Oil to `28.02%` All-5 / `26.13%` Cont; NOT reverted despite blind WC Blend `8.12 pts` vs Naive `7.85 pts` to preserve strict zero-leakage discipline.
- **Asymmetric Two-Sided CQR+ACI — REJECTED (`asymmetric=False` locked):** Pre-cutoff Fold 3 OOF Bonferroni `alpha/2` widened Oil bands (`805.1 -> 1,142.1 Sm3/d`) and degraded Oil Winkler (`1.230 -> 1.526`).
- **Stage-1 Uptime — `naive_trailing_60d` LOCKED:** Won pre-cutoff CV (`RMSE 32.30`, `MAE 23.81`, `Brier 0.140`); blind Step 6C confirms `MEAN |Well Err| = 11.35%` vs ML Hurdle `15.02%`.
- **Portfolio MC — Jensen Centering + `gaussian_ar1_bias` LOCKED:** Analytical shift + pre-cutoff `gamma=0.200` cut blind drift to `-0.07%` (`5/5` wells + field IN band, `-71.7%` width).
- **Phase 3A.1 Hotfix — MERGED:** Removed unconditional `--skip-train` stale Step 6C bypass, added `step6c_booked_calendar_oil.png` + OOF MC refresh in `phase3_train`, and wired horizon routing (`--horizons`, `--merge-existing`, `handoff`).
- **TCN `cudnn.deterministic` Inference Fix — LOCKED:** Cuts GTX 1650 inference `~300–600x` (`12.5–26.1 ms`; `9.0–12.1 ms` on L4) with `max_abs_diff = 3.58e-7`.

## 5. Role & Compute Routing
- **Gemini (Top Orchestrator):** Architecture, research strategy, audit/promotion gates, phase specs, release sign-off.
- **Antigravity — Neon Extra High + Helium High (Executor):** Code, tests, local smoke/post-processing, artifact packaging, git hygiene, docs.
- **Local Laptop (Windows GTX 1650, `C:\Python312\python.exe`):** Builds, `pytest`, isolated `--smoke` checks, cached `--skip-train` post-processing.
- **Primary Colab Pro (CPU High-RAM & L4, `scikit-learn==1.8.0`):** Handles **CPU High-RAM** (OPM Flow / Norne — no GPU needed) and **L4** (heavy multi-seed ML CV sweeps, 5-seed training, Step 7B multi-horizon runs, atomic `--resume` / `--sync-dir`).
- **2nd Colab Account:** Optional overflow only.
- **Workflow Reminder:** Update `PROJECT_STATE.md` (`<= 150` lines) at every phase handoff or hotfix.

## 6. Current Active Step & Watch-Items
- **Active Step:** **Phase 3B-A1.1 Clean Norne Baseline Verified Locally** on `phase3b-subsurface-opm` (`outputs/tables/` & `outputs/figures/` locked at `v0.4.0`). Fixed `D-3BH` zero-pre-cutoff-flow exclusion (`10` scored wells: `6` continuous, `4` intermittent; `4` excluded: `B-1AH/B-1BH/K-3H/D-3BH`), `T_cut` anchor prepend (`15` complete months), schedule-date alignment (`33` dates; **`field_cum_oil_obs = 3450.4446 kSm3` exact across all 8 rows**), and `wc_sim=NaN` dead-well guard. Primary `opm_blind_bhp_frozen_inj` (monthly): **Cont (6) Oil `45.31%` / WC `13.28 pts`**, **Vol-W `54.79%`**, **Active-10 `73.06%`**, **Cum Oil `+12.17%`** *(vs. `lrat_frozen` `44.97%` / `-4.26%`, `oracle_inj` `42.75%` / `+1.15%`, `wconhist_oracle` Cont WC `13.01 pts`)*. Ready for **Sprint 3B-A2** (causal `CRMP+Koval` + DCA + ML on same 10-well Norne monthly panel). **Track B (Volve logs)** awaits `.las`/`.dlis` download.
- **Watch — Norne Zero-Leakage Deck Rules:** `WCONHIST` is 93.4% `RESV` / 6.6% `ORAT` (must switch to predictive `WCONPROD` from `T_cut` restart); all 9 injectors use `WCONINJE` (`0` `WCONINJH`, 8 dual-role wells); irregular cadence (`median=12d`, `29` post-`T_cut` steps); CPU High-RAM exports plain CSV/Parquet (no `sklearn 1.6.1` pickles).
- **Watch — Volve Subsurface LAS vs. DLIS Split:** No local `.las`/`.dlis`/petrophysical/tops/survey files yet (only `Volve production data.xlsx`). Verify LAS vs. DLIS availability, curves, and depth basis for `15/9-F-14`, `15/9-F-4`, and `15/9-F-5` upon Equinor Volve download.
- **Finding / Watch — `H=90` Neural `Q-GRU` WC Extrapolation:** Under late-life regime shift, `joint_v3_crm_physics` `H=90` `Q-GRU` WC hit `8.84 pts` (pulling Blend to `8.12 pts` vs Naive `7.85 pts`), while `Q-HistGBR` (`6.65 pts`) and standalone Koval (`6.36 pts`) beat Naive by `1.2–1.5 pts`. Investigate Koval-residual / bounded WC parameterization via pre-cutoff CV in future work.
- **Finding / Watch — `15/9-F-12` CRMP PDG Fallback (`r2_liq_train = -0.079`):** Post-`2010-10-11` PDG failure forces `J_bhp = 0.0` (`tau=365d`, `f_F4=0.784`, `f_F5=0.093`), yielding `25.89%` standalone CRMP Oil error on F-12 (vs `9.22%` on `15/9-F-11`, beating ML Blend `11.63%`).
- **Finding / Watch — Young-Well Koval `K_val = 25.0` Bound:** `15/9-F-11` (`W_max=0.906 Mm3`) & `15/9-F-15 D` (`W_max=0.093 Mm3`) hit the `[1.05, 25.0]` upper bound pre-cutoff due to low cumulative water throughput.
