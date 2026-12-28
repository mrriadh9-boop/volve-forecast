# volve-forecast

[![CI](https://github.com/mrriadh9-boop/volve-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/mrriadh9-boop/volve-forecast/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

`volve-forecast` (`v1.0.0`) forecasts oil rate and water cut (water fraction) with calibrated 80% uncertainty ranges, adapts to arbitrary custom waterflood CSVs via `volve forecast` and `volve optimize`, and verifies counterfactual waterflood optimization directly in 3D OPM Flow. On the Volve test split starting June 2015, it beats a **7-day trailing active-median baseline** (`anchor_oil`, not a single-day carry-forward) on **both oil rate and water cut across all three horizons** (**18.3% vs. 20.6%** 30-day oil WAPE, **+2.21 pts** improvement, 95% paired block-bootstrap CI **+0.98 to +3.54 pts**; **7.3 vs. 7.9 pts** 90-day water cut after promoting a bounded `±0.15` Koval-residual head strictly on pre-cutoff CV), reaches **76.6% / 79.0%** calibrated coverage on 80% intervals, and adds coupled calendar-day Monte Carlo intervals (**689.0–919.7 kSm³** vs. **727.4 kSm³** actual) plus a 5-origin expanding backtest (**4/5** oil wins, **5/5** water-cut wins). Unpredictable well shut-ins still dominate calendar-day volume errors, and 90-day paired 95% bootstrap CIs straddle zero (`-0.02` to `+3.36` pts oil; `-0.16` to `+1.26` pts water cut). The same workflow is benchmarked against the 3D OPM Flow simulator on Norne, retires Norne's history-match caveat via an **uncontaminated Egg Model 3D OPM Flow twin experiment** (`Realization 0` hidden truth, `Realizations 1..20` prior ensemble, `3,600` days, `T_cut = 2160`) plus a **5-model zero-shot `chronos-3` (`25M–1.5B`) scaling study** (`[foundation]` optional extra, strictly `future_df=None`), and validates **state-anchored CRMP + Gentil WOR P90-aware injection optimization** independently inside 3D OPM Flow across two blind cutoffs (`T_cut = 2160d` and `1440d`).

## Results

On the Volve test split starting 2015-06-01 (1,724 producing well-days, 2,226 calendar well-days), the ensemble lowers producing-day oil error across all three horizons. Error metrics give equal weight to each well, using WAPE for oil and mean absolute error in percentage points for water cut. Lower is better.

| Horizon | Metric (all 5 wells) | 7d median baseline | CRMP + Koval | Ensemble |
| :--- | :--- | :---: | :---: | :---: |
| 7 days | Oil WAPE (%) | 15.1% | 16.7% | 13.5% |
| 7 days | Water cut MAE (pts) | 3.0 | 3.0 | 2.3 |
| 30 days | Oil WAPE (%) | 20.6% | 21.8% | 18.3% |
| 30 days | Water cut MAE (pts) | 4.0 | 3.6 | 3.2 |
| 90 days | Oil WAPE (%) | 31.0% | 35.6% | 29.2% |
| 90 days | Water cut MAE (pts) | 7.9 | 6.3 | 7.3 |

All three horizons use a unified 5-seed / 60-epoch training budget (`horizon_benchmark.csv`). Across the 4 continuous wells at 30 days, the ensemble scores 13.2% oil WAPE compared with 15.7% for the 7d median baseline (each well's 7-day trailing active median, `anchor_oil`). Rolling decline curve analysis at 30 days scores 19.3% across all 5 wells and 14.7% across the 4 continuous wells.

After online CQR + ACI calibration, 30-day 80% prediction interval coverage reaches 76.6% for oil and 79.0% for water cut. Raw coverage before calibration was 68.0% for oil and 68.7% for water cut, and calibrated Winkler scores are 1.122 for oil and 0.192 for water cut. Reaching that coverage roughly doubles average interval width: oil widens from 159.5 to 312.2 Sm³/d, and water cut widens from 7.4 to 12.6 pts ([calibration_scoreboard.csv](outputs/tables/calibration_scoreboard.csv)).

Predicted active-day cumulative field oil totals 766.3 kSm³ against 722.9 kSm³ actual (+6.0%). The simulated Monte Carlo P90–P10 range is 696.9–858.8 kSm³, which is 68.1% narrower than summing daily bounds and encloses all 5 wells. Across all 2,226 calendar well-days, 30-day calendar-day oil totals 792.0 kSm³ against 727.4 kSm³ actual (+8.9%), with a mean absolute well error of 14.1% versus 14.0% for the 7d median baseline. Coupling pre-cutoff 14-day joint uptime residual blocks with correlated active-rate paths (`moving_block_uptime + gaussian_ar1_bias`) produces a 689.0–919.7 kSm³ calendar-day P90–P10 interval (+0.8% P50 drift, 4/5 wells in band—missing `15/9-F-14`), with 68.8% / 67.9% rolling 30-day / 90-day blind coverage.

Across a 5-origin expanding backtest (`2014-03-01` to `2016-09-17`), the locked configuration beats the 7d median baseline in 4/5 origins on oil (3/3 outside CV windows) and 5/5 origins on water cut, with 77.2% oil and 79.6% water-cut mean calibrated coverage ([multi_origin_backtest.csv](outputs/tables/multi_origin_backtest.csv)).

Row-level and summary audit files: [calibrated_predictions.csv](outputs/tables/calibrated_predictions.csv), [bootstrap_cis.csv](outputs/tables/bootstrap_cis.csv), [horizon_bootstrap_cis.csv](outputs/tables/horizon_bootstrap_cis.csv), [calendar_portfolio_mc.csv](outputs/tables/calendar_portfolio_mc.csv), and [multi_origin_backtest.csv](outputs/tables/multi_origin_backtest.csv).

![Calibrated 30-day highlight for 15/9-F-12 and 15/9-F-1 C](outputs/figures/cqr_highlight.png)

![Correlated Monte Carlo cumulative active-day field oil](outputs/figures/cumulative_mc.png)

### Norne benchmark

The benchmark adapts the workflow to monthly data from 10 Norne producers over 15 months from September 2005 (3,450.4 kSm³ observed oil).

#### Open-loop, 15 months, injection frozen

OPM Flow 3D produces the lowest open-loop oil error, while CRMP + Koval runs in a fraction of a second. CRMP + Koval lowers water-cut error on the 6 continuous wells (10.0 vs. 13.3 pts), while OPM Flow leads across all 10 wells (11.9 vs. 18.3 pts). Oil and `WC 6w` columns cover the 6 continuous wells (`B-2H`, `B-4DH`, `D-1CH`, `D-2H`, `E-1H`, `E-3CH`).

| Model | Oil WAPE (%) | WC 6w (pts) | WC All-10 (pts) | Field cum. oil error | Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: |
| OPM Flow 3D | 45.5% | 13.3 | 11.9 | +12.2% | 240.3 s |
| CRMP + Koval | 64.9% | 10.0 | 18.3 | +13.0% | 0.35 s |
| Arps DCA | 63.9% | 12.1 | 18.9 | +49.5% | 0.05 s |
| Last observed value | 99.1% | 12.1 | 18.9 | +85.5% | 0.02 s |

Post-cutoff producers in OPM Flow switch from `WCONHIST` to predictive `WCONPROD` bottom-hole pressure control with frozen injection. However, the public `NORNE_ATW2013.DATA` reservoir model is manually history-matched to 1997–2006 field history and therefore likely incorporates test-period information. In a diagnostic run with actual post-cutoff injection, OPM Flow cumulative field oil error drops from +12.2% to +1.1%.

#### Rolling monthly, 94 pre-cutoff training months

With 94 pre-cutoff training months, rolling DCA leads 1-month oil error (25.8%), while individual ML models edge out the blend on 3-month continuous oil (**HistGBR 42.0%**, **GRU 43.0%**, **Ensemble 43.5%** vs. DCA 45.2%) and continuous water cut (**HistGBR 2.6**, **GRU 2.6**, **Ensemble 2.6 pts** at 1 month; **GRU 5.6**, **Ensemble 5.7 pts** vs. 6.3 pts at 3 months). Across all 10 wells, 3-month ensemble water cut (9.1 pts) trails the naive baseline (7.6 pts).

| Model | 1m Oil (6w) | 3m Oil (6w) | 1m WC (6w / 10w) | 3m WC (6w / 10w) |
| :--- | :---: | :---: | :---: | :---: |
| Rolling DCA | 25.8% | 45.2% | 2.7 / 5.1 pts | 6.3 / 7.6 pts |
| Last observed value | 26.7% | 51.7% | 2.7 / 5.1 pts | 6.3 / 7.6 pts |
| Rolling CRMP + Koval | 42.3% | 53.2% | 3.8 / 5.8 pts | 7.4 / 8.6 pts |
| HistGBR | 29.0% | 42.0% | 2.6 / 5.2 pts | 6.4 / 7.7 pts |
| GRU | 30.7% | 43.0% | 2.6 / 5.1 pts | 5.6 / 9.6 pts |
| TCN | 31.4% | 48.7% | 2.8 / 4.7 pts | 6.1 / 10.5 pts |
| Ensemble (50/25/25) | 29.6% | 43.5% | 2.6 / 4.9 pts | 5.7 / 9.1 pts |

![Norne open-loop OPM Flow vs CRMP + Koval comparison](outputs/norne/open_loop_opm_vs_crmp.png)

### Egg Model twin experiment (`v0.9.0`)

To remove the Norne history-match caveat, `v0.9.0` adds an uncontaminated 3D OPM Flow twin experiment on the TU Delft Egg Model (`Realization 0` hidden truth, `Realizations 1..20` prior ensemble, `360` completed report steps `10..3600` on a `10`-day cadence, `T_cut = 2160` days, `1,440`-day blind window `2170..3600`, conserved observed oil **33.1 kSm³**).

#### Mode 1 open-loop (`T_cut = 2160`, frozen injection)

| Model | Oil WAPE (%) | WC MAE (pts) | Field cum. oil err | Cov 80% (Oil / WC) |
| :--- | :---: | :---: | :---: | :---: |
| OPM Oracle-Geology | 7.1% | 0.83 | +1.4% | — |
| OPM Pre-T_cut Posterior (N=20, ESS=1.85) | 35.3% | 1.28 | -11.0% | 8.3% / 10.4% |
| OPM Prior (N=20) | 55.3% | 1.10 | -10.2% | 75.0% / 52.6% |
| Arps DCA | 38.4% | 2.28 | -35.1% | — |
| Last-30d Median | 46.2% | 2.31 | +47.9% | — |
| CRMP + Koval | 83.3% | 2.79 | -67.5% | — |

Pre-`T_cut` importance weighting lowers prior oil error from **55.3% to 35.3%** (ceiling **7.1%** with oracle geology), though weight degeneracy (`ESS = 1.85`, concentrated on `r05` and `r02`) collapses raw ensemble intervals.

![Egg Model Mode 1 open-loop diagnostics](outputs/egg/egg_open_loop_diagnostics.png)

#### Mode 2 rolling & exact `H=90d` parity

- **Rolling full blind window (`33.1 kSm³`):** `Q-HistGBR` leads ML accuracy (**4.2%** at `H=30d`, **6.6%** at `H=90d`), while `Ensemble (50/25/25) CQR+ACI` scores **6.6%** / **13.4%** with calibrated 80% coverage (**87.5% / 79.7%** at `H=30d`, **86.5% / 80.6%** at `H=90d`). Correlated AR(1) Portfolio MC produces **32.0–33.5 kSm³** (`H=30d`, **84.3%** width reduction) and **26.9–34.2 kSm³** (`H=90d`, **67.7%** width reduction), both enclosing **33.1 kSm³** ([egg_portfolio_mc.csv](outputs/egg/egg_portfolio_mc.csv)).
- **Exact `H=90d` matched parity (`n = 64` rows, `3.608 kSm³`):** Comparing pure `lead_days == 90` endpoints on identical `(well, days)` targets gives `Q-HistGBR` **6.5%**, `Last-30d Median` **7.2%**, `Rolling DCA` **9.1%**, `Ensemble (50/25/25) CQR+ACI` **13.6%**, and `OPM Rolling 90d Posterior (exact H=90d)` **38.5%** ([egg_mode2_h90_exact_parity.csv](outputs/egg/egg_mode2_h90_exact_parity.csv)).

#### Zero-shot Chronos-3 (`25M–1.5B`) scaling challenger

All five `chronos-3` checkpoints ran strictly zero-shot with `future_df=None`, regular frequency checks (`freq="10D"` on Egg, `freq="D"` on Volve), and `keep_final_step_only=True` ([foundation_challenger.csv](outputs/tables/foundation_challenger.csv)). Volve evaluates `n = 1,767` active blind well-days (vs. `1,724` lag-anchored rows in `test_scoreboard.csv`). Note that Volve is a pre-2025 public dataset and may appear in foundation-model pretraining corpora, whereas the synthetic Egg twin is strictly unseen.

| Model | Params | Egg 30d Oil / WC | Egg 90d Oil / WC | Volve 30d Oil / WC | Volve 90d Oil / WC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `chronos-3-tiny` | 25M | 4.2% / 0.92 | 6.4% / 0.97 | 22.3% / 4.10 | 30.9% / 7.49 |
| `chronos-3-mini` | 46M | 3.9% / 0.87 | 6.5% / 0.90 | 21.6% / 4.41 | 29.6% / 7.99 |
| `chronos-3-small` | 156M | 3.7% / 0.87 | 6.7% / 0.90 | 21.0% / 4.21 | 28.6% / 7.80 |
| `chronos-3-base` | 473M | 4.7% / 0.86 | 8.4% / 0.87 | 20.3% / 4.03 | 27.1% / 7.62 |
| `chronos-3-large` | 1500M | 3.6% / 0.86 | 6.6% / 0.87 | 19.7% / 4.12 | 27.1% / 7.75 |

![Chronos-3 zero-shot scaling on Egg Model and Volve](outputs/egg/foundation_scaling.png)

### Counterfactual waterflood optimization (`v1.0.0`)

Using strictly pre-`T_cut` observed producer and injector history on Egg Model `Realization 0`, `volve optimize` fits a 32-member chronological block-bootstrap **state-anchored CRMP + Gentil power-law WOR** surrogate and optimizes post-cutoff injection rates under box bounds (`40–120 Sm³/d`) and voidage-preserving equality (`VRR=1`, `sum(I_i) == Q_base`) or water-cost-penalized NPV throttling (`c_w = 0.05`). Every candidate schedule is verified independently in 3D OPM Flow (`pre_tcut_drift_ksm3 = 0.000 kSm³` across all 12 runs; [egg_opt_scoreboard.csv](outputs/egg/egg_opt_scoreboard.csv)).

| Cutoff | Policy (3D OPM Flow verified) | Cum. Oil (`kSm³`) | Delta Oil (`kSm³` / `%`) | Water Delta | Delta NPV (`kSm³`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `T_cut = 2160d` | Frozen Pre-`T_cut` | 33.59 | 0.00 / 0.00% | 0.0% | 0.00 |
| `T_cut = 2160d` | Equal Allocation (`VRR=1`) | 33.21 | -0.37 / -1.12% | +0.04% | -0.39 |
| `T_cut = 2160d` | Deterministic Opt (`point, VRR=1, K=1`) | 33.72 | +0.13 / +0.39% | -0.01% | +0.14 |
| `T_cut = 2160d` | **P90-Aware Opt (`lambda=0.5, VRR=1, K=1`)** | **34.02** | **+0.43 / +1.27%** | **-0.05%** | **+0.45** |
| `T_cut = 2160d` | P90-Aware Staged (`lambda=0.5, VRR=1, K=4`) | 33.96 | +0.37 / +1.11% | -0.04% | +0.39 |
| `T_cut = 2160d` | P90-Aware NPV Opt (`c_w=0.05, K=1`) | 20.17 | -13.42 / -39.95% | **-50.8%** | **+9.35** |
| `T_cut = 1440d` | Frozen Pre-`T_cut` | 65.02 | 0.00 / 0.00% | 0.0% | 0.00 |
| `T_cut = 1440d` | Equal Allocation (`VRR=1`) | 66.15 | +1.14 / +1.75% | -0.09% | +1.19 |
| `T_cut = 1440d` | Deterministic & P90-Aware (`VRR=1, K=1`) | 66.21 | +1.19 / +1.83% | -0.09% | +1.25 |
| `T_cut = 1440d` | **P90-Aware Staged (`lambda=0.5, VRR=1, K=4`)** | **66.31** | **+1.29 / +1.98%** | **-0.10%** | **+1.35** |
| `T_cut = 1440d` | P90-Aware NPV Opt (`c_w=0.05, K=1`) | 45.26 | -19.76 / -30.39% | **-50.8%** | **+13.65** |

![Egg Model 3D OPM Flow counterfactual waterflood optimization](outputs/egg/egg_opt_diagnostics.png)

*Caveat: While the 0D surrogate tracks 4-year frozen baseline cumulative oil closely (`33.02` vs. `33.59 kSm³` at `2160d`) and picks winning reallocation directions on both cutoffs, it overestimates the magnitude of `VRR=1` incremental oil (`+1.84` vs. `+0.43 kSm³` at `2160d`) because 0D models omit 3D sweep heterogeneity—underscoring why independent 3D OPM Flow grading is required.*

See [docs/RESULTS.md](docs/RESULTS.md) for per-well tables, cross-validation logs, equations, and full diagnostics.

## Quick start

Install dependencies and the package in editable mode, then run the CI-safe test suite on Windows PowerShell:

```powershell
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps --no-build-isolation
$env:VOLVE_SKIP_REAL_DATA="1"; python -m pytest -v
```

On Linux/macOS:

```bash
VOLVE_SKIP_REAL_DATA=1 python -m pytest -v
```

### Bring your own field (`volve forecast` / `volve optimize`)

Run zero-leakage probabilistic forecasting or risk-adjusted injection optimization directly on any daily or multi-day field CSV (see [docs/CUSTOM_FIELD.md](docs/CUSTOM_FIELD.md) for schemas, aliases, and the Python API):

```powershell
volve forecast --csv producers.csv --injectors-csv injectors.csv --cutoff 2024-01-01 --horizon 30 --output-dir outputs_custom/forecast
volve optimize --csv producers.csv --injectors-csv injectors.csv --cutoff 2024-01-01 --horizon 1440 --blocks 4 --output-dir outputs_custom/opt
```

The skipped-real-data test command and `python -m volve.norne_benchmark` run on a fresh clone, while `--skip-train` requires prior model checkpoints in `models/`.

With `Volve production data.xlsx` placed in `data/raw/`, run all 197 tests and regenerate cached post-processing tables or evaluations without retraining.

```powershell
python -m pytest -v
python -m volve.cli --steps calendar_oil portfolio_mc --skip-train
python -m volve.cli --steps eval calibrate --skip-train
```

## Reproduce

The commands below rerun the full Volve training pipeline and the Norne monthly benchmark from raw inputs.

```powershell
python -u -m volve.cli --steps physics cv train eval calibrate portfolio_mc importance horizons --resume
python -m volve.norne_benchmark
```

For GPU training and OPM Flow runs, use the active Colab notebooks in `notebooks/`: `volve_cv.ipynb`, `volve_train.ipynb`, `norne_opm_benchmark.ipynb`, `egg_opm_benchmark_v090.ipynb`, `egg_ml_and_foundation_v090.ipynb`, and `egg_counterfactual_opt_v100.ipynb`.

```text
.
├── src/volve/      # Data, physics, models, calibration, adapter, optimizer, OPM helpers, CLI
├── tests/          # Leakage, physics, calibration, adapter, optimizer, public API, and drift tests
├── notebooks/      # Active Colab notebooks for CV, training, OPM Flow, and counterfactual opt
├── outputs/        # Saved CSV scoreboards, figures, Norne, and egg/ outputs
├── docs/           # Detailed results reference (RESULTS.md) and custom field guide (CUSTOM_FIELD.md)
├── data/raw/       # Place Volve production data.xlsx here (gitignored)
├── models/         # Cached checkpoints and scalers (gitignored)
├── CITATION.cff    # Citation metadata (CFF 1.2.0)
├── LICENSE         # MIT License for source code
├── pyproject.toml  # Package metadata (v1.0.0)
└── requirements.txt
```

## Data

The Volve daily production dataset (2008–2016) was released by Equinor and the former Volve licence partners under the [Volve data licence](https://www.equinor.com/energy/volve-data-sharing). Download `Volve production data.xlsx` and place it in `data/raw/`. The raw Excel file is gitignored and not redistributed in this repository. Verified file details: `2,342,595` bytes, SHA-256 `514d4e38763e09be7fbad12313429909b9799b1a6ec999bf5f36e0df1b6c9cae`.

The Norne benchmark uses `NORNE_ATW2013.DATA`, originally released by Equinor (Statoil) and the Norne licence partners and distributed through [OPM open datasets](https://github.com/OPM/opm-data) under the Open Database License (ODbL 1.0) and Database Contents License (DbCL 1.0). The derived monthly tables tracked in `outputs/norne/observed_monthly.csv` and `outputs/norne/injector_monthly.csv` are attributed to Equinor (Statoil), the Norne licence partners, and OPM, and remain licensed under ODbL 1.0 and DbCL 1.0 (Share-Alike).

The Egg Model twin-experiment benchmark uses the TU Delft Egg Model dataset (`Egg_Model_Data_Files_v2`, Jansen et al., 2014, [doi:10.4121/uuid:916c86cd-3558-4672-829a-105c62985ab2](https://doi.org/10.4121/uuid:916c86cd-3558-4672-829a-105c62985ab2)). Raw `.DATA`/`.INC` simulation decks are gitignored and fetched at runtime on Colab; only lightweight derived CSV scoreboards and diagnostic PNGs are tracked in `outputs/egg/`.

## Method

- **Ensemble:** The ensemble combines a GRU (50%), a causal dilated TCN (25%), and a histogram gradient boosting model (25%).
- **Physics:** CRMP estimates injector-to-producer liquid support, and Koval estimates water cut from cumulative water throughput. Both hold injection at each injector's trailing 30-day average rate over the forecast horizon.
- **Feature routing:** The 7-day and 30-day forecasts use standard well features. The 90-day forecast adds CRMP and Koval estimates with decoupled targets, a bounded `±0.15` Koval-residual water-cut head, and `[0.25, 0.25, 0.50]` GBR-heavy water-cut blend weights, selected strictly by expanding pre-cutoff cross-validation (`< 2015-06-01`).
- **Cutoff and calibration:** All fitting, scaling, and model selection use training targets strictly before June 2015. Later data is used for testing. Only the interval calibration updates from test-period data, after each outcome is observed.
- **Uncertainty and cumulative totals:** The ensemble predicts the 10th, 50th, and 90th percentiles (P90, P50, P10). The outer two form a raw 80% prediction interval, and CQR + ACI adjusts its width online using only forecasts whose target dates have passed. Active-day Monte Carlo draws 2,000 multi-well paths from pre-cutoff residual correlation and persistence (`gaussian_ar1_bias`), and coupled calendar-day Monte Carlo combines those rate paths with joint 14-day uptime residual blocks and a persistent well-level uptime-error term (`moving_block_uptime`).
- **Calendar-day oil:** The workflow multiplies the ensemble's producing-day rate by the well's average uptime over the previous 60 days, which beat tree-based classifiers in pre-cutoff cross-validation.

## Limitations

- **Shut-ins:** Replacing predicted uptime with actual uptime reduces cumulative calendar-day oil error on `15/9-F-15 D` by 87.7%, showing that shut-ins dominate its volume error. Well `15/9-F-1 C` was on stream for 44.4% of the test period, and its 30-day producing-day oil WAPE is 39.1%. In the coupled calendar-day Monte Carlo interval, `15/9-F-14` falls outside P90–P10 after its uptime dropped from 96.3% pre-cutoff average to 84.7%.
- **Gauge, anomaly, and well rules:** Well `15/9-F-12` lost its downhole pressure gauge after 2010-10-11; surface sensors plus a missing-gauge flag keep all 2,798 active days, and CRMP sets `J_bhp = 0`. Verified `+8,000 Sm³` water-spike anomalies on `15/9-F-12` (`2008-05-24` and `2008-05-25`) mask `BORE_WAT_VOL`, `wat_24h`, and `water_cut` to `NaN` while retaining the rows and oil rates. Well `15/9-F-5` converted from water injector to producer in April 2016 (post-cutoff), so the workflow models it as an injector only.
- **90-day statistical uncertainty:** At 90 days, the promoted bounded `±0.15` Koval-residual / `[0.25, 0.25, 0.50]` GBR-heavy configuration beats the 7d median baseline in point error on both oil (29.2% vs. 31.0%) and water cut (7.3 vs. 7.9 pts), though paired 95% block-bootstrap CIs straddle zero (`-0.02` to `+3.36` pts oil; `-0.16` to `+1.26` pts water cut).
- **Norne OPM history match and small sample:** The public `NORNE_ATW2013.DATA` deck is history-matched across 1997–2006. The rolling monthly benchmark also has only 94 pre-cutoff training steps. `v0.9.0` addresses the history-match caveat with an uncontaminated synthetic Egg Model twin experiment (where `CRMP + Koval` exhibits high-water-cut leverage bias and `ESS = 1.85` reflects prior ensemble degeneracy).
- **Foundation-model pretraining exposure:** While the synthetic Egg Model twin is strictly unseen, Volve is a pre-2025 public dataset that may appear in `chronos-3` pretraining corpora; treat Volve zero-shot scores accordingly.

## License

The source code in this repository is released under the MIT License ([LICENSE](LICENSE)). Source datasets and derived CSV outputs remain subject to their respective source data licences: the Equinor Volve data licence for Volve, ODbL 1.0 / DbCL 1.0 (Share-Alike) for the Norne dataset and the derived Norne CSVs tracked in `outputs/norne/` (`observed_monthly.csv` and `injector_monthly.csv`), attributed to Equinor (Statoil), the Norne licence partners, and OPM, and the TU Delft / 4TU.ResearchData attribution for the Egg Model (`Jansen et al., 2014`, `doi:10.4121/uuid:916c86cd-3558-4672-829a-105c62985ab2`). Optional zero-shot foundation-model checkpoints (`chronos-forecasting`, `amazon/chronos-3-*`) are distributed under the Apache 2.0 License.
