# volve-forecast

[![CI](https://github.com/mrriadh9-boop/volve-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/mrriadh9-boop/volve-forecast/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

`volve-forecast` forecasts daily oil rate and water cut (water fraction) 7, 30, and 90 days ahead for individual offshore wells, with 80% uncertainty ranges to support production planning, water-handling capacity, and well-intervention decisions. On the Volve test split starting June 2015, it beats a **7-day trailing active-median baseline** (`anchor_oil`, not a single-day carry-forward) on oil rate across all three horizons (**17.9% vs. 20.6%** WAPE at 30 days; **+2.65 percentage points improvement, 95% paired block-bootstrap CI: +1.58 to +3.80 pts**) and reaches **75.7% / 77.9%** calibrated coverage on 80% intervals. Honest caveats apply: 90-day water cut trails the baseline (9.3 vs. 7.9 pts), unpredictable well shut-ins dominate calendar-day volume errors, and the same workflow is benchmarked against the 3D OPM Flow simulator on Norne.

## Results

On the Volve test split starting 2015-06-01 (1,724 producing well-days, 2,226 calendar well-days), the ensemble lowers producing-day oil error across all three horizons. Error metrics give equal weight to each well, using WAPE for oil and mean absolute error in percentage points for water cut. Lower is better.

| Horizon | Metric (all 5 wells) | 7d median baseline | CRMP + Koval | Ensemble |
| :--- | :--- | :---: | :---: | :---: |
| 7 days | Oil WAPE (%) | 15.1% | 16.7% | 13.4% |
| 7 days | Water cut MAE (pts) | 3.0 | 3.0 | 2.4 |
| 30 days | Oil WAPE (%) | 20.6% | 21.8% | 17.9% |
| 30 days | Water cut MAE (pts) | 4.0 | 3.6 | 3.3 |
| 90 days | Oil WAPE (%) | 31.0% | 35.6% | 28.7% |
| 90 days | Water cut MAE (pts) | 7.9 | 6.3 | 9.3 |

The 30-day rows come from the 5-seed run, while the 7-day and 90-day rows come from the 3-seed horizon check. Across the 4 continuous wells at 30 days, the ensemble scores 13.1% oil WAPE compared with 15.7% for the 7d median baseline (each well's 7-day trailing active median, `anchor_oil`). Rolling decline curve analysis at 30 days scores 19.3% across all 5 wells and 14.7% across the 4 continuous wells.

After online CQR + ACI calibration, 30-day 80% prediction interval coverage reaches 75.7% for oil and 77.9% for water cut. Raw coverage before calibration was 68.2% for oil and 64.8% for water cut, and calibrated Winkler scores are 1.112 for oil and 0.204 for water cut. Reaching that coverage roughly doubles average interval width: oil widens from 151.9 to 300.0 Sm³/d, and water cut widens from 6.8 to 12.7 pts ([calibration_scoreboard.csv](outputs/tables/calibration_scoreboard.csv)).

Predicted active-day cumulative field oil totals 763.6 kSm³ against 722.9 kSm³ actual (+5.6%). The simulated Monte Carlo P90–P10 range is 699.5–849.1 kSm³, which is 69.3% narrower than summing daily bounds and encloses all 5 wells. Across all 2,226 calendar well-days, 30-day calendar-day oil totals 788.4 kSm³ against 727.4 kSm³ actual (+8.4%), with a mean absolute well error of 12.9% versus 14.0% for the 7d median baseline.

Row-level audit files: [calibrated_predictions.csv](outputs/tables/calibrated_predictions.csv) (1,724 row-level predictions and calibrated intervals) and [bootstrap_cis.csv](outputs/tables/bootstrap_cis.csv) (paired and absolute block-bootstrap CIs).

![Calibrated 30-day highlight for 15/9-F-12 and 15/9-F-1 C](outputs/figures/cqr_highlight.png)

![Correlated Monte Carlo cumulative active-day field oil](outputs/figures/cumulative_mc.png)

### Norne benchmark

The benchmark adapts the workflow to monthly data from 10 Norne producers over 15 months from September 2005 (3,450.4 kSm³ observed oil).

#### Open-loop, 15 months, injection frozen

OPM Flow 3D produces the lowest open-loop oil error, while CRMP + Koval runs in a fraction of a second. CRMP + Koval lowers water-cut error on the 6 continuous wells (10.0 vs. 13.3 pts), while OPM Flow leads across all 10 wells (11.9 vs. 18.3 pts). Oil and `WC (6w)` columns cover the 6 continuous wells (`B-2H`, `B-4DH`, `D-1CH`, `D-2H`, `E-1H`, `E-3CH`).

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

The skipped-real-data test command and `python -m volve.norne_benchmark` run on a fresh clone, while `--skip-train` requires prior model checkpoints in `models/`.

With `Volve production data.xlsx` placed in `data/raw/`, run all 124 tests and regenerate cached post-processing tables or evaluations without retraining.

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

For GPU training and OPM Flow runs, use the active Colab notebooks in `notebooks/`: `volve_cv.ipynb`, `volve_train.ipynb`, and `norne_opm_benchmark.ipynb`.

```text
.
├── src/volve/      # Data, physics, models, calibration, OPM helpers, CLI
├── tests/          # Leakage, physics, calibration, uptime, Norne, and README tests
├── notebooks/      # Active Colab notebooks for CV, training, and OPM Flow
├── outputs/        # Saved CSV scoreboards, figures, and Norne outputs
├── docs/           # Detailed results reference (RESULTS.md)
├── data/raw/       # Place Volve production data.xlsx here (gitignored)
├── models/         # Cached checkpoints and scalers (gitignored)
├── CITATION.cff    # Citation metadata (CFF 1.2.0)
├── LICENSE         # MIT License for source code
├── pyproject.toml  # Package metadata (v0.7.0)
└── requirements.txt
```

## Data

The Volve daily production dataset (2008–2016) was released by Equinor and the former Volve licence partners under the [Volve data licence](https://www.equinor.com/energy/volve-data-sharing). Download `Volve production data.xlsx` and place it in `data/raw/`. The raw Excel file is gitignored and not redistributed in this repository. Verified file details: `2,342,595` bytes, SHA-256 `514d4e38763e09be7fbad12313429909b9799b1a6ec999bf5f36e0df1b6c9cae`.

The Norne benchmark uses `NORNE_ATW2013.DATA`, originally released by Equinor (Statoil) and the Norne licence partners and distributed through [OPM open datasets](https://github.com/OPM/opm-data) under the Open Database License (ODbL 1.0) and Database Contents License (DbCL 1.0). The derived monthly tables tracked in `outputs/norne/observed_monthly.csv` and `outputs/norne/injector_monthly.csv` are attributed to Equinor (Statoil), the Norne licence partners, and OPM, and remain licensed under ODbL 1.0 and DbCL 1.0 (Share-Alike).

## Method

- **Ensemble:** The ensemble combines a GRU (50%), a causal dilated TCN (25%), and a histogram gradient boosting model (25%).
- **Physics:** CRMP estimates injector-to-producer liquid support, and Koval estimates water cut from cumulative water throughput. Both hold injection at each injector's trailing 30-day average rate over the forecast horizon.
- **Feature routing:** The 7-day and 30-day forecasts use standard well features. The 90-day forecast adds CRMP and Koval estimates, selected by expanding time-ordered cross-validation before the cutoff.
- **Cutoff and calibration:** All fitting, scaling, and model selection use training targets strictly before June 2015. Later data is used for testing. Only the interval calibration updates from test-period data, after each outcome is observed.
- **Uncertainty and cumulative totals:** The ensemble predicts the 10th, 50th, and 90th percentiles (P90, P50, P10). The outer two form a raw 80% prediction interval, and CQR + ACI adjusts its width online using only forecasts whose target dates have passed. Summing daily bounds overstates uncertainty in cumulative field oil, so a Monte Carlo simulation draws 2,000 multi-well paths using cross-well error correlation and error persistence fitted on pre-cutoff cross-validation residuals.
- **Calendar-day oil:** The workflow multiplies the ensemble's producing-day rate by the well's average uptime over the previous 60 days, which beat tree-based classifiers in pre-cutoff cross-validation.

## Limitations

- **Shut-ins:** Replacing predicted uptime with actual uptime reduces cumulative calendar-day oil error on `15/9-F-15 D` by 94.9%, showing that shut-ins dominate its volume error. Well `15/9-F-1 C` was on stream for 44.4% of the test period, and its 30-day producing-day oil WAPE is 37.0%.
- **Gauge and well rules:** Well `15/9-F-12` lost its downhole pressure gauge after 2010-10-11. Surface sensors plus a missing-gauge flag keep all 2,798 active days, and CRMP sets `J_bhp = 0`. Well `15/9-F-5` converted from water injector to producer in April 2016 (post-cutoff), so the workflow models it as an injector only.
- **90-day water cut:** At 90 days, the promoted physics-assisted ensemble improves oil WAPE (28.7% vs. 31.0% baseline), while the neural water-cut head over-extrapolates (9.3 vs. 7.9 baseline percentage points; standalone Koval reaches 6.3). This configuration was kept unchanged to avoid test-set tuning.
- **Norne OPM history match and small sample:** The public `NORNE_ATW2013.DATA` deck is history-matched across 1997–2006. The rolling monthly benchmark also has only 94 pre-cutoff training steps.

## License

The source code in this repository is released under the MIT License ([LICENSE](LICENSE)). Source datasets and derived CSV outputs remain subject to their respective source data licences: the Equinor Volve data licence for Volve, and ODbL 1.0 / DbCL 1.0 (Share-Alike) for the Norne dataset and the derived Norne CSVs tracked in `outputs/norne/` (`observed_monthly.csv` and `injector_monthly.csv`), attributed to Equinor (Statoil), the Norne licence partners, and OPM.
