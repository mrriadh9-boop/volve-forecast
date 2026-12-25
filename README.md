# volve-forecast

Multi-well oil rate and water-cut forecasting with 80% uncertainty bands (P90, P50, P10) on the
Equinor Volve field (2008-2016). It also benchmarks the same workflow against the 3D OPM Flow
reservoir simulator on the public Norne field. Every feature, model, and calibration choice is
locked before each test cutoff, so no future data leaks into training or evaluation.

## How It Works

- **Data and strict time cutoff:**
  The Volve blind test starts on `2015-06-01` (1,724 active well-days, 2,226 calendar well-days).
  Every input window ends at `target_date - H` with no future data in scaling, physics, or
  calibration.
- **3-model blend and reservoir physics:**
  Blends Quantile GRU (50%), Causal Dilated TCN (25%), and HistGBR (25%) with CRMP and Koval
  physics baselines. Pre-cutoff CV kept baseline features at 7d/30d and promoted physics
  features at 90d.
- **Adaptive uncertainty bands:**
  Calibrates raw quantiles online with CQR + ACI targeting 80% coverage, and uses correlated
  Monte Carlo with drift-free centering for total-field cumulative bands.
- **Calendar-day booked oil accounting:**
  Multiplies a trailing 60-day uptime persistence forecast by the active-day rate forecast
  across all 2,226 post-cutoff calendar days.

## Volve Results (`>= 2015-06-01`, 1,724 active days)

Error metrics use the equal-weighted mean across wells: per-well WAPE for oil and MAE in
percentage points for water cut. Lower is better.

| Metric | Naive | Rolling DCA | CRMP+Koval | Final Blend |
| :--- | :---: | :---: | :---: | :---: |
| 7d Oil Error (All 5 wells) | 15.1% | - | 16.7% | 13.4% |
| 7d Water Cut Error (All 5 wells) | 3.0 pts | - | 3.0 pts | 2.4 pts |
| 30d Oil Error (All 5 wells) | 20.6% | 19.3% | 21.8% | 17.9% |
| 30d Oil Error (Continuous 4) | 15.7% | 14.7% | 16.7% | 13.1% |
| 30d Water Cut Error (All 5 wells) | 4.0 pts | - | 3.6 pts | 3.3 pts |
| 90d Oil Error (All 5 wells) | 31.0% | - | 35.6% | 28.7% |
| 90d Water Cut Error (All 5 wells) | 7.9 pts | - | 6.3 pts | 9.3 pts |
| 30d 80% Coverage (Oil / WC, CQR+ACI) | - | - | - | 75.7% / 77.9% |
| 30d Active-Day Cum Oil (Actual 722.9 kSm³) | 796.1 (+10.1%) | - | - | 763.6 (+5.6%) |
| 30d Field MC P90-P10 Band | - | - | - | 699.5 - 849.1 kSm³ |
| 30d Booked Calendar Oil (Actual 727.4 kSm³) | 814.9 (+12.0%) | - | - | 788.4 (+8.4%) |

The 30d headline metrics use the 5-seed run (Winkler scores: 1.112 oil, 0.204 WC; raw coverage
was 68.2% oil and 64.8% WC). The field MC band covers the actual total and all 5 wells, and is
69.3% narrower than summing daily bands. Booked calendar oil covers all 2,226 days (mean abs
well error: 12.9% vs. 14.0% Naive). The 7d and 90d rows come from the 3-seed horizon check.
Rolling DCA is evaluated for oil at 30d only.

![CQR+ACI Calibrated 30-Day Forecast](outputs/figures/step6_cqr_calibrated.png)

![Correlated Portfolio Cumulative Monte Carlo](outputs/figures/step6_portfolio_cumulative_mc.png)

## Norne + OPM Flow Cross-Field Check

The Norne benchmark tests 10 scored producers (6 continuous, 4 intermittent) over 15 blind
monthly steps starting `2005-09-01` (`3,450.4 kSm³` observed oil). Mode 1 compares open-loop
forecasts against OPM Flow. Mode 2 runs rolling causal ML using observed monthly rates only.

| Mode & Case | Cont Oil Error (6w) | Cont WC Error (6w) | Field Cum Error | Runtime |
| :--- | :---: | :---: | :---: | :---: |
| Mode 1: OPM Flow (BHP, frozen inj) | 45.5% | 13.3 pts | +12.2% | 240.3 s |
| Mode 1: OPM Flow (BHP, true inj) | 42.9% | 12.8 pts | +1.1% | 255.3 s |
| Mode 1: CRMP+Koval (frozen inj) | 64.9% | 10.0 pts | +13.0% | 0.35 s |
| Mode 1: CRMP+Koval (true inj) | 65.4% | 9.5 pts | +6.9% | 0.39 s |
| Mode 2 (1m): Rolling DCA | 25.8% | 2.7 pts | +3.2% | <0.01 s |
| Mode 2 (1m): ML Blend | 29.6% | 2.6 pts | +6.1% | 18.6 s |
| Mode 2 (3m): Rolling DCA | 45.2% | 6.3 pts | +13.9% | <0.01 s |
| Mode 2 (3m): ML Blend | 43.5% | 5.7 pts | +15.6% | 13.0 s |

OPM Flow leads open-loop oil, while CRMP+Koval runs about 686x faster and lowers continuous-well
water-cut error. Giving OPM Flow the true post-cutoff injection schedule drops cumulative error
from +12.2% to +1.1%, separating schedule uncertainty from reservoir physics. With only 94
pre-cutoff monthly steps, Rolling DCA wins at 1m while ML leads at 3m (HistGBR reaches 42.0%
oil error, and 7 of 8 Monte Carlo bands contain the actual total).

![Norne Mode 1 OPM Flow vs CRMP+Koval](outputs/phase3b_norne/norne_mode1_opm_vs_crmp_field_and_wells.png)

## Key Engineering Notes & Honest Limitations

- `15/9-F-12` lost its downhole pressure gauge after `2010-10-11`. Surface sensors (WHP, WHT,
  choke) plus a missing-gauge flag keep all 2,798 active days, and CRMP sets `J_bhp = 0`.
- `15/9-F-5` converted from water injector to oil producer after the cutoff (`2016-04-11`), so
  it is kept only as an injector and excluded from producer modeling.
- Unpredictable well shut-ins dominate booked-oil error on intermittent wells (`15/9-F-15 D`
  has 94.9% shut-in error share; `15/9-F-1 C` has 44.4% actual uptime), so trailing 60-day
  persistence beats tabular ML classifiers on uptime.
- At 90 days, physics features cut oil error (`28.7%` vs. `31.0%` Naive), while the neural
  water-cut head over-corrects (`9.3 pts` vs. `7.9` Naive; HistGBR `7.1` and standalone Koval
  `6.3` both beat Naive). This was left unchanged to avoid tuning on the test set.
- See [docs/RESULTS.md](docs/RESULTS.md) for all per-well tables, cross-validation logs,
  equations, compute timings, and limitations.

## Quickstart & Repo Layout

Download `Volve production data.xlsx` from the Equinor Volve Data Village and place it in
`data/raw/Volve production data.xlsx`.

```powershell
python -m pip install -e . --no-deps --no-build-isolation
python -m pytest -v
python -u -m volve.cli --steps physics phase3_cv phase3_train eval calibrate portfolio_mc step7a step7b handoff --resume
python -m volve.norne_benchmark
```

Set `VOLVE_SKIP_REAL_DATA=1` to run tests without the Excel file. Heavy multi-seed training and
OPM Flow runs use the active notebooks in `notebooks/`.

```text
.
├── src/volve/      # Data, physics, ML, calibration, OPM, and CLI code
├── tests/          # Leakage, calibration, physics, uptime, and Norne tests
├── notebooks/      # Active Colab runners (older ones in notebooks/archive/)
├── outputs/        # Saved CSV scoreboards, figures, and Norne outputs
├── docs/           # RESULTS.md, PROJECT_STATE.md, and archive/ sprint logs
├── data/raw/       # Place Volve production data.xlsx here (gitignored)
├── models/         # Cached checkpoints and scalers (gitignored)
├── pyproject.toml  # Package metadata (v0.6.0)
└── requirements.txt
```
