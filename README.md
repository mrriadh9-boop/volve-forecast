# volve-forecast

[![CI](https://github.com/mrriadh9-boop/volve-forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/mrriadh9-boop/volve-forecast/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![Python 3.10 | 3.12](https://img.shields.io/badge/Python-3.10%20%7C%203.12-blue.svg)](pyproject.toml) [![GitHub Release](https://img.shields.io/github/v/release/mrriadh9-boop/volve-forecast)](https://github.com/mrriadh9-boop/volve-forecast/releases)

[Docs Index](docs/README.md) · [Full Results](docs/RESULTS.md) · [Custom Field CSV](docs/CUSTOM_FIELD.md) · [Architecture](docs/ARCHITECTURE.md) · [Design Decisions](docs/DECISIONS.md)

Probabilistic oil-rate and water-cut forecasting plus counterfactual waterflood optimization for offshore production fields, benchmarked on Volve, Norne, and the Egg Model.

- **Calibrated multi-horizon forecasts:** 7-, 30-, and 90-day P10/P50/P90 predictions with online conformalized quantile regression (CQR) 80% bands and correlated field Monte Carlo totals.
- **Any-field CLI:** `volve forecast` and `volve optimize` run on arbitrary daily or multi-day producer/injector CSVs without Volve-specific hardcoding.
- **3D-verified waterflood optimization:** state-anchored analytical injection reallocation graded independently in 3D OPM Flow reservoir simulations.

**Honest bottom line:** gains over a simple baseline on Volve are modest, simpler baselines or zero-shot foundation models often win on new fields, and unexpected well shut-ins dominate calendar-day volume error.

```mermaid
flowchart LR
    A["Inputs (Field CSV / Volve / Norne / Egg)"] --> B["Forecast & Calibrate (CQR+ACI, MC)"]
    B --> C["Optimize (CRMP + Gentil WOR, CVaR)"]
    C --> D["Optional 3D Check (OPM Flow)"]
```

## Quick start

Tested with Python 3.12.3, torch 2.6.0, numpy 2.1.2, pandas 3.0.0, scikit-learn 1.8.0, and scipy 1.17.0.

```bash
python -m pip install -e ".[dev]"
volve --help
VOLVE_SKIP_REAL_DATA=1 python -m pytest -v
```

For a CPU-only PyTorch build, install it first with `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`. Add `.[foundation]` for Chronos-3.

Run on any daily or multi-day field CSV (schemas in [docs/CUSTOM_FIELD.md](docs/CUSTOM_FIELD.md)):

```bash
volve forecast \
  --csv producers.csv \
  --injectors-csv injectors.csv \
  --cutoff 2024-01-01 \
  --horizon 30 \
  --output-dir outputs_custom/forecast

volve optimize \
  --csv producers.csv \
  --injectors-csv injectors.csv \
  --cutoff 2024-01-01 \
  --horizon 1440 \
  --blocks 4 \
  --output-dir outputs_custom/opt
```

<details>
<summary>Windows PowerShell commands</summary>

```powershell
python -m pip install -e ".[dev]"
volve --help
$env:VOLVE_SKIP_REAL_DATA="1"; python -m pytest -v

volve forecast `
  --csv producers.csv `
  --injectors-csv injectors.csv `
  --cutoff 2024-01-01 `
  --horizon 30 `
  --output-dir outputs_custom/forecast

volve optimize `
  --csv producers.csv `
  --injectors-csv injectors.csv `
  --cutoff 2024-01-01 `
  --horizon 1440 `
  --blocks 4 `
  --output-dir outputs_custom/opt
```

</details>

<details>
<summary>Full Volve / Norne reruns and Colab benchmark notebooks</summary>

With `Volve production data.xlsx` in `data/raw/`, rerun the full Volve pipeline and the Norne benchmark:

```bash
python -u -m volve.cli --steps physics cv train eval calibrate portfolio_mc importance horizons --resume
python -m volve.norne_benchmark
```

Colab notebooks in `notebooks/` (see execution matrix in [docs/README.md](docs/README.md)):

- `notebooks/volve_cv.ipynb`
- `notebooks/volve_train.ipynb`
- `notebooks/norne_opm_benchmark.ipynb`
- `notebooks/egg_opm_benchmark.ipynb`
- `notebooks/egg_ml_and_foundation.ipynb`
- `notebooks/egg_counterfactual_opt.ipynb`

</details>

## Volve results

Test split from 2015-06-01 (1,724 producing well-days, 2,226 calendar well-days). Oil error is weighted absolute percentage error (WAPE); water cut error is mean absolute error in percentage points. Each well has equal weight and lower is better. The baseline is each well's trailing 7-day active median (`anchor_oil`), compared against rolling decline curve analysis (DCA), capacitance-resistance model for producers (CRMP) coupled with the Koval fractional-flow water-cut model (Koval), and the 3-model ensemble.

![Calibrated 30-day highlight for 15/9-F-12 and 15/9-F-1 C](outputs/figures/cqr_highlight.png)

| Horizon | Metric (all 5 wells) | 7d median baseline | Rolling DCA | CRMP + Koval | Ensemble |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 7 days | Oil WAPE (%) | 15.1% | — | 16.7% | 13.5% |
| 7 days | Water cut MAE (pts) | 3.0 | — | 3.0 | 2.3 |
| 30 days | Oil WAPE (%) | 20.6% | 19.3% | 21.8% | 18.3% |
| 30 days | Water cut MAE (pts) | 4.0 | — | 3.6 | 3.2 |
| 90 days | Oil WAPE (%) | 31.0% | — | 35.6% | 29.2% |
| 90 days | Water cut MAE (pts) | 7.9 | — | 6.3 | 7.3 |

- **30-day margin:** ensemble 18.35% vs. baseline 20.56%, **+2.21 pts**, 95% paired block-bootstrap CI **+0.98 to +3.54 pts**. On the 4 continuous wells the ensemble scores 13.2% vs. 15.7% (baseline) and 14.7% (rolling DCA).
- **Calibration:** 30-day 80% CQR coverage rises from 68.0% to 76.6% for oil and from 68.7% to 79.0% for water cut. Mean band width grows 1.96x for oil (159.5 to 312.2 Sm³/d) and 1.70x for water cut (7.4 to 12.6 pts).
- **Cumulative & calendar oil:** active-day total is 766.3 kSm³ vs. 722.9 kSm³ actual (+6.0%), with a Monte Carlo band of 696.9–858.8 kSm³ (68.1% narrower than summed daily bounds). Calendar-day deterministic two-stage oil is 792.0 kSm³ vs. 727.4 kSm³ booked (+8.9%; mean absolute well error 14.1% vs. 14.0% baseline), and the coupled Monte Carlo P50 (798.5 kSm³) spans 689.0–919.7 kSm³ (covering 4 of 5 wells, missing `15/9-F-14`).

<details>
<summary>90-day revision details and 5-origin backtest breakdown</summary>

- **90 days:** CIs straddle zero (`-0.02` to `+3.36` pts oil; `-0.16` to `+1.26` pts water cut). The `7.3 vs. 7.9 pts` water-cut result comes from a post-revision exploratory configuration (bounded `±0.15` Koval residual head) added after `v0.7.0` lost at 9.27 pts. It traded 0.54 pts of 90-day oil WAPE (28.66% to 29.20%) and was selected on pre-cutoff validation only. See [docs/DECISIONS.md](docs/DECISIONS.md).
- **5-origin expanding backtest:** the ensemble wins 4/5 origins on oil and 5/5 on water cut. Two origins overlap the pre-cutoff CV windows, one (`2014-03`) is an independent pre-cutoff origin, and two are halves of the `>= 2015-06-01` blind window, so the origins are not five independent tests.

</details>

## Norne (monthly, 10 producers, 3,450.4 kSm³ observed oil)

The public Norne deck is history-matched to 1997–2006, so it likely contains test-period information.

| Open-loop, 15 months, frozen injection | Oil WAPE (6 wells) | WC 6w (pts) | WC All-10 (pts) | Field cum. oil error | Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: |
| OPM Flow 3D | 45.5% | 13.3 | 11.9 | +12.2% | 240.3 s |
| CRMP + Koval | 64.9% | 10.0 | 18.3 | +13.0% | 0.35 s |

With actual post-cutoff injection, OPM Flow's field oil error drops to +1.1%. In the rolling monthly test (94 training months), **Rolling DCA wins 1-month oil (25.8%)** against the 29.6% ensemble. At 3 months HistGBR (42.0%) and GRU (43.0%) edge out the 43.5% ensemble, and GRU leads continuous water cut (5.6 pts). Rolling DCA scores 45.2% at 3 months.

## Egg Model twin experiment and Chronos-3

Egg `Realization 0` is hidden truth, `Realizations 1..20` are the prior ensemble, `T_cut = 2160` days, and the blind window holds 33.1 kSm³ of oil. Open-loop oil WAPE: OPM Oracle-Geology 7.1%, OPM Pre-T_cut Posterior 35.3% (effective sample size, ESS = 1.85), OPM Prior 55.3%, Arps DCA 38.4%, CRMP + Koval 83.3%.

In rolling forecasts at 30 / 90 days, `Q-HistGBR` leads with 4.2% / 6.6% oil WAPE, `Last-30d Median` is close, and the 3-model ensemble scores 6.6% / 13.4%, about 2x worse (though better calibrated). Portfolio Monte Carlo ranges are 32.0–33.5 kSm³ (30d) and 26.9–34.2 kSm³ (90d). On exact 90-day matched rows, `Q-HistGBR` scores 6.5%, the ensemble 13.6%, and the OPM rolling posterior 38.5%.

Zero-shot `chronos-3` (25M–1.5B, optional `[foundation]` extra) matches or beats the ensemble on Egg: tiny 4.2%, base 4.7%, large 3.6% 30-day oil WAPE. On Volve it trails the ensemble at 30 days (tiny 22.3%, large 19.7%) and scores 27.1% at 90 days for base and large. Volve may appear in its pretraining data.

## Counterfactual waterflood optimization (`v1.0.0`)

`volve optimize` fits a 32-member bootstrap CRMP + Gentil water-oil ratio (WOR) surrogate on pre-cutoff history only, reallocates injection within 40–120 Sm³/d bounds under voidage replacement ratio = 1 (VRR=1) or economic water-cost constraints, and grades every schedule in 3D OPM Flow (pre-cutoff drift 0.000 kSm³ across all 12 runs).

| Cutoff | Policy (3D OPM Flow verified) | Cum. oil (kSm³) | Delta oil (kSm³ / %) | Delta NPV (kSm³) |
| :--- | :--- | :---: | :---: | :---: |
| 2160d | Frozen pre-cutoff | 33.59 | 0.00 / 0.00% | 0.00 |
| 2160d | P90-aware, VRR=1, K=1 | 34.02 | +0.43 / +1.27% | +0.45 |
| 2160d | P90-aware NPV (`c_w=0.05`) | 20.17 | -13.42 / -39.95% | +9.35 |
| 1440d | Frozen pre-cutoff | 65.02 | 0.00 / 0.00% | 0.00 |
| 1440d | P90-aware staged, VRR=1, K=4 | 66.31 | +1.29 / +1.98% | +1.35 |
| 1440d | P90-aware NPV (`c_w=0.05`) | 45.26 | -19.76 / -30.39% | +13.65 |

The NPV policy (`c_w=0.05`) clamps all injectors to `40 Sm³/d`, cutting produced water by -50.8% at the cost of oil. At `1440d`, `Equal Allocation` alone captures 88.1% (`+1.14 kSm³`) of the `K=4` gain. The 0D surrogate overstates the VRR=1 gain (+1.84 vs. +0.43 kSm³ at 2160d), which is why the 3D check is required.

![Egg Model 3D OPM Flow counterfactual waterflood optimization](outputs/egg/egg_opt_diagnostics.png)

Full tables, equations, and diagnostics: [docs/RESULTS.md](docs/RESULTS.md). Custom CSV guide: [docs/CUSTOM_FIELD.md](docs/CUSTOM_FIELD.md). Module map: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Trade-offs and rejected ideas: [docs/DECISIONS.md](docs/DECISIONS.md).

## Method and limitations

- **Models:** GRU (50%), causal dilated TCN (25%), and histogram gradient boosting (25%) predict P10/P50/P90; CRMP and Koval add physics features at 90 days.
- **Cutoff discipline:** all fitting, scaling, and selection use targets before 2015-06-01. Only interval calibration updates on test data, after outcomes are observed.
- **Shut-ins:** calendar-day oil multiplies the producing-day rate by trailing 60-day average uptime. Using actual uptime cuts `15/9-F-15 D` calendar error by 87.7%, and `15/9-F-1 C` was on stream only 44.4% of the test period.
- **Data quirks:** `15/9-F-12` lost its pressure gauge after 2010-10-11. Two `+8,000 Sm³` water spikes (2008-05-24/25) are masked to `NaN`. `15/9-F-5` becomes a producer after the cutoff, so it is modeled as an injector only.
- **Caveats:** the Norne deck is history-matched, the monthly test has few training months, and Volve may be in `chronos-3` pretraining data.

## Data

The Volve daily production dataset (2008–2016) was released by Equinor and the former Volve license partners under the [Volve data licence](https://www.equinor.com/energy/volve-data-sharing). Download `Volve production data.xlsx` and place it in `data/raw/`. The file is gitignored and not redistributed. Verified file details: `2,342,595` bytes, SHA-256 `514d4e38763e09be7fbad12313429909b9799b1a6ec999bf5f36e0df1b6c9cae`.

The Norne benchmark uses `NORNE_ATW2013.DATA`, originally released by Equinor (Statoil) and the Norne license partners and distributed through [OPM open datasets](https://github.com/OPM/opm-data) under the Open Database License (ODbL 1.0) and Database Contents License (DbCL 1.0). The derived monthly tables tracked in `outputs/norne/observed_monthly.csv`, `outputs/norne/injector_monthly.csv`, and `outputs/norne/frozen_controls.csv` are attributed to Equinor (Statoil), the Norne license partners, and OPM, and remain licensed under ODbL 1.0 and DbCL 1.0 (Share-Alike).

The Egg Model benchmark uses the TU Delft Egg Model dataset (`Egg_Model_Data_Files_v2`, Jansen et al., 2014, [doi:10.4121/uuid:916c86cd-3558-4672-829a-105c62985ab2](https://doi.org/10.4121/uuid:916c86cd-3558-4672-829a-105c62985ab2)). Raw `.DATA`/`.INC` decks are gitignored and fetched at runtime on Colab; only derived CSV scoreboards and diagnostic PNGs are tracked in `outputs/egg/`.

## License

The source code is released under the MIT License ([LICENSE](LICENSE)). Source datasets and derived CSV outputs remain subject to their source licenses: the Equinor Volve data licence, ODbL 1.0 / DbCL 1.0 (Share-Alike) for Norne and the derived Norne CSVs in `outputs/norne/` (attributed to Equinor (Statoil), the Norne license partners, and OPM), and TU Delft / 4TU.ResearchData attribution for the Egg Model (`Jansen et al., 2014`, `doi:10.4121/uuid:916c86cd-3558-4672-829a-105c62985ab2`). Optional zero-shot checkpoints (`chronos-forecasting`, `amazon/chronos-3-*`) are distributed under the Apache 2.0 License.
