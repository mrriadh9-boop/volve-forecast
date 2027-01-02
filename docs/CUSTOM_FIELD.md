# Bring Your Own Field Guide

[Docs Index](README.md) · [Results](RESULTS.md) · [Architecture](ARCHITECTURE.md) · [Decisions](DECISIONS.md)

`volve forecast` provides probabilistic forecasting with online CQR + ACI calibration and correlated Portfolio Monte Carlo; `volve optimize` provides state-anchored, risk-adjusted injection allocation. Both accept arbitrary multi-well production and injection CSVs. Volve-specific well names, gauge rules, and anomaly filters apply only when configured through `FieldSchema`.

> **CLI vs. benchmark notebooks:** The local CLI needs no GPU or OPM Flow installation. The 6 Colab notebooks in `notebooks/`, listed in [docs/README.md](README.md), reproduce the frozen Volve, Norne, and Egg benchmark artifacts.

```mermaid
flowchart LR
    A["producers.csv (+ injectors.csv)"] --> B["load_field_csv (Alias Match & Cadence)"]
    B --> C["volve forecast (ML + CQR+ACI + MC)"]
    B --> D["volve optimize (CRMP + Gentil WOR + CVaR)"]
    C --> E["calibrated_predictions, scoreboards, portfolio_mc"]
    D --> F["optimal_schedule, connectivity_bootstrap, summary"]
```

## Expected CSV Schemas

You can supply either:

1. **Separate CSVs:** a producers table (`--csv producers.csv`) plus an optional injectors table (`--injectors-csv injectors.csv`).
2. **A single unified long CSV:** both producers and injectors in one file (`--csv field.csv`), separated by a role column (e.g., `role` / `flow_kind` containing `producer` / `injector`) or non-zero water injection rows.

### Column Resolution & Supported Aliases

Column matching is case-insensitive and can be overridden explicitly via CLI flags (`--date-col`, `--well-col`, `--oil-col`, `--water-col`, `--inj-col`, `--role-col`, `--on-stream-col`, `--bhp-col`) or `FieldSchema(...)`.

| Canonical field | Required | Built-in case-insensitive aliases |
| :--- | :---: | :--- |
| Date | Yes | `date`, `dateprd`, `timestamp`, `time`, `datetime`, `prod_date` |
| Well ID | Yes | `well`, `npd_well_bore_name`, `well_name`, `well_id`, `bore_name`, `wellbore` |
| Oil rate / volume | Yes | `oil`, `oil_rate`, `oil_rate_sm3d`, `oil_vol`, `bore_oil_vol`, `wopr`, `q_oil` |
| Water rate / volume | Yes* | `water`, `water_rate`, `wat_rate_sm3d`, `water_vol`, `bore_wat_vol`, `wwpr`, `q_water`, `q_wat` |
| Water cut (fraction `[0, 1]`) | Optional* | `water_cut`, `wc`, `wc_frac`, `wwct`, `wct` |
| Well role | Optional | `role`, `flow_kind`, `well_type`, `kind`, `type` |
| Water injection | Optional | `water_inj`, `water_inj_rate`, `winj_rate_sm3d`, `water_inj_vol`, `bore_wi_vol`, `wwir`, `q_inj`, `wi_vol`, `wi_rate` |
| On-stream hours | Optional | `on_stream_hrs`, `on_stream`, `uptime_hrs`, `hours_on_stream`, `stream_hrs` |
| Downhole pressure (BHP) | Optional | `bhp`, `avg_downhole_pressure`, `pdg`, `wbhp`, `downhole_pressure`, `bottomhole_pressure` |
| Wellhead pressure (WHP) | Optional | `whp`, `avg_whp_p`, `wellhead_pressure`, `tubing_head_pressure`, `thp` |
| Wellhead temperature (WHT) | Optional | `wht`, `avg_wht_p`, `wellhead_temperature`, `tht` |
| Choke size / dP | Optional | `choke`, `avg_choke_size_p`, `choke_size`, `choke_pct`; `dp_choke`, `dp_choke_size`, `choke_dp` |

*\*At least one of `water` or `water_cut` is recommended; if `water` is absent and `water_cut` is provided, water rate is derived from oil rate and water cut. Volume-style columns (`*_vol`) are normalized to daily rates when `on_stream_hrs` is present.*

### Optional Sensors, Cadence Detection & Pre-Cutoff Causality

- **Missing optional sensors:** Missing `bhp`, `whp`, `wht`, `choke`, or `dp_choke` columns are filled with `NaN` without warnings; missing `on_stream_hrs` defaults to `24.0` on active (`oil > 0`) rows and `0.0` otherwise. Sensorless fields run without dropping rows.
- **Cadence detection:** Median positive per-well date spacing is inferred from timestamps (`step_days <= 1.5` routes to `"daily"`; larger intervals such as 10-day or monthly reports route to `"multi_day"`). When `cutoff_date` is supplied, inference prefers strictly pre-cutoff spacings (`date < cutoff_date`) and falls back to all dates only if no positive pre-cutoff interval exists.
- **Fail-fast validation:** Unparseable dates, empty producer tables, duplicate `(well, date)` keys, negative rates/volumes, or out-of-range `water_cut` (`< 0` or `> 1`) raise a clear `ValueError`.
- **Pre-cutoff causality:** All scalers, CRMP/Koval/Gentil-WOR physics fits, feature-set selection, model training, and CQR + ACI warmup residuals are computed strictly before `cutoff_date`. Multi-day injector alignment uses backward-only forward-fill (`.ffill().fillna(0.0)`), never look-ahead backfill.

## CLI Quick Start

### Forecast & calibrate a custom field (`volve forecast`)

Bash (Linux / macOS):

```bash
# Daily or multi-day producers + separate injectors CSV
volve forecast \
  --csv path/to/producers.csv \
  --injectors-csv path/to/injectors.csv \
  --cutoff 2024-01-01 \
  --horizon 30 \
  --model-family blend_all \
  --output-dir outputs_custom/forecast

# Fast smoke sanity run on a single unified CSV (without injectors or surface sensors)
volve forecast --csv path/to/field.csv --smoke --output-dir outputs_custom/smoke
```

PowerShell (Windows):

```powershell
# Daily or multi-day producers + separate injectors CSV
volve forecast `
  --csv path/to/producers.csv `
  --injectors-csv path/to/injectors.csv `
  --cutoff 2024-01-01 `
  --horizon 30 `
  --model-family blend_all `
  --output-dir outputs_custom/forecast

# Fast smoke sanity run on a single unified CSV (without injectors or surface sensors)
volve forecast --csv path/to/field.csv --smoke --output-dir outputs_custom/smoke
```

### Optimize post-cutoff water injection (`volve optimize`)

Bash (Linux / macOS):

```bash
# Voidage-preserving (VRR=1) P90-aware CVaR reallocation across 4 staged control blocks
volve optimize \
  --csv path/to/producers.csv \
  --injectors-csv path/to/injectors.csv \
  --cutoff 2024-01-01 \
  --horizon 1440 \
  --blocks 4 \
  --inj-min 40 --inj-max 120 \
  --risk-aversion 0.5 \
  --fractional-flow gentil_wor \
  --equality-total-inj \
  --output-dir outputs_custom/opt

# Economic water-throttling mode (disable VRR=1 equality and penalize produced water)
volve optimize \
  --csv path/to/producers.csv \
  --injectors-csv path/to/injectors.csv \
  --cutoff 2024-01-01 \
  --water-cost-ratio 0.05 \
  --no-equality-total-inj \
  --output-dir outputs_custom/opt_npv
```

PowerShell (Windows):

```powershell
# Voidage-preserving (VRR=1) P90-aware CVaR reallocation across 4 staged control blocks
volve optimize `
  --csv path/to/producers.csv `
  --injectors-csv path/to/injectors.csv `
  --cutoff 2024-01-01 `
  --horizon 1440 `
  --blocks 4 `
  --inj-min 40 --inj-max 120 `
  --risk-aversion 0.5 `
  --fractional-flow gentil_wor `
  --equality-total-inj `
  --output-dir outputs_custom/opt

# Economic water-throttling mode (disable VRR=1 equality and penalize produced water)
volve optimize `
  --csv path/to/producers.csv `
  --injectors-csv path/to/injectors.csv `
  --cutoff 2024-01-01 `
  --water-cost-ratio 0.05 `
  --no-equality-total-inj `
  --output-dir outputs_custom/opt_npv
```

## Python API Quick Start

```python
from volve import (
    FieldForecastConfig,
    OptimizationConfig,
    load_field_csv,
    optimize_field_dataset,
    run_field_forecast,
)

dataset = load_field_csv("producers.csv", injectors_csv="injectors.csv")
forecast = run_field_forecast(
    dataset,
    config=FieldForecastConfig(cutoff_date="2024-01-01", horizon_days=30, model_family="blend_all"),
    output_dir="outputs_custom/forecast",
)
opt = optimize_field_dataset(
    dataset,
    cutoff_date="2024-01-01",
    config=OptimizationConfig(horizon_days=1440, n_control_blocks=4, risk_aversion=0.5),
    output_dir="outputs_custom/opt",
)
print(forecast.scoreboard_df)
print(opt.optimal_schedule_df)
```

## Exported Artifacts

### `volve forecast` (`--output-dir`)

- `calibrated_predictions.csv`: per-well blind predictions (`P90`, `P50`, `P10`) for oil rate and water cut after online causal CQR + ACI calibration.
- `test_scoreboard.csv`: per-well and field-mean oil WAPE and water-cut MAE against the trailing anchor baseline.
- `calibration_scoreboard.csv`: raw vs. calibrated 80% interval coverage, width, and Winkler score.
- `portfolio_mc.csv`: AR(1) correlated cumulative oil Monte Carlo P90–P10 intervals vs. naive daily-bound sums.
- `run_metadata.json`: detected cadence, `step_days`, `val_start`, `cutoff_date`, selected `feature_set`, and configuration metadata.
- `crmp_parameters.csv` and `koval_parameters.csv`: exported on daily waterfloods when positive pre-cutoff injection is present.

### `volve optimize` (`--output-dir`)

- `optimal_schedule.csv`: block-level post-cutoff injection rates per injector and total field injection (`Sm³/d`).
- `connectivity_bootstrap.csv`: pre-cutoff bootstrap CRMP (`f_ij`, `tau_days`) and fractional-flow (`wor_beta`, `K_val`, `V_p`, `T_cut` anchors) summary per producer.
- `member_outcomes.csv`: per-bootstrap-member baseline vs. optimized cumulative oil, produced water, and net value (`kSm³`).
- `optimization_summary.json`: baseline vs. optimized surrogate mean, P90, CVaR10, incremental oil, water change, and runtime metadata.

> **Note:** For extreme dry-oil histories (water cut near 0) or ultra-high water-cut histories (water cut above 0.99), prefer the default `gentil_wor` fractional-flow model over `koval`; Koval's water-cut response is poorly conditioned at both ends.
