# Architecture

[Docs Index](README.md) · [Results](RESULTS.md) · [Custom Field](CUSTOM_FIELD.md) · [Decisions](DECISIONS.md)

A short map of `src/volve/` for people who need to change it. Numbers and benchmark results live in [RESULTS.md](RESULTS.md); the reasoning behind the design lives in [DECISIONS.md](DECISIONS.md); custom CSV usage lives in [CUSTOM_FIELD.md](CUSTOM_FIELD.md).

## Repository layout

```text
.
├── src/volve/      # Data, physics, models, calibration, adapter, optimizer, OPM helpers, CLI
├── tests/          # Leakage, physics, calibration, adapter, optimizer, API, and drift tests
├── notebooks/      # Colab notebooks for CV, training, OPM Flow, and counterfactual optimization
├── outputs/        # Saved CSV scoreboards and figures
├── docs/           # README.md, RESULTS.md, CUSTOM_FIELD.md, ARCHITECTURE.md, DECISIONS.md
├── data/raw/       # Place Volve production data.xlsx here (gitignored)
├── models/         # Cached checkpoints and scalers (gitignored)
├── CITATION.cff    # Citation metadata
├── LICENSE         # MIT License for source code
└── pyproject.toml  # Package metadata (v1.0.0)
```

## Layers

Dependencies point downward. A module should only import from its own layer or from layers above it in this list.

```mermaid
flowchart TD
    A["I/O: io_utils, eclipse_parser, opm_io"] --> B
    B["Core: config, data, physics, features, models, uptime, metrics"] --> C
    C["Uncertainty: cqr, portfolio_mc, calendar_mc"] --> E
    B --> D["Validation: cv_folds, cv_ablations, importance, backtest"]
    D --> E
    B --> F["Benchmarks: norne_deck, norne_open_loop, norne_rolling, norne_scoring, egg_decks, egg_mode1, egg_mode2, egg_eval"]
    B --> G["Generic field: adapter_io, adapter_forecast, optimize"]
    B --> H["foundation (optional Chronos-3)"]
    E["Pipeline: volve_pipeline"] --> I
    F --> I
    G --> I
    H --> I
    I["Facades and CLI: opm_norne, opm_egg, egg_benchmark, cv, calibration, adapter, cli"]
```

| Layer | Modules | Role |
| :--- | :--- | :--- |
| I/O | `io_utils`, `eclipse_parser`, `opm_io` | File reading, Eclipse deck parsing, OPM summary extraction. No modeling. |
| Core | `config`, `data`, `physics`, `features`, `models`, `uptime`, `metrics` | Data loading and cleaning, CRMP and Koval physics, feature construction, GRU/TCN/HistGBR models, uptime models, scoring metrics. |
| Uncertainty | `cqr`, `portfolio_mc`, `calendar_mc` | CQR + ACI interval calibration and correlated Monte Carlo totals. |
| Validation | `cv_folds`, `cv_ablations`, `importance`, `backtest` | Pre-cutoff expanding-fold CV, ablations, permutation importance, multi-origin backtest. |
| Benchmarks | `norne_*`, `egg_*` | Norne and Egg Model OPM Flow experiments and scoring. |
| Generic field | `adapter_io`, `adapter_forecast`, `optimize` | Column-alias CSV loading, dual-cadence forecasting, counterfactual injection optimizer. |
| Optional | `foundation` | Zero-shot Chronos-3 challenger; imported lazily. |
| Orchestration | `volve_pipeline` | Step runner behind `python -m volve.cli`. |

## Re-export facades

These files keep older import paths working. Put new code in the submodules, not in the facade.

| Facade | Submodules |
| :--- | :--- |
| `opm_norne` | `norne_deck`, `norne_scoring`, `eclipse_parser`, `opm_io` |
| `opm_egg` | `egg_decks`, `egg_eval`, `eclipse_parser`, `opm_io` |
| `egg_benchmark` | `egg_mode1`, `egg_mode2`, `egg_decks` |
| `cv` | `cv_folds`, `cv_ablations`, `importance` |
| `calibration` | `cqr`, `portfolio_mc`, `calendar_mc` |
| `cli` | `volve_pipeline` (plus `data`, `evaluation`) |
| `adapter` | `adapter_io`, `adapter_forecast` |

`evaluation` (over `metrics`, `backtest`, `cv`) and `norne_benchmark` (over `norne_open_loop`, `norne_rolling`) follow the same pattern.

## Invariants

- **Chronological splits only.** Never shuffle rows across time. Train, validation and test windows are ordered.
- **Fit before the cutoff.** Scalers, physics parameters, feature pruning, model and blend selection, calibration hyperparameters and uptime models use data before `2015-06-01`. Nothing is tuned on blind-test rows.
- **Causal calibration.** CQR + ACI updates only with forecasts whose target dates have already passed (a lag of the forecast horizon).
- **Raw data is read-only.** `data/raw/` is never modified; anomalies are masked downstream and documented.
- **Optional dependencies stay optional.** `chronos-forecasting` and OPM Flow tooling are imported inside functions so the core package and CI-safe tests run without them.
- **Frozen outputs.** `outputs/` and `models/` hold published artifacts; use `--smoke --output-dir outputs_smoke` for trial runs.

## Checks

Bash (Linux / macOS):

```bash
VOLVE_SKIP_REAL_DATA=1 python -m pytest -W error::FutureWarning -W error::DeprecationWarning -v && python -m ruff check src tests && python -m ruff format --check src tests
```

PowerShell (Windows):

```powershell
$env:VOLVE_SKIP_REAL_DATA="1"; python -m pytest -W error::FutureWarning -W error::DeprecationWarning -v
python -m ruff check src tests
python -m ruff format --check src tests
```

Remove `VOLVE_SKIP_REAL_DATA` to run the tests that read the real Volve spreadsheet. `tests/test_readme_metrics.py` fails if README or RESULTS numbers drift from the saved CSVs.
