# Contributing to `volve-forecast`

Thank you for your interest in contributing to `volve-forecast`. Please follow the guidelines below so changes stay reproducible, leak-free, and easy to review.

## Code of Conduct

All contributors and maintainers are expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Development Setup

1. Clone the repository and create a virtual environment (Python 3.10+):
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
   ```
2. Install the package in editable mode with dev dependencies:
   ```bash
   pip install -e ".[dev]"
   ```
   For the optional zero-shot Chronos-3 foundation benchmark, also install:
   ```bash
   pip install -e ".[foundation]"
   ```

## Core Engineering Rules

- **Zero leakage:** Keep all scalers, physics fits (`CRMPModel`, `KovalFractionalFlowModel`), feature pruning specs, model/blend selections, and conformal calibration (`CQR+ACI`) strictly causal and fit on pre-cutoff data (`< 2015-06-01` for Volve, `<= T_cut` for Norne/Egg/generic fields). Never tune hyperparameters or select variants on blind-test rows.
- **Raw data immutability:** `data/raw/` is read-only. Document data anomalies instead of mutating raw source files.
- **Frozen release artifacts:** Do not overwrite or regenerate published CSVs/PNGs in `outputs/` or `models/` during code-only changes. Use `--smoke --output-dir outputs_smoke` for smoke checks and delete temporary directories afterward.
- **Optional dependencies:** Keep `resdata`, `res2df`, `chronos-forecasting`, and `pyarrow` lazily imported so the core package and CI suite run without them.

## Checks Before Opening a Pull Request

Run formatting, linting, and the CI-safe test suite with warnings promoted to errors:

```bash
python -m ruff check src tests
python -m ruff format --check src tests
VOLVE_SKIP_REAL_DATA=1 python -m pytest -W error::FutureWarning -W error::DeprecationWarning -v
```

On Windows PowerShell:

```powershell
python -m ruff check src tests
python -m ruff format --check src tests
$env:VOLVE_SKIP_REAL_DATA="1"; python -m pytest -W error::FutureWarning -W error::DeprecationWarning -v
```

If you have the raw Equinor Volve Excel files staged locally in `data/raw/`, also run the full test suite without `VOLVE_SKIP_REAL_DATA`.

## Submitting Changes

1. Branch from `main` with a descriptive name (e.g., `fix/...`, `feat/...`, `docs/...`).
2. Keep commits focused and scoped to a single concern.
3. Fill out the pull request checklist in `.github/PULL_REQUEST_TEMPLATE.md`.
4. Ensure GitHub Actions CI passes on Python 3.10 and 3.12 before requesting review.
