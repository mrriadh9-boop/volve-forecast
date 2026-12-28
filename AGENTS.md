# `volve-forecast` Project Contract

## Module Boundaries
- `src/volve/`: Core library package (version `1.0.0`, installed editable).
  - `config.py`, `data.py`, `features.py`, `models.py`, `physics.py`, `uptime.py`, `calibration.py`, `plotting.py`, `cli.py`
  - `adapter.py`, `optimize.py` (generic multi-well CSV adapter, dual-cadence zero-leakage forecaster, and state-anchored counterfactual waterflood optimizer)
  - `metrics.py`, `cv.py`, `backtest.py` with `evaluation.py` as backward-compatible re-export facade
  - `norne_open_loop.py`, `norne_rolling.py`, `opm_norne.py` with `norne_benchmark.py` as CLI/orchestrator and re-export facade
  - `opm_egg.py`, `egg_benchmark.py`, `foundation.py` (Egg Model OPM Flow twin experiment, counterfactual optimization verification harness, and optional zero-shot Chronos-3 scaling study)
- `tests/`: Deterministic CI-safe unit, leakage, causality, determinism, public API, and metric-drift tests.
- `notebooks/`: Google Colab Pro runners (`volve_cv.ipynb`, `volve_train.ipynb`, `norne_opm_benchmark.ipynb`, `egg_opm_benchmark_v090.ipynb`, `egg_ml_and_foundation_v090.ipynb`, `egg_counterfactual_opt_v100.ipynb`).
- `.agents/rules/`: Domain invariant contracts (`volve-invariants.md`, `opm-egg-invariants.md`, `generic-adapter-and-opt-invariants.md`).
- `outputs/` and `models/`: Frozen published artifacts. Never overwrite or regenerate during code-only sprints; use `--smoke --output-dir outputs_smoke` for smoke verification and delete temporary directories afterward.

## Data Immutability
- `data/raw/` is strictly read-only (Equinor Volve Data Village Excel and raw datasets).
- Direct `write_file` or `edit_file` operations targeting `data/raw/` are blocked by `.agents/hooks.json` (`scripts/hooks/block_raw_data_edits.py`).
- Preserve raw rows; document anomalies instead of mutating raw source files.

## Zero-Leakage Pre-Cutoff Promotion (`< 2015-06-01`)
- All scalers (`PreCutoffScaler`), reservoir physics models (`CRMPModel`, `KovalFractionalFlowModel`), feature-pruning specs (`cv_derived`), model/blend selections, CQR+ACI hyperparameters, `H=90` routing promotion, Stage-1 uptime models, and Portfolio/Calendar MC methods must be fit and selected strictly on `< 2015-06-01`.
- Never tune hyperparameters or select model variants on blind-test rows (`>= 2015-06-01`).
- Use `python` (never `python3`) in hooks and repo scripts for Windows compatibility.

## Test Commands

Windows PowerShell (CI-safe, skips real Excel tests):
```powershell
$env:VOLVE_SKIP_REAL_DATA="1"; python -m pytest -W error::FutureWarning -W error::DeprecationWarning -v
```

Windows PowerShell (full local suite including real Excel):
```powershell
Remove-Item Env:VOLVE_SKIP_REAL_DATA -ErrorAction SilentlyContinue; python -m pytest -W error::FutureWarning -W error::DeprecationWarning -v
```

Linux / bash (CI-safe):
```bash
VOLVE_SKIP_REAL_DATA=1 python -m pytest -W error::FutureWarning -W error::DeprecationWarning -v
```

Linux / bash (full local suite):
```bash
python -m pytest -W error::FutureWarning -W error::DeprecationWarning -v
```
