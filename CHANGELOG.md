# Changelog

All notable changes to `volve-forecast` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [v1.0.1] - 2027-01-02

### Added
- Community health and governance files (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CHANGELOG.md`, GitHub issue/PR templates, and `dependabot.yml`).
- Shared `volve.io_utils.atomic_save_joblib` helper consolidating atomic joblib persistence across scalers, models, physics, uptime, and Norne artifacts.

### Changed
- CI workflow hardened with read-only permissions, concurrency cancellation, `workflow_dispatch`, and pip caching (targeting `main`).
- `requirements.txt` simplified to delegate dependencies to `pyproject.toml`.
- `pyproject.toml` updated with PyPI classifiers and expanded `[project.urls]`; `CITATION.cff` updated with software type, abstract, keywords, and split author name fields.
- Notebook documentation polish across Egg, Norne, and Volve Colab runners.

### Fixed
- Enforced causal pre-cutoff cutoff/aggregation guards, input validation for non-finite values, deterministic model inference/seed handling, and Windows-safe atomic file/figure/checkpoint persistence.

## [v1.0.0] - 2026-12-28

### Added
- Generic multi-well CSV adapter (`volve.adapter`) and dual-cadence zero-leakage forecaster.
- State-anchored counterfactual waterflood optimizer (`volve.optimize`) using Gentil WOR with VRR=1 equality constraint and OPM Flow Egg Model verification.
- Vectorized CRMP basis computation with `scipy.signal.lfilter` and separated point-estimate optimization arm.
- `egg_counterfactual_opt_v100.ipynb` Colab runner and v1.0.0 CLI subcommands.

### Changed
- Hardened pre-cutoff sensor and multi-day injector alignment in the generic adapter.
- Post-release audit and hygiene pass: decomposed oversized modules behind backward-compatible facades, resolved P0/P1 audit defects, added atomic IO, enforced `ruff` lint/format checks, and expanded CI to Python 3.10 and 3.12.
- Updated `README.md`, architecture/decision docs, and refreshed release figures.

## [v0.9.0] - 2026-12-28

### Added
- Egg Model OPM Flow twin-experiment benchmark (`volve.opm_egg`, `volve.egg_benchmark`).
- Optional zero-shot Chronos-3 foundation model scaling study (`volve.foundation`, `foundation` optional extra covering `tiny`, `mini`, `small`, `base`, and `large`).
- Colab runners `egg_opm_benchmark.ipynb` and `egg_ml_and_foundation.ipynb` with pickle-free plain CSV/PNG artifact exports.

### Fixed
- Aligned OPM summaries to completed `DATES` steps (`days > 0`) and reused finished `SMSPEC` files.
- Prioritized live Egg Model data mirrors ahead of 4TU fallback.
- Handled pandas `infer_freq` offset warnings in foundation frequency checks.

## [v0.8.0] - 2026-12-28

### Added
- Bounded 90-day water-cut physics-residual ablation matrix (`cv_ablation_h90.csv`).
- Coupled calendar-day Monte Carlo method selection and pre-cutoff OOF validation.
- Unified 5-seed / 60-epoch training budget with pre-instantiation seeding, paired horizon bootstrap CIs, and 5-origin expanding backtest.
- Pre-cutoff `cv_derived` feature-pruning export (`pre_cutoff_cv_importance.csv`).

## [v0.7.0] - 2026-12-26

### Added
- Core Equinor Volve multi-well forecasting pipeline with CRMP and Koval physics residuals, quantile neural/tree ensembles, and strictly causal `CQR+ACI` conformal calibration.
- Norne OPM Flow blind-restart benchmark (`volve.norne_benchmark`, `volve.norne_open_loop`, `volve.norne_rolling`, `volve.opm_norne`) and Colab runner `norne_opm_benchmark.ipynb`.
- Initial `volve_cv.ipynb` and `volve_train.ipynb` Colab Pro runners.

[Unreleased]: https://github.com/mrriadh9-boop/volve-forecast/compare/v1.0.1...HEAD
[v1.0.1]: https://github.com/mrriadh9-boop/volve-forecast/compare/v1.0.0...v1.0.1
[v1.0.0]: https://github.com/mrriadh9-boop/volve-forecast/compare/v0.9.0...v1.0.0
[v0.9.0]: https://github.com/mrriadh9-boop/volve-forecast/compare/v0.8.0...v0.9.0
[v0.8.0]: https://github.com/mrriadh9-boop/volve-forecast/compare/v0.7.0...v0.8.0
[v0.7.0]: https://github.com/mrriadh9-boop/volve-forecast/releases/tag/v0.7.0
