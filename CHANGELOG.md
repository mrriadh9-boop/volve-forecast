# Changelog

All notable changes to `volve-forecast` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Added pre-cutoff convex simplex stacking for oil and water-cut quantiles in the daily and multi-day field adapter. The stack combines learned model forecasts with causal Last-Median and Rolling-DCA baselines. Volve CV Experiment 3 now evaluates the stack on expanding OOF folds and exports the fitted weights.
- Added causal convex stacking to the Egg Mode 2 and Norne rolling benchmarks, with pre-cutoff OOF weights, CQR+ACI warmup, and the existing fixed blends retained.

## [v1.0.1] - 2027-01-03

### Added
- `python -m volve` module entry point, top-level CLI `--help`/`--version` dispatch, flag aliases, and `docs/README.md` index (#4).
- Community health and governance files (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CHANGELOG.md`, GitHub issue/PR templates, and `dependabot.yml`) (#4).
- Shared `volve.io_utils.atomic_save_joblib` helper consolidating atomic joblib persistence across scalers, models, physics, and uptime artifacts (#9).
- Expanded CI-safe test coverage across CV folds, calendar Monte Carlo, OPM IO, counterfactual optimization, and foundation scoring (#12).

### Changed
- Decomposed oversized modules behind backward-compatible facades, added atomic IO, enforced `ruff` lint/format checks, expanded CI to Python 3.10 and 3.12, updated `README.md` and architecture/decision docs, and refreshed four release figures (#3).
- Hardened CI with read-only permissions, concurrency cancellation, `workflow_dispatch`, pip caching, and updated `actions/setup-python` / `actions/checkout` to v7 (#4, #5, #6).
- Simplified `requirements.txt` to delegate dependencies to `pyproject.toml`, expanded `pyproject.toml` / `CITATION.cff` metadata, and polished Colab notebook documentation (#4).
- Tightened documentation prose and clarified frozen artifact guidance across `README.md` and `docs/` (#10).

### Fixed
- Resolved audit defects across the optimizer, generic adapter, CV, OPM Egg, foundation, and CLI modules (#3), and made atomic joblib/PyTorch saves Windows-safe with temporary-file cleanup (#7).
- Enforced causal pre-cutoff aggregation guards, non-finite input validation, deterministic inference/seed handling, and atomic file/figure/checkpoint writes (#8).
- Enforced cutoff-aware cadence inference, volume-panel realignment, and numerical guards across calendar MC, quantile loss, and Arps decline caps (#11).
- Preserved Eclipse `DATES` time-of-day (`HH:MM:SS`) and same-line text after `TSTEP` slashes, and hardened Norne cutoff/`TSTEP` audits and Egg deck validation (#13).

## [v1.0.0] - 2026-12-28

### Added
- Generic multi-well CSV adapter (`volve.adapter`) and dual-cadence zero-leakage forecaster.
- State-anchored counterfactual waterflood optimizer (`volve.optimize`) using Gentil WOR with VRR=1 equality constraint and OPM Flow Egg Model verification.
- Vectorized CRMP basis computation with `scipy.signal.lfilter` and separated point-estimate optimization arm.
- `egg_counterfactual_opt_v100.ipynb` Colab runner and v1.0.0 CLI subcommands.

### Changed
- Hardened pre-cutoff sensor and multi-day injector alignment in the generic adapter.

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
