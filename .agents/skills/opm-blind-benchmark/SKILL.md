---
name: opm-blind-benchmark
description: Checklist for running and auditing OPM Flow Egg Model blind twin-experiment benchmarks (truth/prior isolation, Eclipse deck hygiene, post-T_cut marker checks, mass conservation, and pickle-free Colab exports).
---

# OPM Blind Benchmark Checklist

Use this skill when building, modifying, or reviewing OPM Flow twin-experiment benchmarks (e.g., Egg Model).

## Pre-Flight & Isolation
- [ ] Verify `truth_realization_id` (default `0`) is strictly excluded from `prior_realization_ids` (default `1..20`).
- [ ] Confirm importance/GLUE weights across prior realizations use only observed rates and water cut at `t < T_cut` (zero post-`T_cut` residuals or targets).
- [ ] Confirm CRMP+Koval, DCA, ML ensemble, and `chronos-3-mini` receive only synthetic observed producer/injector history — never internal OPM states, permeability fields, or future controls (`future_df=None` strictly for Chronos-3).
- [ ] Confirm zero hard top-level imports of `resdata`, `res2df`, `opm`, or `chronos` anywhere in `src/volve/`.

## Eclipse Deck Construction & Causality
- [ ] Parse and rewrite Eclipse `.DATA`/`.INC` decks with quote-aware tokenization so quoted paths, well names, and comments are preserved without corrupting keywords.
- [ ] Insert and verify `POST_TCUT_FORECAST_MARKER` at `T_cut` in generated blind decks.
- [ ] Scan post-`T_cut` sections for forbidden observed-data/history-matching keywords (e.g., `WCONHIST`, `GCONHIST`, `INCLUDE` leaks pointing to truth history).
- [ ] Keep raw Egg Model decks gitignored under `data/raw/egg/` (runtime fetch on Colab from 4TU.ResearchData `doi:10.4121/uuid:916c86cd-3558-4672-829a-105c62985ab2`, never committed).

## Conservation & Artifact Export
- [ ] Verify every Mode 1 and Mode 2 scoreboard row conserves `field_cum_oil_obs_ksm3` within `1e-3 kSm3`.
- [ ] Export Colab results as plain CSV and/or Parquet only — zero `sklearn` or arbitrary Python pickles.
