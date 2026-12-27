---
trigger: model_decision
description: Domain invariants for the OPM Flow Egg Model twin-experiment benchmark (truth/prior isolation, pre-T_cut posterior causality, observed-only inputs, optional dependency isolation, raw deck hygiene, and cumulative oil conservation).
---

# OPM Flow Egg Model Benchmark Invariants

Follow these 5 invariants whenever modifying Egg benchmark modules, notebooks, or tests:

1. **Truth isolation:** `truth_realization_id` (default `0`) must NEVER appear in `prior_realization_ids` (default `1..20`).
2. **Pre-`T_cut` posterior causality:** Importance/GLUE weights across prior realizations must be computed strictly from observed rates/water cut at `t < T_cut` (zero post-`T_cut` residuals or targets).
3. **Observed-only ML/physics/foundation inputs:** CRMP+Koval, DCA, ML ensemble, and `chronos-3-mini` consume ONLY synthetic observed producer/injector history — never OPM-simulated internal states, permeability fields, or future controls (`future_df=None` strictly for Chronos-3).
4. **Optional dependency isolation:** Zero hard top-level imports of `resdata`, `res2df`, `opm`, or `chronos` anywhere in `src/volve/` so Windows and CI remain clean.
5. **Raw deck hygiene & conservation:** Raw Egg Model `.DATA`/`.INC` files stay gitignored under `data/raw/egg/` (fetched at runtime on Colab from 4TU.ResearchData `doi:10.4121/uuid:916c86cd-3558-4672-829a-105c62985ab2`, never committed). Every Mode 1 & Mode 2 scoreboard row must conserve `field_cum_oil_obs_ksm3` within `1e-3 kSm3`.
