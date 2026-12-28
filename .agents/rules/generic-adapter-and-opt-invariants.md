---
trigger: model_decision
description: Domain invariants for generic field CSV adapters and counterfactual optimization modules (zero Volve-specific hardcoding, strict pre-cutoff causality, non-crossing bounds across cadences, optional dependency isolation).
---

# Generic Field Adapter & Optimization Invariants

Follow these 4 invariants whenever modifying `src/volve/adapter.py`, future `src/volve/optimize.py`, or related CLI/tests:

1. **Zero Volve-specific hardcoding:** Never exclude specific field well names (such as `15/9-F-5`) or quarantine specific well/date anomalies (such as `15/9-F-12`) unless explicitly configured via `FieldSchema`. Never hardcode Egg or Norne well lists or time origins inside generic adapter or optimization logic.
2. **Strict pre-cutoff causality & future-perturbation invariance:** All physics fits (`CRMPModel`, `KovalFractionalFlowModel`), scalers (`PreCutoffScaler`), model trainings, validation OOF warmups, residual correlation estimates, and counterfactual optimization objectives must depend strictly on data prior to `cutoff_date`. Multiplying post-cutoff `oil`, `water`, or `water_inj` values must leave pre-cutoff parameters and the first blind target date's predictions unchanged within floating-point tolerance (`<= 1e-10`).
3. **Non-crossing quantiles & physical bounds across cadences:** Enforce `0 <= P90 <= P50 <= P10` for oil rates and `0 <= P90 <= P50 <= P10 <= 1` for water cut on both raw and calibrated outputs for both `daily` and `multi_day` cadences (and keep all rates/volumes non-negative with exact `dt_days` weighting for cumulative totals).
4. **Optional dependency isolation:** Maintain zero top-level imports of optional packages (`opm`, `resdata`, `res2df`, `chronos`) anywhere in `src/volve/`, including CLI subcommand dispatch (use lazy imports for benchmark subcommands).
