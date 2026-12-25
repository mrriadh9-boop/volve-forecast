---
trigger: model_decision
description: Domain invariants for Equinor Volve reservoir forecasting (shut-in retention, F-12 PDG failure, F-5 injector exclusion, strict H-day CQR+ACI causality, non-crossing quantiles, zero test-set tuning).
---

# Equinor Volve Domain Invariants

Follow these 6 invariants whenever modifying `src/volve/`, `tests/`, or `notebooks/`:

1. **No shut-in row deletion:** Retain all shut-in and zero-rate calendar days when constructing rolling windows, cyclic shut-in/restart features, Stage-1 uptime datasets, and calendar-day booked oil accounting (`booked_oil = uptime_frac * oil_24h_eff`).
2. **`15/9-F-12` permanent PDG failure (post-`2010-10-11`):** Downhole pressure gauges fail permanently after `2010-10-11`. Preserve the `pdg_miss` indicator and surface fallbacks (`WHP`, `WHT`, `choke`), and enforce `J_bhp = 0.0` in `CRMPModel` whenever valid BHP coverage falls below threshold.
3. **`15/9-F-5` injector-only exclusion:** Preserve `FLOW_KIND == "injection"` rows from `15/9-F-5` in `BORE_WI_VOL` / `inj_df` water-injection inputs, while always excluding `15/9-F-5` from modeled producers (`excluded_producers=("15/9-F-5",)`).
4. **Strict `H`-day CQR+ACI causality:** Calibration nonconformity scores and Adaptive Conformal Inference updates evaluated at `target_date` may only access resolved outcomes with `target_date <= current_target_date - horizon_days`. Any `warmup_df` must satisfy `warmup_df["target_date"].max() < pred_df["target_date"].min()`.
5. **Non-crossing quantiles and physical bounds:** Enforce `0 <= P90 <= P50 <= P10` for oil rates and `0 <= P90 <= P50 <= P10 <= 1` for water cut on both raw and calibrated outputs (and `0 <= u_sim <= 1`, `V_sim >= 0` for coupled calendar-day Monte Carlo).
6. **Zero blind-test tuning:** All feature scalers, physics fits, pruning specs, CQR+ACI settings, `H=90` routing gates, uptime models, and MC method selections must be derived strictly from pre-cutoff data (`< 2015-06-01`).
