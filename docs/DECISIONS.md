# Decisions and Trade-offs

[Docs Index](README.md) · [Results](RESULTS.md) · [Custom Field](CUSTOM_FIELD.md) · [Architecture](ARCHITECTURE.md)

A candid log of what was chosen, what was rejected, and what the evidence does and does not support. Numbers come from the saved CSVs summarized in [RESULTS.md](RESULTS.md).

## Decision Summary

| Area | Selected | Rejected / Caveat | Key Evidence |
| :--- | :--- | :--- | :--- |
| Model blend | Fixed 50/25/25 GRU / TCN / HistGBR | Per-field retuning (leakage risk) | +2.21 pts on Volve 30d; loses to simpler models on Egg & Norne 1m |
| Reservoir physics | CRMP + Koval features; Gentil WOR in optimizer | Standalone oil forecast; unverified 0D gains | Koval WC beats baseline; 0D overstates `VRR=1` gain (`+1.84` vs. `+0.43 kSm³` in 3D) |
| Uncertainty | Symmetric CQR + ACI; AR(1) / moving-block MC | Asymmetric Bonferroni CQR; Markov turnaround | 76.6% / 79.0% coverage (1.96x / 1.70x wider); -68.1% MC width |
| Stage-1 uptime | Trailing 60-day average uptime | Hurdle classifier, GBR regressor, 30d average | Lowest OOF RMSE (`32.30` vs. `38.46` / `40.13 pts`); cannot foresee shut-ins |
| 90-day revision (`v0.8.0`) | Bounded `±0.15` Koval-residual + `[0.25, 0.25, 0.50]` WC | Unbounded `v0.7.0` head (`9.27 pts` WC) | Cuts WC to `7.33 pts` (+0.54 pts oil WAPE); exploratory, CIs straddle zero |
| Workflow & QA | Human-reviewed domain choices + automated drift tests | Unverified manual transcription | `tests/test_readme_metrics.py` locks docs to saved CSVs |

## 1. Model choices: GRU + TCN + HistGBR

- **Choice:** A 50/25/25 blend of a quantile GRU, a causal dilated TCN and a histogram gradient boosting model. The blend was picked on pre-cutoff cross-validation for Volve.
- **Result:** On Volve the blend beats the 7-day median baseline by about 2.2 pts of 30-day oil WAPE. That is a real but modest gain.
- **Where it loses:** On the Egg Model, `Q-HistGBR` (4.2% / 6.6% at 30 / 90 days) and `Last-30d Median` beat the blend (6.6% / 13.4%) by roughly 2x, and zero-shot `chronos-3` is on par with or better than `Q-HistGBR`. On Norne's 1-month oil, `Rolling DCA` (25.8%) beats the ensemble (29.6%).
- **Why:** The Egg field is smooth and has few wells, and Norne has only 94 monthly training steps. Neural models have little to learn from there, and simpler methods win.
- **Rejected:** Retuning the blend per field. That would leak test information on blind sets, so the 50/25/25 weights stay fixed.

## 2. Reservoir physics: CRMP + Koval + Gentil WOR

- **Choice:** CRMP estimates injector-to-producer connectivity, Koval gives a water-cut curve, and Gentil power-law WOR is the default for the optimizer.
- **Result:** Standalone `CRMP + Koval` is competitive on water cut (6.3 vs. 7.9 pts at 90 days on Volve, 10.0 pts on Norne) but poor on oil at high water cut: 83.3% on Egg Mode 1, because small water-cut errors become large oil errors.
- **Consequence:** Used as features and as a fast surrogate, not as a standalone forecast.
- **Why a 3D simulator grades the optimizer:** The 0D surrogate predicted `+1.84 kSm³` from `VRR=1` reallocation at `T_cut = 2160d`, while 3D OPM Flow gave `+0.43 kSm³`. The direction was right, the size was not. Every optimizer claim is therefore reported from simulator runs.
- **Koval vs. Gentil:** Koval saturates for young wells with little cumulative water (`K = 25` upper bound on three wells). Gentil WOR is better behaved for dry-oil and very-high-water-cut wells.

## 3. Uncertainty calibration

- **Choice:** Symmetric CQR + ACI (`aci_gamma = 0.01`, `max_hist = 90`) on the raw P10/P90 interval.
- **Rejected:** Asymmetric two-sided CQR with a Bonferroni split. On pre-cutoff Fold 3 it widened oil bands from 805.1 to 1,142.1 Sm³/d and worsened oil Winkler from 1.230 to 1.526.
- **Cost of the choice:** Reaching 76.6% / 79.0% coverage widens bands 1.96x for oil and 1.70x for water cut. Coverage still falls short of 80% for oil.
- **Field totals:** An AR(1) correlated Portfolio Monte Carlo beat summing daily bounds (68.1% narrower on Volve) and encloses actual totals on Volve and Egg. For calendar days, moving-block uptime residuals were selected over a Markov turnaround model; they reached 67.9% vs. 60.7% coverage at 90 days on the blind test.

## 4. Stage-1 uptime selection

- **Choice:** Trailing 60-day average uptime multiplied by the predicted producing-day rate.
- **Evidence:** On 1,365 pre-cutoff out-of-fold calendar rows it had RMSE 32.30 pts, against 34.41 (30-day average), 38.46 (hurdle classifier) and 40.13 (gradient boosting regressor).
- **Limit:** It cannot foresee shut-ins. Calendar-day error is mostly uptime error, and the field total is +8.9% above booked oil. The ML hurdle total looks closer (-3.1%) only because well errors cancel; its mean absolute well error is worse (17.9% vs. 14.1%).

## 5. The `v0.7.0` to `v0.8.0` 90-day revision

- **What happened:** `v0.7.0` lost to the baseline on 90-day water cut (9.27 vs. 7.85 pts). `v0.8.0` added a bounded `±0.15` Koval-residual head and GBR-heavy blend weights `[0.25, 0.25, 0.50]`, giving 7.33 pts.
- **Cost:** 90-day oil WAPE rose from 28.66% to 29.20% (`+0.54 pts`).
- **Honest labeling:** The change was made after seeing the `v0.7.0` result. Candidates were compared only on pre-cutoff CV, but the decision to search was motivated by the blind result. Treat `7.3 vs. 7.9 pts` as exploratory. Both 90-day paired 95% CIs straddle zero.
- **Backtest caveat:** The 5-origin backtest is not five independent tests: two origins overlap CV windows and two are halves of the blind window.

## 6. Development workflow and AI assistance

AI coding tools assisted with scaffolding, test writing and refactoring in this repository. Domain modeling decisions, benchmark design, audits and caveats were reviewed against the code and the saved CSV outputs. The drift tests in `tests/test_readme_metrics.py` exist so that published numbers are checked against those outputs rather than trusted.
