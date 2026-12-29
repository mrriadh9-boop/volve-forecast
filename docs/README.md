# Documentation Index

Navigation, shared terminology, and notebook execution provenance for [volve-forecast](../README.md).

## Reading Paths

| If you want to... | Read | Contents |
| :--- | :--- | :--- |
| Run the CLI on your own field CSVs | [CUSTOM_FIELD.md](CUSTOM_FIELD.md) | Column aliases, cadence detection, `volve forecast` / `volve optimize` examples, exported artifacts |
| Inspect full benchmark tables & equations | [RESULTS.md](RESULTS.md) | Volve (`v0.8.0`), Norne, Egg + Chronos-3 (`v0.9.0`), Egg Opt (`v1.0.0`), CIs, diagnostics |
| Understand trade-offs & rejected ideas | [DECISIONS.md](DECISIONS.md) | Model blend, physics limits, CQR+ACI, uptime selection, 90-day revision, AI workflow |
| Modify or extend `src/volve/` | [ARCHITECTURE.md](ARCHITECTURE.md) | Layered module map, re-export facades, directory tree, invariants, test/lint checks |

## Acronym Glossary

| Term | Meaning |
| :--- | :--- |
| **WAPE** | Weighted absolute percentage error (macro well-mean `MAE / mean_actual * 100`) |
| **MASE** | Mean absolute scaled error relative to in-sample 1-day naive MAE |
| **Winkler** | Interval score penalizing both width and miscoverage at nominal `alpha = 0.20` |
| **DCA** | Decline curve analysis (Arps hyperbolic/exponential decline) |
| **CRMP** | Capacitance-resistance model for producers (0D inter-well connectivity & time constants) |
| **Koval** | Koval fractional-flow water-cut model parameterized by heterogeneity factor `K` and pore volume `V_p` |
| **Gentil WOR** | State-anchored power-law water-oil ratio model (`WOR(t) = alpha * W(t)^beta`), default for `volve optimize` |
| **CQR+ACI** | Conformalized quantile regression with adaptive conformal inference (online causal 80% bands) |
| **VRR=1** | Voidage replacement ratio = 1 (total post-cutoff injection held equal to baseline `Q_base`) |
| **CVaR_0.10** | Conditional Value-at-Risk of the worst 10% bootstrap realizations (downside tail mean) |
| **ESS** | Effective sample size of likelihood-weighted posterior ensemble (`1 / sum(w_i^2)`) |

## Benchmark Notebooks Execution Matrix

Custom CSV users do **not** need these notebooks—use the local CLI (`volve forecast` / `volve optimize`) in [CUSTOM_FIELD.md](CUSTOM_FIELD.md). The 6 notebooks below reproduce the frozen Colab Pro benchmark artifacts:

| Order | Notebook | Runtime | Provenance | Scope |
| :---: | :--- | :--- | :---: | :--- |
| 1 | [volve_cv.ipynb](../notebooks/volve_cv.ipynb) | GPU (Colab L4) | `v0.8.0` | Volve pre-cutoff 3-fold CV, ablations, feature pruning |
| 2 | [volve_train.ipynb](../notebooks/volve_train.ipynb) | GPU (Colab L4) | `v0.8.0` | Volve 7/30/90d training, CQR+ACI, MC, 5-origin backtest |
| 3 | [norne_opm_benchmark.ipynb](../notebooks/norne_opm_benchmark.ipynb) | CPU + OPM Flow | `v0.8.0` | Norne 3D OPM Flow open-loop and rolling monthly benchmark |
| 4 | [egg_opm_benchmark.ipynb](../notebooks/egg_opm_benchmark.ipynb) | CPU + OPM Flow | `v0.9.0` | Egg Model truth/prior 3D simulations and Mode 1 open-loop |
| 5 | [egg_ml_and_foundation.ipynb](../notebooks/egg_ml_and_foundation.ipynb) | GPU (Colab L4/A100) | `v0.9.0` | Egg Mode 2 ML + Chronos-3 zero-shot scaling (Egg & Volve) |
| 6 | [egg_counterfactual_opt.ipynb](../notebooks/egg_counterfactual_opt.ipynb) | CPU + OPM Flow | `v1.0.0` | Egg counterfactual waterflood optimization verified in 3D OPM Flow |
