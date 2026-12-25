# Phase 3B-C (`v0.5.1`) — Norne Head-to-Head Benchmark Handoff
- **Branch:** `main` (`v0.5.1`) | **T_cut:** `2005-09-01` (`15` blind months `2005-09-01 .. 2006-11-01`)
- **Cohort Parity:** `10` scored wells (`6` continuous, `4` intermittent); `4` excluded (`['B-1AH', 'B-1BH', 'D-3BH', 'K-3H']`)
- **Exact Ground-Truth Conservation:** `field_cum_oil_obs_ksm3 = 3450.4446 kSm3` **verified across EVERY row** of Mode 1 & Mode 2 (`tol = 0.001 kSm3`).
- **Zero-Leakage Note:** Analytical & ML models consume ONLY observed producer/injector monthly data (never OPM-simulated rates, WC, or WBHP). `wconhist_oracle` is WC-only and excluded from Oil rankings.

## Mode 1 — Pure 15-Month Open-Loop from `T_cut` (Direct OPM Flow Parity)
```text
                      case_name  n_scored_wells  n_wc_scored_wells  n_wc_periods_total  n_excluded_wells  oil_wape_continuous_pct  oil_wape_vol_weighted_pct  active_only_oil_wape_all10_pct  oil_mean_error_pct  wc_mae_continuous_pts  wc_mean_error_pts  field_cum_oil_obs_ksm3  field_cum_oil_err_pct  total_runtime_sec
                wconhist_oracle              10                 10                 117                 4                      NaN                        NaN                             NaN                 NaN                  13.01              12.14                 3450.44                    NaN             215.42
       opm_blind_bhp_frozen_inj              10                 10                 117                 4                    45.51                      54.79                           73.25              531.12                  13.28              11.92                 3450.44                  12.17             240.25
      opm_blind_lrat_frozen_inj              10                 10                 117                 4                    45.12                      51.58                           67.06              286.73                  13.06              12.19                 3450.44                  -4.24             249.63
             opm_oracle_inj_bhp              10                 10                 117                 4                    42.94                      51.06                           69.69              411.05                  12.79              11.65                 3450.44                   1.07             255.27
              naive_frozen_tcut              10                 10                 117                 4                    99.10                     105.05                          133.23              405.28                  12.14              18.89                 3450.44                  85.46               0.02
             arps_dca_open_loop              10                 10                 117                 4                    63.89                      82.67                          109.44              306.17                  12.14              18.89                 3450.44                  49.50               0.05
crmp_koval_open_loop_frozen_inj              10                 10                 117                 4                    64.90                      78.99                          111.29              417.79                  10.01              18.28                 3450.44                  13.01               0.35
crmp_koval_open_loop_oracle_inj              10                 10                 117                 4                    65.44                      79.25                          109.51              438.54                   9.50              17.93                 3450.44                   6.85               0.39
```

## Mode 2 — Pre-Cutoff 3-Fold Expanding CV (`2004-03 .. 2005-08`, Strictly `< T_cut`)
> *CV Regime Stratification (`W3-M1`):* `cv_regime_map` is computed strictly from CV-window observed activity (`>= 80%` active months), never applying blind-period `NORNE_REGIME_MAP` backward.
```text
 horizon_months          case_name  n_wc_scored_wells  n_wc_periods_total  oil_wape_continuous_pct  oil_wape_vol_weighted_pct  active_only_oil_wape_all10_pct  wc_mae_continuous_pts  wc_mean_error_pts  field_cum_oil_err_pct
              1      rolling_naive                  9                 140                    22.55                      19.61                           32.77                   2.55               4.23                   1.30
              1        rolling_dca                  9                 140                    21.94                      19.93                           32.40                   2.55               4.23                  -0.73
              1 rolling_crmp_koval                  9                 140                    25.00                      20.72                           34.71                   3.53               4.92                  -4.36
              1          Q-HistGBR                  9                 140                    26.88                      25.33                           37.93                   2.31               3.91                  -5.96
              1              Q-GRU                  9                 140                    27.36                      26.56                           39.31                   2.59               4.07                 -11.24
              1              Q-TCN                  9                 140                    28.24                      27.78                           39.67                   2.66               4.23                  -8.98
              1   Blend (50/25/25)                  9                 140                    26.82                      26.07                           38.47                   2.49               4.02                  -9.35
              3      rolling_naive                  9                 136                    39.34                      34.16                           51.34                   6.47              11.84                   2.93
              3        rolling_dca                  9                 136                    35.77                      34.30                           48.91                   6.47              11.84                  -2.86
              3 rolling_crmp_koval                  9                 136                    36.15                      31.79                           48.56                   7.70              12.23                  -8.85
              3          Q-HistGBR                  9                 136                    37.93                      38.67                           51.35                   5.51              10.97                 -12.95
              3              Q-GRU                  9                 136                    39.98                      40.68                           52.92                   6.20              11.09                 -23.57
              3              Q-TCN                  9                 136                    41.97                      40.64                           54.44                   6.27              11.53                 -17.79
              3   Blend (50/25/25)                  9                 136                    38.48                      39.21                           51.86                   5.84              11.01                 -19.47
```

## Mode 2 — Blind Test Rolling Causal Multi-Horizon (`H=1m` & `H=3m`)
> *Sprint C (`v0.5.1`) Fixes:* Column-scaled SLSQP (`W3-B2`/`W4-04`), strictly causal active-to-active CQR+ACI with `max_oil_cap = 2.5 * max_train_oil_rate` (`W3-B1`), clipped-support Jensen-centered Portfolio MC using pre-cutoff calibrated OOF (`W3-M3`/`W4-02`), carried-forward WC parity across all 7 models (`W3-H2`), dynamic `val_start_blind` (`W4-07`), clipped active oil target `[-8.5, 2.0]` (`W3-M4`), and `val_start`-fit neural physics features (`W3-M5`). Blind evaluation conserves `field_cum_oil_obs_ksm3 = 3450.4446 kSm3`.
```text
 horizon_months          case_name  n_wc_scored_wells  n_wc_periods_total  oil_wape_continuous_pct  oil_wape_vol_weighted_pct  active_only_oil_wape_all10_pct  wc_mae_continuous_pts  wc_mean_error_pts  field_cum_oil_obs_ksm3  field_cum_oil_err_pct  oil_cov_cal_pct  oil_cov_cal_active_pct  wc_cov_cal_pct  oil_winkler_cal  wc_winkler_cal  max_oil_p10_cal  mc_p90_ksm3  mc_p10_ksm3  mc_p50_drift_pct  mc_width_reduction_pct mc_actual_in_band  total_runtime_sec
              1      rolling_naive                 10                 117                    26.67                      26.63                           47.58                   2.75               5.06                 3450.44                   8.77              NaN                     NaN             NaN              NaN             NaN              NaN          NaN          NaN               NaN                     NaN               NaN               0.00
              1        rolling_dca                 10                 117                    25.81                      26.01                           45.84                   2.75               5.06                 3450.44                   3.18              NaN                     NaN             NaN              NaN             NaN              NaN          NaN          NaN               NaN                     NaN               NaN               0.00
              1 rolling_crmp_koval                 10                 117                    42.26                      39.35                           58.45                   3.80               5.84                 3450.44                   8.51              NaN                     NaN             NaN              NaN             NaN              NaN          NaN          NaN               NaN                     NaN               NaN               0.36
              1          Q-HistGBR                 10                 117                    29.00                      31.28                           54.05                   2.60               5.18                 3450.44                   4.22            77.06                   73.50           82.05             2.48            0.24          4979.15      3324.66      4061.68              2.21                   80.63              True               1.38
              1              Q-GRU                 10                 117                    30.67                      31.45                           49.40                   2.61               5.06                 3450.44                   4.31            83.49                   79.49           82.91             2.33            0.25          4766.62      3138.85      4055.72             -0.54                   78.73              True               6.92
              1              Q-TCN                 10                 117                    31.37                      33.10                           57.77                   2.84               4.67                 3450.44                  11.46            83.49                   77.78           87.18             2.71            0.25          6610.09      3334.78      4510.71              1.16                   77.39              True              10.31
              1   Blend (50/25/25)                 10                 117                    29.63                      31.10                           51.74                   2.63               4.93                 3450.44                   6.08            80.73                   76.92           85.47             2.43            0.24          4713.94      3286.13      4085.51              0.09                   80.69              True              18.61
              3      rolling_naive                 10                 115                    51.69                      51.16                           69.99                   6.30               7.64                 3450.44                  29.21              NaN                     NaN             NaN              NaN             NaN              NaN          NaN          NaN               NaN                     NaN               NaN               0.00
              3        rolling_dca                 10                 115                    45.25                      46.54                           65.86                   6.30               7.64                 3450.44                  13.92              NaN                     NaN             NaN              NaN             NaN              NaN          NaN          NaN               NaN                     NaN               NaN               0.00
              3 rolling_crmp_koval                 10                 115                    53.21                      55.31                           69.62                   7.36               8.55                 3450.44                   1.06              NaN                     NaN             NaN              NaN             NaN              NaN          NaN          NaN               NaN                     NaN               NaN               0.37
              3          Q-HistGBR                 10                 115                    41.98                      44.85                           52.77                   6.36               7.72                 3450.44                  19.27            82.24                   77.78           87.83             2.21            0.44          5577.78      3521.88      4640.21             -1.75                   79.01             False               1.48
              3              Q-GRU                 10                 115                    43.00                      44.40                           54.98                   5.56               9.56                 3450.44                  11.19            84.11                   78.63           73.91             2.24            0.52          9231.39      3065.26      4913.51             -0.00                   73.09              True               4.66
              3              Q-TCN                 10                 115                    48.67                      48.51                           59.14                   6.15              10.53                 3450.44                  20.67            81.31                   75.21           81.74             2.53            0.51         10383.34      3438.55      5252.32              1.59                   73.66              True               6.87
              3   Blend (50/25/25)                 10                 115                    43.47                      44.88                           54.76                   5.65               9.10                 3450.44                  15.58            80.37                   75.21           80.87             2.29            0.48          8276.31      3335.81      4873.10              0.25                   74.72              True              13.01
```

## Bugfix Audit Note (Phase 3B-A2.1)
- **Root Cause (Strict Parity Bugfix — NOT Blind-Test Tuning):** In Phase 3B-A2 (`e3b37dd`), Mode 2 oil masks (`tr_oil_nn`, `va_oil_nn`, `tr_oil_gbr`) filtered only on `has_started`, admitting shut-in targets (`oil_actual <= 1.0` Sm3/d) and zero-anchor restart rows (`anchor_oil <= 1.0` Sm3/d), producing `+6..+8` `y_oil` spikes that contradicted the inverse delta clip (`<= 2.0`) and broke parity with Volve Stage-2 active-only training and Norne's own `tr_wc` mask.
- **Fix Applied:** `_build_norne_ml_split_masks()` now restricts `tr_oil_nn`, `va_oil_nn`, and `tr_oil_gbr` strictly to active-to-active transitions (`oil_actual > 1.0` AND `anchor_oil > 1.0` Sm3/d). Model architecture (`hidden=32`), seeds `(42, 43, 44)`, hyperparameters, `clip(-8.5, 2.0)`, `tr_wc_*` masks, Mode 1, CQR+ACI, Portfolio MC, and the blind evaluation cohort (`15` months x `10` wells, `3450.4446 kSm3`) are completely unchanged.
- **`H=1m` Blind Split Spikes (`y_oil > 5.5`):** `14` -> **`0`** (unfiltered blind test rows preserved: `N_test = 150`).
- **`H=3m` Blind Split Spikes (`y_oil > 5.5`):** `20` -> **`0`** (unfiltered blind test rows preserved: `N_test = 150`).
```text
horizon       mask  N_before  N_active  removed  zero_anc  shutin_tgt       y_before        y_after
   H=1m  tr_oil_nn       416       378       38        25          23 [-8.10, +8.68] [-5.46, +5.01]
   H=1m  va_oil_nn        51        47        4         2           2 [-4.66, +8.43] [-1.35, +0.48]
   H=1m tr_oil_gbr       467       425       42        27          25 [-8.10, +8.68] [-5.46, +5.01]
   H=3m  tr_oil_nn       400       358       42        25          23 [-8.12, +8.52] [-6.87, +5.13]
   H=3m  va_oil_nn        49        46        3         1           2 [-5.85, +7.90] [-1.87, +1.53]
   H=3m tr_oil_gbr       449       404       45        26          25 [-8.12, +8.52] [-6.87, +5.13]
```

## Highlight: `D-1CH` Water-Cut Recovery (OPM Flow vs Analytical Physics vs ML)
```text
             mode                       case_name  oil_wape_pct  wc_mae_pts  obs_mean_wc_pct  pred_mean_wc_pct  cum_oil_err_pct
  mode1_open_loop                 wconhist_oracle           NaN       41.29            29.48             70.76              NaN
  mode1_open_loop        opm_blind_bhp_frozen_inj         46.41       47.56            29.48             77.04             1.24
  mode1_open_loop       opm_blind_lrat_frozen_inj         41.25       46.01            29.48             75.49           -12.31
  mode1_open_loop              opm_oracle_inj_bhp         37.11       47.77            29.48             77.25           -10.51
  mode1_open_loop               naive_frozen_tcut        189.05       14.08            29.48             15.40           189.05
  mode1_open_loop              arps_dca_open_loop        144.40       14.08            29.48             15.40           144.40
  mode1_open_loop crmp_koval_open_loop_frozen_inj        135.62        4.91            29.48             27.12           135.62
  mode1_open_loop crmp_koval_open_loop_oracle_inj        141.19        5.11            29.48             26.90           141.19
mode2_rolling_h1m                   rolling_naive         31.02        4.12            29.48             28.51            16.31
mode2_rolling_h1m                     rolling_dca         30.24        4.12            29.48             28.51             9.07
mode2_rolling_h1m              rolling_crmp_koval        120.62        4.03            29.48             29.66           120.48
mode2_rolling_h1m                       Q-HistGBR         42.11        4.19            29.48             29.01            22.78
mode2_rolling_h1m                           Q-GRU         53.11        4.15            29.48             29.14            37.16
mode2_rolling_h1m                           Q-TCN         48.51        4.06            29.48             29.00            28.43
mode2_rolling_h1m                Blend (50/25/25)         49.16        4.14            29.48             29.07            31.38
mode2_rolling_h3m                   rolling_naive         72.87        7.50            29.48             26.39            48.69
mode2_rolling_h3m                     rolling_dca         60.84        7.50            29.48             26.39            26.86
mode2_rolling_h3m              rolling_crmp_koval        124.39        5.80            29.48             29.98           124.39
mode2_rolling_h3m                       Q-HistGBR         70.30        6.60            29.48             28.45            49.13
mode2_rolling_h3m                           Q-GRU         62.36        5.69            29.48             30.90            37.38
mode2_rolling_h3m                           Q-TCN         72.06        5.64            29.48             30.19            48.48
mode2_rolling_h3m                Blend (50/25/25)         66.77        5.76            29.48             30.11            43.10
```

## Honest Weaknesses & Limitations
- **Open-Loop Shut-In Blindness:** Mode 1 models (`OPM`, `CRMP+Koval`, `Arps DCA`, `Naive`) have zero knowledge of post-`T_cut` operational shut-ins (`B-1H` active only 2/15 mo, `E-2AH` 6/15 mo, `D-4AH` 8/15 mo), inflating unweighted macro All-10 Oil WAPE across every open-loop method.
- **Young-Well & Small-Sample Monthly Panel:** Only `109` monthly steps (`94` pre-cutoff) exist; `E-2AH` (`1` active pre-cutoff month) and `E-3CH` (`4` active pre-cutoff months) require CRMP/Koval/DCA fallbacks and unstarted masking for `E-2AH` at `H=3m` (`2005-09`, `2005-10`).
- **WAG Gas Equivalence Approximation:** `tot_inj_rate = winj_rate + 0.004 * ginj_rate` approximates ~250 bar reservoir gas FVF without full EOS PVT coupling, whereas OPM Flow solves 3-phase black-oil + gas dissolution rigorously.
- **Deck Artifact (`E-3CH`):** `NORNE_ATW2013.DATA` enforces an atmospheric `1.01325 bara` BHP floor on `E-3CH`.
- **Compute Context:** OPM Flow runtimes reflect 4-rank CPU High-RAM Colab Sprint B (`215.42s` history checkpoint + `24.83–39.85s` restarts); CRMP+Koval and Mode 2 ML runtimes reflect local Windows GTX 1650.
