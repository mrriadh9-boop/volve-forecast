# Phase 3B-A2.1 — Norne Head-to-Head Benchmark Handoff
- **Branch:** `phase3b-subsurface-opm` | **T_cut:** `2005-09-01` (`15` blind months `2005-09-01 .. 2006-11-01`)
- **Cohort Parity:** `10` scored wells (`6` continuous, `4` intermittent); `4` excluded (`['B-1AH', 'B-1BH', 'D-3BH', 'K-3H']`)
- **Exact Ground-Truth Conservation:** `field_cum_oil_obs_ksm3 = 3450.4446 kSm3` **verified across EVERY row** of Mode 1 & Mode 2 (`tol = 0.001 kSm3`).
- **Zero-Leakage Note:** Analytical & ML models consume ONLY observed producer/injector monthly data (never OPM-simulated rates, WC, or WBHP). `wconhist_oracle` is WC-only and excluded from Oil rankings.

## Mode 1 — Pure 15-Month Open-Loop from `T_cut` (Direct OPM Flow Parity)
```text
                      case_name  n_scored_wells  n_excluded_wells  oil_wape_continuous_pct  oil_wape_vol_weighted_pct  active_only_oil_wape_all10_pct  oil_mean_error_pct  wc_mae_continuous_pts  wc_mean_error_pts  field_cum_oil_obs_ksm3  field_cum_oil_err_pct  total_runtime_sec
                wconhist_oracle              10                 4                      NaN                        NaN                             NaN                 NaN                  13.01              12.15                 3450.44                    NaN             298.72
       opm_blind_bhp_frozen_inj              10                 4                    45.31                      54.79                           73.06              534.06                  13.28              11.93                 3450.44                  12.17             327.08
      opm_blind_lrat_frozen_inj              10                 4                    44.97                      51.60                           66.93              288.13                  13.06              12.20                 3450.44                  -4.26             328.06
             opm_oracle_inj_bhp              10                 4                    42.75                      51.04                           69.53              413.97                  12.80              11.67                 3450.44                   1.15             329.69
              naive_frozen_tcut              10                 4                    98.80                     105.05                          132.72              405.83                  12.14              18.87                 3450.44                  85.46               0.02
             arps_dca_open_loop              10                 4                    63.67                      82.67                          108.97              306.17                  12.14              18.87                 3450.44                  49.50               0.05
crmp_koval_open_loop_frozen_inj              10                 4                    60.64                      77.07                          118.70              633.15                  10.76              18.59                 3450.44                  14.90               0.26
crmp_koval_open_loop_oracle_inj              10                 4                    60.44                      74.58                          114.44              533.37                  10.61              18.41                 3450.44                   6.59               0.30
```

## Mode 2 — Pre-Cutoff 3-Fold Expanding CV (`2004-03 .. 2005-08`, Strictly `< T_cut`)
```text
 horizon_months          case_name  oil_wape_continuous_pct  oil_wape_vol_weighted_pct  active_only_oil_wape_all10_pct  wc_mae_continuous_pts  wc_mean_error_pts  field_cum_oil_err_pct
              1      rolling_naive                    22.84                      19.61                           32.65                   4.78               4.11                   1.30
              1        rolling_dca                    23.41                      19.93                           32.29                   4.78               4.11                  -0.73
              1 rolling_crmp_koval                    24.38                      21.51                           34.73                   4.83               4.81                  -2.16
              1          Q-HistGBR                    30.12                      25.96                           39.04                   4.37               3.86                  -6.89
              1              Q-GRU                    27.28                      23.58                           37.65                   4.52               4.07                  -5.78
              1              Q-TCN                    30.03                      26.33                           39.97                   4.62               4.23                  -5.38
              1   Blend (50/25/25)                    28.04                      24.35                           37.75                   4.49               4.01                  -5.96
              3      rolling_naive                    42.83                      34.16                           51.39                  13.67              11.86                   2.93
              3        rolling_dca                    43.45                      34.30                           48.98                  13.67              11.86                  -2.86
              3 rolling_crmp_koval                    42.63                      35.51                           53.24                  12.57              12.19                  -7.37
              3          Q-HistGBR                    46.81                      36.52                           50.40                  12.60              11.03                 -11.47
              3              Q-GRU                    44.73                      38.48                           52.73                  13.50              11.65                 -18.79
              3              Q-TCN                    43.04                      36.83                           51.88                  12.96              11.89                 -15.21
              3   Blend (50/25/25)                    44.09                      36.76                           51.20                  13.03              11.37                 -16.06
```

## Mode 2 — Blind Test Rolling Causal Multi-Horizon (`H=1m` & `H=3m`)
> *Stage-2 Active-Transition Note:* Mode 2 Stage-2 oil models are trained strictly on active-to-active monthly rate transitions (`oil_actual > 1.0` and `anchor_oil > 1.0` Sm3/d, Volve Stage-2 parity), while blind evaluation scores all `15` months x `10` wells (conserving `field_cum_oil_obs_ksm3 = 3450.4446 kSm3`) and reports both active-month (`oil_cov_cal_active_pct`) and full-calendar (`oil_cov_cal_pct`) coverage.
```text
 horizon_months          case_name  oil_wape_continuous_pct  oil_wape_vol_weighted_pct  active_only_oil_wape_all10_pct  wc_mae_continuous_pts  wc_mean_error_pts  field_cum_oil_obs_ksm3  field_cum_oil_err_pct  oil_cov_cal_pct  oil_cov_cal_active_pct  wc_cov_cal_pct  oil_winkler_cal  wc_winkler_cal  mc_p90_ksm3  mc_p10_ksm3 mc_actual_in_band  total_runtime_sec
              1      rolling_naive                    26.72                      26.63                           47.53                   2.75               5.65                 3450.44                   8.77              NaN                     NaN             NaN              NaN             NaN          NaN          NaN               NaN               0.01
              1        rolling_dca                    25.84                      26.01                           45.75                   2.75               5.65                 3450.44                   3.18              NaN                     NaN             NaN              NaN             NaN          NaN          NaN               NaN               0.01
              1 rolling_crmp_koval                    27.70                      29.49                           61.42                   3.81               6.46                 3450.44                  -3.89              NaN                     NaN             NaN              NaN             NaN          NaN          NaN               NaN               0.23
              1          Q-HistGBR                    31.79                      33.51                           57.62                   2.65               5.17                 3450.44                  13.77            60.00                   76.92           80.34             4.53            0.24      3530.47      4388.47             False               1.25
              1              Q-GRU                    29.53                      31.19                           58.05                   2.67               5.05                 3450.44                   5.99            66.00                   84.62           85.47             4.81            0.26      3163.65      4119.77              True               7.04
              1              Q-TCN                    31.19                      32.89                           55.83                   3.11               4.76                 3450.44                  12.11            63.33                   81.20           88.89             5.11            0.26      3299.04      4666.59              True               8.20
              1   Blend (50/25/25)                    29.80                      31.48                           54.99                   2.62               4.88                 3450.44                   9.46            63.33                   81.20           86.32             4.86            0.25      3301.13      4314.83              True              16.50
              3      rolling_naive                    51.55                      51.16                           69.87                   6.31              15.89                 3450.44                  29.21              NaN                     NaN             NaN              NaN             NaN          NaN          NaN               NaN               0.01
              3        rolling_dca                    45.16                      46.54                           65.78                   6.31              15.89                 3450.44                  13.92              NaN                     NaN             NaN              NaN             NaN          NaN          NaN               NaN               0.01
              3 rolling_crmp_koval                    44.08                      47.71                           63.48                   7.44              17.07                 3450.44                  -6.59              NaN                     NaN             NaN              NaN             NaN          NaN          NaN               NaN               0.28
              3          Q-HistGBR                    43.77                      45.44                           54.59                   6.11               7.61                 3450.44                  22.86            66.67                   85.47           86.96             8.30            0.46      3130.59      4433.14              True               1.38
              3              Q-GRU                    44.71                      46.13                           56.53                   5.14               9.30                 3450.44                  12.41            66.67                   85.47           77.39             8.39            0.48      2515.40      4664.05              True               4.42
              3              Q-TCN                    49.39                      49.56                           59.80                   7.73              13.55                 3450.44                  26.03            66.67                   85.47           84.35             8.57            0.51      2869.08      5157.85              True               9.52
              3   Blend (50/25/25)                    44.95                      46.09                           56.27                   5.83               9.72                 3450.44                  18.43            66.00                   84.62           80.00             8.43            0.47      2799.95      4557.81              True              15.33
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
  mode1_open_loop                 wconhist_oracle           NaN       41.28            29.49             70.76              NaN
  mode1_open_loop        opm_blind_bhp_frozen_inj         46.24       47.56            29.49             77.04             1.25
  mode1_open_loop       opm_blind_lrat_frozen_inj         41.16       46.01            29.49             75.49           -12.31
  mode1_open_loop              opm_oracle_inj_bhp         37.01       47.76            29.49             77.25           -10.47
  mode1_open_loop               naive_frozen_tcut        188.38       14.09            29.49             15.40           189.05
  mode1_open_loop              arps_dca_open_loop        143.88       14.09            29.49             15.40           144.40
  mode1_open_loop crmp_koval_open_loop_frozen_inj        120.77        4.98            29.49             26.81           121.23
  mode1_open_loop crmp_koval_open_loop_oracle_inj        113.29        5.02            29.49             26.65           113.71
mode2_rolling_h1m                   rolling_naive         31.48        4.12            29.49             28.48            16.31
mode2_rolling_h1m                     rolling_dca         30.67        4.12            29.49             28.48             9.07
mode2_rolling_h1m              rolling_crmp_koval         30.63        4.09            29.49             29.11            14.46
mode2_rolling_h1m                       Q-HistGBR         48.62        4.15            29.49             29.24            31.22
mode2_rolling_h1m                           Q-GRU         45.48        4.23            29.49             29.69            28.33
mode2_rolling_h1m                           Q-TCN         48.26        4.09            29.49             29.76            28.20
mode2_rolling_h1m                Blend (50/25/25)         46.96        4.17            29.49             29.60            29.02
mode2_rolling_h3m                   rolling_naive         72.59        7.52            29.49             26.35            48.69
mode2_rolling_h3m                     rolling_dca         60.73        7.52            29.49             26.35            26.86
mode2_rolling_h3m              rolling_crmp_koval         60.61        6.07            29.49             28.81            38.56
mode2_rolling_h3m                       Q-HistGBR         66.59        6.54            29.49             29.51            39.54
mode2_rolling_h3m                           Q-GRU         63.17        5.65            29.49             30.48            39.26
mode2_rolling_h3m                           Q-TCN         73.59        5.31            29.49             30.16            51.30
mode2_rolling_h3m                Blend (50/25/25)         66.63        5.75            29.49             30.16            42.34
```

## Honest Weaknesses & Limitations
- **Open-Loop Shut-In Blindness:** Mode 1 models (`OPM`, `CRMP+Koval`, `Arps DCA`, `Naive`) have zero knowledge of post-`T_cut` operational shut-ins (`B-1H` active only 2/15 mo, `E-2AH` 6/15 mo, `D-4AH` 8/15 mo), inflating unweighted macro All-10 Oil WAPE across every open-loop method.
- **Young-Well & Small-Sample Monthly Panel:** Only `109` monthly steps (`94` pre-cutoff) exist; `E-2AH` (`1` active pre-cutoff month) and `E-3CH` (`4` active pre-cutoff months) require CRMP/Koval/DCA fallbacks and unstarted masking for `E-2AH` at `H=3m` (`2005-09`, `2005-10`).
- **WAG Gas Equivalence Approximation:** `tot_inj_rate = winj_rate + 0.004 * ginj_rate` approximates ~250 bar reservoir gas FVF without full EOS PVT coupling, whereas OPM Flow solves 3-phase black-oil + gas dissolution rigorously.
- **Deck Artifact (`E-3CH`):** `NORNE_ATW2013.DATA` enforces an atmospheric `1.01325 bara` BHP floor on `E-3CH`.
- **Compute Context:** OPM Flow runtimes reflect 4-rank CPU High-RAM Colab (`298.72s` history checkpoint + `28.36–30.97s` restarts); CRMP+Koval and Mode 2 ML runtimes reflect local Windows GTX 1650.
