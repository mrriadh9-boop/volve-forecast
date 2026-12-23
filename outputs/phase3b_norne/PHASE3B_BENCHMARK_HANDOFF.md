# Phase 3B-A2 — Norne Head-to-Head Benchmark Handoff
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
             arps_dca_open_loop              10                 4                    63.67                      82.67                          108.97              306.17                  12.14              18.87                 3450.44                  49.50               0.04
crmp_koval_open_loop_frozen_inj              10                 4                    60.64                      77.07                          118.70              633.15                  10.76              18.59                 3450.44                  14.90               0.24
crmp_koval_open_loop_oracle_inj              10                 4                    60.44                      74.58                          114.44              533.37                  10.61              18.41                 3450.44                   6.59               0.27
```

## Mode 2 — Pre-Cutoff 3-Fold Expanding CV (`2004-03 .. 2005-08`, Strictly `< T_cut`)
```text
 horizon_months          case_name  oil_wape_continuous_pct  oil_wape_vol_weighted_pct  active_only_oil_wape_all10_pct  wc_mae_continuous_pts  wc_mean_error_pts  field_cum_oil_err_pct
              1      rolling_naive                    22.84                      19.61                           32.65                   4.78               4.11                   1.30
              1        rolling_dca                    23.41                      19.93                           32.29                   4.78               4.11                  -0.73
              1 rolling_crmp_koval                    24.38                      21.51                           34.73                   4.83               4.81                  -2.16
              1          Q-HistGBR                    29.67                      24.98                           38.01                   4.37               3.86                  -7.82
              1              Q-GRU                    27.41                      22.85                           35.78                   4.58               4.06                  -7.01
              1              Q-TCN                    28.45                      25.62                           37.70                   4.60               4.20                  -6.79
              1   Blend (50/25/25)                    27.03                      23.09                           35.39                   4.51               3.99                  -7.16
              3      rolling_naive                    42.83                      34.16                           51.39                  13.67              11.86                   2.93
              3        rolling_dca                    43.45                      34.30                           48.98                  13.67              11.86                  -2.86
              3 rolling_crmp_koval                    42.63                      35.51                           53.24                  12.57              12.19                  -7.37
              3          Q-HistGBR                    47.33                      37.22                           53.52                  12.60              11.03                 -13.83
              3              Q-GRU                    46.30                      39.08                           51.06                  13.05              11.43                 -17.87
              3              Q-TCN                    43.80                      36.58                           50.11                  12.54              11.53                 -15.80
              3   Blend (50/25/25)                    44.66                      36.94                           50.46                  12.61              11.14                 -16.35
```

## Mode 2 — Blind Test Rolling Causal Multi-Horizon (`H=1m` & `H=3m`)
```text
 horizon_months          case_name  oil_wape_continuous_pct  oil_wape_vol_weighted_pct  active_only_oil_wape_all10_pct  wc_mae_continuous_pts  wc_mean_error_pts  field_cum_oil_obs_ksm3  field_cum_oil_err_pct  oil_cov_cal_pct  oil_cov_cal_active_pct  wc_cov_cal_pct  oil_winkler_cal  wc_winkler_cal  mc_p90_ksm3  mc_p10_ksm3 mc_actual_in_band  total_runtime_sec
              1      rolling_naive                    26.72                      26.63                           47.53                   2.75               5.65                 3450.44                   8.77              NaN                     NaN             NaN              NaN             NaN          NaN          NaN               NaN               0.01
              1        rolling_dca                    25.84                      26.01                           45.75                   2.75               5.65                 3450.44                   3.18              NaN                     NaN             NaN              NaN             NaN          NaN          NaN               NaN               0.01
              1 rolling_crmp_koval                    27.70                      29.49                           61.42                   3.81               6.46                 3450.44                  -3.89              NaN                     NaN             NaN              NaN             NaN          NaN          NaN               NaN               0.22
              1          Q-HistGBR                    32.28                      32.16                           53.84                   2.65               5.17                 3450.44                  11.74            61.33                   78.63           80.34             4.30            0.24      3429.84      4285.71              True               1.21
              1              Q-GRU                    38.40                      38.61                           78.71                   2.55               5.03                 3450.44                  26.32            56.67                   72.65           88.03             4.73            0.26      4004.70      4594.59             False               9.45
              1              Q-TCN                    49.75                      46.15                           91.50                   2.96               4.84                 3450.44                  35.17            62.00                   78.63           86.32             4.75            0.25      4122.10      5131.77             False              12.67
              1   Blend (50/25/25)                    37.73                      37.05                           71.33                   2.59               4.91                 3450.44                  24.89            59.33                   76.07           85.47             4.66            0.25      3954.36      4579.72             False              23.32
              3      rolling_naive                    51.55                      51.16                           69.87                   6.31              15.89                 3450.44                  29.21              NaN                     NaN             NaN              NaN             NaN          NaN          NaN               NaN               0.01
              3        rolling_dca                    45.16                      46.54                           65.78                   6.31              15.89                 3450.44                  13.92              NaN                     NaN             NaN              NaN             NaN          NaN          NaN               NaN               0.01
              3 rolling_crmp_koval                    44.08                      47.71                           63.48                   7.44              17.07                 3450.44                  -6.59              NaN                     NaN             NaN              NaN             NaN          NaN          NaN               NaN               0.23
              3          Q-HistGBR                    43.95                      45.79                           54.67                   6.11               7.61                 3450.44                  16.91            68.00                   87.18           86.96             7.76            0.46      2800.31      4295.27              True               1.35
              3              Q-GRU                    72.59                      66.48                           87.36                   5.28               9.24                 3450.44                  59.32            63.33                   81.20           75.65             8.53            0.48      3860.66      6673.34             False               6.17
              3              Q-TCN                    48.70                      50.40                           65.84                   7.02              11.23                 3450.44                  33.64            64.67                   82.91           86.96             8.79            0.50      3322.66      5279.17              True               8.10
              3   Blend (50/25/25)                    55.06                      53.78                           70.91                   5.76               9.15                 3450.44                  42.30            66.00                   84.62           83.48             8.47            0.47      3500.46      5596.54             False              15.62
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
mode2_rolling_h1m                       Q-HistGBR         44.20        4.15            29.49             29.24            28.02
mode2_rolling_h1m                           Q-GRU         55.77        4.13            29.49             28.91            46.48
mode2_rolling_h1m                           Q-TCN         63.21        4.08            29.49             29.32            56.19
mode2_rolling_h1m                Blend (50/25/25)         53.72        4.12            29.49             29.09            44.29
mode2_rolling_h3m                   rolling_naive         72.59        7.52            29.49             26.35            48.69
mode2_rolling_h3m                     rolling_dca         60.73        7.52            29.49             26.35            26.86
mode2_rolling_h3m              rolling_crmp_koval         60.61        6.07            29.49             28.81            38.56
mode2_rolling_h3m                       Q-HistGBR         66.26        6.54            29.49             29.51            35.28
mode2_rolling_h3m                           Q-GRU         81.52        5.73            29.49             30.48            81.37
mode2_rolling_h3m                           Q-TCN         78.66        5.64            29.49             30.51            61.13
mode2_rolling_h3m                Blend (50/25/25)         74.17        5.83            29.49             30.25            64.79
```

## Honest Weaknesses & Limitations
- **Open-Loop Shut-In Blindness:** Mode 1 models (`OPM`, `CRMP+Koval`, `Arps DCA`, `Naive`) have zero knowledge of post-`T_cut` operational shut-ins (`B-1H` active only 2/15 mo, `E-2AH` 6/15 mo, `D-4AH` 8/15 mo), inflating unweighted macro All-10 Oil WAPE across every open-loop method.
- **Young-Well & Small-Sample Monthly Panel:** Only `109` monthly steps (`94` pre-cutoff) exist; `E-2AH` (`1` active pre-cutoff month) and `E-3CH` (`4` active pre-cutoff months) require CRMP/Koval/DCA fallbacks and unstarted masking for `E-2AH` at `H=3m` (`2005-09`, `2005-10`).
- **WAG Gas Equivalence Approximation:** `tot_inj_rate = winj_rate + 0.004 * ginj_rate` approximates ~250 bar reservoir gas FVF without full EOS PVT coupling, whereas OPM Flow solves 3-phase black-oil + gas dissolution rigorously.
- **Deck Artifact (`E-3CH`):** `NORNE_ATW2013.DATA` enforces an atmospheric `1.01325 bara` BHP floor on `E-3CH`.
- **Compute Context:** OPM Flow runtimes reflect 4-rank CPU High-RAM Colab (`298.72s` history checkpoint + `28.36–30.97s` restarts); CRMP+Koval and Mode 2 ML runtimes reflect local Windows GTX 1650.
