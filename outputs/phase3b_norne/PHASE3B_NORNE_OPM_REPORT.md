# Phase 3B-A1.1 — Norne OPM Flow Blind-Restart Report (Clean Conserved Baseline)
- **Branch:** `phase3b-subsurface-opm` | **T_cut:** `2005-09-01` (`15` complete months `2005-09-01 .. 2006-11-01`; `33` shared schedule dates)
- **Scored Producers (10):** `['B-1H', 'B-2H', 'B-3H', 'B-4DH', 'D-1CH', 'D-2H', 'D-4AH', 'E-1H', 'E-2AH', 'E-3CH']`
  - Continuous (`>=12/15` active mo, `6`): `['B-2H', 'B-4DH', 'D-1CH', 'D-2H', 'E-1H', 'E-3CH']`
  - Intermittent / Abandoned (`<12/15` active mo, `4`): `['B-1H', 'B-3H', 'D-4AH', 'E-2AH']`
- **Excluded Zero-Pre-Cutoff-Flow / Post-Only Producers (`4`):** `['B-1AH', 'B-1BH', 'D-3BH', 'K-3H']` *(mirrors Volve `15/9-F-5` rule; `D-3BH` had `0.0 Sm3/d` oil before `2005-09-01`, first production `2006-03-01`)*
- **Exact Ground-Truth Conservation:** `field_cum_oil_obs_ksm3 = 3450.4446 kSm3` **verified identical across ALL 8 scoreboard rows** (tolerance `0.001 kSm3`).
- **Notable Deck Control Note:** `E-3CH` carries a `frozen_wbhp_bara = 1.01325 bara` floor directly from `NORNE_ATW2013.DATA` (atmospheric BHP limit in the public deck).

## Scoreboard (Macro Well-Mean + Regime-Stratified + Volume-Weighted)
```text
                case_name cadence  n_scored_wells  n_excluded_wells  blind_oil_eligible  oil_mean_error_pct  oil_wape_continuous_pct  oil_wape_intermittent_pct  oil_wape_vol_weighted_pct  oil_wape_median_well_pct  active_only_oil_wape_all10_pct  wc_mean_error_pts  wc_mae_continuous_pts  mean_abs_well_cum_err_pct  field_cum_oil_obs_ksm3  field_cum_oil_pred_ksm3  field_cum_oil_err_pct
          wconhist_oracle monthly              10                 0               False                 NaN                      NaN                        NaN                        NaN                       NaN                             NaN          12.147658              13.014008                        NaN             3450.444592                      NaN                    NaN
          wconhist_oracle  native              10                 0               False                 NaN                      NaN                        NaN                        NaN                       NaN                             NaN          12.260688              13.350573                        NaN             3450.444592                      NaN                    NaN
 opm_blind_bhp_frozen_inj monthly              10                 0                True          534.061783                45.309462                1267.190265                  54.793074                 75.483695                       73.058416          11.933658              13.279801                 500.439569             3450.444592              3870.458408              12.172745
 opm_blind_bhp_frozen_inj  native              10                 0                True          865.532114                53.922900                2082.945937                  57.173326                 84.703822                       73.826140          11.534893              13.302701                 500.439569             3450.444592              3870.458408              12.172745
opm_blind_lrat_frozen_inj monthly              10                 0                True          288.134143                44.973294                 652.875417                  51.603397                 73.472027                       66.925838          12.198102              13.063650                 257.357717             3450.444592              3303.620080              -4.255235
opm_blind_lrat_frozen_inj  native              10                 0                True          441.637083                51.961680                1026.150188                  54.162944                 83.965544                       68.778061          11.791418              12.935525                 257.357717             3450.444592              3303.620080              -4.255235
       opm_oracle_inj_bhp monthly              10                 0                True          413.970306                42.750412                 970.800147                  51.044169                 74.906496                       69.533886          11.665219              12.798022                 382.694882             3450.444592              3490.070627               1.148433
       opm_oracle_inj_bhp  native              10                 0                True          640.030814                50.485701                1524.348483                  53.960621                 82.898492                       70.362347          11.232933              12.710177                 382.694882             3450.444592              3490.070627               1.148433
```

## Primary Case 1 (`opm_blind_bhp_frozen_inj`) — Full 10-Well Monthly Breakdown
```text
 well       regime  obs_active_steps  pred_active_steps  cum_oil_obs_ksm3  cum_oil_pred_ksm3  cum_oil_err_pct  oil_wape_pct  active_only_oil_wape_pct  obs_mean_wc_pct  pred_mean_wc_pct  wc_mae_pts
 B-1H intermittent                 2                 15              4.09             182.90          4374.09       4408.27                    159.70            50.85             45.09        5.76
E-2AH intermittent                 6                 15             40.43             173.11           328.13        426.10                    172.41            76.52             75.67       21.39
D-4AH intermittent                 8                 15             64.82             107.74            66.20        152.51                     84.83             3.65              4.08        5.78
B-4DH   continuous                15                 15            198.56             385.65            94.22         93.43                     93.43            58.65             63.57        5.23
 B-3H intermittent                11                 15            428.87             622.61            45.17         81.89                     41.79            72.58             75.12        6.72
 E-1H   continuous                15                 15            503.67             155.36           -69.15         69.08                     69.08            76.30             89.55       13.25
D-1CH   continuous                15                 15            405.83             410.91             1.25         46.24                     46.24            29.49             77.04       47.56
E-3CH   continuous                15                 15            406.62             379.38            -6.70         29.66                     29.66            76.49             81.25        4.77
 D-2H   continuous                15                 15            832.00             930.45            11.83         18.96                     18.96            50.04             46.44        6.82
 B-2H   continuous                15                 15            565.55             522.35            -7.64         14.49                     14.49            65.45             65.92        2.06
```

## Step-1 Collapse Checks
```text
                              pre_fopr  post_step1_fopr  rel_change_pct  collapse_detected                                             status_msg
opm_blind_bhp_frozen_inj   9024.294922      9049.726562        0.281813              False  OK: Step-1 FOPR change +0.3% (9024.3 -> 9049.7 Sm3/d)
opm_blind_lrat_frozen_inj  9024.294922      8743.257812       -3.114228              False  OK: Step-1 FOPR change -3.1% (9024.3 -> 8743.3 Sm3/d)
opm_oracle_inj_bhp         9024.294922      9049.726562        0.281813              False  OK: Step-1 FOPR change +0.3% (9024.3 -> 9049.7 Sm3/d)
```

## Artifact Policy Check
- Lightweight CSV + PNG + Markdown report only (**zero sklearn pickles**, zero raw multi-MB summary copies in git).
