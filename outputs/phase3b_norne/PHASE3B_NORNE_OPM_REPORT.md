# Phase 3B-A1.1 — Norne OPM Flow Blind-Restart Report
- **Branch:** `main` | **T_cut:** `2005-09-01` (`RESTART` step `218`)
- **Scored Producers (10):** `['B-1H', 'B-2H', 'B-3H', 'B-4DH', 'D-1CH', 'D-2H', 'D-4AH', 'E-1H', 'E-2AH', 'E-3CH']`
- **Excluded Post-Only / Zero-Pre-Cutoff-Flow:** `['B-1AH', 'B-1BH', 'D-3BH', 'K-3H']`
- **Conserved Obs Cum Oil:** `3450.4446 kSm3` across all `8` rows
- **Case Timings (s):** `{'case0_hist_ref': 215.42, 'opm_blind_bhp_frozen_inj': 24.83, 'opm_blind_lrat_frozen_inj': 34.21, 'opm_oracle_inj_bhp': 39.85}` | **Case 4 Quarterly Ran:** `False`

## Scoreboard (Macro Well-Mean + Regime-Stratified + Volume-Weighted)
```text
                case_name cadence  n_scored_wells  n_wc_scored_wells  n_wc_cont_scored_wells  n_wc_periods_total  n_excluded_wells  blind_oil_eligible  oil_mean_error_pct  oil_wape_continuous_pct  oil_wape_intermittent_pct  oil_wape_vol_weighted_pct  oil_wape_median_well_pct  active_only_oil_wape_all10_pct  wc_mean_error_pts  wc_mae_continuous_pts  mean_abs_well_cum_err_pct  field_cum_oil_obs_ksm3  field_cum_oil_pred_ksm3  field_cum_oil_err_pct
          wconhist_oracle monthly              10                 10                       6                 117                 4               False                 NaN                      NaN                        NaN                        NaN                       NaN                             NaN          12.138190              13.010098                        NaN             3450.444592                      NaN                    NaN
          wconhist_oracle  native              10                 10                       6                 236                 4               False                 NaN                      NaN                        NaN                        NaN                       NaN                             NaN          11.791731              13.072599                        NaN             3450.444592                      NaN                    NaN
 opm_blind_bhp_frozen_inj monthly              10                 10                       6                 117                 4                True          531.117315                45.509022                1259.529755                  54.789883                 75.773643                       73.251064          11.919394              13.276921                 500.354867             3450.444592              3870.204920              12.165398
 opm_blind_bhp_frozen_inj  native              10                 10                       6                 236                 4                True          536.020041                47.372457                1268.991416                  57.170202                 75.773643                       73.261802          11.462714              13.255494                 500.354867             3450.444592              3870.204920              12.165398
opm_blind_lrat_frozen_inj monthly              10                 10                       6                 117                 4                True          286.732235                45.122434                 649.146935                  51.579727                 73.968916                       67.059184          12.185768              13.064644                 257.264253             3450.444592              3303.983514              -4.244702
opm_blind_lrat_frozen_inj  native              10                 10                       6                 236                 4                True          291.453937                47.092856                 657.995558                  54.136863                 74.428025                       67.405580          11.767137              13.072888                 257.264253             3450.444592              3303.983514              -4.244702
       opm_oracle_inj_bhp monthly              10                 10                       6                 117                 4                True          411.045769                42.935614                 963.211001                  51.057555                 75.230473                       69.685640          11.648432              12.787292                 381.989894             3450.444592              3487.534342               1.074927
       opm_oracle_inj_bhp  native              10                 10                       6                 236                 4                True          416.129068                45.207438                 972.511513                  53.970045                 75.230473                       70.291600          11.208472              12.787501                 381.989894             3450.444592              3487.534342               1.074927
```

## Step-1 Collapse Checks
```text
                              pre_fopr  post_step1_fopr  rel_change_pct  collapse_detected                                             status_msg
opm_blind_bhp_frozen_inj   9023.887695      9049.276367        0.281350              False  OK: Step-1 FOPR change +0.3% (9023.9 -> 9049.3 Sm3/d)
opm_blind_lrat_frozen_inj  9023.887695      8819.827148       -2.261337              False  OK: Step-1 FOPR change -2.3% (9023.9 -> 8819.8 Sm3/d)
opm_oracle_inj_bhp         9023.887695      9041.509766        0.195282              False  OK: Step-1 FOPR change +0.2% (9023.9 -> 9041.5 Sm3/d)
```

## Artifact Policy Check
- Plain CSV/Parquet + PNG only (**zero sklearn pickles**).
