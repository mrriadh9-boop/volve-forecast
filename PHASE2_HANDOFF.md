# Phase 2 Handoff Report — `volve-forecast` v0.3.0

**Test Cutoff:** `2015-06-01` | **Tables Dir:** `/content/volve_work/repo/outputs/tables`

## 1. Selected Configuration (Strictly Pre-Cutoff CV)

```json
{
  "target_mode": "median_log1p",
  "feature_set": "v1_baseline",
  "model_family": "blend_all",
  "model_label": "blend_gru50_tcn25_gbr25_joint_v1",
  "blend_gru_weight": 0.5,
  "blend_tcn_weight": 0.25,
  "blend_gbr_weight": 0.25,
  "aci_gamma": 0.01,
  "min_hist": 15,
  "max_hist": 60,
  "causal_val_warmup": true,
  "cv_selection_note": "Selected strictly on expanding pre-cutoff CV (< 2015-06-01).",
  "asymmetric": false,
  "cqr_asymmetric_oof_note": "Promoted asymmetric=False on pre-cutoff Fold 3 OOF (warm=F1+2): Sym Oil Cov=78.1%, W=805.1, Wk=1.230, WC Cov=74.7%, WC Wk=0.269 vs Asym Oil Cov=78.9%, W=1142.1, Wk=1.526, WC Cov=73.9%, WC Wk=0.299.",
  "decoupled_targets": false,
  "pruning_preset": "none",
  "monotonic_quantiles": false,
  "uptime_model_selected": "naive_trailing_60d",
  "uptime_ml_model": "hurdle_cls_cond",
  "uptime_naive_model": "naive_trailing_60d",
  "phase2_promotion_note": "Retained joint_v1 baseline (no decoupled/pruned/monotonic candidate cleared promotion gate). Winner=joint_v1 (decoupled=False, pruning=none, monotonic=False): Oil=18.64% (vs 18.64%), WC=3.74 pts (vs 3.74), OilWk=1.585 (vs 1.585), WCWk=0.249 (vs 0.249)."
}
```

## 2. Workstream 2A — Decoupled / Pruning / Monotonic CV

Source: `phase2_cv_experiments.csv`

```text
   experiment                                variant  oof_rows  oil_naive_all_pct  oil_all_pct  oil_cont_pct  oil_cyclic_pct  oil_f1c_pct  oil_f15d_pct  wc_naive_all_pts  wc_all_pts  oil_cov_pct  wc_cov_pct  oil_winkler  wc_winkler                                              cv_note                                                                                                                                                                                            fold_well_counts_tr_va  F1_F-1C_tr  F1_F-1C_va  F1_F-11_tr  F1_F-11_va  F1_F-12_tr  F1_F-12_va  F1_F-14_tr  F1_F-14_va  F1_F-15D_tr  F1_F-15D_va  F2_F-1C_tr  F2_F-1C_va  F2_F-11_tr  F2_F-11_va  F2_F-12_tr  F2_F-12_va  F2_F-14_tr  F2_F-14_va  F2_F-15D_tr  F2_F-15D_va  F3_F-1C_tr  F3_F-1C_va  F3_F-11_tr  F3_F-11_va  F3_F-12_tr  F3_F-12_va  F3_F-14_tr  F3_F-14_va  F3_F-15D_tr  F3_F-15D_va  decoupled_targets   pruning_preset  monotonic_quantiles
Phase2A_Blend                               joint_v1      1100          19.311368    18.636119     18.636119             NaN    25.005921     11.611231          4.192429    3.744664    62.168591   66.993097     1.584523    0.249132 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90              False             none                False
  Phase2A_GRU                           joint_v1_gru      1100          19.311368    19.435048     19.435048             NaN    25.993939     13.635224          4.192429    3.809192    48.364603   63.387442     1.754754    0.258696 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90              False             none                False
Phase2A_Blend                         decoupled_full      1100          19.311368    19.216409     19.216409             NaN    24.442188     12.068046          4.192429    3.608746    66.577336   64.122549     1.568698    0.241032 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90               True             none                False
  Phase2A_GRU                     decoupled_full_gru      1100          19.311368    20.450550     20.450550             NaN    25.081487     13.685419          4.192429    3.620509    55.734232   56.209705     1.700961    0.249281 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90               True             none                False
Phase2A_Blend                  decoupled_prune_light      1100          19.311368    19.287120     19.287120             NaN    24.707153     12.418021          4.192429    3.758958    69.857242   68.319688     1.545033    0.240412 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90               True      prune_light                False
  Phase2A_GRU              decoupled_prune_light_gru      1100          19.311368    20.150130     20.150130             NaN    24.371554     14.672627          4.192429    3.800932    55.824893   59.529637     1.694349    0.254921 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90               True      prune_light                False
Phase2A_Blend               decoupled_prune_moderate      1100          19.311368    18.751329     18.751329             NaN    24.424296     10.273163          4.192429    3.888507    65.967242   72.407922     1.544726    0.253289 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90               True   prune_moderate                False
  Phase2A_GRU           decoupled_prune_moderate_gru      1100          19.311368    19.287094     19.287094             NaN    24.243805     10.743028          4.192429    4.011713    53.127843   69.680909     1.685627    0.258973 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90               True   prune_moderate                False
Phase2A_Blend             decoupled_prune_aggressive      1100          19.311368    18.922625     18.922625             NaN    24.511828     10.207590          4.192429    3.940400    66.889402   70.664334     1.531157    0.245053 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90               True prune_aggressive                False
  Phase2A_GRU         decoupled_prune_aggressive_gru      1100          19.311368    19.287094     19.287094             NaN    24.243805     10.743028          4.192429    3.883311    53.127843   67.649179     1.685627    0.256835 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90               True prune_aggressive                False
Phase2A_Blend               decoupled_full_monotonic      1100          19.311368    19.006792     19.006792             NaN    24.436442     12.056348          4.192429    3.759405    77.556144   68.280075     1.543854    0.255543 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90               True             none                 True
  Phase2A_GRU           decoupled_full_monotonic_gru      1100          19.311368    19.664437     19.664437             NaN    24.620679     13.567327          4.192429    3.940892    71.803680   63.459380     1.586220    0.263072 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90               True             none                 True
Phase2A_Blend     decoupled_prune_moderate_monotonic      1100          19.311368    18.594490     18.594490             NaN    23.842856     10.995587          4.192429    3.960227    74.326588   77.455174     1.517100    0.247360 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90               True   prune_moderate                 True
  Phase2A_GRU decoupled_prune_moderate_monotonic_gru      1100          19.311368    19.378785     19.378785             NaN    23.612251     12.615244          4.192429    4.178452    68.707305   81.274664     1.580660    0.257585 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90               True   prune_moderate                 True
```

## 3. Workstream 2B — Stage-1 Calendar-Day Uptime CV

Source: `uptime_cv.csv`

```text
              mode family  oof_rows  uptime_rmse_pts  uptime_mae_pts  active_brier  cum_uptime_bias_pct  f1c_uptime_mae_pts  f15d_uptime_mae_pts
naive_trailing_60d  Naive      1365        32.302530       23.809662      0.140459            -0.472396           42.893985            33.952129
naive_trailing_30d  Naive      1365        34.413206       24.092376      0.160270            -1.361691           43.654635            34.513928
   hurdle_cls_cond     ML      1365        38.456300       28.343554      0.167847            -1.622895           45.877628            30.395664
    direct_hgb_reg     ML      1365        40.130123       31.382889      0.179098            -7.903365           44.042265            37.353018
```

## 4. Step 5 — Blind-Test Raw P50 Scoreboard

Source: `step5_scoreboard.csv`

```text
              Well     Regime  Oil Naive (%)  Oil Arps (%)  Oil Rolling DCA (%)  Oil Q-HistGBR (%)  Oil Q-GRU (%)  Oil P50 Ens (%)  Oil Band Cov (%)  WC Naive (pts)  WC Q-HistGBR (pts)  WC Q-GRU (pts)  WC P50 Ens (pts)  WC Band Cov (%)
         15/9-F-11 Continuous      14.625704     36.174228            14.224658          15.583463      11.274355        12.033973         75.000000        4.085082            3.238029        3.285952          3.255656        42.826087
         15/9-F-12 Continuous      16.005766     59.178120            14.338571          12.604975      12.754683        11.620071         74.252874        2.340045            1.497964        1.703585          1.628717        75.172414
        15/9-F-1 C     Cyclic      40.174573     37.419538            37.785822          33.865492      39.164936        36.506234         43.511450        7.826950            7.318762        6.313382          6.437613        60.305344
       15/9-F-15 D Continuous      20.925645     48.798291            20.489245          20.497409      19.653429        19.548176         63.822526        5.048514            4.851922        4.481481          4.566533        45.392491
         15/9-F-14 Continuous      11.075622     58.362663             9.891642           8.508719      10.542822         9.380177         81.481481        0.543026            0.575292        0.673263          0.627974        99.259259
 MEAN (Continuous) Continuous      15.658184     50.628325            14.736029          14.298641      13.556323        13.145599         73.639220        3.004167            2.540802        2.536070          2.519720        65.662563
     MEAN (Cyclic)     Cyclic      40.174573     37.419538            37.785822          33.865492      39.164936        36.506234         43.511450        7.826950            7.318762        6.313382          6.437613        60.305344
MEAN (All 5 wells)        All      20.561462     47.986568            19.345988          18.212011      18.678045        17.817726         67.613666        3.968723            3.496394        3.291533          3.303298        64.591119
```

## 5. Step 6A — Causal CQR + ACI Scoreboard

Source: `step6_scoreboard.csv`

```text
              Well     Regime  Oil Naive (%)  Oil P50 (%)  Oil Cov Raw (%)  Oil Cov CQR (%)  Oil Width Raw (Sm3/d)  Oil Width CQR (Sm3/d)  WC Cov Raw (%)  WC Cov CQR (%)  WC Width Raw (pts)  WC Width CQR (pts)
         15/9-F-11 Continuous      14.625704    12.033973        75.000000        70.217391             334.664719             651.170955       42.826087       77.391304            5.428731           12.934053
         15/9-F-12 Continuous      16.005766    11.620071        74.252874        74.942529             114.091407             127.008322       75.172414       81.379310            4.243888            5.574781
        15/9-F-1 C     Cyclic      40.174573    36.506234        43.511450        76.335878             193.076935             539.866779       60.305344       77.862595           14.592863           22.735275
       15/9-F-15 D Continuous      20.925645    19.548176        63.822526        76.791809              68.043737             117.800489       45.392491       77.815700            5.693813           20.443154
         15/9-F-14 Continuous      11.075622     9.380177        81.481481        80.493827              51.866768              60.108120       99.259259       75.555556            4.208419            2.137582
 MEAN (Continuous) Continuous      15.658184    13.145599        73.639220        75.611389             142.166658             239.021972       65.662563       78.035467            4.893713           10.272392
     MEAN (Cyclic)     Cyclic      40.174573    36.506234        43.511450        76.335878             193.076935             539.866779       60.305344       77.862595           14.592863           22.735275
MEAN (All 5 wells)        All      20.561462    17.817726        67.613666        75.756287             152.348713             299.190933       64.591119       78.000893            6.833543           12.764969
```

## 6. Step 6B — Active-Day Cumulative Oil

Source: `step6_cumulative.csv`

```text
                 Well     Regime  Test Days  Actual (kSm3)  Actual (kbbl)  Naive (kSm3)  Naive Err (%)  P50 (kSm3)  P50 Err (%)  Sum P90_cqr (kSm3)*  Sum P10_cqr (kSm3)*
            15/9-F-11 Continuous        460     423.522559    2663.876755    466.574464      10.165197  448.773600     5.962148           338.414986           637.953626
            15/9-F-12 Continuous        435     147.907713     930.311525    162.017816       9.539802  149.923835     1.363095           128.092240           183.340860
           15/9-F-1 C     Cyclic        131      35.894834     225.771712     44.725810      24.602360   43.894748    22.287092            23.442268            94.164816
          15/9-F-15 D Continuous        293      53.079170     333.857932     55.408861       4.389087   54.742718     3.134090            42.075745            76.591288
            15/9-F-14 Continuous        405      62.529477     393.298579     67.362958       7.729924   65.203349     4.276177            56.130914            80.474703
FIELD TOTAL (5 wells)        All       1724     722.933753    4547.116503    796.089908      10.119344  762.538250     5.478303           588.156154          1072.525293
```

## 7. Step 6C — 2-Stage Calendar-Day Booked Oil & Error Decomposition

Source: `step6c_booked_calendar_oil.csv`

```text
                 Well     Regime  Calendar Days  Active Days  Actual Uptime (%)  Naive Uptime (%)  Hurdle Uptime (%)  Actual Booked (kSm3)  Actual Booked (kbbl)  Naive Booked (kSm3)  Naive Err (%)  Hurdle P50 Booked (kSm3)  Hurdle P50 Booked (kbbl)  Hurdle Err (%)  Shut-In / Uptime Err (kSm3)  Shut-In / Uptime Err (%)  Rate Err (kSm3)  Rate Err (%)  Shut-In Err Share (%)
            15/9-F-11 Continuous            475          460          96.003955         96.158750          84.985341             420.71505           2646.218053           464.991417      10.524075                390.417596               2455.652798       -7.201419                   -54.813383                -13.028624        24.515928      5.827205              69.096002
            15/9-F-12 Continuous            475          435          90.579978         98.007568          71.629122             146.67610            922.564913           165.647917      12.934498                120.389543                757.227445      -17.921500                   -28.172326                -19.207169         1.885769      1.285669              93.726251
            15/9-F-14 Continuous            475          405          84.657605         96.250854          86.720804              62.22103            391.358505            72.939021      17.225674                 63.580646                399.910233        2.185139                    -1.176514                 -1.890862         2.536130      4.076002              31.689382
          15/9-F-15 D Continuous            475          319          65.354895         77.122701          89.694953              57.37461            360.875440            63.029363       9.855846                 75.906456                477.437242       32.299733                    18.227805                 31.769810         0.304041      0.529922              98.359360
           15/9-F-1 C     Cyclic            326          148          44.438158         42.479342          46.725481              40.42567            254.269815            48.304394      19.489409                 50.054187                314.831366       23.817830                    -1.788845                 -4.425023        11.417363     28.242853              13.545488
FIELD TOTAL (5 wells)        All           2226         1767          78.333398         84.649463          77.907395             727.41246           4575.286725           814.912113      12.028891                700.348428               4405.059084       -3.720590                   -67.723264                 -9.310160        40.659231      5.589570              62.485426
```

## 8. Workstream 2C — Pre-Cutoff Rolling OOF MC Calibration

Source: `step6_portfolio_mc_oof_validation.csv`

```text
      Method  Window (days)  N Windows  MC Cov 80 (%)  MC Mean Width (kSm3)  MC Winkler (kSm3)  Naive Cov 80 (%)  Naive Mean Width (kSm3)  Target Cov (%)
gaussian_ar1             30         35      80.000000             52.963266          64.722270         91.428571                99.633054            80.0
gaussian_ar1             90         27      92.592593            103.596807         107.135738        100.000000               299.259153            80.0
moving_block             30         35      71.428571             51.003092          72.105600         91.428571                99.633054            80.0
moving_block             90         27      88.888889            102.151566         108.338878        100.000000               299.259153            80.0
```

## 9. Workstream 2C — Correlated Portfolio Cumulative MC (Blind Test)

Source: `step6_portfolio_mc.csv`

```text
                 Well     Regime  Test Days  Actual (kSm3)  Actual (kbbl)  P50_daily_sum (kSm3)  Sum_P90_cqr (kSm3)  Sum_P10_cqr (kSm3)  Naive_Width (kSm3)  P90_mc (kSm3)  P50_mc (kSm3)  P10_mc (kSm3)  P90_mc (kbbl)  P50_mc (kbbl)  P10_mc (kbbl)  MC_Width (kSm3)  Width_Reduction (%)  Actual_In_MC_Band       Method  Phi_AR1
            15/9-F-11 Continuous        460     423.522559    2663.876755            448.773600          338.414986          637.953626          299.538639     427.374630     469.121125     522.551995    2688.105548    2950.683103    3286.753165        95.177365            68.225346              False gaussian_ar1 0.927688
            15/9-F-12 Continuous        435     147.907713     930.311525            149.923835          128.092240          183.340860           55.248620     147.040589     153.406436     160.243542     924.857483     964.897453    1007.901555        13.202952            76.102657               True gaussian_ar1 0.881960
           15/9-F-1 C     Cyclic        131      35.894834     225.771712             43.894748           23.442268           94.164816           70.722548      43.618923      52.439963      64.029791     274.354774     329.837442     402.735272        20.410868            71.139518              False gaussian_ar1 0.847721
          15/9-F-15 D Continuous        293      53.079170     333.857932             54.742718           42.075745           76.591288           34.515543      52.663935      57.267723      63.319647     331.246184     360.203140     398.268596        10.655712            69.127787               True gaussian_ar1 0.882383
            15/9-F-14 Continuous        405      62.529477     393.298579             65.203349           56.130914           80.474703           24.343789      64.525890      67.126069      70.191162     405.855641     422.210272     441.489125         5.665271            76.728063              False gaussian_ar1 0.888579
FIELD TOTAL (5 wells)        All       1724     722.933753    4547.116503            762.538250          588.156154         1072.525293          484.369139     755.952518     801.168654     857.760095    4754.798291    5039.199227    5395.148684       101.807577            78.981407              False gaussian_ar1 0.885666
```

## 10. Step 7A — Blend Permutation Importance

Source: `step7a_importance.csv`

```text
          Feature Group  Delta Oil Err (%)  Oil Std (%)  Delta WC Err (pts)  WC Std (pts)  Baseline Oil Err (%)  Baseline WC Err (pts)
       Rate & On-Stream           0.725959     0.188761            0.059912      0.009302             17.817726               3.303298
 Cyclic Shut-In/Restart           0.357155     0.046420           -0.022274      0.005483             17.817726               3.303298
        Surface & Choke           0.260176     0.084928           -0.018549      0.006351             17.817726               3.303298
     Reservoir Maturity           0.082183     0.016594            0.004041      0.001547             17.817726               3.303298
  Field Water Injection           0.029042     0.034957           -0.017488      0.001035             17.817726               3.303298
Downhole Pressure (PDG)          -0.010542     0.024512           -0.012578      0.006742             17.817726               3.303298
     Water Cut Dynamics          -0.164308     0.040245            0.074941      0.013133             17.817726               3.303298
```

## 11. Step 7B — Multi-Horizon Forecast Decay

Source: `step7b_horizons.csv`

```text
 Horizon (days)       Scope  Test Rows  Oil Naive (%)  Oil Q-HistGBR (%)  Oil Q-GRU (%)  GRU vs Naive (%)  WC Naive (pts)  WC Q-HistGBR (pts)  WC Q-GRU (pts)  Oil Blend (%)  Blend vs Naive (%)  WC Blend (pts)
              7  Continuous       1598       8.586437           8.232286       8.700656         -1.330226        1.466235            1.471381        1.328766       7.786988            9.310595        1.292089
              7 All 5 wells       1694      15.142613          13.846941      16.622386         -9.772243        3.015244            2.610146        2.312843      13.728874            9.336165        2.370270
             30  Continuous       1593      15.658184          14.298641      14.338135          8.430414        3.004167            2.540802        2.513273      13.488215           13.858371        2.479072
             30 All 5 wells       1724      20.561462          18.212011      20.130184          2.097509        3.968723            3.496394        3.292270      18.495112           10.049625        3.285161
             90  Continuous       1587      29.076086          35.145570      23.847434         17.982654        7.769115            6.137083        6.077518      24.316117           16.370736        5.896846
             90 All 5 wells       1672      31.001113          35.867515      27.317380         11.882584        7.852588            6.429431        6.443510      26.986510           12.949867        6.233281
```

