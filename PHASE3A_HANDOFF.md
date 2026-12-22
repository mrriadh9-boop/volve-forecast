# Phase 3A Handoff Report — `volve-forecast` v0.4.0-dev

**Test Cutoff:** `2015-06-01` | **Tables Dir:** `/content/volve_work/repo/outputs/tables`

## 1. Selected Configuration (Strictly Pre-Cutoff CV)

```json
{
  "target_mode": "median_log1p",
  "feature_set": "v1_baseline",
  "model_family": "blend_all",
  "model_label": "blend_gru50_tcn25_gbr25_asym_decoupled_v1",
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
  "decoupled_targets": true,
  "pruning_preset": "asymmetric",
  "monotonic_quantiles": false,
  "uptime_model_selected": "naive_trailing_60d",
  "uptime_ml_model": "hurdle_cls_cond",
  "uptime_naive_model": "naive_trailing_60d",
  "phase2_promotion_note": "Retained joint_v1 baseline (no decoupled/pruned/monotonic candidate cleared promotion gate). Winner=joint_v1 (decoupled=False, pruning=none, monotonic=False): Oil=18.64% (vs 18.64%), WC=3.74 pts (vs 3.74), OilWk=1.585 (vs 1.585), WCWk=0.249 (vs 0.249).",
  "oil_pruning_preset": "prune_moderate",
  "wc_pruning_preset": "none",
  "oil_monotonic_quantiles": true,
  "wc_monotonic_quantiles": false,
  "wc_physics_reg_weight": 0.0,
  "wc_physics_drop_tol": 0.05,
  "phase3a_promotion_note": "Promoted over joint_v1_baseline on pre-cutoff Phase 3A CV. Winner=asym_decoupled_v1 (fs=v1_baseline, dec=True, oil=prune_moderate/mono=True, wc=none/mono=False, wreg=0.0): Oil=18.75% (vs 18.81%), WC=3.65 pts (vs 3.73), OilWk=1.518 (vs 1.584), WCWk=0.243 (vs 0.248).",
  "phase3a_top_v3_h90_candidate": "joint_v3_crm_physics",
  "h90_promoted": true,
  "h90_config": {
    "config_label": "joint_v3_crm_physics",
    "feature_set": "v3_crm_physics",
    "decoupled_targets": false,
    "oil_pruning_preset": "none",
    "wc_pruning_preset": "none",
    "oil_monotonic_quantiles": false,
    "wc_monotonic_quantiles": false,
    "wc_physics_reg_weight": 0.0,
    "source": "phase3_cv_h90.csv"
  },
  "h90_config_label": "joint_v3_crm_physics",
  "h90_feature_set": "v3_crm_physics",
  "h90_decoupled_targets": false,
  "h90_oil_pruning_preset": "none",
  "h90_wc_pruning_preset": "none",
  "h90_oil_monotonic_quantiles": false,
  "h90_wc_monotonic_quantiles": false,
  "h90_wc_physics_reg_weight": 0.0,
  "h90_promotion_note": "Promoted joint_v3_crm_physics for H=90 strictly on pre-cutoff phase3_cv_h90.csv (beat joint_v1_baseline_h90 on all 4 metrics): Oil 32.62% vs 36.66%, WC 8.78 vs 10.88 pts, OilWk 2.809 vs 2.943, WCWk 0.710 vs 0.830."
}
```

## 2. Workstream 3A-1 — CRMP Connectivity Parameters (< 2015-06-01)

Source: `crmp_parameters.csv`

```text
   producer   tau_days     f_F4     f_F5  sum_f_j     J_bhp fit_cutoff  r2_liq_train
 15/9-F-1 C   5.000000 0.000000 0.139662 0.139662 23.053867 2015-06-01      0.016249
  15/9-F-11 365.000000 0.006192 0.106192 0.112384 22.877670 2015-06-01      0.222773
  15/9-F-12 365.000000 0.783748 0.092890 0.876638  0.000000 2015-06-01     -0.079183
  15/9-F-14 256.103334 0.210060 0.622217 0.832276 21.544729 2015-06-01      0.361718
15/9-F-15 D  50.138458 0.000000 0.039040 0.039040  0.448152 2015-06-01      0.671335
```

## 3. Workstream 3A-2 — Koval Fractional-Flow Parameters (< 2015-06-01)

Source: `koval_parameters.csv`

```text
   producer     K_val  V_p_mm3  W_max_mm3  wc_mae_train_pts fit_cutoff
 15/9-F-1 C 11.953944 0.444763   0.222195          5.706018 2015-06-01
  15/9-F-11 25.000000 7.759346   0.905582          6.020618 2015-06-01
  15/9-F-12  2.639657 4.761423  10.754057          8.984543 2015-06-01
  15/9-F-14  4.152363 4.293593   9.762854          3.667052 2015-06-01
15/9-F-15 D 25.000000 1.828618   0.092916          1.271964 2015-06-01
```

## 4. Workstream 3A-3 — Phase 3A Pre-Cutoff CV Ablation

Source: `phase3_cv_experiments.csv`

```text
             experiment                           variant  oof_rows  oil_naive_all_pct  oil_all_pct  oil_cont_pct  oil_cyclic_pct  oil_f1c_pct  oil_f15d_pct  wc_naive_all_pts  wc_all_pts  oil_cov_pct  wc_cov_pct  oil_winkler  wc_winkler                                              cv_note                                                                                                                                                                                            fold_well_counts_tr_va  F1_F-1C_tr  F1_F-1C_va  F1_F-11_tr  F1_F-11_va  F1_F-12_tr  F1_F-12_va  F1_F-14_tr  F1_F-14_va  F1_F-15D_tr  F1_F-15D_va  F2_F-1C_tr  F2_F-1C_va  F2_F-11_tr  F2_F-11_va  F2_F-12_tr  F2_F-12_va  F2_F-14_tr  F2_F-14_va  F2_F-15D_tr  F2_F-15D_va  F3_F-1C_tr  F3_F-1C_va  F3_F-11_tr  F3_F-11_va  F3_F-12_tr  F3_F-12_va  F3_F-14_tr  F3_F-14_va  F3_F-15D_tr  F3_F-15D_va  horizon_days    feature_set decoupled_targets oil_pruning_preset wc_pruning_preset oil_monotonic_quantiles wc_monotonic_quantiles  wc_physics_reg_weight
Phase3A_PhysicsBaseline                crmp_koval_physics      1100          19.311368    25.805374     25.805374             NaN    41.644531      9.598218          4.192429    4.604472     0.000000    2.549020     3.149176    0.460447 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30 v3_crm_physics             False               none              none                   False                  False                    0.0
          Phase3A_Blend                 joint_v1_baseline      1100          19.311368    18.811206     18.811206             NaN    25.218443     12.069794          4.192429    3.731609    61.988735   68.531650     1.584195    0.247615 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30    v1_baseline             False               none              none                   False                  False                    0.0
            Phase3A_GRU             joint_v1_baseline_gru      1100          19.311368    19.475672     19.475672             NaN    25.770943     14.013706          4.192429    3.781168    50.081493   64.740383     1.723752    0.257140 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30    v1_baseline             False               none              none                   False                  False                    0.0
          Phase3A_Blend              joint_v3_crm_physics      1100          19.311368    24.313964     24.313964             NaN    26.859569     12.012107          4.192429    4.694379    60.088551   61.343056     1.629262    0.276121 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30 v3_crm_physics             False               none              none                   False                  False                    0.0
            Phase3A_GRU          joint_v3_crm_physics_gru      1100          19.311368    26.330687     26.330687             NaN    28.770614     12.741374          4.192429    5.446747    51.837865   50.530203     1.813437    0.360008 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30 v3_crm_physics             False               none              none                   False                  False                    0.0
          Phase3A_Blend                 asym_decoupled_v1      1100          19.311368    18.751725     18.751725             NaN    24.400226     10.976232          4.192429    3.645398    73.824496   62.811336     1.517621    0.242999 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30    v1_baseline              True     prune_moderate              none                    True                  False                    0.0
            Phase3A_GRU             asym_decoupled_v1_gru      1100          19.311368    19.462616     19.462616             NaN    24.245622     12.444536          4.192429    3.620509    67.518584   56.209705     1.585137    0.249281 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30    v1_baseline              True     prune_moderate              none                    True                  False                    0.0
          Phase3A_Blend             asym_decoupled_v3_crm      1100          19.311368    25.872341     25.872341             NaN    24.447209     12.243414          4.192429    4.603463    66.193586   64.158508     1.552811    0.272266 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30 v3_crm_physics              True     prune_moderate              none                    True                  False                    0.0
            Phase3A_GRU         asym_decoupled_v3_crm_gru      1100          19.311368    29.614503     29.614503             NaN    24.900122     12.565882          4.192429    5.488865    57.580554   54.562426     1.637258    0.342846 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30 v3_crm_physics              True     prune_moderate              none                    True                  False                    0.0
          Phase3A_Blend     asym_decoupled_v3_crm_physreg      1100          19.311368    26.327362     26.327362             NaN    24.536458     12.503516          4.192429    4.769653    65.997846   61.994208     1.553977    0.288218 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30 v3_crm_physics              True     prune_moderate              none                    True                  False                    2.0
            Phase3A_GRU asym_decoupled_v3_crm_physreg_gru      1100          19.311368    29.614503     29.614503             NaN    24.900122     12.565882          4.192429    5.720891    57.580554   49.542221     1.637258    0.386163 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30 v3_crm_physics              True     prune_moderate              none                    True                  False                    2.0
      Phase3A_H90_Check            crmp_koval_physics_h90      1101          38.525630    39.002987     39.002987             NaN    41.722000     13.316786         10.850539   10.355447     0.000000    2.679426     5.994788    1.035545 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct)    F1[F-1 C:0/80,F-11:273/90,F-12:1964/85,F-14:1855/90,F-15 D:96/84] | F2[F-1 C:80/39,F-11:363/88,F-12:2049/58,F-14:1945/90,F-15 D:180/59] | F3[F-1 C:119/18,F-11:451/92,F-12:2107/70,F-14:2035/92,F-15 D:239/66]           0          80         273          90        1964          85        1855          90           96           84          80          39         363          88        2049          58        1945          90          180           59         119          18         451          92        2107          70        2035          92          239           66            90 v3_crm_physics               NaN                NaN               NaN                     NaN                    NaN                    NaN
      Phase3A_H90_Check             joint_v1_baseline_h90      1101          38.525630    36.659458     36.659458             NaN    51.647523     15.138833         10.850539   10.881658    53.912098   57.032532     2.943400    0.829801 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct)    F1[F-1 C:0/80,F-11:273/90,F-12:1964/85,F-14:1855/90,F-15 D:96/84] | F2[F-1 C:80/39,F-11:363/88,F-12:2049/58,F-14:1945/90,F-15 D:180/59] | F3[F-1 C:119/18,F-11:451/92,F-12:2107/70,F-14:2035/92,F-15 D:239/66]           0          80         273          90        1964          85        1855          90           96           84          80          39         363          88        2049          58        1945          90          180           59         119          18         451          92        2107          70        2035          92          239           66            90    v1_baseline             False               none              none                   False                  False                    0.0
      Phase3A_H90_Check          joint_v3_crm_physics_h90      1101          38.525630    32.615260     32.615260             NaN    35.631862     16.031588         10.850539    8.778380    51.247726   54.715060     2.809405    0.709652 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct)    F1[F-1 C:0/80,F-11:273/90,F-12:1964/85,F-14:1855/90,F-15 D:96/84] | F2[F-1 C:80/39,F-11:363/88,F-12:2049/58,F-14:1945/90,F-15 D:180/59] | F3[F-1 C:119/18,F-11:451/92,F-12:2107/70,F-14:2035/92,F-15 D:239/66]           0          80         273          90        1964          85        1855          90           96           84          80          39         363          88        2049          58        1945          90          180           59         119          18         451          92        2107          70        2035          92          239           66            90 v3_crm_physics             False               none              none                   False                  False                    0.0
```

## 5. Workstream 3A-3 — Dedicated H=90 Pre-Cutoff CV Check

Source: `phase3_cv_h90.csv`

```text
       experiment                  variant  oof_rows  oil_naive_all_pct  oil_all_pct  oil_cont_pct  oil_cyclic_pct  oil_f1c_pct  oil_f15d_pct  wc_naive_all_pts  wc_all_pts  oil_cov_pct  wc_cov_pct  oil_winkler  wc_winkler                                              cv_note                                                                                                                                                                                         fold_well_counts_tr_va  F1_F-1C_tr  F1_F-1C_va  F1_F-11_tr  F1_F-11_va  F1_F-12_tr  F1_F-12_va  F1_F-14_tr  F1_F-14_va  F1_F-15D_tr  F1_F-15D_va  F2_F-1C_tr  F2_F-1C_va  F2_F-11_tr  F2_F-11_va  F2_F-12_tr  F2_F-12_va  F2_F-14_tr  F2_F-14_va  F2_F-15D_tr  F2_F-15D_va  F3_F-1C_tr  F3_F-1C_va  F3_F-11_tr  F3_F-11_va  F3_F-12_tr  F3_F-12_va  F3_F-14_tr  F3_F-14_va  F3_F-15D_tr  F3_F-15D_va  horizon_days    feature_set decoupled_targets oil_pruning_preset wc_pruning_preset oil_monotonic_quantiles wc_monotonic_quantiles  wc_physics_reg_weight
Phase3A_H90_Check   crmp_koval_physics_h90      1101           38.52563    39.002987     39.002987             NaN    41.722000     13.316786         10.850539   10.355447     0.000000    2.679426     5.994788    1.035545 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:0/80,F-11:273/90,F-12:1964/85,F-14:1855/90,F-15 D:96/84] | F2[F-1 C:80/39,F-11:363/88,F-12:2049/58,F-14:1945/90,F-15 D:180/59] | F3[F-1 C:119/18,F-11:451/92,F-12:2107/70,F-14:2035/92,F-15 D:239/66]           0          80         273          90        1964          85        1855          90           96           84          80          39         363          88        2049          58        1945          90          180           59         119          18         451          92        2107          70        2035          92          239           66            90 v3_crm_physics               NaN                NaN               NaN                     NaN                    NaN                    NaN
Phase3A_H90_Check    joint_v1_baseline_h90      1101           38.52563    36.659458     36.659458             NaN    51.647523     15.138833         10.850539   10.881658    53.912098   57.032532     2.943400    0.829801 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:0/80,F-11:273/90,F-12:1964/85,F-14:1855/90,F-15 D:96/84] | F2[F-1 C:80/39,F-11:363/88,F-12:2049/58,F-14:1945/90,F-15 D:180/59] | F3[F-1 C:119/18,F-11:451/92,F-12:2107/70,F-14:2035/92,F-15 D:239/66]           0          80         273          90        1964          85        1855          90           96           84          80          39         363          88        2049          58        1945          90          180           59         119          18         451          92        2107          70        2035          92          239           66            90    v1_baseline             False               none              none                   False                  False                    0.0
Phase3A_H90_Check joint_v3_crm_physics_h90      1101           38.52563    32.615260     32.615260             NaN    35.631862     16.031588         10.850539    8.778380    51.247726   54.715060     2.809405    0.709652 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:0/80,F-11:273/90,F-12:1964/85,F-14:1855/90,F-15 D:96/84] | F2[F-1 C:80/39,F-11:363/88,F-12:2049/58,F-14:1945/90,F-15 D:180/59] | F3[F-1 C:119/18,F-11:451/92,F-12:2107/70,F-14:2035/92,F-15 D:239/66]           0          80         273          90        1964          85        1855          90           96           84          80          39         363          88        2049          58        1945          90          180           59         119          18         451          92        2107          70        2035          92          239           66            90 v3_crm_physics             False               none              none                   False                  False                    0.0
```

## 6. Stage-1 Calendar-Day Uptime CV

Source: `uptime_cv.csv`

```text
              mode family  oof_rows  uptime_rmse_pts  uptime_mae_pts  active_brier  cum_uptime_bias_pct  f1c_uptime_mae_pts  f15d_uptime_mae_pts
naive_trailing_60d  Naive      1365        32.302530       23.809662      0.140459            -0.472396           42.893985            33.952129
naive_trailing_30d  Naive      1365        34.413206       24.092376      0.160270            -1.361691           43.654635            34.513928
   hurdle_cls_cond     ML      1365        38.456300       28.343554      0.167847            -1.622895           45.877628            30.395664
    direct_hgb_reg     ML      1365        40.130123       31.382889      0.179098            -7.903365           44.042265            37.353018
```

## 7. Step 5 — Blind-Test Raw P50 Scoreboard (incl. CRMP+Koval)

Source: `step5_scoreboard.csv`

```text
              Well     Regime  Oil Naive (%)  Oil Arps (%)  Oil Rolling DCA (%)  Oil CRMP+Koval (%)  Oil Q-HistGBR (%)  Oil Q-GRU (%)  Oil P50 Ens (%)  Oil Band Cov (%)  WC Naive (pts)  WC Koval (pts)  WC Q-HistGBR (pts)  WC Q-GRU (pts)  WC P50 Ens (pts)  WC Band Cov (%)
         15/9-F-11 Continuous      14.625704     36.174228            14.224658            9.224283          19.726594      10.391250        11.628851         93.478261        4.085082        3.286772            3.238029        3.430786          3.300037        34.782609
         15/9-F-12 Continuous      16.005766     59.178120            14.338571           25.888477          12.570430      11.879611        11.384553         83.908046        2.340045        2.057251            1.497964        1.370908          1.405495        80.000000
        15/9-F-1 C     Cyclic      40.174573     37.419538            37.785822           42.506547          34.009383      38.271815        35.535407         46.564885        7.826950        7.062834            7.318762        6.176340          6.377905        61.068702
       15/9-F-15 D Continuous      20.925645     48.798291            20.489245           26.127267          20.508205      18.683973        19.010042         78.156997        5.048514        4.641427            4.851922        4.538791          4.508021        41.296928
         15/9-F-14 Continuous      11.075622     58.362663             9.891642           11.189088           9.086785       9.851004         9.417256         92.592593        0.543026        0.501444            0.575292        0.770545          0.636600        99.012346
 MEAN (Continuous) Continuous      15.658184     50.628325            14.736029           18.107279          15.473003      12.701460        12.860175         87.033974        3.004167        2.621724            2.540802        2.527758          2.462538        63.772971
     MEAN (Cyclic)     Cyclic      40.174573     37.419538            37.785822           42.506547          34.009383      38.271815        35.535407         46.564885        7.826950        7.062834            7.318762        6.176340          6.377905        61.068702
MEAN (All 5 wells)        All      20.561462     47.986568            19.345988           22.987132          19.180279      17.815531        17.395222         78.940156        3.968723        3.509946            3.496394        3.257474          3.245612        63.232117
```

## 8. Step 6A — Causal CQR + ACI Scoreboard

Source: `step6_scoreboard.csv`

```text
              Well     Regime  Oil Naive (%)  Oil P50 (%)  Oil Cov Raw (%)  Oil Cov CQR (%)  Oil Width Raw (Sm3/d)  Oil Width CQR (Sm3/d)  WC Cov Raw (%)  WC Cov CQR (%)  WC Width Raw (pts)  WC Width CQR (pts)
         15/9-F-11 Continuous      14.625704    11.628851        93.478261        70.434783             521.653641             612.111582       34.782609       78.695652            4.713577           14.054947
         15/9-F-12 Continuous      16.005766    11.384553        83.908046        74.712644             156.557363             130.047578       80.000000       81.379310            4.356206            4.833669
        15/9-F-1 C     Cyclic      40.174573    35.535407        46.564885        74.045802             202.174886             476.950981       61.068702       75.572519           14.074686           22.404496
       15/9-F-15 D Continuous      20.925645    19.010042        78.156997        79.180887              87.252297             149.774922       41.296928       77.474403            4.639486           25.213936
         15/9-F-14 Continuous      11.075622     9.417256        92.592593        80.493827              62.948120              59.748236       99.012346       79.259259            3.497071            2.129015
 MEAN (Continuous) Continuous      15.658184    12.860175        87.033974        76.205535             207.102855             237.920579       63.772971       79.202156            4.301585           11.557891
     MEAN (Cyclic)     Cyclic      40.174573    35.535407        46.564885        74.045802             202.174886             476.950981       61.068702       75.572519           14.074686           22.404496
MEAN (All 5 wells)        All      20.561462    17.395222        78.940156        75.773588             206.117261             285.726660       63.232117       78.476229            6.256205           13.727212
```

## 9. Step 6B — Active-Day Cumulative Oil

Source: `step6_cumulative.csv`

```text
                 Well     Regime  Test Days  Actual (kSm3)  Actual (kbbl)  Naive (kSm3)  Naive Err (%)  P50 (kSm3)  P50 Err (%)  Sum P90_cqr (kSm3)*  Sum P10_cqr (kSm3)*
            15/9-F-11 Continuous        460     423.522559    2663.876755    466.574464      10.165197  448.035261     5.787815           340.530944           622.102272
            15/9-F-12 Continuous        435     147.907713     930.311525    162.017816       9.539802  150.271432     1.598104           126.785404           183.356101
           15/9-F-1 C     Cyclic        131      35.894834     225.771712     44.725810      24.602360   43.017019    19.841813            23.024314            85.504893
          15/9-F-15 D Continuous        293      53.079170     333.857932     55.408861       4.389087   53.959582     1.658679            38.048791            81.932843
            15/9-F-14 Continuous        405      62.529477     393.298579     67.362958       7.729924   64.804751     3.638722            54.671315            78.869351
FIELD TOTAL (5 wells)        All       1724     722.933753    4547.116503    796.089908      10.119344  760.088046     5.139377           583.060769          1051.765459
```

## 10. Step 6C — 2-Stage Calendar-Day Booked Oil & Error Decomposition

Source: `step6c_booked_calendar_oil.csv`

```text
                     Well     Regime  Calendar Days  Active Days  Actual Uptime (%)  CV-Selected Uptime (%)  ML Hurdle Uptime (%)  Actual Booked (kSm3)  Actual Booked (kbbl)  Naive Booked (kSm3)  Naive Err (%)  CV-Selected 2-Stage (kSm3)  CV-Selected 2-Stage (kbbl)  CV-Selected Err (%)  Shut-In / Uptime Err (kSm3)  Shut-In / Uptime Err (%)  Rate Err (kSm3)  Rate Err (%)  Shut-In Err Share (%)  ML Hurdle Challenger (kSm3)  ML Hurdle Err (%) Selected_Stage1_Mode ML_Challenger_Mode
                15/9-F-11 Continuous          475.0        460.0          96.003955               96.158750             84.985341             420.71505           2646.218053           464.991417      10.524075                  446.584374                 2808.931204             6.148894                     2.124774                  0.505039        23.744550      5.643856               8.213487                   390.125170          -7.270926   naive_trailing_60d    hurdle_cls_cond
                15/9-F-12 Continuous          475.0        435.0          90.579978               98.007568             71.629122             146.67610            922.564913           165.647917      12.934498                  154.125887                  969.422666             5.079074                     5.227429                  3.563927         2.222358      1.515147              70.168841                   120.512831         -17.837445   naive_trailing_60d    hurdle_cls_cond
                15/9-F-14 Continuous          475.0        405.0          84.657605               96.250854             86.720804              62.22103            391.358505            72.939021      17.225674                   70.600090                  444.061205            13.466604                     6.238126                 10.025752         2.140934      3.440852              74.449000                    63.172534           1.529232   naive_trailing_60d    hurdle_cls_cond
              15/9-F-15 D Continuous          475.0        319.0          65.354895               77.122701             89.694953              57.37461            360.875440            63.029363       9.855846                   62.593558                  393.701635             9.096268                     5.677780                  9.895979        -0.458832     -0.799712              92.523047                    74.382141          29.642958   naive_trailing_60d    hurdle_cls_cond
               15/9-F-1 C     Cyclic          326.0        148.0          44.438158               42.479342             46.725481              40.42567            254.269815            48.304394      19.489409                   49.714915                  312.697405            22.978579                    -1.328325                 -3.285846        10.617570     26.264425              11.119511                    48.030617          18.812173   naive_trailing_60d    hurdle_cls_cond
    FIELD TOTAL (5 wells)        All         2226.0       1767.0          78.333398               84.649463             77.907395             727.41246           4575.286725           814.912113      12.028891                  783.618824                 4928.814117             7.726890                    17.939784                  2.466246        38.266580      5.260644              31.917709                   696.223293          -4.287687   naive_trailing_60d    hurdle_cls_cond
MEAN |Well Err| (5 wells)  Macro Abs            NaN          NaN                NaN                     NaN                   NaN                   NaN                   NaN                  NaN      14.005900                         NaN                         NaN            11.353884                          NaN                  5.455309              NaN      7.532798              51.294777                          NaN          15.018547   naive_trailing_60d    hurdle_cls_cond
```

## 11. Pre-Cutoff Rolling OOF MC Calibration

Source: `step6_portfolio_mc_oof_validation.csv`

```text
           Method  Window (days)  N Windows  MC Cov 80 (%)  MC Mean Width (kSm3)  MC Winkler (kSm3)  Mean P50 Drift (%)  Naive Cov 80 (%)  Naive Mean Width (kSm3)  Target Cov (%)
     gaussian_ar1             30         35      74.285714             37.124999          61.182783           -5.958638         91.428571                97.060100            80.0
     gaussian_ar1             90         27      88.888889             71.897616          78.876415           -3.662035        100.000000               290.338216            80.0
gaussian_ar1_bias             30         35      77.142857             41.448048          63.267406           -4.441485         91.428571                97.060100            80.0
gaussian_ar1_bias             90         27      92.592593             90.687977          94.146408           -2.169674        100.000000               290.338216            80.0
     moving_block             30         35      71.428571             31.328451          60.262855           -5.757230         91.428571                97.060100            80.0
     moving_block             90         27      85.185185             61.810059          72.262733           -2.051788        100.000000               290.338216            80.0
```

## 12. Blind-Test Rolling OOF MC Calibration

Source: `step6_portfolio_mc_blind_rolling.csv`

```text
           Method  Window (days)  N Windows  MC Cov 80 (%)  MC Mean Width (kSm3)  MC Winkler (kSm3)  Mean P50 Drift (%)  Naive Cov 80 (%)  Naive Mean Width (kSm3)  Target Cov (%)
     gaussian_ar1             30         64      67.187500             14.201131          18.692117           -1.671543           95.3125                28.803770            80.0
     gaussian_ar1             90         56      69.642857             29.187336          39.695324           -1.120997          100.0000                84.719841            80.0
gaussian_ar1_bias             30         64      68.750000             14.499364          19.248152           -1.011915           95.3125                28.803770            80.0
gaussian_ar1_bias             90         56      75.000000             32.615693          41.737043           -0.632765          100.0000                84.719841            80.0
     moving_block             30         64      60.937500              9.658882          16.921694           -0.339525           95.3125                28.803770            80.0
     moving_block             90         56      51.785714             18.570991          43.244546           -0.349004          100.0000                84.719841            80.0
```

## 13. Correlated Portfolio Cumulative MC (Blind Test)

Source: `step6_portfolio_mc.csv`

```text
                 Well     Regime  Test Days  Actual (kSm3)  Actual (kbbl)  P50_daily_sum (kSm3)  Sum_P90_cqr (kSm3)  Sum_P10_cqr (kSm3)  Naive_Width (kSm3)  P90_mc (kSm3)  P50_mc (kSm3)  P10_mc (kSm3)  P90_mc (kbbl)  P50_mc (kbbl)  P10_mc (kbbl)  MC_Width (kSm3)  Width_Reduction (%)  Actual_In_MC_Band  P50_Drift (%)            Method  Phi_AR1  Gamma_Bias
            15/9-F-11 Continuous        460     423.522559    2663.876755            448.035261          340.530944          622.102272          281.571328     393.983018     445.146552     506.685474    2478.078630    2799.887576    3186.955753       112.702456            59.973746               True      -0.644750 gaussian_ar1_bias 0.938759       0.100
            15/9-F-12 Continuous        435     147.907713     930.311525            150.271432          126.785404          183.356101           56.570696     137.734969     149.979295     165.546365     866.326892     943.341386    1041.255308        27.811396            50.837806               True      -0.194406 gaussian_ar1_bias 0.891493       0.225
           15/9-F-1 C     Cyclic        131      35.894834     225.771712             43.017019           23.024314           85.504893           62.480579      30.501536      43.027896      60.417833     191.848888     270.637323     380.016735        29.916297            52.119046               True       0.025284 gaussian_ar1_bias 0.832157       0.225
          15/9-F-15 D Continuous        293      53.079170     333.857932             53.959582           38.048791           81.932843           43.884052      44.821503      53.779036      65.816875     281.918771     338.259959     413.975689        20.995372            52.157171               True      -0.334596 gaussian_ar1_bias 0.796981       0.225
            15/9-F-14 Continuous        405      62.529477     393.298579             64.804751           54.671315           78.869351           24.198036      59.544427      64.851185      71.448967     374.523180     407.901683     449.400482        11.904540            50.803694               True       0.071653 gaussian_ar1_bias 0.902476       0.225
FIELD TOTAL (5 wells)        All       1724     722.933753    4547.116503            760.088046          583.060769         1051.765459          468.704690     700.543301     759.570894     832.986061    4406.284800    4777.557192    5239.324697       132.442760            71.742813               True      -0.068038 gaussian_ar1_bias 0.872373       0.200
```

## 14. Step 7A — Blend Permutation Importance

Source: `step7a_importance.csv`

```text
          Feature Group  Delta Oil Err (%)  Oil Std (%)  Delta WC Err (pts)  WC Std (pts)  Baseline Oil Err (%)  Baseline WC Err (pts)
       Rate & On-Stream           0.562234     0.148806            0.071471      0.014163             17.395222               3.245612
        Surface & Choke           0.262816     0.072533           -0.023838      0.012482             17.395222               3.245612
  Field Water Injection           0.092192     0.021794           -0.021003      0.001323             17.395222               3.245612
 Cyclic Shut-In/Restart           0.072794     0.057820            0.010722      0.009671             17.395222               3.245612
     Reservoir Maturity           0.067359     0.012294            0.018328      0.002186             17.395222               3.245612
Downhole Pressure (PDG)           0.000000     0.000000           -0.002888      0.004812             17.395222               3.245612
     Water Cut Dynamics           0.000000     0.000000            0.149720      0.026865             17.395222               3.245612
```

## 15. Step 7B — Multi-Horizon Forecast Decay (incl. CRMP+Koval)

Source: `step7b_horizons.csv`

```text
 Horizon (days)       Scope               Config    Feature_Set  Test Rows  Oil Naive (%)  Oil Q-HistGBR (%)  Oil Q-GRU (%)  GRU vs Naive (%)  WC Naive (pts)  WC Q-HistGBR (pts)  WC Q-GRU (pts)  Oil CRMP+Koval (%)  WC Koval (pts)  Oil Blend (%)  Blend vs Naive (%)  WC Blend (pts)
              7  Continuous    asym_decoupled_v1    v1_baseline       1598       8.586437           7.847627       7.471313         12.987033        1.466235            1.471381        1.338967            8.574229        1.400562       7.187906           16.287675        1.272204
              7 All 5 wells    asym_decoupled_v1    v1_baseline       1694      15.142613          13.654348      14.507524          4.194050        3.015244            2.610146        2.205392           16.865511        2.964768      13.779481            9.001960        2.232489
             30  Continuous    asym_decoupled_v1    v1_baseline       1593      15.658184          15.473003      13.377282         14.566839        3.004167            2.540802        2.633022           18.107279        2.621724      13.481928           13.898524        2.544235
             30 All 5 wells    asym_decoupled_v1    v1_baseline       1724      20.561462          19.180279      17.973911         12.584470        3.968723            3.496394        3.397965           22.987132        3.509946      18.038905           12.268375        3.336027
             90  Continuous joint_v3_crm_physics v3_crm_physics       1587      29.076086          36.842362      26.125245         10.148686        7.769115            6.542451        9.500508           36.704901        6.076918      26.127582           10.140650        8.487967
             90 All 5 wells joint_v3_crm_physics v3_crm_physics       1672      31.001113          38.073017      28.180930          9.097037        7.852588            6.649263        8.842128           39.994809        6.358531      28.024573            9.601399        8.117903
```

