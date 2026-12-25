# Phase 3A Handoff Report — `volve-forecast` v0.6.0

**Test Cutoff:** `2015-06-01` | **Tables Dir:** `outputs/tables`

## 1. Selected Configuration (Strictly Pre-Cutoff CV)

```json
{
  "target_mode": "median_log1p",
  "feature_set": "v1_baseline",
  "model_family": "blend_all",
  "model_label": "blend_gru50_tcn25_gbr25_joint_v1_baseline",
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
  "phase2_promotion_note": "Retained joint_v1 baseline (no decoupled/pruned/monotonic candidate cleared promotion gate). Winner=joint_v1 (decoupled=False, pruning=none, monotonic=False): Oil=18.64% (vs 18.64%), WC=3.74 pts (vs 3.74), OilWk=1.585 (vs 1.585), WCWk=0.249 (vs 0.249).",
  "oil_pruning_preset": "none",
  "wc_pruning_preset": "none",
  "oil_monotonic_quantiles": false,
  "wc_monotonic_quantiles": false,
  "wc_physics_reg_weight": 0.0,
  "wc_physics_drop_tol": 0.05,
  "phase3a_promotion_note": "Retained joint_v1_baseline (no Phase 3A candidate cleared promotion gate without Winkler degradation). Winner=joint_v1_baseline (fs=v1_baseline, dec=False, wctm=anchor_delta, oil=none/mono=False, wc=none/mono=False, wreg=0.0): Oil=18.67% (vs 18.67%), WC=3.72 pts (vs 3.72), OilWk=1.576 (vs 1.576), WCWk=0.248 (vs 0.248).",
  "phase3a_top_v3_h90_candidate": "asym_decoupled_v3_crm_koval_resid",
  "h90_promoted": true,
  "h90_config": {
    "config_label": "joint_v3_crm_koval_resid",
    "feature_set": "v3_crm_physics",
    "decoupled_targets": false,
    "oil_pruning_preset": "none",
    "wc_pruning_preset": "none",
    "oil_monotonic_quantiles": false,
    "wc_monotonic_quantiles": false,
    "wc_physics_reg_weight": 0.0,
    "wc_target_mode": "koval_residual",
    "source": "phase3_cv_h90.csv"
  },
  "h90_config_label": "joint_v3_crm_koval_resid",
  "h90_feature_set": "v3_crm_physics",
  "h90_decoupled_targets": false,
  "h90_oil_pruning_preset": "none",
  "h90_wc_pruning_preset": "none",
  "h90_oil_monotonic_quantiles": false,
  "h90_wc_monotonic_quantiles": false,
  "h90_wc_physics_reg_weight": 0.0,
  "h90_promotion_note": "Promoted joint_v3_crm_koval_resid for H=90 strictly on pre-cutoff phase3_cv_h90.csv (beat joint_v1_baseline_h90 on all 4 metrics): Oil 33.19% vs 36.62%, WC 7.88 vs 10.89 pts, OilWk 2.859 vs 2.940, WCWk 0.626 vs 0.831.",
  "wc_target_mode": "anchor_delta",
  "crmp_refine_tau": true,
  "koval_throughput_mode": "allocated_injection",
  "koval_k_ridge": 0.0,
  "cv_pruning_spec": {
    "provenance": "pre_cutoff_cv",
    "test_cutoff": "2015-06-01",
    "oil": {
      "drop_groups": [
        "Field Water Injection",
        "Reservoir Maturity",
        "Water Cut Dynamics"
      ],
      "drop_seq": [
        "field_wi_30d",
        "log_age_days",
        "wc_ff",
        "wc_rel"
      ],
      "drop_static": [
        "anchor_wc"
      ],
      "drop_tab": [
        "age_days",
        "anchor_wc",
        "cum_oil_mm3",
        "cum_wi_mm3",
        "field_wi_30d"
      ]
    },
    "wc": {
      "drop_groups": [
        "Cyclic Shut-In/Restart",
        "Downhole Pressure (PDG)",
        "Field Water Injection"
      ],
      "drop_seq": [
        "field_wi_30d",
        "log_dsr",
        "log_psl",
        "pdg_ff",
        "pdg_miss",
        "shut_in_30d"
      ],
      "drop_static": [
        "gap_norm",
        "log_dsr",
        "log_psl",
        "shut_in_30d"
      ],
      "drop_tab": [
        "cum_wi_mm3",
        "days_since_restart",
        "field_wi_30d",
        "gap_days",
        "pdg",
        "prev_shutin_len",
        "shut_in_30d"
      ]
    }
  },
  "h90_wc_target_mode": "koval_residual"
}
```

## 2. Workstream 3A-1 — CRMP Connectivity Parameters (< 2015-06-01)

Source: `crmp_parameters.csv`

```text
   producer   tau_days         f_F4     f_F5  sum_f_j     J_bhp fit_cutoff  r2_liq_train
 15/9-F-1 C   5.000000 3.076703e-20 0.139534 0.139534 23.103202 2015-06-01      0.016149
  15/9-F-11 365.000000 0.000000e+00 0.109549 0.109549 23.135996 2015-06-01      0.221251
  15/9-F-12 365.000000 6.984862e-01 0.179788 0.878274  0.000000 2015-06-01     -0.062057
  15/9-F-14 241.517461 3.015138e-01 0.532143 0.833657 25.002139 2015-06-01      0.366383
15/9-F-15 D  50.837364 0.000000e+00 0.038985 0.038985  0.428404 2015-06-01      0.671310
```

## 3. Workstream 3A-2 — Koval Fractional-Flow Parameters (< 2015-06-01)

Source: `koval_parameters.csv`

```text
   producer     K_val  V_p_mm3  W_max_mm3  wc_mae_train_pts fit_cutoff
 15/9-F-1 C 25.000000 0.867325   0.257964          5.938521 2015-06-01
  15/9-F-11 25.000000 3.656178   0.360235          5.283470 2015-06-01
  15/9-F-12  1.963274 4.858818  11.814183          6.850371 2015-06-01
  15/9-F-14  3.407896 4.810297  10.706288          3.296343 2015-06-01
15/9-F-15 D 25.000000 1.771188   0.091951          1.436036 2015-06-01
```

## 4. Pre-Cutoff CV Feature-Group Importance (< 2015-06-01)

Source: `pre_cutoff_cv_importance.csv`

```text
          Feature Group  Delta Oil Err (%)  Delta Oil Err Std (%)  Delta WC Err (pts)  Delta WC Err Std (pts)  N Eval  Drop Oil  Drop WC
       Rate & On-Stream           1.865119               0.784506            0.058481                0.082621      15     False    False
 Cyclic Shut-In/Restart           0.219147               0.385935           -0.007934                0.082519      15     False     True
        Surface & Choke           0.131589               0.237687            0.058613                0.048052      15     False    False
Downhole Pressure (PDG)           0.048551               0.113864           -0.012356                0.046347      15     False     True
     Reservoir Maturity          -0.003760               0.007616            0.006212                0.008600      15      True    False
     Water Cut Dynamics          -0.006120               0.084579            0.128880                0.155166      15      True    False
  Field Water Injection          -0.137583               0.173505           -0.016713                0.050247      15      True     True
```

## 5. Workstream 3A-3 — Phase 3A Pre-Cutoff CV Ablation

Source: `phase3_cv_experiments.csv`

```text
             experiment                               variant  oof_rows  oil_naive_all_pct  oil_all_pct  oil_cont_pct  oil_cyclic_pct  oil_f1c_pct  oil_f15d_pct  wc_naive_all_pts  wc_all_pts  oil_cov_pct  wc_cov_pct  oil_winkler  wc_winkler                                              cv_note                                                                                                                                                                                            fold_well_counts_tr_va  F1_F-1C_tr  F1_F-1C_va  F1_F-11_tr  F1_F-11_va  F1_F-12_tr  F1_F-12_va  F1_F-14_tr  F1_F-14_va  F1_F-15D_tr  F1_F-15D_va  F2_F-1C_tr  F2_F-1C_va  F2_F-11_tr  F2_F-11_va  F2_F-12_tr  F2_F-12_va  F2_F-14_tr  F2_F-14_va  F2_F-15D_tr  F2_F-15D_va  F3_F-1C_tr  F3_F-1C_va  F3_F-11_tr  F3_F-11_va  F3_F-12_tr  F3_F-12_va  F3_F-14_tr  F3_F-14_va  F3_F-15D_tr  F3_F-15D_va  horizon_days    feature_set decoupled_targets oil_pruning_preset wc_pruning_preset oil_monotonic_quantiles wc_monotonic_quantiles  wc_physics_reg_weight wc_target_mode
Phase3A_PhysicsBaseline                    crmp_koval_physics      1100          19.311368    24.799499     24.799499             NaN    39.673280      9.766927          4.192429    4.405884     0.000000    2.549020     3.093581    0.440588 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30 v3_crm_physics             False               none              none                   False                  False                    0.0   anchor_delta
          Phase3A_Blend                     joint_v1_baseline      1100          19.311368    18.666324     18.666324             NaN    24.603415     11.709931          4.192429    3.722853    63.890368   68.263131     1.576226    0.248178 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30    v1_baseline             False               none              none                   False                  False                    0.0   anchor_delta
            Phase3A_GRU                 joint_v1_baseline_gru      1100          19.311368    19.339943     19.339943             NaN    24.898230     13.467195          4.192429    3.755511    52.759846   64.520340     1.719635    0.260899 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30    v1_baseline             False               none              none                   False                  False                    0.0   anchor_delta
          Phase3A_Blend                  joint_v3_crm_physics      1100          19.311368    23.095825     23.095825             NaN    25.490577     12.727434          4.192429    4.391346    63.740385   59.468004     1.585408    0.267890 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30 v3_crm_physics             False               none              none                   False                  False                    0.0   anchor_delta
            Phase3A_GRU              joint_v3_crm_physics_gru      1100          19.311368    25.565996     25.565996             NaN    26.748415     14.027146          4.192429    5.020007    53.652018   49.711705     1.721481    0.349060 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30 v3_crm_physics             False               none              none                   False                  False                    0.0   anchor_delta
          Phase3A_Blend                     asym_decoupled_v1      1100          19.311368    19.129802     19.129802             NaN    23.541975     12.028229          4.192429    3.611941    69.200211   64.836586     1.567672    0.241853 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30    v1_baseline              True         cv_derived              none                    True                  False                    0.0   anchor_delta
            Phase3A_GRU                 asym_decoupled_v1_gru      1100          19.311368    19.613871     19.613871             NaN    23.359681     14.039234          4.192429    3.620509    69.323181   56.209705     1.568313    0.249281 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30    v1_baseline              True         cv_derived              none                    True                  False                    0.0   anchor_delta
          Phase3A_Blend                 asym_decoupled_v3_crm      1100          19.311368    22.996956     22.996956             NaN    23.655893     11.403359          4.192429    4.441726    69.869281   64.878239     1.598760    0.263823 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30 v3_crm_physics              True         cv_derived              none                    True                  False                    0.0   anchor_delta
            Phase3A_GRU             asym_decoupled_v3_crm_gru      1100          19.311368    26.699112     26.699112             NaN    23.183187     12.740146          4.192429    5.100159    61.766801   55.568350     1.661510    0.312539 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30 v3_crm_physics              True         cv_derived              none                    True                  False                    0.0   anchor_delta
          Phase3A_Blend         asym_decoupled_v3_crm_physreg      1100          19.311368    23.310866     23.310866             NaN    23.546687     11.387262          4.192429    4.482574    69.679857   61.226323     1.607177    0.273860 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30 v3_crm_physics              True         cv_derived              none                    True                  False                    2.0   anchor_delta
            Phase3A_GRU     asym_decoupled_v3_crm_physreg_gru      1100          19.311368    26.699112     26.699112             NaN    23.183187     12.740146          4.192429    5.294179    61.766801   51.664601     1.661510    0.352075 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30 v3_crm_physics              True         cv_derived              none                    True                  False                    2.0   anchor_delta
          Phase3A_Blend     asym_decoupled_v3_crm_koval_resid      1100          19.311368    23.013914     23.013914             NaN    23.578602     11.150889          4.192429    4.389602    70.433700   58.861066     1.601505    0.267890 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30 v3_crm_physics              True         cv_derived              none                    True                  False                    0.0 koval_residual
            Phase3A_GRU asym_decoupled_v3_crm_koval_resid_gru      1100          19.311368    26.699112     26.699112             NaN    23.183187     12.740146          4.192429    5.050780    61.766801   54.151078     1.661510    0.321362 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:60/78,F-11:333/90,F-12:2038/85,F-14:1933/90,F-15 D:155/81] | F2[F-1 C:138/30,F-11:423/88,F-12:2123/36,F-14:2023/90,F-15 D:236/33] | F3[F-1 C:168/35,F-11:511/92,F-12:2159/90,F-14:2113/92,F-15 D:269/90]          60          78         333          90        2038          85        1933          90          155           81         138          30         423          88        2123          36        2023          90          236           33         168          35         511          92        2159          90        2113          92          269           90            30 v3_crm_physics              True         cv_derived              none                    True                  False                    0.0 koval_residual
      Phase3A_H90_Check                crmp_koval_physics_h90      1101          38.525630    38.888230     38.888230             NaN    38.725860     13.419642         10.850539    9.741584     0.000000    2.679426     7.824852    0.974158 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct)    F1[F-1 C:0/80,F-11:273/90,F-12:1964/85,F-14:1855/90,F-15 D:96/84] | F2[F-1 C:80/39,F-11:363/88,F-12:2049/58,F-14:1945/90,F-15 D:180/59] | F3[F-1 C:119/18,F-11:451/92,F-12:2107/70,F-14:2035/92,F-15 D:239/66]           0          80         273          90        1964          85        1855          90           96           84          80          39         363          88        2049          58        1945          90          180           59         119          18         451          92        2107          70        2035          92          239           66            90 v3_crm_physics               NaN                NaN               NaN                     NaN                    NaN                    NaN            NaN
      Phase3A_H90_Check                 joint_v1_baseline_h90      1101          38.525630    36.623661     36.623661             NaN    51.633007     14.950104         10.850539   10.888472    53.912098   57.319614     2.940022    0.831009 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct)    F1[F-1 C:0/80,F-11:273/90,F-12:1964/85,F-14:1855/90,F-15 D:96/84] | F2[F-1 C:80/39,F-11:363/88,F-12:2049/58,F-14:1945/90,F-15 D:180/59] | F3[F-1 C:119/18,F-11:451/92,F-12:2107/70,F-14:2035/92,F-15 D:239/66]           0          80         273          90        1964          85        1855          90           96           84          80          39         363          88        2049          58        1945          90          180           59         119          18         451          92        2107          70        2035          92          239           66            90    v1_baseline             False               none              none                   False                  False                    0.0   anchor_delta
      Phase3A_H90_Check asym_decoupled_v3_crm_koval_resid_h90      1101          38.525630    33.328359     33.328359             NaN    43.852090     15.508840         10.850539    8.317601    52.304235   51.999151     2.775679    0.646672 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct)    F1[F-1 C:0/80,F-11:273/90,F-12:1964/85,F-14:1855/90,F-15 D:96/84] | F2[F-1 C:80/39,F-11:363/88,F-12:2049/58,F-14:1945/90,F-15 D:180/59] | F3[F-1 C:119/18,F-11:451/92,F-12:2107/70,F-14:2035/92,F-15 D:239/66]           0          80         273          90        1964          85        1855          90           96           84          80          39         363          88        2049          58        1945          90          180           59         119          18         451          92        2107          70        2035          92          239           66            90 v3_crm_physics              True         cv_derived              none                    True                  False                    0.0 koval_residual
      Phase3A_H90_Check          joint_v3_crm_koval_resid_h90      1101          38.525630    33.193896     33.193896             NaN    44.350896     14.216664         10.850539    7.883919    58.050414   62.719552     2.859488    0.626385 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct)    F1[F-1 C:0/80,F-11:273/90,F-12:1964/85,F-14:1855/90,F-15 D:96/84] | F2[F-1 C:80/39,F-11:363/88,F-12:2049/58,F-14:1945/90,F-15 D:180/59] | F3[F-1 C:119/18,F-11:451/92,F-12:2107/70,F-14:2035/92,F-15 D:239/66]           0          80         273          90        1964          85        1855          90           96           84          80          39         363          88        2049          58        1945          90          180           59         119          18         451          92        2107          70        2035          92          239           66            90 v3_crm_physics             False               none              none                   False                  False                    0.0 koval_residual
```

## 6. Workstream 3A-3 — Dedicated H=90 Pre-Cutoff CV Check

Source: `phase3_cv_h90.csv`

```text
       experiment                               variant  oof_rows  oil_naive_all_pct  oil_all_pct  oil_cont_pct  oil_cyclic_pct  oil_f1c_pct  oil_f15d_pct  wc_naive_all_pts  wc_all_pts  oil_cov_pct  wc_cov_pct  oil_winkler  wc_winkler                                              cv_note                                                                                                                                                                                         fold_well_counts_tr_va  F1_F-1C_tr  F1_F-1C_va  F1_F-11_tr  F1_F-11_va  F1_F-12_tr  F1_F-12_va  F1_F-14_tr  F1_F-14_va  F1_F-15D_tr  F1_F-15D_va  F2_F-1C_tr  F2_F-1C_va  F2_F-11_tr  F2_F-11_va  F2_F-12_tr  F2_F-12_va  F2_F-14_tr  F2_F-14_va  F2_F-15D_tr  F2_F-15D_va  F3_F-1C_tr  F3_F-1C_va  F3_F-11_tr  F3_F-11_va  F3_F-12_tr  F3_F-12_va  F3_F-14_tr  F3_F-14_va  F3_F-15D_tr  F3_F-15D_va  horizon_days    feature_set decoupled_targets oil_pruning_preset wc_pruning_preset oil_monotonic_quantiles wc_monotonic_quantiles  wc_physics_reg_weight wc_target_mode
Phase3A_H90_Check                crmp_koval_physics_h90      1101           38.52563    38.888230     38.888230             NaN    38.725860     13.419642         10.850539    9.741584     0.000000    2.679426     7.824852    0.974158 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:0/80,F-11:273/90,F-12:1964/85,F-14:1855/90,F-15 D:96/84] | F2[F-1 C:80/39,F-11:363/88,F-12:2049/58,F-14:1945/90,F-15 D:180/59] | F3[F-1 C:119/18,F-11:451/92,F-12:2107/70,F-14:2035/92,F-15 D:239/66]           0          80         273          90        1964          85        1855          90           96           84          80          39         363          88        2049          58        1945          90          180           59         119          18         451          92        2107          70        2035          92          239           66            90 v3_crm_physics               NaN                NaN               NaN                     NaN                    NaN                    NaN            NaN
Phase3A_H90_Check                 joint_v1_baseline_h90      1101           38.52563    36.623661     36.623661             NaN    51.633007     14.950104         10.850539   10.888472    53.912098   57.319614     2.940022    0.831009 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:0/80,F-11:273/90,F-12:1964/85,F-14:1855/90,F-15 D:96/84] | F2[F-1 C:80/39,F-11:363/88,F-12:2049/58,F-14:1945/90,F-15 D:180/59] | F3[F-1 C:119/18,F-11:451/92,F-12:2107/70,F-14:2035/92,F-15 D:239/66]           0          80         273          90        1964          85        1855          90           96           84          80          39         363          88        2049          58        1945          90          180           59         119          18         451          92        2107          70        2035          92          239           66            90    v1_baseline             False               none              none                   False                  False                    0.0   anchor_delta
Phase3A_H90_Check asym_decoupled_v3_crm_koval_resid_h90      1101           38.52563    33.328359     33.328359             NaN    43.852090     15.508840         10.850539    8.317601    52.304235   51.999151     2.775679    0.646672 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:0/80,F-11:273/90,F-12:1964/85,F-14:1855/90,F-15 D:96/84] | F2[F-1 C:80/39,F-11:363/88,F-12:2049/58,F-14:1945/90,F-15 D:180/59] | F3[F-1 C:119/18,F-11:451/92,F-12:2107/70,F-14:2035/92,F-15 D:239/66]           0          80         273          90        1964          85        1855          90           96           84          80          39         363          88        2049          58        1945          90          180           59         119          18         451          92        2107          70        2035          92          239           66            90 v3_crm_physics              True         cv_derived              none                    True                  False                    0.0 koval_residual
Phase3A_H90_Check          joint_v3_crm_koval_resid_h90      1101           38.52563    33.193896     33.193896             NaN    44.350896     14.216664         10.850539    7.883919    58.050414   62.719552     2.859488    0.626385 0 CV wells >= 15% pre-fold shut-in (see oil_f1c_pct) F1[F-1 C:0/80,F-11:273/90,F-12:1964/85,F-14:1855/90,F-15 D:96/84] | F2[F-1 C:80/39,F-11:363/88,F-12:2049/58,F-14:1945/90,F-15 D:180/59] | F3[F-1 C:119/18,F-11:451/92,F-12:2107/70,F-14:2035/92,F-15 D:239/66]           0          80         273          90        1964          85        1855          90           96           84          80          39         363          88        2049          58        1945          90          180           59         119          18         451          92        2107          70        2035          92          239           66            90 v3_crm_physics             False               none              none                   False                  False                    0.0 koval_residual
```

## 7. Stage-1 Calendar-Day Uptime CV

Source: `uptime_cv.csv`

```text
              mode family  oof_rows  uptime_rmse_pts  uptime_mae_pts  active_brier  cum_uptime_bias_pct  f1c_uptime_mae_pts  f15d_uptime_mae_pts
naive_trailing_60d  Naive      1365        32.302530       23.809662      0.140459            -0.472396           42.893985            33.952129
naive_trailing_30d  Naive      1365        34.413206       24.092376      0.160270            -1.361691           43.654635            34.513928
   hurdle_cls_cond     ML      1365        38.456300       28.343554      0.167847            -1.622895           45.877628            30.395664
    direct_hgb_reg     ML      1365        40.130123       31.382889      0.179098            -7.903365           44.042265            37.353018
```

## 8. Step 5 — Blind-Test Raw P50 Scoreboard (incl. CRMP+Koval)

Source: `step5_scoreboard.csv`

```text
              Well     Regime  Oil Naive (%)  Oil Arps (%)  Oil Rolling DCA (%)  Oil CRMP+Koval (%)  Oil Q-HistGBR (%)  Oil Q-GRU (%)  Oil P50 Ens (%)  Oil Band Cov (%)  WC Naive (pts)  WC Koval (pts)  WC Q-HistGBR (pts)  WC Q-GRU (pts)  WC P50 Ens (pts)  WC Band Cov (%)
         15/9-F-11 Continuous      14.625704     36.174228            14.224658            9.914808          15.583463      11.478283        12.166737         76.521739        4.085082        3.677645            3.238029        3.249928          3.211738        40.434783
         15/9-F-12 Continuous      16.005766     59.178120            14.338571           21.039584          12.604975      12.442230        11.572514         74.252874        2.340045        1.552043            1.497964        1.580162          1.578652        79.080460
        15/9-F-1 C     Cyclic      40.174573     37.419538            37.785822           42.054401          33.865492      41.085935        36.956975         44.274809        7.826950        7.221484            7.318762        6.327072          6.418759        60.305344
       15/9-F-15 D Continuous      20.925645     48.798291            20.489245           25.271516          20.497409      19.889408        19.549785         64.505119        5.048514        4.953582            4.851922        4.411468          4.498285        44.368601
         15/9-F-14 Continuous      11.075622     58.362663             9.891642           10.542399           8.508719      10.444577         9.293049         81.481481        0.543026        0.482597            0.575292        0.705068          0.616461       100.000000
 MEAN (Continuous) Continuous      15.658184     50.628325            14.736029           16.692077          14.298641      13.563625        13.145521         74.190303        3.004167        2.666467            2.540802        2.486656          2.476284        65.970961
     MEAN (Cyclic)     Cyclic      40.174573     37.419538            37.785822           42.054401          33.865492      41.085935        36.956975         44.274809        7.826950        7.221484            7.318762        6.327072          6.418759        60.305344
MEAN (All 5 wells)        All      20.561462     47.986568            19.345988           21.764542          18.212011      19.068087        17.907812         68.207205        3.968723        3.577470            3.496394        3.254739          3.264779        64.837837
```

## 9. Step 6A — Causal CQR + ACI Scoreboard

Source: `step6_scoreboard.csv`

```text
              Well     Regime  Oil Naive (%)  Oil P50 (%)  Oil Cov Raw (%)  Oil Cov CQR (%)  Oil Width Raw (Sm3/d)  Oil Width CQR (Sm3/d)  WC Cov Raw (%)  WC Cov CQR (%)  WC Width Raw (pts)  WC Width CQR (pts)
         15/9-F-11 Continuous      14.625704    12.166737        76.521739        69.347826             335.868501             659.033360       40.434783       77.608696            5.306248           13.246793
         15/9-F-12 Continuous      16.005766    11.572514        74.252874        75.402299             113.401158             125.521669       79.080460       81.379310            4.334786            5.344119
        15/9-F-1 C     Cyclic      40.174573    36.956975        44.274809        76.335878             191.799393             537.351157       60.305344       77.099237           14.660618           22.658973
       15/9-F-15 D Continuous      20.925645    19.549785        64.505119        76.791809              67.247327             119.044203       44.368601       77.815700            5.708634           20.350764
         15/9-F-14 Continuous      11.075622     9.293049        81.481481        80.493827              51.049022              59.146006      100.000000       75.555556            4.193116            2.131058
 MEAN (Continuous) Continuous      15.658184    13.145521        74.190303        75.508940             141.891502             240.686310       65.970961       78.089815            4.885696           10.268184
     MEAN (Cyclic)     Cyclic      40.174573    36.956975        44.274809        76.335878             191.799393             537.351157       60.305344       77.099237           14.660618           22.658973
MEAN (All 5 wells)        All      20.561462    17.907812        68.207205        75.674328             151.873080             300.019279       64.837837       77.891700            6.840680           12.746342
```

## 10. Step 6B — Active-Day Cumulative Oil

Source: `step6_cumulative.csv`

```text
                 Well     Regime  Test Days  Actual (kSm3)  Actual (kbbl)  Naive (kSm3)  Naive Err (%)  P50 (kSm3)  P50 Err (%)  Sum P90_cqr (kSm3)*  Sum P10_cqr (kSm3)*
            15/9-F-11 Continuous        460     423.522559    2663.876755    466.574464      10.165197  449.971846     6.245072           336.934612           640.089957
            15/9-F-12 Continuous        435     147.907713     930.311525    162.017816       9.539802  149.550608     1.110757           127.815935           182.417861
           15/9-F-1 C     Cyclic        131      35.894834     225.771712     44.725810      24.602360   44.224787    23.206552            23.436883            93.829885
          15/9-F-15 D Continuous        293      53.079170     333.857932     55.408861       4.389087   54.776439     3.197618            41.804092            76.684043
            15/9-F-14 Continuous        405      62.529477     393.298579     67.362958       7.729924   65.123969     4.149230            56.027980            79.982112
FIELD TOTAL (5 wells)        All       1724     722.933753    4547.116503    796.089908      10.119344  763.647650     5.631760           586.019501          1073.003858
```

## 11. Step 6C — 2-Stage Calendar-Day Booked Oil & Error Decomposition

Source: `step6c_booked_calendar_oil.csv`

```text
                     Well     Regime  Calendar Days  Active Days  Actual Uptime (%)  CV-Selected Uptime (%)  ML Hurdle Uptime (%)  Actual Booked (kSm3)  Actual Booked (kbbl)  Naive Booked (kSm3)  Naive Err (%)  CV-Selected 2-Stage (kSm3)  CV-Selected 2-Stage (kbbl)  CV-Selected Err (%)  Shut-In / Uptime Err (kSm3)  Shut-In / Uptime Err (%)  Rate Err (kSm3)  Rate Err (%)  Shut-In Err Share (%)  ML Hurdle Challenger (kSm3)  ML Hurdle Err (%) Selected_Stage1_Mode ML_Challenger_Mode
                15/9-F-11 Continuous          475.0        460.0          96.003955               96.158750             84.985341             420.71505           2646.218053           464.991417      10.524075                  448.368447                 2820.152689             6.572952                     1.946961                  0.462774        25.706436      6.110177               7.040587                   391.486710          -6.947301   naive_trailing_60d    hurdle_cls_cond
                15/9-F-12 Continuous          475.0        435.0          90.579978               98.007568             71.629122             146.67610            922.564913           165.647917      12.934498                  153.505206                  965.518697             4.655909                     5.313525                  3.622625         1.515581      1.033284              77.807042                   120.060555         -18.145795   naive_trailing_60d    hurdle_cls_cond
                15/9-F-14 Continuous          475.0        405.0          84.657605               96.250854             86.720804              62.22103            391.358505            72.939021      17.225674                   70.954768                  446.292064            14.036633                     6.276166                 10.086889         2.457572      3.949744              71.861172                    63.454790           1.982866   naive_trailing_60d    hurdle_cls_cond
              15/9-F-15 D Continuous          475.0        319.0          65.354895               77.122701             89.694953              57.37461            360.875440            63.029363       9.855846                   63.720649                  400.790826            11.060710                     6.020388                 10.493122         0.325652      0.567588              94.868427                    75.920646          32.324465   naive_trailing_60d    hurdle_cls_cond
               15/9-F-1 C     Cyclic          326.0        148.0          44.438158               42.479342             46.725481              40.42567            254.269815            48.304394      19.489409                   51.866492                  326.230421            28.300885                    -0.372997                 -0.922674        11.813819     29.223559               3.060661                    50.780405          25.614257   naive_trailing_60d    hurdle_cls_cond
    FIELD TOTAL (5 wells)        All         2226.0       1767.0          78.333398               84.649463             77.907395             727.41246           4575.286725           814.912113      12.028891                  788.415562                 4958.984696             8.386315                    19.184043                  2.637299        41.819059      5.749016              31.447652                   701.703106          -3.534357   naive_trailing_60d    hurdle_cls_cond
MEAN |Well Err| (5 wells)  Macro Abs            NaN          NaN                NaN                     NaN                   NaN                   NaN                   NaN                  NaN      14.005900                         NaN                         NaN            12.925418                          NaN                  5.117617              NaN      8.176871              50.927578                          NaN          17.002937   naive_trailing_60d    hurdle_cls_cond
```

## 12. Pre-Cutoff Rolling OOF MC Calibration

Source: `step6_portfolio_mc_oof_validation.csv`

```text
           Method  Window (days)  N Windows  MC Cov 80 (%)  MC Mean Width (kSm3)  MC Winkler (kSm3)  Mean P50 Drift (%)  Naive Cov 80 (%)  Naive Mean Width (kSm3)  Target Cov (%)
     gaussian_ar1             30         30      70.000000             33.234392          66.401872           -4.484654              90.0               110.533775            80.0
     gaussian_ar1             90         22      86.363636             63.750219          71.003023           -2.352789             100.0               346.622573            80.0
gaussian_ar1_bias             30         30      70.000000             38.233227          68.609175           -3.020661              90.0               110.533775            80.0
gaussian_ar1_bias             90         22      86.363636             88.904202          96.278918           -0.900660             100.0               346.622573            80.0
     moving_block             30         30      66.666667             26.348398          63.421107           -1.035954              90.0               110.533775            80.0
     moving_block             90         22      59.090909             45.005896          67.109938           -0.382181             100.0               346.622573            80.0
```

## 13. Blind-Test Rolling OOF MC Calibration

Source: `step6_portfolio_mc_blind_rolling.csv`

```text
           Method  Window (days)  N Windows  MC Cov 80 (%)  MC Mean Width (kSm3)  MC Winkler (kSm3)  Mean P50 Drift (%)  Naive Cov 80 (%)  Naive Mean Width (kSm3)  Target Cov (%)
     gaussian_ar1             30         64      65.625000             14.605904          19.466275           -1.968016           95.3125                30.099423            80.0
     gaussian_ar1             90         56      69.642857             30.212284          43.542123           -1.330257          100.0000                89.422413            80.0
gaussian_ar1_bias             30         64      64.062500             15.165694          20.260586           -0.957544           95.3125                30.099423            80.0
gaussian_ar1_bias             90         56      71.428571             34.957620          46.225307           -0.417301          100.0000                89.422413            80.0
     moving_block             30         64      57.812500             10.360134          17.609498           -0.371435           95.3125                30.099423            80.0
     moving_block             90         56      50.000000             19.310737          47.488392           -0.236423          100.0000                89.422413            80.0
```

## 14. Correlated Portfolio Cumulative MC (Blind Test)

Source: `step6_portfolio_mc.csv`

```text
                 Well     Regime  Test Days  Actual (kSm3)  Actual (kbbl)  P50_daily_sum (kSm3)  Sum_P90_cqr (kSm3)  Sum_P10_cqr (kSm3)  Naive_Width (kSm3)  P90_mc (kSm3)  P50_mc (kSm3)  P10_mc (kSm3)  P90_mc (kbbl)  P50_mc (kbbl)  P10_mc (kbbl)  MC_Width (kSm3)  Width_Reduction (%)  Actual_In_MC_Band  P50_Drift (%)            Method  Phi_AR1  Gamma_Bias
            15/9-F-11 Continuous        460     423.522559    2663.876755            449.971846          336.934612          640.089957          303.155346     389.294081     447.962883     521.229501    2448.586104    2817.601765    3278.434926       131.935420            56.479270               True      -0.446464 gaussian_ar1_bias 0.928892    0.147858
            15/9-F-12 Continuous        435     147.907713     930.311525            149.550608          127.815935          182.417861           54.601926     137.551310     149.450609     164.927516     865.171712     940.016047    1037.362865        27.376206            49.862198               True      -0.066867 gaussian_ar1_bias 0.881168    0.232976
           15/9-F-1 C     Cyclic        131      35.894834     225.771712             44.224787           23.436883           93.829885           70.393002      30.902896      44.265170      64.519469     194.373366     278.419543     405.815253        33.616574            52.244438               True       0.091313 gaussian_ar1_bias 0.845173    0.232976
          15/9-F-15 D Continuous        293      53.079170     333.857932             54.776439           41.804092           76.684043           34.879951      47.176275      54.622547      64.820279     296.729840     343.565483     407.707291        17.644005            49.415053               True      -0.280946 gaussian_ar1_bias 0.872433    0.232976
            15/9-F-14 Continuous        405      62.529477     393.298579             65.123969           56.027980           79.982112           23.954132      60.289547      65.281452      72.104073     379.209845     410.607981     453.520976        11.814526            50.678549               True       0.241820 gaussian_ar1_bias 0.887969    0.232976
FIELD TOTAL (5 wells)        All       1724     722.933753    4547.116503            763.647650          586.019501         1073.003858          486.984357     699.537097     764.827063     849.088020    4399.955965    4810.617500    5340.602975       149.550924            69.290405               True       0.154445 gaussian_ar1_bias 0.883127    0.215953
```

## 15. Step 7A — Blend Permutation Importance

Source: `step7a_importance.csv`

```text
          Feature Group  Delta Oil Err (%)  Oil Std (%)  Delta WC Err (pts)  WC Std (pts)  Baseline Oil Err (%)  Baseline WC Err (pts)
       Rate & On-Stream           0.913998     0.191386            0.076371      0.009697             17.907812               3.264779
 Cyclic Shut-In/Restart           0.316961     0.064178           -0.016905      0.013616             17.907812               3.264779
        Surface & Choke           0.218483     0.081479           -0.016578      0.006353             17.907812               3.264779
     Reservoir Maturity           0.080062     0.018427            0.005850      0.001364             17.907812               3.264779
  Field Water Injection           0.027743     0.034976           -0.017623      0.001389             17.907812               3.264779
Downhole Pressure (PDG)          -0.035260     0.021089           -0.009824      0.006619             17.907812               3.264779
     Water Cut Dynamics          -0.144384     0.043667            0.085274      0.015919             17.907812               3.264779
```

## 16. Step 7B — Multi-Horizon Forecast Decay (incl. CRMP+Koval)

Source: `step7b_horizons.csv`

```text
 Horizon (days)       Scope                   Config    Feature_Set  Test Rows  Oil Naive (%)  Oil Q-HistGBR (%)  Oil Q-GRU (%)  GRU vs Naive (%)  WC Naive (pts)  WC Q-HistGBR (pts)  WC Q-GRU (pts)  Oil CRMP+Koval (%)  WC Koval (pts)  Oil Blend (%)  Blend vs Naive (%)  WC Blend (pts)
              7  Continuous        joint_v1_baseline    v1_baseline       1598       8.586437           8.232286       7.927053          7.679367        1.466235            1.471381        1.343347            8.344624        1.416045       7.521912           12.397750        1.307478
              7 All 5 wells        joint_v1_baseline    v1_baseline       1694      15.142613          13.846941      14.866869          1.820980        3.015244            2.610146        2.347066           16.654191        2.973317      13.352698           11.820382        2.373824
             30  Continuous        joint_v1_baseline    v1_baseline       1593      15.658184          14.298641      14.338135          8.430414        3.004167            2.540802        2.513273           16.692077        2.666467      13.468705           13.982970        2.489598
             30 All 5 wells        joint_v1_baseline    v1_baseline       1724      20.561462          18.212011      20.130184          2.097509        3.968723            3.496394        3.292270           21.764542        3.577470      18.468715           10.178007        3.292080
             90  Continuous joint_v3_crm_koval_resid v3_crm_physics       1587      29.076086          34.405651      30.447621         -4.717057        7.769115            7.352797       11.961331           31.535393        5.968450      27.218777            6.387754       10.213017
             90 All 5 wells joint_v3_crm_koval_resid v3_crm_physics       1672      31.001113          37.207395      31.197437         -0.633279        7.852588            7.095687       10.661937           35.623414        6.256241      28.659171            7.554379        9.269463
```

