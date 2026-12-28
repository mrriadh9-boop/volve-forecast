"""Compatibility facade for pre-cutoff temporal cross-validation, ablations, and importance."""

from __future__ import annotations

from volve.cv_ablations import (
    _H90_STALE_SELECTED_KEYS,
    _clean_cv_experiments_csv,
    _clear_stale_h90_selected_keys,
    evaluate_h90_promotion_gate,
    run_ablation_cv,
    run_pre_cutoff_cqr_and_dca_checks,
    run_pre_cutoff_cv,
)
from volve.cv_folds import (
    _build_cv_folds,
    _eval_oof_bundle,
    _fit_per_fold_physics_models,
    _fold_well_columns,
    _make_fold_count_summary,
    _run_cv_model_family,
    _run_cv_neural_variant,
    build_pre_cutoff_calendar_oof_df,
    build_pre_cutoff_uptime_history_df,
)
from volve.importance import (
    compute_pre_cutoff_cv_group_importance,
    run_blend_permutation_importance,
    run_permutation_importance,
)

__all__ = [
    "_H90_STALE_SELECTED_KEYS",
    "_build_cv_folds",
    "_clean_cv_experiments_csv",
    "_clear_stale_h90_selected_keys",
    "_eval_oof_bundle",
    "_fit_per_fold_physics_models",
    "_fold_well_columns",
    "_make_fold_count_summary",
    "_run_cv_model_family",
    "_run_cv_neural_variant",
    "build_pre_cutoff_calendar_oof_df",
    "build_pre_cutoff_uptime_history_df",
    "compute_pre_cutoff_cv_group_importance",
    "evaluate_h90_promotion_gate",
    "run_ablation_cv",
    "run_blend_permutation_importance",
    "run_permutation_importance",
    "run_pre_cutoff_cqr_and_dca_checks",
    "run_pre_cutoff_cv",
]
