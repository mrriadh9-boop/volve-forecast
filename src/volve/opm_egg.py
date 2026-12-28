"""Pure-Python Egg Model OPM Flow twin-experiment deck builder, posterior weighting, and scoreboard facade.

Re-exports all symbols and constants from ``volve.eclipse_parser``, ``volve.opm_io``,
``volve.egg_decks``, and ``volve.egg_eval`` with zero hard top-level imports of
``resdata``, ``res2df``, ``opm``, or ``torch``.
"""

from __future__ import annotations

from volve.eclipse_parser import (
    FORBIDDEN_POST_TCUT_KEYWORDS,
    POST_TCUT_FORECAST_MARKER,
)
from volve.egg_decks import _DEFAULT_WELSPECS as _DEFAULT_WELSPECS
from volve.egg_decks import _EGG_FORBIDDEN_POST_TCUT as _EGG_FORBIDDEN_POST_TCUT
from volve.egg_decks import _EGG_SECTIONS as _EGG_SECTIONS
from volve.egg_decks import _EGG_WELL_SUMMARY_SET as _EGG_WELL_SUMMARY_SET
from volve.egg_decks import (
    EGG_CASE_MODES,
    EGG_END_DAYS,
    EGG_FIELD_SUMMARY_VECTORS,
    EGG_INJECTORS,
    EGG_PRIOR_REALIZATIONS,
    EGG_PRODUCERS,
    EGG_REQUIRED_SUMMARY_VECTORS,
    EGG_START_DATE,
    EGG_STEP_DAYS,
    EGG_TCUT_DAYS,
    EGG_TRUTH_REALIZATION,
    EGG_WELL_SUMMARY_VECTORS,
    _as_dt64_ns,
    align_summary_to_schedule_days,
    build_egg_counterfactual_deck,
    build_egg_realization_deck,
    evaluate_egg_counterfactual_policies,
    generate_egg_injection_schedule,
    validate_twin_isolation,
    verify_counterfactual_deck_causality,
    verify_egg_deck_zero_leakage,
)
from volve.egg_decks import _coerce_date as _coerce_date
from volve.egg_decks import _default_compdat_lines as _default_compdat_lines
from volve.egg_decks import _default_welspecs_lines as _default_welspecs_lines
from volve.egg_decks import _extract_existing_schedule_well_blocks as _extract_existing_schedule_well_blocks
from volve.egg_decks import _extract_inline_rest as _extract_inline_rest
from volve.egg_decks import _extract_keyword as _extract_keyword
from volve.egg_decks import _find_summary_col as _find_summary_col
from volve.egg_decks import _format_perm_include_line as _format_perm_include_line
from volve.egg_decks import _format_summary_keyword_lines as _format_summary_keyword_lines
from volve.egg_decks import _is_perm_include_target as _is_perm_include_target
from volve.egg_decks import _resolve_perm_posix as _resolve_perm_posix
from volve.egg_decks import _strip_trailing_pre_marker_freeze as _strip_trailing_pre_marker_freeze
from volve.egg_decks import _summary_days_and_dates as _summary_days_and_dates
from volve.egg_eval import (
    _summary_to_producer_panel,
    aggregate_ensemble_forecast,
    compute_egg_scoreboard,
    compute_pre_tcut_posterior_weights,
    synthesize_observed_egg_panel,
    verify_egg_obs_conservation,
)
from volve.egg_eval import _weighted_quantile as _weighted_quantile
from volve.opm_io import (
    list_unrst_report_steps,
    read_opm_summary_dataframe,
)

__all__ = [
    "EGG_PRODUCERS",
    "EGG_INJECTORS",
    "EGG_TRUTH_REALIZATION",
    "EGG_PRIOR_REALIZATIONS",
    "EGG_START_DATE",
    "EGG_TCUT_DAYS",
    "EGG_END_DAYS",
    "EGG_STEP_DAYS",
    "EGG_CASE_MODES",
    "EGG_FIELD_SUMMARY_VECTORS",
    "EGG_WELL_SUMMARY_VECTORS",
    "EGG_REQUIRED_SUMMARY_VECTORS",
    "POST_TCUT_FORECAST_MARKER",
    "FORBIDDEN_POST_TCUT_KEYWORDS",
    "read_opm_summary_dataframe",
    "list_unrst_report_steps",
    "validate_twin_isolation",
    "generate_egg_injection_schedule",
    "align_summary_to_schedule_days",
    "build_egg_realization_deck",
    "build_egg_counterfactual_deck",
    "verify_egg_deck_zero_leakage",
    "verify_counterfactual_deck_causality",
    "evaluate_egg_counterfactual_policies",
    "synthesize_observed_egg_panel",
    "compute_pre_tcut_posterior_weights",
    "aggregate_ensemble_forecast",
    "compute_egg_scoreboard",
    "verify_egg_obs_conservation",
    "_as_dt64_ns",
    "_summary_to_producer_panel",
]
