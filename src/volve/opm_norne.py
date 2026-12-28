"""Pure-Python Norne OPM Flow blind-restart deck builder, aggregation, and scoreboard facade.

Re-exports all public and tested symbols from ``volve.eclipse_parser``, ``volve.opm_io``,
``volve.norne_scoring``, and ``volve.norne_deck`` with zero hard top-level imports of
``resdata``, ``res2df``, ``opm``, or ``torch``.
"""

from __future__ import annotations

from volve.eclipse_parser import _EXPAND_SECTIONS as _EXPAND_SECTIONS
from volve.eclipse_parser import _INCLUDE_NAME_HINTS as _INCLUDE_NAME_HINTS
from volve.eclipse_parser import _MONTH_FMT as _MONTH_FMT
from volve.eclipse_parser import _MONTH_MAP as _MONTH_MAP
from volve.eclipse_parser import _SECTIONS as _SECTIONS
from volve.eclipse_parser import _SKIP_DATA_KEYWORDS as _SKIP_DATA_KEYWORDS
from volve.eclipse_parser import (
    FORBIDDEN_POST_TCUT_KEYWORDS,
    POST_TCUT_FORECAST_MARKER,
    expand_path_aliases,
    find_record_terminator,
    find_unquoted_slash,
    format_eclipse_date,
    iter_records,
    parse_eclipse_date,
    read_single_record,
    resolve_include_path,
    strip_eclipse_comment,
    tokenize_record,
)
from volve.eclipse_parser import _coerce_date as _coerce_date
from volve.eclipse_parser import _is_non_default_conn_token as _is_non_default_conn_token
from volve.eclipse_parser import _safe_float as _safe_float
from volve.norne_deck import _audit_pre_tcut_include as _audit_pre_tcut_include
from volve.norne_deck import _build_pre_tcut_schedule_lines as _build_pre_tcut_schedule_lines
from volve.norne_deck import _build_wconinje_block as _build_wconinje_block
from volve.norne_deck import (
    _build_wconprod_block,
    build_norne_base_deck_with_rptrst,
    build_norne_restart_deck,
    extract_pre_tcut_flowing_controls,
    parse_norne_schedule_dates_and_wells,
    verify_deck_zero_leakage,
)
from volve.norne_deck import _ensure_summary_vectors_lines as _ensure_summary_vectors_lines
from volve.norne_deck import _extract_path_aliases_from_deck as _extract_path_aliases_from_deck
from volve.norne_deck import _format_wconinje_record as _format_wconinje_record
from volve.norne_deck import _rewrite_include_lines_abs as _rewrite_include_lines_abs
from volve.norne_deck import _split_deck_sections as _split_deck_sections
from volve.norne_scoring import (
    FLOWING_LOOKBACK_DAYS,
    FLOWING_OIL_RATE_THRESHOLD_SM3D,
    LRAT_BHP_FLOOR_FRAC,
    MIN_BHP_FLOOR_BARA,
    NORNE_DEFAULT_TCUT,
    NORNE_DUAL_ROLE_WELLS,
    NORNE_POST_ONLY_PRODUCERS,
    REQUIRED_SUMMARY_VECTORS,
    VALID_CASE_MODES,
    _cumulative_from_vector_or_trapezoid,
    aggregate_summary_to_monthly,
    check_step1_collapse,
    classify_norne_well_regimes,
    compute_norne_opm_scoreboard,
    extract_native_step_panel,
    get_common_schedule_dates,
    prepend_tcut_anchor_row,
    qualify_pre_tcut_active_producers,
    recompute_norne_opm_outputs,
    verify_scoreboard_obs_conservation,
)
from volve.norne_scoring import _safe_period_weights as _safe_period_weights
from volve.opm_io import _get_well_series as _get_well_series
from volve.opm_io import _normalize_summary_index as _normalize_summary_index
from volve.opm_io import (
    list_unrst_report_steps,
    read_opm_summary_dataframe,
)

__all__ = [
    "NORNE_DEFAULT_TCUT",
    "NORNE_POST_ONLY_PRODUCERS",
    "NORNE_DUAL_ROLE_WELLS",
    "FLOWING_OIL_RATE_THRESHOLD_SM3D",
    "FLOWING_LOOKBACK_DAYS",
    "LRAT_BHP_FLOOR_FRAC",
    "MIN_BHP_FLOOR_BARA",
    "POST_TCUT_FORECAST_MARKER",
    "VALID_CASE_MODES",
    "FORBIDDEN_POST_TCUT_KEYWORDS",
    "REQUIRED_SUMMARY_VECTORS",
    "format_eclipse_date",
    "strip_eclipse_comment",
    "find_unquoted_slash",
    "find_record_terminator",
    "read_single_record",
    "iter_records",
    "tokenize_record",
    "parse_eclipse_date",
    "expand_path_aliases",
    "resolve_include_path",
    "read_opm_summary_dataframe",
    "list_unrst_report_steps",
    "parse_norne_schedule_dates_and_wells",
    "extract_pre_tcut_flowing_controls",
    "build_norne_base_deck_with_rptrst",
    "build_norne_restart_deck",
    "verify_deck_zero_leakage",
    "qualify_pre_tcut_active_producers",
    "prepend_tcut_anchor_row",
    "get_common_schedule_dates",
    "classify_norne_well_regimes",
    "aggregate_summary_to_monthly",
    "extract_native_step_panel",
    "compute_norne_opm_scoreboard",
    "verify_scoreboard_obs_conservation",
    "recompute_norne_opm_outputs",
    "check_step1_collapse",
    "_build_wconprod_block",
    "_cumulative_from_vector_or_trapezoid",
]
