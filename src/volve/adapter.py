"""Compatibility facade for generic waterflood CSV ingestion and dual-cadence forecasting."""

from __future__ import annotations

from volve.adapter_forecast import (
    FieldForecastConfig,
    FieldForecastResult,
    _build_multiday_features,
    _build_multiday_sequences,
    run_field_forecast,
)
from volve.adapter_io import FieldDataset, FieldSchema, load_field_csv

__all__ = [
    "FieldSchema",
    "FieldDataset",
    "FieldForecastConfig",
    "FieldForecastResult",
    "load_field_csv",
    "run_field_forecast",
    "_build_multiday_features",
    "_build_multiday_sequences",
]
