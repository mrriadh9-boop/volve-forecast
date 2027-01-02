"""Multi-well oil & water-cut forecasting, calibrated uncertainty, and waterflood optimization."""

from volve.adapter import (
    FieldDataset,
    FieldForecastConfig,
    FieldForecastResult,
    FieldSchema,
    load_field_csv,
    run_field_forecast,
)
from volve.calibration import apply_causal_cqr_aci
from volve.config import PipelineConfig
from volve.models import fit_convex_blend_weights, stack_quantile_predictions
from volve.optimize import (
    OptimizationConfig,
    OptimizationResult,
    SurrogateMember,
    WaterfloodSurrogateEnsemble,
    optimize_field_dataset,
    optimize_waterflood_allocation,
)
from volve.physics import CRMPModel, KovalFractionalFlowModel

__version__ = "1.0.1"

__all__ = [
    "__version__",
    "FieldSchema",
    "FieldDataset",
    "FieldForecastConfig",
    "FieldForecastResult",
    "load_field_csv",
    "run_field_forecast",
    "fit_convex_blend_weights",
    "stack_quantile_predictions",
    "OptimizationConfig",
    "SurrogateMember",
    "OptimizationResult",
    "WaterfloodSurrogateEnsemble",
    "optimize_waterflood_allocation",
    "optimize_field_dataset",
    "PipelineConfig",
    "CRMPModel",
    "KovalFractionalFlowModel",
    "apply_causal_cqr_aci",
]
