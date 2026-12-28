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
from volve.optimize import (
    OptimizationConfig,
    OptimizationResult,
    SurrogateMember,
    WaterfloodSurrogateEnsemble,
    optimize_field_dataset,
    optimize_waterflood_allocation,
)
from volve.physics import CRMPModel, KovalFractionalFlowModel

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "FieldSchema",
    "FieldDataset",
    "FieldForecastConfig",
    "FieldForecastResult",
    "load_field_csv",
    "run_field_forecast",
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
