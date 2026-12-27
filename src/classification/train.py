"""Classification training entry points for Member 4 Milestone 2."""

from src.classification.convnext.train import (
    DEFAULT_CONVNEXT_TRIALS,
    SHARED_CLASSIFIER_PROTOCOL,
    ConvNeXtTrialConfig,
    run_convnext_experiment,
)

__all__ = [
    "ConvNeXtTrialConfig",
    "DEFAULT_CONVNEXT_TRIALS",
    "SHARED_CLASSIFIER_PROTOCOL",
    "run_convnext_experiment",
]
