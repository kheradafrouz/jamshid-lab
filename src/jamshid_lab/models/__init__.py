"""Model architectures and the unified factory."""

from .factory import (
    ARCHITECTURES,
    ArchitectureInfo,
    available_architectures,
    count_trainable_parameters,
    create_model,
    get_architecture_info,
    parameter_breakdown,
)

__all__ = [
    "ARCHITECTURES",
    "ArchitectureInfo",
    "available_architectures",
    "count_trainable_parameters",
    "create_model",
    "get_architecture_info",
    "parameter_breakdown",
]
