"""Central model factory: construction, parameter accounting and metadata."""

from .factory import (
    ParameterBudgetError,
    count_parameters,
    count_trainable_parameters,
    create_model,
    model_metadata,
    parameter_breakdown,
    validate_parameter_budget,
)
from core.registry import (
    ArchitectureSpec,
    available_architectures,
    available_aliases,
    get_architecture_info,
    register_architecture,
)

__all__ = [
    "ArchitectureSpec",
    "ParameterBudgetError",
    "available_aliases",
    "available_architectures",
    "count_parameters",
    "count_trainable_parameters",
    "create_model",
    "get_architecture_info",
    "model_metadata",
    "parameter_breakdown",
    "register_architecture",
    "validate_parameter_budget",
]
