"""Central model factory and parameter accounting.

``create_model`` is the only construction path used by training, evaluation
and benchmarking. It resolves the architecture through the registry, builds
the model, verifies the layer composition and enforces the strict parameter
budget (default 12,000,000 total parameters, tied parameters counted once).
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from core.registry import ArchitectureSpec, get_architecture_info, resolve_architecture_name
from core.config.base import ModelConfig


class ParameterBudgetError(ValueError):
    """Raised when a model exceeds its configured parameter budget."""


def count_parameters(model: nn.Module) -> int:
    """Exact total parameter count (shared/tied parameters counted once)."""
    seen: set[int] = set()
    total = 0
    for param in model.parameters():
        if id(param) in seen:
            continue
        seen.add(id(param))
        total += param.numel()
    return total


def count_trainable_parameters(model: nn.Module) -> int:
    """Exact trainable parameter count (shared parameters counted once)."""
    seen: set[int] = set()
    total = 0
    for param in model.parameters():
        if not param.requires_grad:
            continue
        if id(param) in seen:
            continue
        seen.add(id(param))
        total += param.numel()
    return total


def validate_parameter_budget(model: nn.Module, config: ModelConfig) -> int:
    budget = int(getattr(config, "max_parameters", 0) or 0)
    total = count_parameters(model)
    if budget > 0 and total > budget:
        raise ParameterBudgetError(
            f"Architecture {config.architecture!r} has {total:,} total parameters, "
            f"exceeding the configured budget of {budget:,}."
        )
    return total


def create_model(config: ModelConfig) -> nn.Module:
    """Instantiate any registered architecture from a ModelConfig."""
    canonical = resolve_architecture_name(config.architecture)
    if canonical != config.architecture:
        # Legacy aliases (gpt2, model_a, ...) are accepted and normalized.
        config.architecture = canonical
    config.resolve()
    config.validate()
    spec: ArchitectureSpec = get_architecture_info(config.architecture)
    model = spec.model_class(config)
    model.architecture_key = spec.key

    counts = model.layer_composition()
    if hasattr(model, "expected_layer_composition"):
        expected = model.expected_layer_composition(config)
        if counts != expected:
            raise ValueError(
                f"Architecture {config.architecture} composition mismatch: "
                f"expected {expected}, built {counts}"
            )
    if config.architecture not in ("lfm3", "gated_conv_hybrid"):
        total_layers = sum(counts.values())
        if total_layers != config.n_layer:
            raise ValueError(
                f"Architecture {config.architecture} expects {config.n_layer} blocks, "
                f"built {total_layers} ({counts})"
            )

    validate_parameter_budget(model, config)
    return model


_CORE_CLASS_GROUP: list[tuple[type, str]] = []


def _register_breakdown_classes() -> None:
    if _CORE_CLASS_GROUP:
        return
    from architectures.common.convolution import GatedShortConvBlock
    from architectures.common.deltanet import GatedDeltaNetCore
    from architectures.common.retention import MultiScaleRetention
    from architectures.common.ssm import MambaCore

    _CORE_CLASS_GROUP.extend([
        (MambaCore, "ssm"),
        (GatedDeltaNetCore, "deltanet"),
        (MultiScaleRetention, "retention"),
        (GatedShortConvBlock, "convolution"),
    ])
    for name, group in (
        ("architectures.architecture_g.model.GatedDualScaleConvCore", "convolution"),
        ("architectures.architecture_g.model.SlidingGQACore", "attention"),
        ("architectures.architecture_g.model.GlobalGQACore", "attention"),
        ("architectures.lfm3_h.model.LFM3GatedShortConv", "convolution"),
        ("architectures.lfm3_h.model.LFM3Attention", "attention"),
    ):
        try:
            module_name, class_name = name.rsplit(".", 1)
            module = __import__(module_name, fromlist=[class_name])
            _CORE_CLASS_GROUP.append((getattr(module, class_name), group))
        except (ImportError, AttributeError):
            pass


def _owner_groups(model: nn.Module) -> dict[str, str]:
    _register_breakdown_classes()
    groups: dict[str, str] = {}
    for name, module in model.named_modules():
        for cls, group in _CORE_CLASS_GROUP:
            if isinstance(module, cls):
                groups[name] = group
    return groups


def parameter_breakdown(model: nn.Module) -> dict[str, int]:
    """Exact parameter counts grouped by component (tied params counted once)."""
    _register_breakdown_classes()
    owner_group = _owner_groups(model)
    breakdown: dict[str, int] = {}
    seen: set[int] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if id(param) in seen:
            continue
        seen.add(id(param))

        if name.startswith("embeddings.token_embedding"):
            group = "embedding (tied input)"
        elif name.startswith("embeddings.position_embedding"):
            group = "positional embedding"
        elif name.startswith("lm_head"):
            group = "lm_head"
        elif ".core." in name:
            owner = name.rsplit(".core.", 1)[0] + ".core"
            group = owner_group.get(owner, "core")
        elif ".operator." in name:
            owner = name.rsplit(".operator.", 1)[0] + ".operator"
            group = owner_group.get(owner, "sequence operator")
        elif ".attn." in name or ".attention." in name:
            group = "attention"
        elif ".ffn." in name:
            group = "feedforward"
        elif ".merge_proj" in name:
            group = "gating (dual-path merge)"
        elif "norm" in name.lower() or ".ln_" in name:
            group = "normalization"
        elif ".dwconv." in name:
            group = "convolution"
        else:
            group = "other"
        breakdown[group] = breakdown.get(group, 0) + param.numel()
    return breakdown


def model_metadata(model: nn.Module, config: ModelConfig) -> dict[str, Any]:
    spec = get_architecture_info(config.architecture)
    return {
        "architecture": spec.key,
        "letter": spec.letter,
        "title": spec.title,
        "composition": spec.composition,
        "references": list(spec.references),
        "layer_composition": model.layer_composition(),
        "total_parameters": count_parameters(model),
        "trainable_parameters": count_trainable_parameters(model),
        "parameter_budget": int(config.max_parameters),
        "parameter_breakdown": parameter_breakdown(model),
    }


__all__ = [
    "ParameterBudgetError",
    "count_parameters",
    "count_trainable_parameters",
    "create_model",
    "model_metadata",
    "parameter_breakdown",
    "validate_parameter_budget",
]
