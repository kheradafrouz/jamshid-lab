"""Architecture registry.

Every architecture implementation under ``src/architectures/`` registers a
lightweight :class:`ArchitectureSpec`. The registry maps the ``architecture``
identifier used in TOML configuration to its implementation class and metadata.

Adding a new architecture requires:

1. Implement the model module under ``src/architectures/<name>/model.py``.
2. Register one :class:`ArchitectureSpec` in this file.

After that, any number of model configurations (``configs/models/*.toml``) can
select the architecture through TOML only. Adding a variant of an existing
architecture needs no Python change at all.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class ArchitectureSpec:
    key: str
    letter: str
    title: str
    composition: str
    references: tuple[str, ...] = field(default_factory=tuple)
    model_class: Callable[..., Any] | None = None
    config_file: str = ""


class ArchitectureRegistryError(ValueError):
    """Raised when an architecture identifier is unknown or duplicated."""


_REGISTRY: dict[str, ArchitectureSpec] = {}
_ALIASES: dict[str, str] = {}


def register_architecture(spec: ArchitectureSpec, aliases: tuple[str, ...] = ()) -> None:
    if spec.key in _REGISTRY:
        raise ArchitectureRegistryError(f"Architecture already registered: {spec.key}")
    if spec.model_class is None:
        raise ArchitectureRegistryError(f"Architecture {spec.key} has no model_class")
    _REGISTRY[spec.key] = spec
    for alias in aliases:
        if alias in _REGISTRY or alias in _ALIASES:
            raise ArchitectureRegistryError(f"Duplicate architecture alias: {alias}")
        _ALIASES[alias] = spec.key


def resolve_architecture_name(name: str) -> str:
    """Resolve aliases (e.g. ``gpt2`` -> ``baseline``, ``model_a`` -> ``mamba_gqa``)."""
    if name in _REGISTRY:
        return name
    if name in _ALIASES:
        return _ALIASES[name]
    known = ", ".join(sorted(_REGISTRY))
    raise ArchitectureRegistryError(
        f"Unknown architecture {name!r}. Registered architectures: {known}"
    )


def get_architecture_info(name: str) -> ArchitectureSpec:
    return _REGISTRY[resolve_architecture_name(name)]


def available_architectures() -> list[str]:
    return sorted(_REGISTRY)


def available_aliases() -> dict[str, str]:
    return dict(_ALIASES)


def all_architecture_specs() -> list[ArchitectureSpec]:
    return [_REGISTRY[key] for key in sorted(_REGISTRY)]


def _load_builtin_architectures() -> None:
    from architectures.architecture_a.model import MambaGQAModel
    from architectures.architecture_b.model import GatedDeltaNetGQAMambaModel
    from architectures.architecture_c.model import ConvMambaGQAModel
    from architectures.architecture_d.model import RetNetMambaModel
    from architectures.architecture_e.model import PureMambaModel
    from architectures.architecture_f.model import DualPathGatedMambaModel
    from architectures.gpt2.model import GPT2Model

    register_architecture(
        ArchitectureSpec(
            key="baseline",
            letter="base",
            title="GPT-2 Baseline",
            composition="12 GPT-2 blocks (learned absolute positions, LayerNorm, GELU MLP)",
            references=(
                "Radford et al. 2019, Language Models are Unsupervised Multitask Learners",
            ),
            model_class=GPT2Model,
            config_file="base.toml",
        ),
        aliases=("gpt2", "base"),
    )
    register_architecture(
        ArchitectureSpec(
            key="mamba_gqa",
            letter="A",
            title="Mamba-GQA Hybrid",
            composition="8 Mamba (S6) + 4 GQA (8 q heads / 4 KV heads, RoPE)",
            references=(
                "Gu & Dao 2023, Mamba",
                "Ainslie et al. 2023, GQA",
                "Su et al. 2021, RoPE",
            ),
            model_class=MambaGQAModel,
            config_file="model_a.toml",
        ),
        aliases=("model_a",),
    )
    register_architecture(
        ArchitectureSpec(
            key="deltanet_gqa_mamba",
            letter="B",
            title="Gated DeltaNet-GQA-Mamba Hybrid",
            composition="6 Gated DeltaNet + 4 GQA + 2 Mamba",
            references=(
                "Yang et al. 2024, Gated Delta Networks",
                "Schlag et al. 2021, Linear Transformers are Secretly Fast Weight Programmers",
                "Gu & Dao 2023, Mamba",
            ),
            model_class=GatedDeltaNetGQAMambaModel,
            config_file="model_b.toml",
        ),
        aliases=("model_b",),
    )
    register_architecture(
        ArchitectureSpec(
            key="conv_mamba_gqa",
            letter="C",
            title="Local-Global Conv-Mamba-GQA Hybrid",
            composition="4 gated short-conv + 4 Mamba + 4 GQA",
            references=(
                "Gu & Dao 2023, Mamba",
                "Ainslie et al. 2023, GQA",
            ),
            model_class=ConvMambaGQAModel,
            config_file="model_c.toml",
        ),
        aliases=("model_c",),
    )
    register_architecture(
        ArchitectureSpec(
            key="retnet_mamba",
            letter="D",
            title="RetNet-Mamba Hybrid",
            composition="6 RetNet multi-scale retention + 6 Mamba (no softmax attention)",
            references=(
                "Sun et al. 2023, Retentive Network",
                "Gu & Dao 2023, Mamba",
            ),
            model_class=RetNetMambaModel,
            config_file="model_d.toml",
        ),
        aliases=("model_d",),
    )
    register_architecture(
        ArchitectureSpec(
            key="pure_mamba",
            letter="E",
            title="Pure Mamba",
            composition="12 Mamba (S6), no attention",
            references=("Gu & Dao 2023, Mamba",),
            model_class=PureMambaModel,
            config_file="model_e.toml",
        ),
        aliases=("model_e",),
    )
    register_architecture(
        ArchitectureSpec(
            key="dpgm_hybrid",
            letter="F",
            title="Dual-Path Gated Mamba + Sliding-Window GQA",
            composition="6 dual-path gated (Mamba|Conv) + 3 sliding-window GQA + 3 Mamba",
            references=(
                "Gu & Dao 2023, Mamba",
                "Ainslie et al. 2023, GQA",
                "Beltagy et al. 2020, Longformer (sliding window attention)",
                "docs/architectures/model_f.md",
            ),
            model_class=DualPathGatedMambaModel,
            config_file="model_f.toml",
        ),
        aliases=("model_f",),
    )


try:  # Optional new architectures; registered when their modules exist.
    from architectures.architecture_g.model import GatedConvHybridModel

    register_architecture(
        ArchitectureSpec(
            key="gated_conv_hybrid",
            letter="G",
            title="Gated Dual-Scale Convolution-Attention Hybrid",
            composition="8 dual-scale gated short-conv + 3 sliding-window GQA + 1 global GQA",
            references=(
                "Gu & Dao 2023, Mamba (motivation for efficient recurrence)",
                "Beltagy et al. 2020, Longformer (sliding window attention)",
                "Ainslie et al. 2023, GQA",
                "docs/architectures/model_g.md",
            ),
            model_class=GatedConvHybridModel,
            config_file="model_g.toml",
        ),
        aliases=("model_g",),
    )
except ImportError:  # pragma: no cover - during incremental development
    pass

try:
    from architectures.lfm3_h.model import LFM3TextModel

    register_architecture(
        ArchitectureSpec(
            key="lfm3",
            letter="H",
            title="LFM3 Text Backbone (parameter-constrained)",
            composition="13 gated short-conv (k=7) + 5 sliding-window + 6 global attention (24 layers)",
            references=(
                "Liquid AI, LFM3 official announcement: https://www.liquid.ai/blog/lfm3",
                "LFM3 technical report: https://arxiv.org/abs/2612.00514",
                "https://huggingface.co/LiquidAI/LFM3-1.7B-Base/blob/main/config.json",
                "https://huggingface.co/LiquidAI/LFM3-1.7B-Base/blob/main/modeling_lfm3.py",
                "docs/architectures/model_h_lfm3.md",
            ),
            model_class=LFM3TextModel,
            config_file="model_h.toml",
        ),
        aliases=("model_h",),
    )
except ImportError:  # pragma: no cover - during incremental development
    pass


_load_builtin_architectures()

__all__ = [
    "ArchitectureRegistryError",
    "ArchitectureSpec",
    "all_architecture_specs",
    "available_aliases",
    "available_architectures",
    "get_architecture_info",
    "register_architecture",
    "resolve_architecture_name",
]
