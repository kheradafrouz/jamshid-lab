"""Unified model factory and architecture registry.

All architectures are instantiated through :func:`create_model`, which
validates the requested composition, builds the model and reports metadata.
Parameter counting helpers produce exact trainable-parameter counts and a
per-component breakdown (embedding / head / attention / SSM / retention /
DeltaNet / convolution / feedforward / normalization).
"""

from __future__ import annotations

import torch.nn as nn

from ..config.base import ModelConfig
from architectures.common.convolution import GatedShortConvBlock
from architectures.common.deltanet import GatedDeltaNetCore
from architectures.common.retention import MultiScaleRetention
from architectures.common.ssm import MambaCore


class ArchitectureInfo:
    def __init__(self, key: str, letter: str, title: str, composition: str,
                 references: list[str], expected_counts: dict[str, int],
                 builder):
        self.key = key
        self.letter = letter
        self.title = title
        self.composition = composition
        self.references = references
        self.expected_counts = expected_counts
        self.builder = builder


def _build_baseline(config: ModelConfig):
    from architectures.gpt2.model import GPT2Model

    return GPT2Model(config)


def _build_mamba_gqa(config: ModelConfig):
    from architectures.architecture_a.model import MambaGQAModel

    return MambaGQAModel(config)


def _build_deltanet_gqa_mamba(config: ModelConfig):
    from architectures.architecture_b.model import GatedDeltaNetGQAMambaModel

    return GatedDeltaNetGQAMambaModel(config)


def _build_conv_mamba_gqa(config: ModelConfig):
    from architectures.architecture_c.model import ConvMambaGQAModel

    return ConvMambaGQAModel(config)


def _build_retnet_mamba(config: ModelConfig):
    from architectures.architecture_d.model import RetNetMambaModel

    return RetNetMambaModel(config)


def _build_pure_mamba(config: ModelConfig):
    from architectures.architecture_e.model import PureMambaModel

    return PureMambaModel(config)


def _build_dpgm(config: ModelConfig):
    from architectures.architecture_f.model import DualPathGatedMambaModel

    return DualPathGatedMambaModel(config)


ARCHITECTURES: dict[str, ArchitectureInfo] = {
    info.key: info
    for info in (
        ArchitectureInfo(
            key="baseline", letter="baseline",
            title="GPT-2 Baseline",
            composition="12 GPT-2 blocks (learned absolute positions)",
            references=[
                "Radford et al. 2019, Language Models are Unsupervised Multitask Learners",
            ],
            expected_counts={},
            builder=_build_baseline,
        ),
        ArchitectureInfo(
            key="mamba_gqa", letter="A",
            title="Mamba-GQA Hybrid",
            composition="8 Mamba (S6) + 4 GQA (8 q heads / 4 KV heads, RoPE)",
            references=[
                "Gu & Dao 2023, Mamba",
                "Ainslie et al. 2023, GQA",
                "Su et al. 2021, RoPE",
            ],
            expected_counts={"mamba": 8, "gqa": 4},
            builder=_build_mamba_gqa,
        ),
        ArchitectureInfo(
            key="deltanet_gqa_mamba", letter="B",
            title="Gated DeltaNet-GQA-Mamba Hybrid",
            composition="6 Gated DeltaNet + 4 GQA + 2 Mamba",
            references=[
                "Yang et al. 2024, Gated Delta Networks",
                "Schlag et al. 2021, Linear Transformers are Secretly Fast Weight Programmers",
                "Gu & Dao 2023, Mamba",
            ],
            expected_counts={"deltanet": 6, "gqa": 4, "mamba": 2},
            builder=_build_deltanet_gqa_mamba,
        ),
        ArchitectureInfo(
            key="conv_mamba_gqa", letter="C",
            title="Local-Global Conv-Mamba-GQA Hybrid",
            composition="4 gated short-conv + 4 Mamba + 4 GQA",
            references=[
                "Gu & Dao 2023, Mamba",
                "Ainslie et al. 2023, GQA",
            ],
            expected_counts={"conv": 4, "mamba": 4, "gqa": 4},
            builder=_build_conv_mamba_gqa,
        ),
        ArchitectureInfo(
            key="retnet_mamba", letter="D",
            title="RetNet-Mamba Hybrid",
            composition="6 RetNet multi-scale retention + 6 Mamba (no softmax attention)",
            references=[
                "Sun et al. 2023, Retentive Network",
                "Gu & Dao 2023, Mamba",
            ],
            expected_counts={"retnet": 6, "mamba": 6},
            builder=_build_retnet_mamba,
        ),
        ArchitectureInfo(
            key="pure_mamba", letter="E",
            title="Pure Mamba",
            composition="12 Mamba (S6), no attention",
            references=["Gu & Dao 2023, Mamba"],
            expected_counts={"mamba": 12},
            builder=_build_pure_mamba,
        ),
        ArchitectureInfo(
            key="dpgm_hybrid", letter="F",
            title="Dual-Path Gated Mamba + Sliding-Window GQA (autonomous design)",
            composition="6 dual-path gated (Mamba|Conv) + 3 sliding-window GQA + 3 Mamba",
            references=[
                "Gu & Dao 2023, Mamba",
                "Ainslie et al. 2023, GQA",
                "Beltagy et al. 2020, Longformer (sliding window attention)",
                "See docs/ARCHITECTURE_F_DESIGN.md",
            ],
            expected_counts={"dualpath": 6, "gqa": 3, "mamba": 3},
            builder=_build_dpgm,
        ),
    )
}

_CORE_CLASS_GROUP = [
    (MambaCore, "ssm"),
    (GatedDeltaNetCore, "deltanet"),
    (MultiScaleRetention, "retention"),
    (GatedShortConvBlock, "convolution"),
]


def get_architecture_info(key: str) -> ArchitectureInfo:
    if key not in ARCHITECTURES:
        known = ", ".join(sorted(ARCHITECTURES))
        raise ValueError(f"Unknown architecture {key!r}. Available: {known}")
    return ARCHITECTURES[key]


def available_architectures() -> list[str]:
    return sorted(ARCHITECTURES)


def create_model(config: ModelConfig) -> nn.Module:
    """Instantiate any registered architecture from a ModelConfig."""
    config.resolve()
    config.validate()
    info = get_architecture_info(config.architecture)
    model = info.builder(config)
    counts = model.layer_composition()
    if hasattr(model, "expected_layer_composition"):
        expected = model.expected_layer_composition(config)
        if counts != expected:
            raise ValueError(
                f"Architecture {config.architecture} composition mismatch: "
                f"expected {expected}, built {counts}"
            )
    total = sum(counts.values())
    if total != config.n_layer:
        raise ValueError(
            f"Architecture {config.architecture} expects {config.n_layer} blocks, "
            f"built {total} ({counts})"
        )
    return model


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


def _owner_groups(model: nn.Module) -> dict[str, str]:
    """Map every module path to its component group."""
    groups: dict[str, str] = {}
    for name, module in model.named_modules():
        for cls, group in _CORE_CLASS_GROUP:
            if isinstance(module, cls):
                groups[name] = group
    return groups


def parameter_breakdown(model: nn.Module) -> dict[str, int]:
    """Exact parameter counts grouped by component.

    Tied parameters (embedding == lm_head) are counted once, in the
    embedding group. Group rules are applied to the longest matching module
    path owning each parameter.
    """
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
        elif ".attn." in name:
            group = "attention"
        elif ".ffn." in name:
            group = "feedforward"
        elif ".merge_proj" in name:
            group = "gating (dual-path merge)"
        elif ".norm" in name or ".ln_" in name:
            group = "normalization"
        elif ".dwconv." in name:
            group = "convolution"
        else:
            group = "other"
        breakdown[group] = breakdown.get(group, 0) + param.numel()
    return breakdown
