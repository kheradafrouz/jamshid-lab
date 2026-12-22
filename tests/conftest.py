"""Shared pytest fixtures for the jamshid_lab test suite.

All tests run on CPU with tiny configurations unless explicitly marked
otherwise (CUDA tests are marked with ``@pytest.mark.cuda`` and skipped
when no GPU is present). The suite must stay fast: every architecture is
exercised at d_model 64 / 6 layers / context 64.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.config.base import ModelConfig  # noqa: E402

ARCHITECTURE_KEYS = [
    "baseline", "mamba_gqa", "deltanet_gqa_mamba", "conv_mamba_gqa",
    "retnet_mamba", "pure_mamba", "dpgm_hybrid", "gated_conv_hybrid", "lfm3",
]


# Layer assignments for the 6-layer tiny configs (indices unique per arch).
_LAYER_MAP = {
    "baseline": {},
    "mamba_gqa": {"gqa_layers": [2, 5]},
    "deltanet_gqa_mamba": {"gqa_layers": [2, 5], "mamba_layers": [1, 4]},
    "conv_mamba_gqa": {"gqa_layers": [3, 5], "mamba_layers": [1, 4],
                       "conv_layers": [0, 2]},
    "retnet_mamba": {"mamba_layers": [1, 4]},
    "pure_mamba": {},
    "dpgm_hybrid": {"gqa_layers": [3, 5], "mamba_layers": [1],
                    "dualpath_layers": [0, 2, 4]},
    "gated_conv_hybrid": {"layer_schedule": [
        "conv", "conv", "sliding_attention", "conv", "sliding_attention",
        "full_attention",
    ]},
    "lfm3": {"layer_schedule": [
        "conv", "conv", "full_attention", "conv", "sliding_attention",
        "full_attention",
    ], "conv_kernel": 7, "conv_bias": False, "use_sandwich_norm": True,
        "qk_norm": True, "attn_gate": True, "partial_rotary_factor": 0.5,
        "global_rope_theta": 1000000.0, "sliding_rope_theta": 10000.0,
        "rms_norm_epsilon": 1e-5, "norm_type": "rmsnorm"},
}


def tiny_model_config(architecture: str, **overrides) -> ModelConfig:
    """A tiny, fast configuration exercising every block type of an arch."""
    base = dict(
        architecture=architecture,
        vocab_size=96,
        context_length=64,
        d_model=64,
        n_layer=6,
        n_head=4,
        n_kv_head=2,
        dropout=0.0,
        initializer_range=0.02,
        ffn_type="swiglu",
        ffn_hidden=96,
        norm_type="rmsnorm" if architecture != "baseline" else "layernorm",
        head_dim=16 if architecture == "lfm3" else 0,
        weight_tying=True,
        mamba_d_state=8,
        mamba_d_conv=4,
        mamba_dt_rank=4,
        mamba_expand=2,
        deltanet_heads=2,
        deltanet_head_dim=32,
        retnet_heads=4,
        conv_kernel=4,
        sliding_window=32 if architecture == "dpgm_hybrid" else 0,
        gqa_layers=[],
        mamba_layers=[],
        conv_layers=[],
        dualpath_layers=[],
    )
    base.update(_LAYER_MAP.get(architecture, {}))
    base.update(overrides)
    return ModelConfig(**base)


@pytest.fixture()
def tiny_config_factory():
    return tiny_model_config


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


cuda_available = torch.cuda.is_available()
requires_cuda = pytest.mark.skipif(not cuda_available, reason="CUDA not available")
LEGACY_CHECKPOINT = Path(
    r"E:\Project\Jamshid\laboratory\training\v0.1\runs\jamshid_12m_v0_0_1\experiment_004\best.pt"
)
REAL_DATASET_DIR = Path(r"E:\Project\Jamshid\dataset\pre-training\tokenized_v1")
