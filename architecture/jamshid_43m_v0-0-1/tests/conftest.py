import pytest
import torch

@pytest.fixture
def tiny_config():
    return {
        "hidden_size": 32,
        "num_heads": 4,
        "head_dim": 8,
        "intermediate_size": 64,
        "seq_len": 16,
        "batch_size": 2,
    }

@pytest.fixture
def rope_for(tiny_config):
    from jamshid_43m_v1.rope import RotaryEmbedding
    return RotaryEmbedding(
        head_dim=tiny_config["head_dim"],
        max_position_embeddings=64,
    )
