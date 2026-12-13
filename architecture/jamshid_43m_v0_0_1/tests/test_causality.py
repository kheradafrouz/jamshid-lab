"""Dedicated causal invariance checks for the attention and block contracts."""
import torch
from jamshid_43m_v0_0_1.attention import CausalSelfAttention
from jamshid_43m_v0_0_1.block import TransformerBlock
from jamshid_43m_v0_0_1.rope import RotaryEmbedding

def _check_prefix_invariant(module, x, cos, sin, changed_position):
    x_changed = x.clone()
    x_changed[:, changed_position] = x_changed[:, changed_position] + 123.0
    y1 = module(x, cos, sin)
    y2 = module(x_changed, cos, sin)
    torch.testing.assert_close(
        y1[:, :changed_position],
        y2[:, :changed_position],
        rtol=1e-5,
        atol=1e-6,
    )

def test_attention_prefix_invariance():
    module = CausalSelfAttention(32, 4).eval()
    rope = RotaryEmbedding(8, 32)
    x = torch.randn(2, 9, 32)
    cos, sin = rope(seq_len=9)
    _check_prefix_invariant(module, x, cos, sin, 5)

def test_block_prefix_invariance():
    module = TransformerBlock(32, 4, 64).eval()
    rope = RotaryEmbedding(8, 32)
    x = torch.randn(2, 9, 32)
    cos, sin = rope(seq_len=9)
    _check_prefix_invariant(module, x, cos, sin, 5)
