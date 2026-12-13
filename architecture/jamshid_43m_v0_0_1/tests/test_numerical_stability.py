import torch
from jamshid_43m_v0_0_1.block import TransformerBlock
from jamshid_43m_v0_0_1.rope import RotaryEmbedding

def test_forward_is_finite_for_longest_v1_sequence():
    block = TransformerBlock(64, 4, 128).eval()
    rope = RotaryEmbedding(16, max_position_embeddings=2048)
    x = torch.randn(1, 2048, 64)
    cos, sin = rope(seq_len=2048)
    with torch.no_grad():
        y = block(x, cos, sin)
    assert torch.isfinite(y).all()

def test_forward_and_backward_finite():
    block = TransformerBlock(32, 4, 64)
    rope = RotaryEmbedding(8, 32)
    x = torch.randn(2, 12, 32, requires_grad=True)
    cos, sin = rope(seq_len=12)
    y = block(x, cos, sin)
    loss = y.float().square().mean()
    loss.backward()
    assert torch.isfinite(y).all()
    assert torch.isfinite(loss)
    assert torch.isfinite(x.grad).all()
