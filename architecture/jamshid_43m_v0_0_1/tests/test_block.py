import torch
from jamshid_43m_v0_0_1.block import TransformerBlock
from jamshid_43m_v0_0_1.rope import RotaryEmbedding

def test_block_shape_and_gradient_flow():
    block = TransformerBlock(32, 4, 64)
    rope = RotaryEmbedding(8, 32)
    x = torch.randn(2, 8, 32, requires_grad=True)
    cos, sin = rope(seq_len=8)
    y = block(x, cos, sin)
    assert y.shape == x.shape
    y.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name, p in block.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name

def test_block_causality():
    torch.manual_seed(2)
    block = TransformerBlock(32, 4, 64).eval()
    rope = RotaryEmbedding(8, 32)
    x1 = torch.randn(2, 8, 32)
    x2 = x1.clone()
    x2[:, 6] = torch.randn_like(x2[:, 6]) * 50
    cos, sin = rope(seq_len=8)
    y1 = block(x1, cos, sin)
    y2 = block(x2, cos, sin)
    torch.testing.assert_close(y1[:, :6], y2[:, :6], rtol=1e-5, atol=1e-6)

def test_block_parameter_count():
    block = TransformerBlock(448, 7, 1152)
    assert sum(p.numel() for p in block.parameters()) == 2_352_000
