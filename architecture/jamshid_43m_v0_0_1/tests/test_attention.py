import pytest
import torch
from jamshid_43m_v0_0_1.attention import CausalSelfAttention
from jamshid_43m_v0_0_1.rope import RotaryEmbedding

def test_shapes_and_projection_dimensions():
    attn = CausalSelfAttention(32, 4)
    rope = RotaryEmbedding(8, 32)
    x = torch.randn(2, 7, 32)
    cos, sin = rope(seq_len=7)
    y = attn(x, cos, sin)
    assert y.shape == x.shape
    assert attn.qkv_proj.weight.shape == (96, 32)
    assert attn.o_proj.weight.shape == (32, 32)

def test_causal_no_future_leakage():
    torch.manual_seed(1)
    attn = CausalSelfAttention(32, 4).eval()
    rope = RotaryEmbedding(8, 32)
    x1 = torch.randn(2, 8, 32)
    x2 = x1.clone()
    x2[:, 5, :] += 100.0
    cos, sin = rope(seq_len=8)
    y1 = attn(x1, cos, sin)
    y2 = attn(x2, cos, sin)
    torch.testing.assert_close(y1[:, :5], y2[:, :5], rtol=1e-5, atol=1e-6)

def test_gradient_reaches_all_projection_weights():
    attn = CausalSelfAttention(32, 4)
    rope = RotaryEmbedding(8, 32)
    x = torch.randn(2, 8, 32, requires_grad=True)
    cos, sin = rope(seq_len=8)
    attn(x, cos, sin).square().mean().backward()
    for name, p in attn.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name

def test_eval_is_deterministic_with_dropout_configured():
    attn = CausalSelfAttention(32, 4, dropout=0.5).eval()
    rope = RotaryEmbedding(8, 32)
    x = torch.randn(2, 8, 32)
    cos, sin = rope(seq_len=8)
    torch.testing.assert_close(attn(x, cos, sin), attn(x, cos, sin))

def test_invalid_configuration():
    with pytest.raises(ValueError):
        CausalSelfAttention(30, 4)
    with pytest.raises(ValueError):
        CausalSelfAttention(32, 4, dropout=1.0)

def test_cuda_forward_if_available():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    device = torch.device("cuda")
    attn = CausalSelfAttention(32, 4).to(device)
    rope = RotaryEmbedding(8, 32).to(device)
    x = torch.randn(2, 8, 32, device=device)
    cos, sin = rope(seq_len=8, device=device)
    y = attn(x, cos, sin)
    assert y.is_cuda and torch.isfinite(y).all()
