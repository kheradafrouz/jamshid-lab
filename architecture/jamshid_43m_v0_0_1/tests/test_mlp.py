import torch
from torch import nn
from torch.nn import functional as F
from jamshid_43m_v0_0_1.mlp import SwiGLU

def test_shape_and_gradient():
    mlp = SwiGLU(32, 64)
    x = torch.randn(2, 5, 32, requires_grad=True)
    y = mlp(x)
    assert y.shape == x.shape
    y.square().mean().backward()
    for p in mlp.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()

def test_fused_projection_matches_two_linear_reference():
    torch.manual_seed(7)
    mlp = SwiGLU(32, 64)
    gate_proj = nn.Linear(32, 64, bias=False)
    up_proj = nn.Linear(32, 64, bias=False)
    down_proj = nn.Linear(64, 32, bias=False)
    with torch.no_grad():
        gate_proj.weight.copy_(mlp.gate_up_proj.weight[:64])
        up_proj.weight.copy_(mlp.gate_up_proj.weight[64:])
        down_proj.weight.copy_(mlp.down_proj.weight)
    x = torch.randn(2, 5, 32)
    reference = down_proj(F.silu(gate_proj(x)) * up_proj(x))
    torch.testing.assert_close(mlp(x), reference)

def test_no_bias_and_parameter_count():
    mlp = SwiGLU(448, 1152)
    assert mlp.gate_up_proj.bias is None
    assert mlp.down_proj.bias is None
    assert sum(p.numel() for p in mlp.parameters()) == 1_548_288
