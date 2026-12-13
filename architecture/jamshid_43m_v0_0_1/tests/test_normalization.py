import pytest
import torch
from jamshid_43m_v0_0_1.normalization import RMSNorm

def test_shape_and_zero_vector():
    norm = RMSNorm(8)
    x = torch.zeros(2, 3, 8)
    y = norm(x)
    assert y.shape == x.shape
    assert torch.equal(y, torch.zeros_like(y))

@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_dtype_and_reference(dtype):
    norm = RMSNorm(8)
    x = torch.randn(2, 3, 8).to(dtype)
    y = norm(x)
    assert y.dtype == dtype
    ref = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    ref = ref * norm.weight.detach()
    # Match the module's output quantization.
    ref = ref.to(dtype).float()
    torch.testing.assert_close(y.float(), ref, rtol=0, atol=0)

def test_gradient_is_finite():
    norm = RMSNorm(8)
    x = torch.randn(2, 3, 8, requires_grad=True)
    norm(x).square().mean().backward()
    assert norm.weight.grad is not None
    assert torch.isfinite(norm.weight.grad).all()
    assert x.grad is not None and torch.isfinite(x.grad).all()

@pytest.mark.parametrize("dim,eps", [(0, 1e-6), (8, 0.0), (-1, 1e-6)])
def test_invalid_constructor(dim, eps):
    with pytest.raises(ValueError):
        RMSNorm(dim, eps)

def test_invalid_input_shape():
    with pytest.raises(ValueError):
        RMSNorm(8)(torch.randn(2, 3, 7))
