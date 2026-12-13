import pytest
import torch
from jamshid_43m_v0_0_1.block import TransformerBlock
from jamshid_43m_v0_0_1.rope import RotaryEmbedding

@pytest.mark.parametrize("device_type,dtype", [
    ("cpu", torch.bfloat16),
    ("cuda", torch.float16),
    ("cuda", torch.bfloat16),
])
def test_autocast_forward_backward_optimizer_step(device_type, dtype):
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    device = torch.device(device_type)
    if device_type == "cuda" and dtype == torch.bfloat16:
        if not torch.cuda.is_bf16_supported():
            pytest.skip("CUDA device does not support BF16")

    if device_type == "cpu" and dtype == torch.float16:
        pytest.skip("CPU FP16 autocast is not part of the v1 validation matrix")

    block = TransformerBlock(32, 4, 64).to(device)
    rope = RotaryEmbedding(8, 32).to(device)
    optimizer = torch.optim.AdamW(block.parameters(), lr=1e-3)
    x = torch.randn(2, 8, 32, device=device)
    cos, sin = rope(seq_len=8, device=device)

    with torch.autocast(device_type=device_type, dtype=dtype):
        y = block(x, cos, sin)
        loss = y.float().square().mean()

    assert torch.isfinite(y).all()
    assert torch.isfinite(loss)

    loss.backward()

    for p in block.parameters():
        assert p.grad is not None
        assert torch.isfinite(p.grad).all()

    optimizer.step()

    for p in block.parameters():
        assert torch.isfinite(p).all()
