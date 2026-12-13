import torch
from jamshid_43m_v0_0_1.block import TransformerBlock
from jamshid_43m_v0_0_1.rope import RotaryEmbedding

def test_all_block_parameters_receive_finite_gradients():
    block = TransformerBlock(32, 4, 64)
    rope = RotaryEmbedding(8, 32)
    x = torch.randn(2, 8, 32, requires_grad=True)
    cos, sin = rope(seq_len=8)
    loss = block(x, cos, sin).float().pow(2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    missing = []
    invalid = []
    for name, parameter in block.named_parameters():
        if parameter.grad is None:
            missing.append(name)
        elif not torch.isfinite(parameter.grad).all():
            invalid.append(name)
    assert not missing, f"Missing gradients: {missing}"
    assert not invalid, f"Non-finite gradients: {invalid}"
