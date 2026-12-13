import pytest
import torch
from jamshid_43m_v0_0_1.rope import RotaryEmbedding, apply_rotary_emb, rotate_half

def test_shapes_and_position_zero():
    rope = RotaryEmbedding(8, max_position_embeddings=16)
    cos, sin = rope(seq_len=5, device="cpu")
    assert cos.shape == sin.shape == (1, 1, 5, 8)
    torch.testing.assert_close(cos[..., 0, :], torch.ones_like(cos[..., 0, :]))
    torch.testing.assert_close(sin[..., 0, :], torch.zeros_like(sin[..., 0, :]))

def test_maximum_length_and_overflow():
    rope = RotaryEmbedding(8, max_position_embeddings=16)
    cos, sin = rope(seq_len=16)
    assert cos.shape[-2] == 16
    with pytest.raises(ValueError):
        rope(seq_len=17)

def test_custom_position_ids_batch_and_shared():
    rope = RotaryEmbedding(8, max_position_embeddings=32)
    ids = torch.tensor([0, 3, 7])
    cos, sin = rope(position_ids=ids)
    assert cos.shape == sin.shape == (1, 1, 3, 8)
    batched = torch.tensor([[0, 1, 2], [4, 5, 6]])
    cos_b, sin_b = rope(position_ids=batched)
    assert cos_b.shape == sin_b.shape == (2, 1, 3, 8)
    cos_first, sin_first = rope(position_ids=batched[0])
    cos_second, sin_second = rope(position_ids=batched[1])

    torch.testing.assert_close(cos_b[0], cos_first[0])
    torch.testing.assert_close(sin_b[0], sin_first[0])
    torch.testing.assert_close(cos_b[1], cos_second[0])
    torch.testing.assert_close(sin_b[1], sin_second[0])

def test_invalid_positions():
    rope = RotaryEmbedding(8, max_position_embeddings=8)
    with pytest.raises(ValueError):
        rope(position_ids=torch.tensor([8]))
    with pytest.raises(ValueError):
        rope(position_ids=torch.tensor([-1]))
    with pytest.raises(ValueError):
        rope(position_ids=torch.tensor([1.5]))
    with pytest.raises(ValueError):
        rope(position_ids=torch.tensor([[1, 2, 3]]), seq_len=2)

def test_split_half_rotation_preserves_norm_and_matches_direct_pair():
    x = torch.randn(2, 3, 4, 8)
    rotated = rotate_half(x)
    torch.testing.assert_close(rotated.norm(dim=-1), x.norm(dim=-1))
    rope = RotaryEmbedding(8, max_position_embeddings=8)
    cos, sin = rope(seq_len=4)
    q = x
    k = x.clone()
    q_rot, _ = apply_rotary_emb(q, k, cos, sin)
    # Direct 2-D rotation for the first split-half pair (x[0], x[4]).
    theta = torch.tensor(1.0)  # position 1, frequency index 0
    expected0 = x[:, :, 1, 0] * theta.cos() - x[:, :, 1, 4] * theta.sin()
    expected4 = x[:, :, 1, 4] * theta.cos() + x[:, :, 1, 0] * theta.sin()
    torch.testing.assert_close(q_rot[:, :, 1, 0], expected0)
    torch.testing.assert_close(q_rot[:, :, 1, 4], expected4)

def test_gradient_flows_through_q_and_k():
    rope = RotaryEmbedding(8, max_position_embeddings=8)
    cos, sin = rope(seq_len=4)
    q = torch.randn(2, 3, 4, 8, requires_grad=True)
    k = torch.randn(2, 3, 4, 8, requires_grad=True)
    q2, k2 = apply_rotary_emb(q, k, cos, sin)
    (q2.sum() + k2.sum()).backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert k.grad is not None and torch.isfinite(k.grad).all()

def test_inv_freq_is_buffer_not_parameter_or_checkpoint_state():
    rope = RotaryEmbedding(8)
    assert "inv_freq" not in dict(rope.named_parameters())
    assert "inv_freq" not in rope.state_dict()
