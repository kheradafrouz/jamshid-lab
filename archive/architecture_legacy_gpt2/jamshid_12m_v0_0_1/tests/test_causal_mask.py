import torch
from jamshid import GPT2Config, GPT2Model


def test_future_token_does_not_change_prefix_logits():
    torch.manual_seed(42)
    model = GPT2Model(GPT2Config(
        vocab_size=128, n_positions=16, n_embd=32,
        n_layer=2, n_head=4, dropout=0.0
    ))
    model.eval()
    a = torch.tensor([[10, 20, 30, 40]])
    b = torch.tensor([[10, 20, 99, 40]])

    with torch.no_grad():
        logits_a = model(a)["logits"]
        logits_b = model(b)["logits"]

    prefix_diff = (logits_a[:, :2] - logits_b[:, :2]).abs().max().item()
    changed_position_diff = (
        logits_a[:, 2] - logits_b[:, 2]
    ).abs().max().item()

    assert prefix_diff < 1e-6
    assert changed_position_diff > 0.0
