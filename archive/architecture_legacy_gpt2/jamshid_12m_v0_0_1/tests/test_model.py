import torch
from jamshid import GPT2Config, GPT2Model


def small_model():
    return GPT2Model(GPT2Config(
        vocab_size=128, n_positions=32, n_embd=64,
        n_layer=2, n_head=4, dropout=0.0
    ))


def test_forward_shape_and_loss():
    model = small_model()
    ids = torch.randint(0, 128, (2, 16))
    result = model(ids, labels=ids)
    assert result["logits"].shape == (2, 16, 128)
    assert result["loss"] is not None
    assert torch.isfinite(result["loss"])


def test_backward_finite():
    model = small_model()
    ids = torch.randint(0, 128, (2, 16))
    model(ids, labels=ids)["loss"].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)


def test_weight_tying():
    model = small_model()
    assert model.lm_head.weight is model.embeddings.token_embedding.weight


def test_context_limit():
    model = small_model()
    ids = torch.zeros((1, 33), dtype=torch.long)
    try:
        model(ids)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected context-length ValueError")
