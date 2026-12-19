import math
import torch
from jamshid import GPT2Config, GPT2Model


def test_gpt2_initialization_statistics_and_special_projections():
    torch.manual_seed(1234)
    cfg = GPT2Config(
        vocab_size=8192, n_positions=512, n_embd=256,
        n_layer=12, n_head=8, dropout=0.1
    )
    model = GPT2Model(cfg)

    token_std = model.embeddings.token_embedding.weight.std().item()
    position_std = model.embeddings.position_embedding.weight.std().item()
    qkv_std = model.h[0].attn.c_attn.weight.std().item()
    residual_std = 0.02 / math.sqrt(2 * cfg.n_layer)
    attn_proj_std = model.h[0].attn.c_proj.weight.std().item()
    mlp_proj_std = model.h[0].mlp.c_proj.weight.std().item()

    assert abs(token_std - 0.02) < 0.001
    assert abs(position_std - 0.02) < 0.002
    assert abs(qkv_std - 0.02) < 0.001
    assert abs(attn_proj_std - residual_std) < 0.0005
    assert abs(mlp_proj_std - residual_std) < 0.0005

    assert torch.equal(model.ln_f.weight, torch.ones_like(model.ln_f.weight))
    assert torch.equal(model.ln_f.bias, torch.zeros_like(model.ln_f.bias))
    assert model.lm_head.weight is model.embeddings.token_embedding.weight

    for module in model.modules():
        if isinstance(module, torch.nn.Linear) and module.bias is not None:
            assert torch.equal(module.bias, torch.zeros_like(module.bias))
