import sys

sys.path.insert(0, r"E:\Project\Jamshid\laboratory\src")

import torch

from jamshid_lab.config.base import ModelConfig
from jamshid_lab.models import create_model, count_trainable_parameters

torch.manual_seed(0)
for key in [
    "baseline", "mamba_gqa", "deltanet_gqa_mamba", "conv_mamba_gqa",
    "retnet_mamba", "pure_mamba", "dpgm_hybrid",
]:
    cfg = ModelConfig(
        architecture=key, vocab_size=256, context_length=64, d_model=64, n_layer=6,
        gqa_layers=[3, 5], mamba_layers=[1, 4], conv_layers=[0, 2],
        dualpath_layers=[0, 2, 4],
        n_head=4, n_kv_head=2, deltanet_heads=2, deltanet_head_dim=32,
        retnet_heads=4, mamba_d_state=8, mamba_dt_rank=4,
        ffn_type="swiglu", ffn_hidden=96, dropout=0.0,
    )
    model = create_model(cfg)
    n = count_trainable_parameters(model)
    x = torch.randint(0, 256, (2, 32))
    labels = torch.randint(0, 256, (2, 32))
    out = model(x, labels=labels)
    out["loss"].backward()
    gnorm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    loss = out["loss"].item()
    print(f"{key:22s} params={n:8,} loss={loss:.4f} grad_sum={gnorm:.3f} comp={model.layer_composition()}")
print("ALL ARCHITECTURES OK")
