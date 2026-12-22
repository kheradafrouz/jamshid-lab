import sys

sys.path.insert(0, r"E:\Project\Jamshid\laboratory\src")

import tomllib
from pathlib import Path

from jamshid_lab.config.base import ModelConfig
from jamshid_lab.models import create_model

path = Path(r"E:\Project\Jamshid\laboratory\configs\architectures\mamba_gqa.toml")
with path.open("rb") as f:
    data = tomllib.load(f)
cfg = ModelConfig.from_dict({**data.get("model", {}), "architecture": data["architecture"]})
print("ffn_type:", cfg.ffn_type, "ffn_hidden:", cfg.ffn_hidden)
model = create_model(cfg)
block = model.layers[3]
total = 0
for name, p in block.named_parameters():
    print(f"  {name:28s} {tuple(p.shape)} {p.numel():,}")
    total += p.numel()
print("block total:", f"{total:,}")
