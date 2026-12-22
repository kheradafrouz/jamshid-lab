# Jamshid GPT-2 implementation

A small decoder-only GPT-2-style causal language model, implemented in PyTorch.

## Architecture

Default configuration:

- Vocabulary: 8,192
- Context length: 512
- Hidden size: 256
- Transformer blocks: 12
- Attention heads: 8 (head dimension 32)
- MLP expansion: 4x (1,024)
- Pre-LayerNorm, learned absolute position embeddings
- Fused QKV projection and manually implemented causal attention
- GPT-2 New GELU
- Dropout: 0.1
- Tied token embedding / language-model head
- GPT-2 initialization: Normal(0, 0.02), zero linear biases, unit LayerNorm scale,
  and residual output projections scaled by 1/sqrt(2 * number_of_layers).

This implementation does not load or claim binary checkpoint compatibility with OpenAI GPT-2.
It implements the requested GPT-2-style architecture and initialization.

## Install

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
pip install pytest
```

## Run tests

```powershell
python -m pytest -q
```

## Basic model test

```python
import torch
from jamshid import GPT2Model

model = GPT2Model()
input_ids = torch.randint(0, 8192, (2, 128))
result = model(input_ids, labels=input_ids)

print("Parameters:", model.num_parameters())
print("Logits:", result["logits"].shape)
print("Loss:", result["loss"].item())
result["loss"].backward()
```

Expected parameter count for the default configuration: 11,705,856.

## Hekmat Tokenizer integration

The Hekmat tokenizer binary/model is external and is intentionally not copied into this source archive.
Install your Hekmat Tokenizer 1.4.0 package in the same Python environment, then either pass the path:

```python
from jamshid.tokenizer import load_hekmat_tokenizer, encode_texts

tok = load_hekmat_tokenizer(
    r"E:\\Project\\Jamshid\\laboratory\\tokenizer\\v0.1\\models\\Jamshid_v0.0.1_8k\\hekmat.htok"
)
ids = tok.encode("سلام دنیا. Hello world!")
print(ids)
```

or set the environment variable:

```powershell
$env:JAMSHID_TOKENIZER_PATH = "E:\\Project\\Jamshid\\laboratory\\tokenizer\\v0.1\\models\\Jamshid_v0.0.1_8k\\hekmat.htok"
```

The model expects token IDs in `[0, 8191]`. It does not add BOS/EOS automatically.
If your training pipeline uses EOS separators, append the actual Hekmat EOS token ID explicitly
according to the tokenizer's `special_tokens` / `token_to_id` API. Do not assume an EOS ID.

## Important data handling note

The Hekmat API summary says its `__call__` does not add special tokens automatically.
Use the exact tokenizer IDs and preserve the tokenizer's intended normalization and pretokenization.
Do not decode/re-encode training text through another tokenizer.
