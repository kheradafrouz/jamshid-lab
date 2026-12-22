# Archive

This directory contains material from earlier stages of the repository that is
**not part of the active Jamshid Lab package**. It is kept for provenance only.
Nothing here is imported, tested or packaged.

| Path | Origin | Why it is archived |
|---|---|---|
| `architecture_legacy_gpt2/jamshid_12m_v0_0_1/` | Frozen original GPT-2 baseline package | Replaced by `src/architectures/gpt2/`; kept because legacy checkpoints used identical parameter names. |
| `architecture_legacy_gpt2/fails/jamshid_43m_v0_0_1.zip` | Failed 43M-parameter GPT-2 attempt | Violates the 12M parameter budget; failed experiment. |
| `dataset_builder/v0.1/` | Separate corpus preparation project | Parquet audit, corpus building, u13 packing; requires the real corpus and heavy optional dependencies (pyarrow, pandas). The active lab only reads the already-packed u13 format via `src/data/u13_dataset.py`. |
| `dataset_builder/v0.1/fails/` | Failed dataset builder snapshot | Failed experiment. |
| `tokenizer/v0.1/` | Separate Hekmat tokenizer project | Tokenizer training, dataset download scripts, duplicate downloaders, C++ parquet counter, and `fails.zip`. The active lab loads tokenizer assets at runtime through the optional interface in `src/tokenization/`. |
| `training_v0.1/scripts/` | Legacy standalone GPT-2 pilot and flash-attention micro-benchmark | Hardcoded Windows paths and its own training loop. The original `flash_attention_benchmark.json` (RTX 3050, PyTorch 2.15+cu134) is a real historical measurement and is kept as a reference; it is not comparable to current CPU results. |
| `legacy_packaging/` | Old `jamshid-gpt2` packaging stub | Superseded by the root `pyproject.toml`. |
| `debug/` | `_dev_debug_a.py`, `_dev_debug_delta.py`, `_dev_smoke.py` | Personal debug scripts with absolute `E:\Project\Jamshid\...` paths. |
| `legacy_scripts_inventory.md` | Line-by-line inventory of the earlier scripts | Historical documentation. |
