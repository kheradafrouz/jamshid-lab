# Jamshid Lab

Research code for compact autoregressive language models. The package contains
seven model variants (GPT-2 baseline, GQA/Mamba/DeltaNet/RetNet/convolutional
hybrids), a 13-bit packed-token reader, synthetic smoke datasets, a shared
training engine, checkpointing and evaluation utilities.

## Installation

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Python 3.10+ and PyTorch 2.1+ are supported. Python 3.10 installs `tomli` as
the TOML parser fallback. CUDA is optional; `device = "auto"` selects CUDA when
available and otherwise uses CPU.

## Quick smoke test (no corpus or tokenizer needed)

```bash
python scripts/train.py --arch baseline --preset smoke \
  --set training.max_steps=5 --set training.device=auto
```

The smoke preset uses a synthetic Markov corpus and is intended to validate
forward/backward, optimizer, validation and checkpoint paths—not to compare
model quality or represent the full research parameter budget.

## Real corpus setup

Place the tokenized dataset under `data/tokenized`, or set
`JAMSHID_DATASET_DIR` to its location. The directory must contain
`manifest.json`, `verification_report.json`, and the declared `train.u13`,
`validation.u13` and optional `test.u13` split files. Alternatively, specify
`dataset_dir` in a TOML experiment or use a CLI override:

```bash
python scripts/train.py --arch baseline --preset pilot \
  --set data.dataset_dir=/path/to/tokenized_data
```

The pilot preset uses the real corpus and is not runnable until the data is
provided. To inspect its integrity first:

```bash
python scripts/prepare_data.py --dataset-dir /path/to/tokenized_data
```

## Tokenizer setup

Text generation requires the optional `hekmat-tokenizer` package and the
corresponding tokenizer files. Put them under
`tokenizer/models/Jamshid_v0.0.2_8k`, or set `JAMSHID_TOKENIZER_DIR`. Evaluation
also accepts `--tokenizer-dir` explicitly.

## Common commands

```bash
# Inspect architecture composition and parameter counts
python scripts/inspect_models.py --arch all

# Benchmark one or all architectures (choose a batch/sequence size suitable
# for the available memory)
python scripts/benchmark.py --arch baseline --device auto

# Evaluate a checkpoint using the dataset settings saved with the run
python scripts/evaluate.py --checkpoint experiments/<run>/best.pt --device auto

# Evaluate on an alternate copy of the corpus
python scripts/evaluate.py --checkpoint experiments/<run>/best.pt \
  --dataset-dir /path/to/tokenized_data

# Run tests
python -m pytest -q
```

Training runs are isolated under `experiments/<experiment_name>` by default.
Each run stores a resolved configuration snapshot, model metadata, JSONL
metrics, a summary and atomic checkpoints. New checkpoints retain the data
signature and batch cursor so resume can reconstruct the same epoch shuffle
and continue from the next batch. Older checkpoints without a cursor remain
loadable but cannot guarantee exact mid-epoch data-order replay.

## Security note

Checkpoint loading uses PyTorch's `weights_only=True` safe deserializer by
default. Older checkpoints that require pickle deserialization must be loaded
only after verifying their origin, using `--trust-checkpoint`. Never enable
this option for a checkpoint received from an untrusted source.

## Project layout

- `src/jamshid_lab/`: package source
- `configs/architectures/`: architecture definitions
- `configs/training/`: pilot and synthetic smoke presets
- `scripts/`: train, inspect, prepare-data, benchmark and evaluation CLIs
- `docs/`: architecture notes and design rationale
- `tests/`: CPU tests and optional CUDA/legacy integration tests
- `legacy/`: archived older project metadata; not the active package config
- `reports/`: inventory and parameter-count reference outputs

The distributed archive did not include the actual corpus, tokenizer assets,
trained checkpoints or a license file. Those are deliberately not fabricated
or copied into the optimized package.
