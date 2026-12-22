# Laboratory Guide

How the lab works end to end: configuration, registry, factory, data,
training, pilot, evaluation, checkpointing and benchmarking.

## 1. Architecture and lifecycle

```mermaid
flowchart TD
    subgraph Config["Configuration"]
        M["configs/models/<id>.toml<br/>[model], max_parameters=12M"]
        E["configs/experiments/*.toml<br/>model + data + training + checkpointing + eval"]
        P["configs/training/*.toml<br/>presets (smoke, pilot)"]
    end
    subgraph Core["src/core"]
        L["config.loading<br/>TOML + overrides + validation"]
        R["registry<br/>ArchitectureSpec + aliases"]
        F["model_factory<br/>create_model, budget check, breakdown"]
        X["experiment.manager<br/>run directory + environment snapshot"]
    end
    M --> L --> F
    E --> L
    P --> L
    L --> R --> F
    F --> T["training.engine.Trainer"]
    L --> T
    X --> T
    T --> A["Artifacts per run<br/>config, env, metadata, metrics, checkpoints, report"]
    A --> EV["evaluation.evaluate_checkpoint"]
    A --> B["benchmarking.benchmark_model"]
    T --> C["training.compare multi-model"]
```

## 2. Configuration system

- **Model configs** (`configs/models/*.toml`): top-level `id`, `architecture`,
  `description`, and `[model]` fields. `max_parameters = 12000000` is required
  for budget enforcement. `load_model_config_by_id("model_g")` loads TOML by
  file name; `available_model_ids()` lists them.
- **Experiment configs** (`configs/experiments/*.toml`): optional top-level
  `experiment_name`, `architecture`, `notes` plus `[model]`, `[data]`,
  `[training]`, `[checkpointing]`, `[eval]`, `[benchmarking]`.
- **Presets** (`configs/training/smoke.toml`, `pilot.toml`): merged with a
  model TOML by `scripts/train.py --model <id> --preset smoke|pilot`.
- **Overrides**: `--set section.field=value` repeats; values are parsed as
  TOML/JSON scalars where possible, otherwise strings. Unknown fields raise
  validation errors.

Validation (`ModelConfig.validate`) checks positive widths/vocab/context,
head divisibility, budget (`ParameterBudgetError` from the factory), and data
resolution (`DataConfig.resolve` enforces vocab/context consistency and that
synthetic samples cover a batch).

## 3. Architecture registry and factory

`src/core/registry/__init__.py` holds an `ArchitectureSpec` per architecture:

```python
ArchitectureSpec(
    key="lfm3",              # value used in TOML `architecture = ...`
    letter="H",
    title="LFM3 Text Backbone (parameter-constrained)",
    composition="13 gated short-conv (k=7) + 5 sliding-window + 6 global attention (24 layers)",
    references=(...),
    model_class=LFM3Model,
    config_file="model_h.toml",
)
```

Aliases include `gpt2`/`base` → `baseline` and `model_a`..`model_h` →
architecture keys. Every model class returns an object with `config`, a
forward returning a dict with `logits`, and (for sequence models)
`forward_incremental` where supported.

`src/core/model_factory/factory.py`:

- `create_model(config)` builds the class from the registry after validating
  the 12M budget.
- `count_parameters` counts total parameters once (tied weights counted once);
  `count_trainable_parameters` counts trainable ones.
- `validate_parameter_budget` raises `ParameterBudgetError` above
  `max_parameters`.
- `model_metadata`, `parameter_breakdown` provide architecture, composition,
  exact counts and per-module breakdown.

## 4. Adding a new model

### 4.1 Variant of an existing architecture (TOML only)

No Python change. Copy a file, change `id` and fields:

```bash
cp configs/models/model_g.toml configs/models/model_g_wide.toml
# edit id = "model_g_wide", e.g. d_model = 320, ffn_hidden = 640
python3 scripts/inspect_models.py --arch model_g_wide
```

### 4.2 New architecture implementation (Python + registry)

Additional Python implementation is required **only** when the layer/operator
semantics themselves are new (e.g. a new mixer or attention rule). Steps:

1. Create `src/architectures/<name>/__init__.py` and `model.py` implementing a
   model class with `forward(input_ids, ...)` returning `{"logits": ...}` and,
   ideally, `forward_incremental` for KV/cache decoding.
2. Reuse `src/architectures/common/` building blocks where possible (RMSNorm,
   RoPE, causal conv, attention, SwiGLU, HybridCausalLM, losses).
3. Register one `ArchitectureSpec` in `_load_builtin_architectures()` in
   `src/core/registry/__init__.py` with a unique key and optional aliases.
4. Add `configs/models/<id>.toml` with `max_parameters = 12000000`.
5. Add tests under `tests/architectures/` (shape, causality, parameter count,
   incremental/full agreement where relevant) and run `python3 -m pytest -q`.

Everything else — factory budget enforcement, TOML training, pilot, resume,
evaluation, checkpointing, performance benchmarking, comparison, charts —
works automatically because those layers only use the registry and the
common model interface.

## 5. Data and tokenization

- **Synthetic** (no assets needed): `data.synthetic_enabled = true`,
  `synthetic_n_samples`, `synthetic_seq_len`, `synthetic_vocab_size`,
  `synthetic_pattern` (`markov`, `repeat`, `copy`, ...), `synthetic_seed`.
  Used by `smoke` preset and pilot/benchmark CLIs for pipeline checks.
- **Real corpus**: 13-bit packed `.u13` split files plus `manifest.json` and
  `verification_report.json` under `dataset_dir` (default `data/tokenized`,
  or `JAMSHID_DATASET_DIR`, or `[data].dataset_dir`). `src/data/loaders.py`
  reads split files directly; `scripts/prepare_data.py` verifies integrity.
  **No real corpus is included in this repository.**

## 6. Training

```bash
# Experiment TOML
python3 scripts/train.py --config configs/experiments/pilot_model_a.toml \
  --set data.dataset_dir=/path/to/tokenized_data

# Model TOML + preset + overrides
python3 scripts/train.py --model model_h --preset smoke \
  --name h_smoke --set training.max_steps=4 --set training.device=cpu

# Resume: rerun with the same --name/output directory; latest.pt is restored
python3 scripts/train.py --model model_a --preset smoke --name a_run \
  --set training.max_steps=2
# Start fresh in an existing directory:
python3 scripts/train.py --model model_a --preset smoke --name a_run --no-resume
```

Capabilities: AdamW with cosine/warmup scheduler, gradient clipping, gradient
accumulation, gradient checkpointing (model dependent), mixed precision
(`auto`/`fp32`/`bf16`/`fp16`), periodic validation (loss/perplexity),
`save_best`, best/latest/periodic checkpoints, automatic resume when the same
run directory already has `latest.pt`, token budget stop (`max_tokens`),
`tokens_seen` tracking, CSV/JSONL metrics, and a full metadata bundle
(`config.toml`, `resolved_config.json`, `environment.json`,
`model_metadata.json`, `summary.json`, `reports/report.md`).

## 7. Pilot pipeline

`scripts/pilot.py` runs one or more models in sequence with identical
settings and logs completion status, parameters, timing and best validation
loss. It accepts `--models` (`all`, ids, architecture keys), `--preset`
(default `smoke`; use `pilot` with real data), `--steps`, `--eval-every`,
`--eval-batches`, `--batch-size`, `--sequence-length`, `--seed`, `--device`,
`--precision`, `--output-root`, `--tag`, `--set` overrides. It uses the same
runner/trainer as `train.py` and writes per-model run directories plus a
`comparison_results.json` summary (plus `comparison_results.csv`,
`comparison_report.md`, charts and chart data).

## 8. Checkpointing and evaluation

Checkpoints contain model state, optimizer state, scheduler, step counters,
`tokens_seen`, RNG state and model config (`src/checkpointing/checkpoint.py`;
payload helpers exported by `training`). `scripts/evaluate.py` rebuilds the
model from the checkpoint's saved config (through the factory, so the 12M
budget is validated), evaluates validation/test loss and perplexity, and
optionally generates text when the optional Hekmat tokenizer is installed.
Default evaluation output is `results/reports/`.

```bash
python3 scripts/evaluate.py --checkpoint <run>/best.pt --split validation \
  --output results/reports/eval.json
```

## 9. Experiment metadata and reproducibility

`ExperimentManager` creates a timestamped (or explicit `--name`) run directory
and records environment/hardware/git information. Every training run stores
its resolved config and git commit; benchmarks store the model config and
environment. To reproduce a run: use the same `config.toml`,
`resolved_config.json`, dataset, seed, device and precision. Deterministic
seeding is applied to Python/NumPy/PyTorch; CPU/GPU nondeterminism and
non-fused ops still apply.

## 10. Charts and reports

Charts are dependency-free SVG generated in `src/benchmarking/charts.py` with
accompanying CSV data. Training comparisons produce loss/perplexity line
charts; performance benchmarks produce parameter-count and throughput bar
charts. `scripts/generate_charts.py` regenerates charts from an existing
benchmark `results.json`.

## 11. Tests

`python3 -m pytest -q` covers configuration/registry, all nine architectures
(shape, causality, parameter budget, incremental decoding for G/H/LFM3),
training pipeline/resume/max-tokens, benchmarking measurement and artifacts,
and numerical/CUDA tests (skipped on CPU).
