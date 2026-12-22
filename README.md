# Jamshid Lab

A compact, reproducible language-model research laboratory. It contains nine
small autoregressive architectures (**Base, Models A–F, Model G, Model H /
LFM3**), one shared configuration/registry layer, one shared training engine,
and unified pilot, evaluation, checkpointing and benchmarking tools. Every
model is kept at or below **12,000,000 total parameters** (tied weights
counted once).

[فارسی](README.fa.md) · [Documentation index](docs/README.md) ·
[Final engineering report](docs/reports/final_report.md)

---

## 1. Research objective

- Keep all earlier architectures (Base and A–F) intact, understood and
  tested inside one laboratory.
- Replace scattered scripts and hard-coded model code with a configuration
  and architecture registry: models are selected by TOML files, not by
  editing Python.
- Provide one trusted, optimized central engine for training, pilot runs,
  evaluation, checkpointing and benchmarking.
- Design **Model G** from evidence already present in the repository, stated
  explicitly as a falsifiable hypothesis.
- Implement **Model H** faithfully as the LFM3 text backbone, scaled down to
  the strict 12M-parameter budget.
- Record every important result together with its model configuration and
  hardware/software environment.

## 2. Model catalog

Exact parameter counts at the production configuration (`configs/models/*.toml`,
vocab 8192, context 512, tied embeddings). All are well below the 12M ceiling.

| Model | Config | Architecture id | Composition | Total parameters | vs Base |
|---|---|---|---|---|---|
| Base | `configs/models/base.toml` | `baseline` | 12 GPT-2 blocks | 11,705,856 | — |
| A | `configs/models/model_a.toml` | `mamba_gqa` | 8 Mamba (S6) + 4 GQA | 11,698,432 | −0.06% |
| B | `configs/models/model_b.toml` | `deltanet_gqa_mamba` | 6 Gated DeltaNet + 4 GQA + 2 Mamba | 11,690,800 | −0.13% |
| C | `configs/models/model_c.toml` | `conv_mamba_gqa` | 4 gated short-conv + 4 Mamba + 4 GQA | 11,759,872 | +0.46% |
| D | `configs/models/model_d.toml` | `retnet_mamba` | 6 RetNet + 6 Mamba (no softmax attention) | 11,708,160 | +0.02% |
| E | `configs/models/model_e.toml` | `pure_mamba` | 12 Mamba (S6), no attention | 11,675,904 | −0.26% |
| F | `configs/models/model_f.toml` | `dpgm_hybrid` | 6 dual-path gated + 3 sliding GQA + 3 Mamba | 11,696,640 | −0.08% |
| G | `configs/models/model_g.toml` | `gated_conv_hybrid` | 8 dual-scale gated conv + 3 sliding GQA + 1 global GQA | 9,201,920 | −21.39% |
| H | `configs/models/model_h.toml` | `lfm3` | 13 gated short-conv (k=7) + 5 sliding attention + 6 global attention | 10,436,720 | −10.84% |

Per-model documentation: [Base](docs/architectures/base.md),
[A](docs/architectures/model_a.md), [B](docs/architectures/model_b.md),
[C](docs/architectures/model_c.md), [D](docs/architectures/model_d.md),
[E](docs/architectures/model_e.md), [F](docs/architectures/model_f.md),
[G](docs/architectures/model_g.md), [H / LFM3](docs/architectures/model_h_lfm3.md).
The canonical parameter table is also in
[`results/reports/param_counts.json`](results/reports/param_counts.json).

### Parameter-budget policy

`max_parameters = 12000000` is part of every model TOML. The factory validates
the total parameter count (counting tied weights once) and raises
`ParameterBudgetError` before a model is built if the budget is exceeded.
`tests/conftest.py` and `tests/test_architecture.py` check every registered
architecture.

## 3. Laboratory architecture

```mermaid
flowchart LR
    TOML["configs/models/*.toml<br/>configs/experiments/*.toml"] --> CFG["core.config<br/>TOML load + validation"]
    CFG --> REG["core.registry<br/>ArchitectureSpec + aliases"]
    REG --> FAC["core.model_factory<br/>create_model + budget check"]
    FAC --> ARCH["architectures/*<br/>baseline, A-F, G, H/LFM3"]
    CFG --> ENG["training.engine<br/>Trainer + checkpoints"]
    FAC --> ENG
    DATA["data.loaders<br/>u13 real corpus or synthetic"] --> ENG
    ENG --> RUN["training.runner<br/>train.py / pilot.py"]
    RUN --> EVAL["evaluation<br/>loss, perplexity, generation"]
    FAC --> BENCH["benchmarking<br/>performance + charts"]
    ENG --> CMP["training.compare<br/>multi-model equal setup"]
    RUN --> OUT["results/<br/>JSON, CSV, MD, SVG"]
    EVAL --> OUT
    BENCH --> OUT
    CMP --> OUT
```

```mermaid
flowchart TD
    A["Experiment config / CLI"] --> B["build_experiment_config"]
    B --> C["ExperimentManager<br/>run dir + env/git snapshot"]
    C --> D["Factory: validate budget + build model"]
    C --> E["Resolve dataset: synthetic or tokenized u13"]
    D --> F["Trainer: train loop, validation, checkpoints"]
    E --> F
    F --> G["metrics.jsonl + summary.json + report.md"]
    F --> H["latest.pt / best.pt / step_*.pt"]
    G --> I["comparison + charts (optional)"]
```

## 4. Repository layout

```
configs/
  models/          # one TOML per model (Base, A-H) with 12M budget
  experiments/     # full experiment examples (real pilot, synthetic smoke)
  benchmarks/      # benchmark settings
  training/        # presets used by train.py/pilot.py (smoke, pilot)
src/
  core/            # config, registry, model_factory, experiment metadata
  architectures/   # baseline (gpt2), architecture_a..g, lfm3_h, common
  data/            # synthetic dataset + packed u13 split loader
  tokenization/    # 13-bit packed token format helpers
  training/        # engine, optimizer, runner, comparison
  evaluation/      # loss/perplexity, generation, tokenizer glue
  checkpointing/   # checkpoint save/load payloads
  benchmarking/    # latency/throughput measurement, suite, SVG charts
  utilities/       # logging, device/dtype helpers, misc utilities
scripts/           # train.py, pilot.py, evaluate.py, benchmark.py,
                   # benchmark_training.py, benchmark_suite.py, run_experiments.py,
                   # inspect_models.py, generate_charts.py, prepare_data.py
tests/             # unit, architecture, causality, numerical, pipeline, training, benchmarking
docs/              # English + Persian documentation, diagrams, reports
archive/           # archived corpus/tokenizer project and legacy material
results/           # measured CPU benchmarks, experiment runs and reports
```

## 5. Installation

```bash
python3 -m venv .venv
# Activate the virtual environment, then:
python3 -m pip install --upgrade pip
python3 -m pip install -e ".[dev]"
```

Python 3.10+ and PyTorch 2.1+ are supported (tested on Python 3.12,
PyTorch 2.16.0+cpu, NumPy 2.5.5, pytest 9.2.0). CUDA is optional; `device =
"auto"` selects CUDA when available, else CPU. Python 3.10 installs `tomli`
as a TOML parser fallback.

## 6. Quick start

All commands below run from the repository root.

### Inspect the catalog and parameter budget

```bash
python3 scripts/inspect_models.py --arch all
python3 scripts/inspect_models.py --arch all --json results/reports/param_counts.json
```

### Smoke training without corpus or tokenizer

```bash
python3 scripts/train.py --model model_g --preset smoke \
  --set training.max_steps=4 --set training.device=cpu
```

Every run creates a self-contained directory with `config.toml`,
`resolved_config.json`, `environment.json`, `model_metadata.json`,
`metrics.jsonl`, `summary.json`, checkpoints (`latest.pt`, `best.pt`, periodic
`step_*.pt`) and `reports/report.md`. Resume is automatic when the same
run directory (same `--name` / `--output-dir`) already contains `latest.pt`;
use `--no-resume` to start fresh.

### Pilot runs

```bash
# Fast synthetic pilot for one or more models (select ids, architecture keys or "all")
python3 scripts/pilot.py --models model_a,model_g,model_h --steps 5 --tag pilot

# Real-corpus pilot once a tokenized dataset exists (see below)
python3 scripts/train.py --config configs/experiments/pilot_model_a.toml \
  --set data.dataset_dir=/path/to/tokenized_data
```

### Real corpus and tokenizer

The real-corpus presets need tokenized data under `data/tokenized` (or
`JAMSHID_DATASET_DIR`, or `--set data.dataset_dir=...`): `manifest.json`,
`verification_report.json`, `train.u13`, `validation.u13` and optional
`test.u13`. Inspect integrity first with:

```bash
python3 scripts/prepare_data.py --dataset-dir /path/to/tokenized_data
```

**No tokenized corpus, tokenizer assets, trained checkpoints or historical
training curves are present in this repository**, so real-corpus quality
comparisons could not be run here. See [Limitations](#10-limitations-and-known-gaps).

### Evaluation

```bash
python3 scripts/evaluate.py --checkpoint results/experiments/.../best.pt \
  --split validation --output results/reports/eval.json
```

Generation also needs the optional tokenizer package and files (under
`tokenizer/models/Jamshid_v0.0.2_8k`, `JAMSHID_TOKENIZER_DIR`, or
`--tokenizer-dir`).

### Single-run performance benchmark

```bash
python3 scripts/benchmark.py --models all --config configs/benchmarks/quick_cpu.toml
# or explicit settings:
python3 scripts/benchmark.py --models model_g,model_h \
  --batch-sizes 1,2 --sequence-lengths 32 --warmup 1 --iterations 2 \
  --device cpu --precision fp32 --output-dir results/benchmarks
```

Reports include tokens/s for inference, forward+backward and optimizer step,
latency, parameter counts, CPU RSS and CUDA allocation when available, plus
SVG charts and chart CSV data.

### Multi-model training comparison (equal setup)

```bash
python3 scripts/benchmark_training.py --models all \
  --max-steps 5 --eval-every 5 --eval-batches 2 \
  --batch-size 4 --sequence-length 32 --seed 42 --device cpu --precision fp32 \
  --output-root results/experiments --run-tag training_compare_smoke \
  --set data.synthetic_vocab_size=256 --set data.synthetic_n_samples=256 \
  --set data.synthetic_seq_len=32 --set data.context_length=32 \
  --set model.vocab_size=256 --set model.context_length=32 \
  --set model.n_positions=32 --set training.val_interval=5
```

Aliases: `scripts/benchmark_suite.py` (performance benchmark) and
`scripts/run_experiments.py` (comparison wrapper).

### Tests

```bash
python3 -m pytest -q
```

## 7. Measured results in this repository

All numbers below were measured on this CPU-only machine and are stored with
their full configuration, environment snapshot, JSON, CSV, Markdown reports,
SVG charts and chart data.

- **Performance benchmark, all 9 models, CPU fp32, batch 2 × 32 tokens:**
  [`results/benchmarks/bench_20261222T161330Z/`](results/benchmarks/bench_20261222T161330Z/report.md)
  (charts in `charts/`). Example: Model G reaches the highest inference
  throughput (about 2600 tok/s) and Model H about 1800 tok/s; the recurrent
  models A/B/D/E are slower per token on CPU (e.g. E about 247 tok/s) because
  their exact scans are Python loops.
- **Synthetic training smoke comparison, all 9 models, 5 steps, batch 4 ×
  32 tokens, vocab 256:** [`results/experiments/training_compare_smoke/`](results/experiments/training_compare_smoke/comparison_report.md).
  All 9 models completed forward/backward/validation and checkpointing. This
  is a **plumbing smoke test**, not a quality comparison: 5 steps on random
  synthetic data cannot rank architectures, and model parameter counts differ
  from production because the synthetic vocabulary is 256.
- **Link budget fields:** GPU CUDA memory fields are `null` on CPU and are
  reported as `n/a (CPU)`; GPU paths exist but are unverified here.

See [Benchmarking](docs/benchmarks/benchmarking.md) and
[Experiments & results](docs/experiments/results.md) for methods,
interpretation and historical evidence.

## 8. Model highlights

- **Base** — GPT-2 baseline: 12 blocks, learned absolute positions, LayerNorm,
  GELU MLP. Keeps legacy parameter names for checkpoint loading.
- **A–F** — preserved, tested classical hybrids (Mamba, Gated DeltaNet, RetNet,
  short convolutions, sliding-window GQA, dual-path gating).
- **G — Gated Dual-Scale Convolution-Attention Hybrid** — designed from
  evidence (no corpus/metrics existed in the original repo): 8 parallel
  dual-scale causal conv layers (kernels 3 and 7, learned per-channel sigmoid
  mix) + 3 sliding-window GQA (128) + 1 global GQA. No Python time-step loops.
  See [Model G](docs/architectures/model_g.md).
- **H — LFM3 Text Backbone** — faithful LFM3 design scaled to 10,436,720
  parameters: 24 layers (13 gated short-conv k=7, 5 sliding-window attention
  w=256, 6 global attention), GQA 4/2 heads, head-wise sigmoid gate, QK
  RMSNorm, partial RoPE (factor 0.5, θ=1e6) on global layers, full RoPE
  (θ=1e4) on sliding layers, sandwich normalization, SwiGLU, tied embeddings.
  See [Model H](docs/architectures/model_h_lfm3.md).

```mermaid
flowchart LR
    subgraph H["Model H / LFM3: 24-layer schedule"]
        direction LR
        C1["conv"] --> C2["conv"] --> C3["conv"] --> S1["sliding"]
        S1 --> C4["conv"] --> C5["conv"] --> C6["conv"] --> S2["sliding"]
        S2 --> C7["conv"] --> C8["conv"] --> C9["conv"] --> S3["sliding"]
        S3 --> C10["conv"] --> C11["conv"] --> C12["conv"] --> S4["sliding"]
        S4 --> C13["conv"] --> G["global"] --> S5["sliding"] --> G2["global"] --> G3["global"]
    end
```

## 9. Adding a model

- **Variant of an existing architecture** (different depth, width, schedule,
  kernel size, window, FFN size, etc.): add or edit a TOML file under
  `configs/models/`; **no Python change is required**.
- **New architecture implementation**: add `src/architectures/<name>/model.py`
  and register one `ArchitectureSpec` in `src/core/registry/__init__.py`.
  Additional Python implementation is only required when the layer/operator
  semantics themselves are new; all configuration, factory budget checking,
  training, pilot, evaluation, checkpointing and benchmarking automatically
  apply to anything registered.

See the [Laboratory guide](docs/guides/laboratory_guide.md) for the full
lifecycle and a worked example.

## 10. Limitations and known gaps

- **No real corpus, tokenizer files, checkpoints or historical training
  curves** exist in the repository. Real-corpus training/pilot quality
  comparisons are therefore **not measured**; only synthetic smoke training
  and CPU performance/system checks are measured.
- **No GPU/CUDA** was available. CUDA memory accounting, autocast/bf16 and GPU
  throughput are implemented but were not measured; only CPU fp32 benchmark
  numbers are reported here.
- **Model G** is a hypothesis derived from architectural/evidence analysis, not
  a proven improvement; its quality must be tested on the real corpus.
- **Model H** is a faithful LFM3 *architecture scaled to 12M*, not the 1.7B
  checkpoint.
- Benchmark measurements are a single CPU process with two measurement
  iterations (after one warmup), so fine-grained throughput differences are
  noisy; use `--repetitions`/`--iterations` for publication-quality numbers.
- The legacy corpus/tokenizer production pipeline is archived under
  `archive/`; it is not part of the active package.

## 11. Documentation

- [Documentation index](docs/README.md) (English + Persian)
- [Architecture docs](docs/architectures/model_h_lfm3.md)
- [Laboratory guide](docs/guides/laboratory_guide.md)
- [Benchmarking guide](docs/benchmarks/benchmarking.md)
- [Experiments & results](docs/experiments/results.md)
- [Audit report](docs/reports/audit_report.md)
- [Final engineering report](docs/reports/final_report.md)
- Persian: [README.fa.md](README.fa.md), [راهنمای آزمایشگاه](docs/fa/laboratory_guide_fa.md),
  [معماری‌ها](docs/fa/architectures_fa.md), [آموزش و ارزیابی](docs/fa/training_fa.md),
  [بنچمارک](docs/fa/benchmarking_fa.md).

## 12. License

See [LICENSE](LICENSE).
