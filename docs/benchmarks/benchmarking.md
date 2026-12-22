# Benchmarking Guide

The benchmarking package (`src/benchmarking/`) measures real performance and
writes reproducible artifacts: JSON, CSV, Markdown, SVG charts and chart CSV
data. It supports every registered model id, architecture key and the `all`
selection.

## 1. What is measured

For each selected model and each `(batch_size, sequence_length)` pair:

| Mode | Description |
|---|---|
| `inference` | Forward pass in `inference_mode` with `torch.no_grad()` |
| `forward_backward` | Forward + next-token loss + backward under autograd |
| `optimizer_step` | Forward + backward + `optimizer.step()` with an SGD optimizer |

Each mode is timed after warmup iterations, repeated `repetitions` times, and
reported as runs, median, mean, std and tokens/second. Before timing, model
construction time is measured (`initialization_seconds`). If CUDA is used,
`torch.cuda.synchronize()` is called around timing and peak allocated/reserved
memory is reported. On CPU, CPU max RSS is recorded and CUDA memory fields are
`null`.

Every result also stores the resolved `model_config`, model metadata
(parameter count, architecture, composition), precision, device and an
environment snapshot (Python, PyTorch, NumPy, OS, CPU, GPU list, git commit).

## 2. CLI

```bash
# Default: all models, quick CPU config
python3 scripts/benchmark.py --models all --config configs/benchmarks/quick_cpu.toml

# Custom shape, repeatable:
python3 scripts/benchmark.py --models model_g,model_h \
  --batch-sizes 1,2 --sequence-lengths 32,64 \
  --warmup 2 --iterations 5 --repetitions 3 \
  --device cpu --precision fp32 --output-dir results/benchmarks
```

`--models` accepts `all`, comma-separated model ids (`model_a`), architecture
ids (`mamba_gqa`), aliases (`gpt2`, `lfm3`) or a single value. The config file
`configs/benchmarks/default.toml` holds general defaults; `quick_cpu.toml` is a
small CPU-friendly setup. CLI flags override config values.

## 3. Outputs

Each invocation creates a timestamped directory under the output root, e.g.
`results/benchmarks/bench_20261222T161330Z/`:

- `results.json` — full structured results (config, environment, per-mode stats)
- `results.csv` — one row per model × batch × sequence
- `report.md` — human-readable table (CUDA memory shows `n/a (CPU)` on CPU)
- `charts/*.svg` — dependency-free SVG charts (no matplotlib required):
  parameter count, inference tok/s, train (fwd+bwd) tok/s, optimizer tok/s
- `chart_data/*.csv` — exact data plotted in each chart

Chart generation can also be invoked directly:

```bash
python3 scripts/generate_charts.py --results results/benchmarks/<run>/results.json
```

## 4. Results in this repository

The measured all-model CPU run is documented in
[Experiments & results](../experiments/results.md) and stored at
[`results/benchmarks/bench_20261222T161330Z/`](../../results/benchmarks/bench_20261222T161330Z/report.md).

- Hardware: CPU-only container (no CUDA).
- Shape: batch sizes 1 and 2, sequence length 32, fp32, warmup 1, iterations 2,
  repetitions 1.
- Limits: short measurement window; single run; not a replacement for
  multi-GPU, multi-shape benchmarking. CUDA memory accounting and bf16 were
  not exercised on this machine.

## 5. Multi-model training comparison

For equal-setup training runs across models, use
`scripts/benchmark_training.py` (library: `src/training/compare.py`):

```bash
python3 scripts/benchmark_training.py --models all \
  --max-steps 100 --eval-every 25 --eval-batches 8 \
  --batch-size 8 --sequence-length 128 --seed 42 \
  --output-root results/experiments --run-tag pilot_v1 \
  --set data.dataset_dir=/path/to/tokenized_data
```

It runs every model sequentially with the same data, steps, batch size, seed
and optimizer settings, then writes `comparison_results.json/csv`,
`comparison_report.md`, charts (`training_loss`, `validation_loss`,
`validation_perplexity`) and chart data. With `--preset smoke` it uses
synthetic data; with `--preset pilot` it expects the real tokenized corpus.

Aliases: `scripts/benchmark_suite.py` calls the performance benchmark;
`scripts/run_experiments.py` calls the training comparison.
