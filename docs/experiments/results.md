# Experiments and Results

This page separates **historical evidence present before cleanup**,
**new measurements produced by the new pipeline**, and **what could not be
measured here**.

## 1. Historical evidence (pre-cleanup, preserved)

The original repository contained no corpus, tokenizer assets, checkpoints,
training logs or training curves. The only quantitative evidence available was:

| Evidence | Source (preserved) | Used for |
|---|---|---|
| Parameter counts of Base and A–F (11.67–11.76M) | `results/reports/param_counts_legacy.json` | Confirming all earlier models were near the 12M ceiling; motivating a smaller-budget test for G |
| Persian audit report | `results/reports/AUDIT_REPORT_FA.md` | Identifying disorganization and Python recurrence bottlenecks |
| Flash-attention micro-benchmark JSON (RTX 3050, PyTorch 2.15+cu134) | `archive/.../flash_attention_benchmark.json` | Showing SDPA flash attention was ~1.085× faster than the automatic backend for one attention shape |
| Model code review | `src/architectures/`, `archive/` | Observing that Mamba, DeltaNet and RetNet scans are exact Python loops with no fused GPU kernels in this repo |

No quality ranking of Base or A–F can be inferred from these artifacts.
Historical GPU data was not re-run (no GPU here) and is kept as archived
reference, not as a new measurement.

## 2. New measured results (this workspace, CPU-only)

Environment: Python 3.12.3, PyTorch 2.16.0+cpu, NumPy 2.5.5, CPU-only Linux
container. Full snapshots are inside each result JSON
(`environment`, `hardware`).

### 2.1 Performance benchmark — all nine models

Command:

```bash
python3 scripts/benchmark.py --models all \
  --batch-sizes 1,2 --sequence-lengths 32 --warmup 1 --iterations 2 \
  --repetitions 1 --device cpu --precision fp32 --output-dir results/benchmarks
```

Result directory:
[`results/benchmarks/bench_20261222T161330Z/`](../../results/benchmarks/bench_20261222T161330Z/report.md)
— `results.json`, `results.csv`, `report.md`, `charts/*.svg`,
`chart_data/*.csv`.

Selected rows (batch 2 × 32 tokens, CPU fp32, tokens/s):

| Model | Params | Inference | Forward+backward | Optimizer step |
|---|---:|---:|---:|---:|
| base | 11,705,856 | 2,466 | 319 | 262 |
| model_a | 11,698,432 | 353 | 69 | 64 |
| model_b | 11,690,800 | 737 | 113 | 107 |
| model_c | 11,759,872 | 1,278 | 136 | 96 |
| model_d | 11,708,160 | 1,330 | 157 | 149 |
| model_e | 11,675,904 | 247 | 29 | 36 |
| model_f | 11,696,640 | 1,194 | 208 | 179 |
| model_g | 9,201,920 | 2,600 | 767 | 523 |
| model_h | 10,436,720 | 1,801 | 310 | 326 |

Observations (measured, single process, 2 iterations after 1 warmup):

- The parallel-convolution hybrid G has the highest throughput at this shape;
  H (LFM3) is also strong despite 24 layers and 6 global attention layers.
- The Python-loop recurrent models A, B, D, E are much slower per token on
  CPU. E (pure Mamba) is slowest, consistent with the 12 sequential scans per
  forward.
- Some optimizer-step values exceed forward+backward values slightly (e.g.
  E and H): with only 2 measurement iterations, CPU scheduling noise is
  significant. Treat fine differences as indicative; rerun with
  `--iterations 5 --repetitions 3` for tighter estimates.
- CUDA memory fields are empty/`null` on CPU and displayed as `n/a (CPU)`.

Charts (dependency-free SVG, with CSV data in `chart_data/`):

- `charts/parameter_count.svg`
- `charts/inference_tokens_per_second.svg`
- `charts/train_tokens_per_second.svg`
- `charts/optimizer_step_tokens_per_second.svg`

### 2.2 Synthetic training smoke comparison — all nine models

Command:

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

Result directory:
[`results/experiments/training_compare_smoke/`](../../results/experiments/training_compare_smoke/comparison_report.md)
— `comparison_results.json`, `comparison_results.csv`,
`comparison_report.md`, `charts/{training_loss,validation_loss,validation_perplexity}.svg`,
`chart_data/*.csv`, and one self-contained run directory per model.

What this experiment verifies:

- All 9 architectures run the same trainer, optimizer, validation loop and
  checkpoint writer without error (9 completed, 0 failed).
- Training loss decreases and validation loss is recorded over steps.
- Per-model runs store config, environment, model metadata and metrics.

What it **does not** establish:

- It is not a quality comparison. It uses random synthetic data (vocab 256),
  only 5 optimizer steps, batch 4 × 32 tokens and parameter counts reduced by
  the smaller vocabulary (e.g. Base 9.55M, G 7.17M, H 9.17M instead of the
  production 8192-vocab counts). Architecture quality must be tested on the
  real tokenized corpus with equal tokens/steps and multiple seeds.

## 3. What could not be measured

- Real-corpus training loss/perplexity comparisons and quality claims for
  Base, A–F, G, H: **no dataset or tokenizer assets are present** in the
  repository.
- GPU throughput, CUDA peak memory, bf16/fp16 autocast performance: **no
  CUDA device available**.
- Historical training curves: none existed in the original repository.

## 4. How results influenced Model G and H

- **G evidence chain:** A/B/D/E rely on exact Python recurrent scans that are
  slow on CPU (measured: E ≈ 29 tok/s fwd+bwd at batch 2 × 32 vs G ≈ 767
  tok/s); E also lacks an explicit local mechanism; C/F show the value of
  short convolutions but F pays both Mamba and conv costs. G replaces all
  recurrence with parallel dual-scale causal convolutions plus four GQA
  layers. This is a falsifiable hypothesis, not a quality claim; see
  [Model G](../architectures/model_g.md).
- **H:** a faithful parameter-constrained LFM3 schedule (13 conv / 5 sliding /
  6 global) at 10,436,720 parameters; its measured CPU throughput (1,801 tok/s
  inference at batch 2 × 32) shows the tri-hybrid is practical at this scale.
