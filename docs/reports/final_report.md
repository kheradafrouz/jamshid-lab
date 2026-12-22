# Final Engineering Report — Jamshid Lab

Date: 2026-12-22 · Branch: `freebuff/98e9e92df598b22a6f0cd7a0` ·
Baseline before cleanup: `cbec4e0` ("mess project!")

This report distinguishes **completed and verified work** from **unmeasured or
incomplete work**. The laboratory is a reliable research prototype, **not** a
production-ready training system: no real corpus/tokenizer/checkpoints are
present and no GPU measurements were possible here.

---

## 1. What was wrong with the original project

Observed in the baseline commit and documented in
[`docs/reports/audit_report.md`](audit_report.md):

- **Two mixed projects in one tree**: the LM laboratory (`src/jamshid_lab/`,
  model code, training/eval scripts) and a separate corpus/tokenizer
  production pipeline (`dataset_builder/v0.1/`, `tokenizer/v0.1/`,
  `training/v0.1/` with hard-coded Windows paths).
- **Hard-coded architecture logic** and scattered scripts; adding a model
  variant meant editing Python rather than configuration.
- **Duplicated test trees** (`tests/test_*.py` and nested
  `tests/{unit,integration,...}/` copies).
- **Archived/frozen/legacy code mixed with active code** (`architecture/`,
  `legacy/`, `_dev_debug_*.py`, `_dev_smoke.py`).
- **No single source of truth for the 12M parameter budget**; parameter
  counts existed only in scattered reports.
- **Reports path vs results path inconsistency** (`reports/` mixed with
  `results/`), and no unified benchmarking or multi-model comparison pipeline.
- **No corpus, tokenizer assets, checkpoints, or training curves** were in
  the repository, although some documents implied otherwise.
- Python-level exact recurrence loops in A/B/D/E were slow on CPU and were not
  documented as a performance limitation.

## 2. What was reorganized

- All active code moved under **top-level packages in `src/`**: `core`,
  `architectures`, `data`, `tokenization`, `training`, `evaluation`,
  `checkpointing`, `benchmarking`, `utilities`. Imports are absolute
  (`from core.config...`), with no `jamshid_lab` compatibility shim.
- **Configuration-driven models**: `configs/models/{base,model_a..model_h}.toml`
  each carry `architecture`, `[model]` fields and `max_parameters = 12000000`.
- **Architecture registry + factory**: `src/core/registry` maps architecture
  keys/aliases to `ArchitectureSpec`; `src/core/model_factory` creates models,
  validates the budget, and reports counts/breakdowns.
- **Shared runner/engine**: `src/training/runner.py`, `engine.py`, `compare.py`
  power `scripts/train.py`, `scripts/pilot.py`, `scripts/benchmark_training.py`
  and `scripts/run_experiments.py`.
- **Shared benchmarking package**: `src/benchmarking/{performance,suite,charts}.py`
  with JSON/CSV/Markdown/SVG outputs.
- **Scripts cleaned into CLIs**: `train.py`, `pilot.py`, `evaluate.py`,
  `benchmark.py`, `benchmark_training.py`, `benchmark_suite.py`,
  `run_experiments.py`, `inspect_models.py`, `generate_charts.py`,
  `prepare_data.py`.
- **Duplicate tests removed**; new tests added for registry/config, G, H/LFM3,
  training pipeline and benchmarking.

```mermaid
flowchart LR
    TOML["configs/models + experiments"] --> CORE["core: config, registry, factory, experiment"]
    CORE --> ARCHS["architectures: baseline, A-F, G, H"]
    CORE --> TRAIN["training: engine, runner, compare"]
    ARCHS --> TRAIN
    TRAIN --> OUT["results: JSON, CSV, MD, checkpoints"]
    ARCHS --> BENCH["benchmarking: perf, suite, charts"]
    BENCH --> OUT
```

## 3. What was removed, archived, or preserved

- **Archived** under `archive/` with history preserved via `git mv`:
  the corpus/tokenizer project B (`dataset_builder/`, `tokenizer/`, legacy
  Windows pilot/training scripts), legacy GPT-2/frozen source, old packaging
  stub, debug scripts (`_dev_*.py`), failed/experimental archives, and a
  legacy scripts inventory. See [`archive/README.md`](../../archive/README.md).
- **Removed**: duplicated older test trees that duplicated the active suite;
  stale `reports/` directory layout (legacy files moved under `results/reports/`).
- **Preserved**: all Base and A–F implementations (ported into the new layout
  with identical baseline parameter names/checkpoint compatibility),
  legacy parameter counts (`results/reports/param_counts_legacy.json`), the
  Persian audit (`results/reports/AUDIT_REPORT_FA.md`), the F design document
  (now [`docs/architectures/model_f.md`](../architectures/model_f.md)), and
  training presets (`configs/training/{smoke,pilot}.toml`).

## 4. Final project structure

```mermaid
flowchart TD
    ROOT["Jamshid Lab"] --> CFG["configs/{models,experiments,benchmarks,training}"]
    ROOT --> SRC["src/"]
    ROOT --> SCR["scripts/"]
    ROOT --> TST["tests/"]
    ROOT --> DOCS["docs/ (English + Persian + reports)"]
    ROOT --> RES["results/{benchmarks,experiments,reports}"]
    ROOT --> ARC["archive/ (separate data project, legacy)"]
    SRC --> C["core/"]
    SRC --> A["architectures/"]
    SRC --> D["data/ + tokenization/"]
    SRC --> T["training/"]
    SRC --> E["evaluation/ + checkpointing/"]
    SRC --> B["benchmarking/"]
    SRC --> U["utilities/"]
```

Top-level packages: `src/core`, `src/architectures` (`gpt2`, `architecture_a..g`,
`lfm3_h`, `common`), `src/data`, `src/tokenization`, `src/training`,
`src/evaluation`, `src/checkpointing`, `src/benchmarking`, `src/utilities`.
Configs: `configs/models/` (9 model TOMLs), `configs/experiments/`
(`pilot_model_a.toml`, `smoke_model_g.toml`), `configs/benchmarks/`
(`default.toml`, `quick_cpu.toml`), `configs/training/` (`smoke.toml`,
`pilot.toml`).

## 5. How configuration and the architecture registry work

- **Model TOML** (`configs/models/*.toml`): `id`, `architecture`, optional
  `description`, and `[model]` with `max_parameters = 12000000`.
  `available_model_ids()` lists file ids; `load_model_config_by_id(id)` loads
  and validates them.
- **Experiment TOML** (`configs/experiments/*.toml`): optional top-level
  `experiment_name`, `architecture`, `notes` plus `[model]`, `[data]`,
  `[training]`, `[checkpointing]`, `[eval]`, `[benchmarking]`.
- **Presets + overrides**: `scripts/train.py --model <id> --preset smoke`
  merges a model TOML with `configs/training/smoke.toml`; `--set
  section.field=value` repeats; unknown fields raise config errors.
- **Registry** (`src/core/registry/__init__.py`): each architecture registers
  one `ArchitectureSpec(key, letter, title, composition, references,
  model_class, config_file)`. Aliases map `gpt2`/`base` → `baseline` and
  `model_a`..`model_h` → architecture keys. `resolve_architecture_name`,
  `get_architecture_info`, `available_architectures` are the public API.
- **Factory** (`src/core/model_factory/factory.py`): `create_model(config)`
  resolves the class through the registry, builds it, and raises
  `ParameterBudgetError` if `count_parameters(model) > max_parameters`.
  Helpers: `count_parameters`, `count_trainable_parameters`,
  `validate_parameter_budget`, `model_metadata`, `parameter_breakdown`.

```mermaid
sequenceDiagram
    participant U as User/CLI
    participant C as core.config
    participant R as core.registry
    participant F as core.model_factory
    U->>C: --model model_h --preset smoke --set ...
    C->>C: load TOML, merge preset, apply overrides, validate
    C->>R: resolve architecture "lfm3"
    R-->>C: ArchitectureSpec + model class
    C->>F: create_model(config)
    F->>F: build model, count parameters (<= 12M)
    F-->>U: model + metadata
```

## 6. How new architectures are added

- **New variant of an existing architecture (TOML only):** copy a
  `configs/models/*.toml`, change `id` and `[model]` fields (depth, width,
  layer schedule/lists, kernels, windows, FFN, seed-related fields). No Python
  change; factory/registry/training/pilot/eval/benchmark/compare pick it up.
- **New architecture (Python + registry):** implement
  `src/architectures/<name>/model.py` with a forward returning `{"logits": ...}`
  (and incremental decoding where applicable), register one `ArchitectureSpec`
  in `_load_builtin_architectures()`, add a model TOML with the 12M budget,
  add tests, and run `pytest`.

## 7. When additional Python implementation is required

Only when the **layer/operator semantics themselves are new** (a new mixer,
attention rule, recurrence, normalization or gating scheme). Anything expressible
by existing layer types/parameters (schedules, sizes, kernels, windows,
layer counts, tying, RoPE settings) needs TOML only. Shared blocks live in
`src/architectures/common/` and should be reused.

## 8. Status of Base and A–F

**Status: preserved, ported, tested and integrated** into the shared registry,
factory, training and benchmark infrastructure. Their architectural
definitions were not modified to claim improvements; they are functional and
covered by tests (forward shapes, causality, parameter budget, incremental
checks where applicable).

| Model | Architecture id | Composition | Parameters | Config |
|---|---|---|---:|---|
| Base | `baseline` | 12 GPT-2 blocks | 11,705,856 | `configs/models/base.toml` |
| A | `mamba_gqa` | 8 Mamba + 4 GQA | 11,698,432 | `configs/models/model_a.toml` |
| B | `deltanet_gqa_mamba` | 6 Gated DeltaNet + 4 GQA + 2 Mamba | 11,690,800 | `configs/models/model_b.toml` |
| C | `conv_mamba_gqa` | 4 short-conv + 4 Mamba + 4 GQA | 11,759,872 | `configs/models/model_c.toml` |
| D | `retnet_mamba` | 6 RetNet + 6 Mamba | 11,708,160 | `configs/models/model_d.toml` |
| E | `pure_mamba` | 12 Mamba, no attention | 11,675,904 | `configs/models/model_e.toml` |
| F | `dpgm_hybrid` | 6 dual-path + 3 sliding GQA + 3 Mamba | 11,696,640 | `configs/models/model_f.toml` |

**Not done for A–F:** no real-corpus quality comparison (no corpus), and no
rewrite of their exact Python recurrences into fused/parallel kernels.

## 9. Model G — research hypothesis and implementation

**Design basis (available evidence only):** legacy parameter counts, the
Persian audit, code review showing exact Python scans in A/B/D/E, the absence
of an explicit local mechanism in E, the local-conv precedent in C/F, and the
archived flash-attention micro-benchmark JSON. **No corpus, checkpoints or
training curves existed**, so G is explicitly a falsifiable hypothesis, not a
claimed improvement.

**Hypothesis:** replacing recurrent token mixing with parallel dual-scale
gated causal convolutions plus a minority of attention layers should remove
the Python-loop bottleneck while retaining local pattern extraction and
limited global interaction.

**Implementation:** `src/architectures/architecture_g/model.py`,
`configs/models/model_g.toml`, 12 layers with schedule 8 × `conv`,
3 × `sliding_attention` (window 128), 1 × `full_attention`:
- gated causal depthwise conv with two parallel kernels (3 and 7), per-channel
  sigmoid mixing, SiLU input gate and output projection;
- GQA 8 query / 4 KV heads, RoPE, RMSNorm, SwiGLU (`ffn_hidden = 512`);
- `d_model = 256`, vocab 8192, context 512, tied embeddings, dropout 0.1.
- **Total parameters: 9,201,920** (below 12M; 21.39% fewer than Base).
- Per-channel incremental decoding and full-forward agreement tested.

**What is measured:** CPU throughput (see §16) and pipeline smoke training.
**What is not measured:** language-modeling quality on the real corpus.

## 10. Model H — architecture and 12M parameter budget

**Implementation:** `src/architectures/lfm3_h/model.py`,
`configs/models/model_h.toml`, `docs/architectures/model_h_lfm3.md`.

Faithful parameter-constrained LFM3 text backbone:
- 24 layers with the exact schedule **13 gated short-conv (kernel 7, no bias)
  + 5 sliding-window attention (window 256) + 6 global attention**.
- GQA with 4 query / 2 KV heads, `head_dim = 40`, `d_model = 160`.
- Head-wise sigmoid gate, QK RMSNorm, sandwich normalization, SwiGLU
  (`ffn_hidden = 600`), RMSNorm epsilon 1e-5, tied embeddings, dropout 0.0.
- Partial RoPE on global layers (factor 0.5, θ = 1e6); full RoPE on sliding
  layers (θ = 1e4).
- Vocab 8192, context 512.
- **Total and trainable parameters: 10,436,720** (budget 12,000,000;
  **not** a reproduction of the 1.7B LFM3 checkpoint — it is the same
  architecture scaled to the strict budget).
- Incremental decoding (`forward_incremental`) matches full forward
  (max diff ≈ 2.7e-6 in tests).

## 11. Exact parameter counts (production configs)

From `python3 scripts/inspect_models.py --arch all --json results/reports/param_counts.json`:

| Model | Total = trainable parameters | Budget status |
|---|---:|---|
| base | 11,705,856 | ≤ 12,000,000 |
| model_a | 11,698,432 | ≤ 12,000,000 |
| model_b | 11,690,800 | ≤ 12,000,000 |
| model_c | 11,759,872 | ≤ 12,000,000 |
| model_d | 11,708,160 | ≤ 12,000,000 |
| model_e | 11,675,904 | ≤ 12,000,000 |
| model_f | 11,696,640 | ≤ 12,000,000 |
| model_g | 9,201,920 | ≤ 12,000,000 |
| model_h | 10,436,720 | ≤ 12,000,000 |

All counts use tied embeddings counted once; all nine are validated by the
factory budget check and architecture tests.

## 12. Training pipeline capabilities

Completed and verified (`scripts/train.py`, `src/training/{engine,runner}.py`):
- TOML experiment or model TOML + preset (`smoke`, `pilot`) + CLI overrides;
- synthetic data or real `.u13` split files with manifest;
- AdamW, cosine/warmup LR schedule, gradient clipping and accumulation,
  gradient checkpointing where supported;
- precision/device selection (`auto`, `fp32`, `bf16`, `fp16`; CUDA optional);
- periodic validation loss/perplexity, `save_best`, best/latest/periodic
  checkpoints, automatic resume from `latest.pt` restoring model/optimizer/
  scheduler/step/`tokens_seen`/RNG, `--no-resume`;
- stop by `max_steps` or `max_tokens`, `tokens_seen` tracking;
- artifacts per run: `config.toml`, `resolved_config.json`, `environment.json`
  (including git commit), `model_metadata.json`, `metrics.jsonl`,
  `summary.json`, `reports/report.md`.
- Evaluation (`scripts/evaluate.py`): rebuilds from checkpoint config,
  validation/test loss & perplexity, optional generation with the optional
  Hekmat tokenizer; default output `results/reports/`.

Verified by unit tests (`tests/training/test_training_pipeline.py`) including
fresh run artifacts, resume continuation/token restoration, `max_tokens` stop,
and real CLI smoke runs. Real-corpus training itself requires the missing
dataset/tokenizer and is **not** verified here.

## 13. Pilot pipeline capabilities

`scripts/pilot.py` (library `training.compare.run_training_comparison`):
- selects `all`, comma-separated model ids, architecture keys or aliases;
- synthetic by default (`--synthetic`, vocab 256, batch 4, seq 32), or
  `--no-synthetic` with `--dataset-dir`/`--train-data`/`--validation-data`;
- identical steps/eval interval/batch/seed/device/precision across models;
- uses the same factory, data pipeline, Trainer and checkpoint writer as full
  training;
- outputs per-model run directories plus `comparison_results.json/csv`,
  `comparison_report.md`, charts and chart data;
- works with `--set` overrides and records failures per model without hiding
  them (`completed`/`failed` counts).

Verified: CLI run for `model_a,model_g,model_h`; full all-9 comparison (9
completed, 0 failed) stored in `results/experiments/training_compare_smoke/`.

## 14. Benchmarking capabilities

`src/benchmarking/` and `scripts/benchmark.py`:
- selects model ids/architecture keys/aliases/`all`;
- measures inference (inference_mode), forward+backward and optimizer step,
  with warmup, measurement iterations, repetitions, median/mean/std/latency/
  tokens-per-second, model initialization time;
- records model config, parameter count/metadata, precision/device and full
  environment snapshot; CPU RSS; CUDA peak allocated/reserved + synchronization
  when CUDA is available;
- writes `results.json`, `results.csv`, `report.md`, SVG charts and chart CSV
  data (dependency-free, no matplotlib);
- TOML benchmark configs (`configs/benchmarks/default.toml`, `quick_cpu.toml`)
  with CLI override; skips shapes longer than context with an explicit reason.
- All-9 CPU benchmark executed and stored with its artifacts.

## 15. Test results

Command: `python3 -m pytest -q` (Python 3.12.3, PyTorch 2.16.0+cpu, pytest 9.2.0).

Final measured status: **248 passed, 4 skipped**.
Skipped: 3 CUDA numerical/autocast tests (`CUDA not available`) and 1 legacy
checkpoint compatibility test (`legacy architecture package not present`).

Coverage includes: config/registry/factory and budget validation
(`tests/unit/test_registry_and_config.py`), architecture interface/causality/
parameter tests for all nine models (`tests/test_architecture.py`,
`tests/conftest.py`), Model G tests, Model H/LFM3 tests (incremental decoding
agreement, bf16 CPU autocast, schedule/parameter budget), numerical stability
tests, data/config tests, training pipeline/resume/max-tokens tests
(`tests/training/test_training_pipeline.py`), and benchmarking measurement/
selection/artifact/chart tests (`tests/benchmarking/test_benchmarking.py`).

Not verified by tests here: GPU/CUDA kernels and memory, real-corpus data
loading (no `.u13` files present), tokenizer-based generation.

## 16. Performance optimizations and measured impact

**Honest scope:** the existing architectures A–F were not rewritten for speed;
no before/after optimization claim is made for them. What was done:

1. **New parallel architectures (G, H)** avoid Python time-step scans for
   token mixing; H is a faithful LFM3 design. Their measured CPU throughput
   (batch 2 × 32, fp32, tokens/s) from
   `results/benchmarks/bench_20261222T161330Z/results.csv`:

   | Model | Inference | Forward+backward | Optimizer step |
   |---|---:|---:|---:|
   | base | 2,466 | 319 | 262 |
   | model_a | 353 | 69 | 64 |
   | model_b | 737 | 113 | 107 |
   | model_c | 1,278 | 136 | 96 |
   | model_d | 1,330 | 157 | 149 |
   | model_e | 247 | 29 | 36 |
   | model_f | 1,194 | 208 | 179 |
   | model_g | 2,600 | 767 | 523 |
   | model_h | 1,801 | 310 | 326 |

   Measured impact: at this CPU shape, G and H reach about 11× and 26× the
   forward+backward throughput of loop-based E (10.7× and 26.4×), and G is
   about 2.4× faster than Base in forward+backward. In inference, G and H
   reach about 10.5× and 7.3× the throughput of E. These are **system throughput** comparisons,
   not quality claims.

2. **Caching fix:** RoPE/mask caches are now built outside `torch.inference_mode`
   so a model benchmarked with inference can immediately run autograd training
   measurements (previously raised `RuntimeError: Inference tensors cannot be
   saved for backward`). This removed a correctness blocker, not a timed speedup.

3. **Dependency-free SVG chart generation** avoids adding matplotlib as a
   dependency; chart data is written alongside SVG.

4. **Historical evidence preserved:** archived RTX 3050 flash-attention
   micro-benchmark (`~1.085×` speedup) is kept as reference only; it was not
   re-run here (no GPU).

Limits of the measurement: single CPU process, 2 iterations after 1 warmup,
1 repetition, single shape family; some optimizer-step values slightly exceed
forward+backward values due to CPU noise. No CUDA timing was possible.

## 17. Documentation created

- Rewritten English [README](../../README.md) with catalog, budget policy,
  Mermaid architecture/lifecycle/schedule diagrams, quick start, measured
  results, limitations, doc links.
- Persian [README.fa.md](../../README.fa.md) and Persian docs:
  `docs/fa/laboratory_guide_fa.md`, `docs/fa/architectures_fa.md`,
  `docs/fa/training_fa.md`, `docs/fa/benchmarking_fa.md`.
- Per-model docs: `docs/architectures/{base,model_a,model_b,model_c,model_d,model_e,model_f,model_g,model_h_lfm3}.md`.
- Guides: `docs/guides/laboratory_guide.md`, `docs/benchmarks/benchmarking.md`,
  `docs/experiments/results.md`, `docs/README.md` index.
- Reports: `docs/reports/audit_report.md`, this `docs/reports/final_report.md`.
- Machine-readable parameter table `results/reports/param_counts.json`;
  benchmark and experiment reports/charts/CSV under `results/`.

## 18. Known limitations

- **No real corpus, tokenizer files, checkpoints or historical training
  curves** are present. Real-corpus quality comparisons for Base/A–F/G/H are
  therefore **not measured**; only synthetic smoke training is.
- **No GPU/CUDA** in this environment: CUDA memory, bf16/fp16 GPU autocast and
  GPU throughput paths are implemented but unverified.
- **G** is an untested quality hypothesis derived from architectural/evidence
  analysis.
- **H** is the LFM3 architecture scaled to 10.4M parameters, not the 1.7B
  checkpoint.
- CPU benchmark numbers have a short measurement window and cannot rank
  architectures for training quality.
- Legacy corpus/tokenizer pipeline is archived, not integrated.
- Persian documentation covers the main project/architecture/guide/benchmark
  topics; per-model deep-dive docs and reports are English-first.
- The laboratory is **not production-ready**; it is a clean research prototype.

## 19. Remaining technical debt

- Replace exact Python recurrence loops in Mamba/DeltaNet/RetNet with
  fused/parallel kernels (CUDA/Triton) and profile them; A–F remain slow on CPU.
- Run real-corpus multi-seed training with the same token/step budget to test
  the G hypothesis and compare all 9 models; generate checkpoints and curves.
- Verify CUDA paths, memory accounting, bf16/fp16 autocast and gradient
  checkpointing on real GPUs.
- Integrate or document how to restore tokenizer/tokenizer assets for
  generation evaluation (`hekmat-tokenizer` optional dependency).
- Add CI configuration and longer benchmark repetitions for publication-quality
  numbers.
- Further cleanup/retirement decisions for archived legacy material once data
  pipeline ownership is settled.
- Optional: complete Persian translations of per-model deep-dive docs.

## 20. Git commits and author verification

All commits on `freebuff/98e9e92df598b22a6f0cd7a0` were authored with the
requested local identity `sobhanmohammadi-dev <sobhanmohammadi.dev@gmail.com>`
(verified with `git log --format='%h %an <%ae> %s'` and
`git config user.name/user.email`).

| Commit | Message |
|---|---|
| `b6db39b` | chore: archive separate data project and add repository audit |
| `71e08bd` | refactor: reorganize package into modular src layout |
| `90fa871` | feat: add TOML-driven model configs, architecture registry and budget check |
| `a7a2769` | feat: implement Model G (gated dual-scale convolution-attention hybrid) |
| `a5699c4` | feat: implement Model H (parameter-constrained LFM3 text backbone) |
| `659a1b4` | feat: add benchmarking package with real performance measurement and charts |
| `78f8a56` | feat: add config-driven training, pilot and experiment benchmark pipelines |
| `750645b` | fix: build RoPE and mask caches outside torch.inference_mode |
| `a8957e1` | chore: record measured CPU benchmarks and synthetic training comparison |
| `600b78a` | docs: rewrite README, add English and Persian documentation and final report |

All listed commits were verified with
`git log --format='%h %an <%ae> %s'` to carry the same author identity. The
branch including all commits is pushed to the remote (see the final push
operation requested by the user).
