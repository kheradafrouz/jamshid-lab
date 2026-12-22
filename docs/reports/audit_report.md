# Repository Audit — Jamshid Lab

Date: 2026-12-22
Baseline commit before cleanup: `cbec4e0` ("mess project!")

## 1. Original repository structure (observed)

```
.
├── README.md, pyproject.toml, requirements.txt, LICENSE, .gitignore
├── configs/{architectures,training}/*.toml
├── src/jamshid_lab/{config,data,evaluation,models,modules,tokenization,training,utils}/
├── scripts/{train,inspect_models,benchmark,evaluate,prepare_data,training_benchmark}.py
├── docs/ARCHITECTURE_F_DESIGN.md
├── reports/{AUDIT_REPORT_FA.md,param_counts.json,legacy_scripts_inventory.md}
├── tests/ (two parallel copies of the suite: tests/test_*.py and tests/{unit,integration,architecture,numerical,causality}/)
├── architecture/{jamshid_12m_v0_0_1, fails/jamshid_43m_v0_0_1.zip}
├── dataset_builder/v0.1/ (Parquet audit, corpus preparation, tokenizer, u13 packing)
├── tokenizer/v0.1/ (Hekmat tokenizer training, dataset download, C++ parquet counter)
├── training/v0.1/scripts/ (legacy 1000-step GPT-2 pilot and flash-attention micro-benchmarks)
├── legacy/jamshid-gpt2/pyproject.toml
└── _dev_debug_a.py, _dev_debug_delta.py, _dev_smoke.py
```

Git history: 15 commits. The last historical commit (`cbec4e0`) contained the
optimized package plus all the material above. The legacy GPT-2 baseline was
already ported into `src/jamshid_lab/models/baseline.py` with identical
parameter names so old checkpoints load. No corpus, tokenizer assets, trained
checkpoints or experiment metrics were present in the repository.

## 2. The two mixed projects and their boundaries

| Project | Files | Role |
|---|---|---|
| **A. Language-model research laboratory** (active) | `src/jamshid_lab/`, `configs/`, `scripts/`, `tests/`, `docs/ARCHITECTURE_F_DESIGN.md`, `reports/param_counts.json`, `architecture/jamshid_12m_v0_0_1/` | Small-scale LM architectures (GPT-2 base, A–F), data loading, training, evaluation, checkpointing. |
| **B. Corpus / tokenizer production pipeline** (separate project) | `dataset_builder/v0.1/`, `tokenizer/v0.1/`, `training/v0.1/` | Parquet dataset audit, corpus building, Hekmat tokenizer training, 13-bit u13 packing, legacy Windows pilot script with absolute `E:\Project\Jamshid` paths and a standalone flash-attention micro-benchmark. |

`architecture/jamshid_12m_v0_0_1/` is the frozen legacy source of the GPT-2
baseline; it is history, not the active implementation. `legacy/jamshid-gpt2/`
is an old packaging stub. `_dev_*.py` are personal debug scripts with absolute
Windows paths.

Boundary decision: project A stays in the active tree. Project B and the old
debug/packaging/failed archives were moved to `archive/` with `git mv`, so
history is preserved and nothing was deleted.

## 3. Major architectural problems found

1. **Monolithic package layout.** Model definitions, reusable modules, the
   training engine, configuration and utilities all live under one package.
   Architectures are selected through string conditionals (`baseline`,
   `mamba_gqa`, …) spread over `config/base.py`, `models/factory.py` and
   `models/hybrid_base.py`. Adding a model requires editing several Python
   files.
2. **Configuration is split.** Model shape lives in
   `configs/architectures/<key>.toml`, training presets in
   `configs/training/<preset>.toml`; `scripts/train.py` merges them through
   ad-hoc `--set` overrides. There is no validation of a parameter budget.
3. **Architecture-specific defaults in code.** Layer schedules are duplicated
   as Python constants (`DEFAULT_GQA_LAYERS`, …) inside each model module and
   again in TOML. Configuration and implementation can drift.
4. **No benchmarking module.** `benchmark.py` and `training_benchmark.py` are
   scripts with duplicated JSON/CSV writing; there is no library package, no
   multi-model selection interface, no CSV/Markdown report, no charts, and no
   separation between inference, forward/backward and optimizer-step
   measurement.
5. **No experiment metadata module.** Trainer writes `summary.json`, but
   git commit, dataset hash, environment fingerprint and start/end timestamps
   are incomplete or scattered.
6. **Duplicated test suite.** `tests/test_*.py` and
   `tests/{unit,integration,architecture,numerical,causality}/` contained
   near-identical copies. The pytest config used `--import-mode=importlib`,
   which broke `from conftest import ...`; 8 of 10 files failed collection at
   `cbec4e0` until the import mode was corrected.
7. **Only one project was documented.** README is English-only, no Persian
   README, no per-model docs, no guide.
8. **Obsolete material in the active tree.** Debug scripts, failed archives
   (`.zip`), duplicate tokenizer downloaders (`download_datasets.py` vs
   `download_benchmark_datasets.py`), absolute Windows paths.

## 4. Duplicated implementations

- `tests/*.py` vs `tests/{unit,integration,…}/test_*.py` — duplicated suites.
- `tokenizer/v0.1/download_datasets.py` vs `download_benchmark_datasets.py` —
  near-identical twins (archived).
- `architecture/jamshid_12m_v0_0_1/jamshid/*.py` vs
  `src/jamshid_lab/models/baseline.py` + `modules/*` — the active baseline is
  the intended replacement; the legacy copy is archived.
- `scripts/benchmark.py` vs `scripts/training_benchmark.py` — overlapping
  result-writing and metric extraction code.
- Layer schedule defaults duplicated between TOML files and model modules.

## 5. Failed or incomplete components (found, explained, preserved)

| Component | Problem | Handling |
|---|---|---|
| `architecture/fails/jamshid_43m_v0_0_1.zip` | 43M-parameter attempt, far over the 12M budget; failed experiment kept as zip. | Archived intact; no code from it is active. |
| `tokenizer/v0.1/fails.zip`, `dataset_builder/v0.1/fails/dataset_builder.zip` | Failed snapshots of the dataset/tokenizer project. | Archived intact. |
| `training/v0.1/scripts/training_pilot.py` | 2,531-line legacy script, hardcoded `E:\...` paths, standalone engine. | Archived; replaced by the unified trainer and `scripts/train.py`. |
| `_dev_debug_*.py`, `_dev_smoke.py` | Debug scratch files with absolute Windows paths. | Archived under `archive/debug/`. |
| Model G, Model H | Did not exist. | Implemented in this refactor (G: evidence-based design; H: scaled LFM3 text backbone). |
| Test collection | `--import-mode=importlib` broke conftest imports. | Fixed pytest configuration. |
| Parameter-budget enforcement | Only documented, never checked. | Automated test and factory check added. |

The original GNU `LICENSE` was present and is kept. The Persian audit report
from the previous optimization round is preserved at
`results/reports/AUDIT_REPORT_FA.md`.

## 6. Components worth preserving (kept, moved or refactored)

- All seven working architectures (GPT-2 baseline and A–F) and their shared
  blocks (GQA, Mamba S6 scan, Gated DeltaNet, RetNet retention, gated short
  convolution, RMSNorm, RoPE, SwiGLU, GPT-2 LayerNorm/MLP).
- The unified trainer (`Trainer`), optimizer/schedule and atomic checkpoint
  manager with safe `weights_only=True` loading and resume signature checks.
- The 13-bit packed u13 dataset reader, synthetic Markov/zipf/repeat corpora,
  manifest/verification validation and DataLoader factory.
- The Hekmat tokenizer adapter (optional dependency, deferred import).
- Evaluation engine (loss/perplexity, generation, throughput benchmark).
- Legacy parameter-count report, Persian audit report, Architecture F design
  rationale, legacy flash-attention JSON benchmark (in `archive/`).
- Historical git commits (no rewrite, no squash).

## 7. Proposed target architecture (adopted)

```
configs/
  models/{base,model_a,...,model_h}.toml
  experiments/, benchmarks/, training/ (pilot & smoke presets)
src/
  core/{config,registry,model_factory,experiment}/
  architectures/{common,gpt2,architecture_a..architecture_g,lfm3_h}/
  data/, tokenization/, training/, evaluation/, benchmarking/,
  checkpointing/, utilities/
scripts/{train,pilot,benchmark,benchmark_training,benchmark_suite,evaluate,
         run_experiments,inspect_models,prepare_data,generate_charts}.py
tests/{unit,integration,architectures,training,benchmarking}/
docs/{architectures,experiments,benchmarks,guides,fa,reports}/
results/{benchmarks,experiments,reports}/
archive/ (obsolete material, excluded from package)
```

Model TOMLs are the single source of truth for architecture shape. The
architecture registry maps a model TOML `architecture` identifier to an
implementation class under `src/architectures/`, discovers the model configs
in `configs/models/`, constructs models through the factory, and validates the
strict 12,000,000-parameter budget. Adding a variant of an existing
architecture needs only a new TOML file. Adding a new mathematical operator
needs one implementation under `src/architectures/` and one registry entry.

## 8. Migration plan (executed incrementally)

1. Audit, archive unrelated project material, fix pytest config, commit.
2. Move code into the target `src/` packages, update imports, keep tests green,
   commit.
3. Introduce TOML model configs, architecture registry, model factory with
   parameter-budget validation, experiment metadata manager, commit.
4. Migrate architectures base and A–F into `src/architectures/` with tests,
   commit.
5. Design and implement Model G with documented hypothesis, tests and docs,
   commit.
6. Implement Model H (parameter-constrained LFM3 text backbone) with component
   unit tests, causality tests and docs, commit.
7. Build benchmarking package and CLI scripts (performance, multi-model suite,
   training experiments, pilot), generate real CPU benchmark data and charts,
   commit.
8. Write bilingual documentation, per-model docs, guides, diagrams, final
   report, run full test suite, commit and push.
