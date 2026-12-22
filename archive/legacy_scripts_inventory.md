# Legacy Scripts Inventory

> **Note:** This inventory was produced as input to `LABORATORY_AUDIT.md`.
> It is a read-only code audit of the legacy scripts under `laboratory/dataset_builder/v0.1/`,
> `laboratory/tokenizer/v0.1/` and `laboratory/training/v0.1/scripts/` in `E:\Project\Jamshid`.
> No source file was modified; the only file created is this report
> (`laboratory/reports/legacy_scripts_inventory.md`).
>
> - Audit date: 2026-12-19.
> - Line numbers refer to the files as they exist on disk at audit time (verified programmatically, not estimated).
> - All quoted paths/constants are copied verbatim from the source.
> - Verification note: during the audit, the file-reading tool's output masked some strings
>   (e.g. `HF_TOKEN`, `<|endoftext|>`) as `[redacted]`. Raw byte-level checks confirmed these masks are
>   display artifacts only — the actual files contain `token=HF_TOKEN` (an environment-variable read, not a
>   hardcoded secret) and `"bytes_per_token": BIT_WIDTH / 8`. Nothing in the audited files is literally `[redacted]`.

---

## 1. Scope overview

19 scripts audited (13,456 LOC total), plus one shared dependency module (`jamshid_dataloader.py`, 821 LOC)
that four of the audited scripts import, one tokenizer model artifact, and 9 benchmark report JSON files.

| # | Script (relative to `laboratory/`) | LOC | Role |
|---|---|---|---|
| 1 | `dataset_builder/v0.1/initial_audit.py` | 739 | Full raw-dataset audit (stats + exact dedup + sample near-dup) |
| 2 | `dataset_builder/v0.1/zoomit_source_audit.py` | 709 | Single-shard source/schema audit of the Zoomit crawl |
| 3 | `dataset_builder/v0.1/prepare_corpus.py` | 615 | Dedup + split → `prepared_v1` parquet |
| 4 | `dataset_builder/v0.1/tokenize_corpus.py` | 1881 | Tokenize prepared corpus → 13-bit packed `.u13` |
| 5 | `dataset_builder/v0.1/verify_tokenized.py` | 445 | Independent verification of tokenized outputs |
| 6 | `dataset_builder/v0.1/training_preflight.py` | 1195 | GPU batch-size × precision sweep for the 12M model |
| 7 | `dataset_builder/v0.1/benchmark_dataloader.py` | 510 | DataLoader worker-count benchmark |
| 8 | `dataset_builder/v0.1/parquet_inspector.py` | 27 | Throwaway console dump of raw shards |
| 9 | `tokenizer/v0.1/train_tokenizer.py` | 294 | CLI to train a Hekmat tokenizer |
| 10 | `tokenizer/v0.1/tokenize_dataset.py` | 795 | Tokenizer **analysis** CLI (despite the name) |
| 11 | `tokenizer/v0.1/build_corpus.py` | 176 | Parquet → single `.txt` corpus |
| 12 | `tokenizer/v0.1/benchmark_tokenizer.py` | 709 | Functional tests + speed benchmark for `.htok` |
| 13 | `tokenizer/v0.1/download_datasets.py` | 766 | Resumable HF downloader → `tokenizer_dataset/` |
| 14 | `tokenizer/v0.1/download_benchmark_datasets.py` | 716 | Near-identical twin → `tokenizer_benchmark_dataset/` |
| 15 | `tokenizer/v0.1/inspect_dataset.py` | 194 | Pandas-based parquet inspector |
| 16 | `training/v0.1/scripts/training_pilot.py` | 2531 | 1000-step fp16 training experiment with full resume |
| 17 | `training/v0.1/scripts/full_validation.py` | 597 | Full-split re-validation of `best.pt` |
| 18 | `training/v0.1/scripts/flash_attention_benchmark.py` | 444 | SDPA backend micro-benchmark + profiler |
| 19 | `training/v0.1/scripts/flash_attention_test.py` | 113 | Minimal Flash Attention compatibility check |

---

## 2. Per-script inventory

Conventions: line references like `:L392` are line numbers in the named file. "External dependencies"
lists non-stdlib imports; stdlib modules are summarized in parentheses.

### 2.1 `laboratory/dataset_builder/v0.1/`

---

#### 2.1.1 `initial_audit.py`

1. **Purpose.** One-off audit of the raw pre-training dataset (3 train shards + 1 test shard):
   row/null/empty statistics, character/word/Unicode quality indicators, exact-duplicate detection via
   SHA-256 on whitespace-collapsed text (including train↔test leakage accounting), approximate length
   distribution via reservoir sampling, and a sample-based near-duplicate estimate using MinHash + LSH.
   Writes a JSON report and a log file into the dataset directory. Docstrings are in Persian.
2. **Main entry points.** `main()` :L392 (invoked from `__main__` at :L738); helpers
   `normalize_exact` :L104, `normalize_similarity` :L112, `safe_preview` :L130, `new_stats` :L142,
   `update_stats` :L186, `reservoir_add` :L228, `make_shingles` :L243, `make_minhash` :L258,
   `estimate_similarity` :L270, `run_near_duplicate_audit` :L277.
3. **External dependencies.** `numpy`, `pyarrow.parquet`, `datasketch` (`MinHash`, `MinHashLSH`).
   (stdlib: gc, hashlib, json, logging, random, re, statistics, sys, time, unicodedata, pathlib.)
4. **Hardcoded paths / constants.**
   - `DATA_DIR = Path(r"E:\Project\Jamshid\dataset\pre-training")` :L24
   - `FILES = ["train_00000.parquet", "train_00001.parquet", "train_00002.parquet", "test_00000.parquet"]` :L26–31
   - `BATCH_SIZE = 16_384` :L33; `NEAR_SAMPLE_SIZE = 50_000` :L37; `LENGTH_SAMPLE_SIZE = 200_000` :L38
   - `NUM_PERM = 128` :L41; `LSH_THRESHOLD = 0.85` :L42; `SHINGLE_SIZE = 3` :L43; `MIN_WORDS_FOR_LSH = 5` :L44
   - `RANDOM_SEED = 42` :L46
   - `REPORT_FILE = DATA_DIR / "initial_audit_report.json"` :L48; `LOG_FILE = DATA_DIR / "initial_audit.log"` :L49
5. **Data formats.** Consumes Parquet shards (reads only the `text` column via `iter_batches`).
   Produces `initial_audit_report.json` (sections: metadata, exact_deduplication, near_deduplication,
   dataset, language_and_unicode, content_indicators, quality, per_file, sampling, samples) and
   `initial_audit.log`.
6. **Notable issues.**
   - Module-level side effect: `logging.basicConfig(..., FileHandler(LOG_FILE))` at import time :L87–93 —
     importing the module writes a log file and fails if `DATA_DIR` does not exist.
   - Statistics are computed over *all* valid rows including duplicates; median/p95 are explicitly
     approximate (reservoir sample of 200k lengths, seed 42) and the report says so.
   - Near-duplicate section is a sample estimate only (50k docs); the report itself carries a
     `"warning"` string that it is not a full-corpus count — good honesty, but numbers must not be quoted
     as corpus-wide.
   - Language inconsistency: Persian docstrings in an otherwise English codebase.
   - `PERSIAN_SCRIPT_RE` covers the whole Arabic block (U+0600–U+06FF etc.); the report notes this is not
     an exact Persian count.
   - All unique-text SHA-256 digests for the full corpus are held in RAM (no spill).

---

#### 2.1.2 `zoomit_source_audit.py`

1. **Purpose.** Schema and content audit of one shard (`train_00002.parquet`) of the Zoomit Persian
   crawl: verifies the 6 expected metadata fields, checks row count and total characters against
   dataset-card constants, measures duplicates by text/article_url/title, content indicators
   (URLs/emails/HTML tags/entities) and unusual Unicode (ZWSP/ZWNJ, tatweel, bidi, presentation forms).
2. **Main entry points.** `main()` :L130; helpers `normalize_whitespace` :L70, `percentile` :L79,
   `median` :L89, `get_host` :L106, `is_zoomit_domain` :L114, `add_example` :L121.
3. **External dependencies.** `pyarrow.parquet`.
   (stdlib: hashlib, json, math, re, unicodedata, collections.Counter, pathlib, urllib.parse.urlsplit.)
4. **Hardcoded paths / constants.**
   - `PARQUET_PATH = Path(r"E:\Project\Jamshid\dataset\pre-training\train_00002.parquet")` :L22
   - `REPORT_PATH = ROOT / "zoomit_source_audit.json"` :L25, where `ROOT = Path(__file__).resolve().parent` :L20
     (report lands in the *scripts folder*, unlike most other scripts which write next to the data)
   - `BATCH_SIZE = 8192` :L27; `MAX_EXAMPLES = 50` :L28
   - `EXPECTED_ROWS = 156_792` :L30; `EXPECTED_TEXT_CHARS = 538_840_488` :L31 (dataset-card values for the Zoomit shard)
   - `EXPECTED_FIELDS = ["text", "title", "topic", "article_url", "website_url", "author"]` :L33–40
5. **Data formats.** Consumes a Parquet shard with the six metadata fields; produces
   `zoomit_source_audit.json` (metadata, schema, field_integrity, dataset_checks, text_statistics,
   metadata_integrity, content_indicators, unicode, examples).
6. **Notable issues.**
   - Dead branch: `if unicode_counts["arabic_presentation_forms"] > 0:` → comment → `pass` at :L510–513;
     the real per-row check is done separately right below (`current_presentation_forms = any(...)`).
     The `if` tests the *cumulative* counter, so it is meaningless as written.
   - Memory: keeps every distinct normalized title and article URL in dicts for the whole run.
   - Duplicate detection is per-shard only (no cross-shard or train/test view here — that is
     `initial_audit.py`'s job).
   - `EXPECTED_ROWS`/`EXPECTED_TEXT_CHARS` are frozen constants; they silently become stale if the
     upstream dataset card changes (the script does flag mismatches in its report, which is the point).

---

#### 2.1.3 `prepare_corpus.py`

1. **Purpose.** Builds the prepared corpus `prepared_v1/`: exact deduplication of the 3 train shards
   (SHA-256 of whitespace-collapsed text), deterministic 1% validation split by hash prefix, and
   test-set leakage removal (test rows matching train, and intra-test duplicates, are dropped).
   Writes `train/validation/test` parquet (zstd, single `text` column) plus `manifest.json`.
2. **Main entry points.** `main()` :L206; helpers `setup_logging` :L54, `normalize_for_hash` :L76,
   `calculate_hash` :L87, `belongs_to_validation` :L96, `OUTPUT_SCHEMA` :L112, `write_buffer` :L117,
   `append_text` :L149, `validate_input_file` :L172, `iter_text_batches` :L190.
3. **External dependencies.** `pyarrow` (`pa`, `pq`).
   (stdlib: hashlib, json, logging, time, pathlib, collections.Counter.)
4. **Hardcoded paths / constants.**
   - `ROOT = Path(r"E:\Project\Jamshid\dataset\pre-training")` :L19
   - `TRAIN_FILES = [ROOT / "train_00000.parquet", ROOT / "train_00001.parquet", ROOT / "train_00002.parquet"]` :L21–25
   - `TEST_FILE = ROOT / "test_00000.parquet"` :L27
   - `OUTPUT_DIR = ROOT / "prepared_v1"` :L29; `MANIFEST_PATH = OUTPUT_DIR / "manifest.json"` :L37
   - `BATCH_SIZE = 16_384` :L40; `WRITE_BATCH_SIZE = 8_192` :L41
   - `VALIDATION_PERCENT = 1` :L43; `TEXT_COLUMN = "text"` :L47
5. **Data formats.** Consumes raw Parquet (`text` column); produces
   `prepared_v1/{train,validation,test}.parquet` (schema: one `text` string field; zstd; dictionary
   encoding off; statistics on) and `manifest.json` v1 (inputs, dedup policy
   "Unicode unchanged; whitespace collapsed for hashing", split method
   `int.from_bytes(SHA256(text)[:8], 'big') % 100`, per-split stats, output row counts).
6. **Notable issues.**
   - Refuses to overwrite existing outputs (`FileExistsError`) — safe, but re-runs require manual cleanup.
   - Split happens *after* dedup and is keyed on the text hash, so identical texts always land in the
     same split regardless of order — deterministic and leak-free by construction.
   - Output text is `raw_text.strip()`; original Unicode preserved otherwise.
   - No near-duplicate removal at this stage (only exact, whitespace-collapsed).
   - All unique train hashes are held in RAM (documented in the manifest's `memory_note`).

---

#### 2.1.4 `tokenize_corpus.py` (largest dataset_builder script)

1. **Purpose.** Tokenizes the `prepared_v1` splits with the Hekmat tokenizer into *continuous,
   13-bit bit-packed token streams* (`.u13`), appending exactly one EOS (id 8191) after each document,
   no BOS/PAD. Resumable via a `progress.json` checkpoint guarded by a SHA-256 fingerprint of
   (job config + tokenizer + inputs); writes a final `manifest.json` with per-split token accounting,
   length histograms, non-overlapping 512-token block counts, storage details and SHA-256 digests.
2. **Main entry points.** `main()` :L1710; bit-packing `pack_u13` :L213, `unpack_u13_bytes` :L304,
   `read_u13_slice` :L368, self-test `test_bitpacking` :L424; `load_tokenizer` :L485,
   `validate_prepared_inputs` :L604, `new_split_state` :L701, `create_job_config` :L736,
   `initialize_checkpoint` :L772, `validate_resume_file` :L857, `flatten_encodings` :L952,
   `process_split` :L985, `build_final_manifest` :L1390; helpers `setup_logging` :L77,
   `sha256_file` :L105, `save_json_atomic` :L123, `load_json` :L153, `length_bucket` :L163,
   `HISTOGRAM_BUCKETS` :L195.
3. **External dependencies.** `numpy`, `pyarrow` (`pa`, `pq`), `hekmat_tokenizer` (`HekmatTokenizer`).
   (stdlib: hashlib, json, logging, os, time, pathlib.)
4. **Hardcoded paths / constants.**
   - `ROOT = Path(r"E:\Project\Jamshid\dataset\pre-training")` :L23; `PREPARED_DIR = ROOT / "prepared_v1"` :L25
   - `TOKENIZER_PATH = Path(r"E:\Project\Jamshid\laboratory\tokenizer\v0.1\models"`
     `r"\Jamshid_v0.0.2_8k\hekmat.htok")` :L27–30
   - `OUTPUT_DIR = ROOT / "tokenized_v1"` :L32; `PROGRESS_PATH`/`MANIFEST_PATH`/`LOG_PATH` :L34–36
   - `VOCAB_SIZE = 8192` :L52; `EOS_ID = 8191` :L53
   - `CONTEXT_LENGTH = 512` :L55; `SAMPLE_TOKEN_LENGTH = CONTEXT_LENGTH + 1` :L56
   - `BATCH_SIZE = 1024` :L58; `TOKENIZER_WORKERS = 4` :L59; `CHECKPOINT_EVERY_BATCHES = 20` :L61
   - `BIT_WIDTH = 13` :L63; `BIT_MASK = (1 << BIT_WIDTH) - 1` :L64
   - `FORMAT_NAME = "jamshid-u13-bitpacked-v1"` :L66
5. **Data formats.** Consumes `prepared_v1/*.parquet` (`text` column) and the `.htok` tokenizer file.
   Produces `tokenized_v1/{train,validation,test}.u13` — little-endian, least-significant-bit-first
   13-bit packed stream (≈1.625 bytes/token vs 2 bytes for uint16); `progress.json` (version 1 +
   fingerprint, pending bit-pack state per split); `manifest.json` v1 (job config, tokenizer SHA-256,
   prepared-manifest SHA-256, per-split stats including `non_overlapping_blocks`, `tail_tokens_preserved`,
   storage section with `bytes_per_token: BIT_WIDTH / 8`, `sha256` per file); `tokenize.log`.
6. **Notable issues.**
   - The 13-bit decode logic exists here (`unpack_u13_bytes`, `read_u13_slice`) and is *duplicated* in
     `verify_tokenized.py:unpack_from_file` and again in `jamshid_dataloader.py:_decode_indices` —
     four implementations of the same bit format across the repo. `read_u13_slice` even carries the
     comment "This function is useful for the future PyTorch Dataset" :L376, i.e. production logic was
     prototyped inside a legacy script and later copied rather than shared.
   - `validate_resume_file` silently *truncates* output files longer than the checkpoint expects
     (logged as a warning) — reasonable for crash recovery but destructive if pointed at the wrong state.
   - Strong correctness culture otherwise: packing self-test before any processing, fingerprint check
     refuses reuse with changed inputs, token accounting asserted (`tokens == text_tokens + eos_count`,
     `documents == eos_count`), head+tail probe decode of finished files, exact file-size assertions.

---

#### 2.1.5 `verify_tokenized.py`

1. **Purpose.** Independent post-hoc verification of the `tokenized_v1` outputs against
   `manifest.json`: file sizes, a complete re-scan of every token (ID range check, EOS count vs
   document count per split), final padding-bits-must-be-zero check, and SHA-256 comparison.
   Writes `verification_report.json`, which is the downstream gate for training.
2. **Main entry points.** `main()` :L351; `unpack_from_file` :L45, `calculate_sha256` :L116,
   `verify_split` :L140.
3. **External dependencies.** `numpy`. (stdlib: hashlib, json, logging, time, pathlib.)
4. **Hardcoded paths / constants.**
   - `ROOT = Path(r"E:\Project\Jamshid\dataset\pre-training")` :L18
   - `DATA_DIR = ROOT / "tokenized_v1"` :L20; `MANIFEST_PATH = DATA_DIR / "manifest.json"` :L21
   - `BIT_WIDTH = 13` :L23; `EOS_ID = 8191` :L24; `CHUNK_TOKENS = 1_000_000` :L26
5. **Data formats.** Consumes `tokenized_v1/manifest.json` + `.u13` files; produces
   `tokenized_v1/verification_report.json` (`verified`, `format`, per-split results with
   `minimum/maximum_token_id`, `eos_count`, `sha256_matches`, `padding_bits_valid`, `totals`).
6. **Notable issues.**
   - Third copy of the 13-bit decoder (`unpack_from_file` duplicates `tokenize_corpus.unpack_u13_bytes`).
   - Manifest schema coupling: expects exactly the keys `total_tokens`, `documents`, `eos_tokens`,
     `final_padding_bits`, `sha256` produced by `tokenize_corpus.build_final_manifest`; a manifest
     format change breaks this silently at KeyError level.
   - `jamshid_dataloader.load_metadata()` refuses to construct loaders unless this script's report says
     `verified: true` with matching SHA-256 — so this script is a mandatory pipeline gate, not optional.

---

#### 2.1.6 `training_preflight.py`

1. **Purpose.** GPU preflight for the Jamshid 12M model: sweeps batch sizes {1,2,4,8,16} × precisions
   (fp32, fp16, bf16 when supported) running real AdamW training steps on the tokenized train split;
   measures tokens/s, peak VRAM, loss/grad-norm sanity, skips larger batches after the first OOM, and
   recommends the best config under an 85 % VRAM safety ratio. Writes `training_preflight.json`.
2. **Main entry points.** `main()` :L880; `set_seed` :L117, `make_autocast` :L133, `make_grad_scaler` :L156,
   `get_hardware_info` :L180, `create_train_loader` :L210, `create_model` :L244, `train_step` :L295,
   `run_trial` :L385, `make_recommendations` :L774.
3. **External dependencies.** `torch` (`nn.functional`, `DataLoader`), `numpy`.
   (stdlib: gc, json, logging, math, random, sys, time, contextlib.nullcontext, pathlib.)
   Imports `jamshid` (`GPT2Config`, `GPT2Model`) from the architecture directory injected into
   `sys.path`, and sibling `jamshid_dataloader` (`JamshidU13Dataset`, `collate_token_windows`, `load_metadata`).
4. **Hardcoded paths / constants.**
   - `MODEL_ROOT = Path(r"E:\PROJECT\JAMSHID\LABORATORY\ARCHITECTURE"`
     `r"\JAMSHID_12M_V0_0_1")` :L26–29 — **ALL-CAPS path**; works only because Windows paths are
     case-insensitive; every other script spells it `E:\Project\Jamshid\...`.
   - `DATA_DIR = Path(r"E:\Project\Jamshid\dataset\pre-training\tokenized_v1")` :L31
   - `REPORT_PATH = DATA_DIR / "training_preflight.json"` :L35
   - `EXPECTED_PARAMETERS = 11_705_856` :L58; `VOCAB_SIZE = 8192` :L60; `CONTEXT_LENGTH = 512` :L61;
     `EOS_ID = 8191` :L63
   - `BATCH_SIZES = [1, 2, 4, 8, 16]` :L65; `PRECISIONS = ["fp32", "fp16", "bf16"]` :L73
   - `WARMUP_STEPS = 2` :L79; `MEASURE_STEPS = 5` :L80; `LEARNING_RATE = 3e-4` :L82;
     `WEIGHT_DECAY = 0.01` :L83; `GRADIENT_CLIP = 1.0` :L84; `NUM_WORKERS = 0` :L86;
     `PIN_MEMORY = True` :L88; `SEED = 42` :L90; `SAFE_VRAM_RATIO = 0.85` :L92
5. **Data formats.** Consumes `tokenized_v1` manifest + `train.u13` via `JamshidU13Dataset`;
   produces `tokenized_v1/training_preflight.json` (version 1: model block with architecture
   parameters, hardware, dataset, configuration, per-trial results incl. `peak_memory`,
   `target_tokens_per_second`, `safe_vram`, recommendations with `overall_candidate`).
6. **Notable issues.**
   - Path casing inconsistency (see 4).
   - Very small measurement window (5 steps after 2 warm-up) — fine for a preflight, not a benchmark.
   - Loss semantics documented in the report string: DataLoader returns already-shifted X/Y; the model
     is called *without* labels and cross-entropy is computed directly (avoids double shift).
     Same convention as `training_pilot.py` — consistent across the repo.
   - Hard failures (not graceful) if parameter count ≠ 11,705,856 or embeddings not tied — strict
     contract checking is a strength here.

---

#### 2.1.7 `benchmark_dataloader.py`

1. **Purpose.** Benchmarks the training DataLoader over `num_workers ∈ {0,1,2,4}` at batch size 8
   against the tokenized train split: iterator startup, warm-up 40 batches, measured 800 batches;
   reports batches/s, tokens/s and latency mean/median/p95/p99. Writes `dataloader_benchmark.json`.
2. **Main entry points.** `main()` :L352; `benchmark_workers` :L64.
3. **External dependencies.** `torch` (`DataLoader`), `numpy`.
   (stdlib: gc, json, logging, time, pathlib.) Imports from sibling `jamshid_dataloader`:
   `DATA_DIR`, `BATCH_SIZE`, `RANDOM_SEED`, `JamshidU13Dataset`, `collate_token_windows`, `load_metadata`.
4. **Hardcoded paths / constants.**
   - `OUTPUT_PATH = DATA_DIR / "dataloader_benchmark.json"` :L30 — `DATA_DIR` is *inherited* from
     `jamshid_dataloader.py` (`E:\Project\Jamshid\dataset\pre-training\tokenized_v1`).
   - `WORKER_CONFIGS = [0, 1, 2, 4]` :L32
   - `BATCH_SIZE = 8` :L34 — **shadows the `BATCH_SIZE = 24` imported from `jamshid_dataloader`**.
   - `WARMUP_BATCHES = 40` :L36; `MEASURE_BATCHES = 800` :L37; `CONTEXT_LENGTH = 512` :L39;
     `PREFETCH_FACTOR = 2` :L41; `PIN_MEMORY = torch.cuda.is_available()` :L43; `SEED = 42` :L45
5. **Data formats.** Consumes `train.u13` via the dataset class; produces
   `dataloader_benchmark.json` (configuration, per-worker results with `latency_ms` percentiles,
   ranking, `best_num_workers`).
6. **Notable issues.**
   - Imported `BATCH_SIZE` is dead (immediately shadowed at :L34) and imported `RANDOM_SEED` is never
     used (local `SEED = 42` is used instead) — confusing leftovers.
   - `__import__("os").cpu_count()` inline-import hack :L375.
   - The benchmark measures CPU-side decode + collate only (no model), so its "tokens/s" is an upper
     bound on pipeline feed rate, not training throughput.

---

#### 2.1.8 `parquet_inspector.py`

1. **Purpose.** Tiny ad-hoc console dump: for each of three raw shards, prints row count, row groups,
   schema and the first 3 rows. No functions, no report file.
2. **Main entry points.** None — module-level script (top-level `for` loop over `files`).
3. **External dependencies.** `pyarrow.parquet`. (stdlib: pathlib.)
4. **Hardcoded paths / constants.**
   - `DATA_DIR = Path(r"E:\Project\Jamshid\dataset\pre-training")` :L4
   - `files = ["train_00000.parquet", "train_00001.parquet", "test_00000.parquet"]` :L6–10 —
     `train_00002.parquet` is missing from the list.
5. **Data formats.** Consumes raw Parquet; output is stdout only.
6. **Notable issues.** Incomplete shard list; no error handling; zero structure — a throwaway debug
   script committed to the repo. Candidate for deletion during cleanup.

---

### 2.2 `laboratory/tokenizer/v0.1/`

---

#### 2.2.1 `train_tokenizer.py`

1. **Purpose.** CLI wrapper around `HekmatTokenizer.train`: trains a BPE tokenizer from a `.txt`
   corpus (Persian-specific pretokenizer/normalization options), prints progress, saves native
   `.htok` plus a Hugging Face export via `save_pretrained`.
2. **Main entry points.** `main()` :L214; `train_tokenizer(args)` :L41; `parse_args` :L118;
   `progress_callback` :L14; `NORMALIZATIONS` map (`none`/`persian`/`full_persian` → `Normalization` enum) :L30.
3. **External dependencies.** `hekmat_tokenizer` (`HekmatTokenizer`, `Normalization`).
   (stdlib: argparse, traceback, time, pathlib.)
4. **Hardcoded paths / constants.** No absolute paths — all via CLI (`--corpus`, `--output` required).
   Defaults: `--name` `persian_32k`; `--vocab-size` `8192`; `--min-frequency` `2`; `--workers` `0`;
   `--persian` `True` (`BooleanOptionalAction`); `--pretokenizer` `persian`;
   `--normalization` `full_persian`; `--special-tokens` `["<|endoftext|>"]`; `--allow-lossy-hf` `True`.
5. **Data formats.** Consumes a UTF-8 `.txt` corpus (suffix `.txt` enforced). Produces a tokenizer
   output directory (native `.htok` + HF `tokenizer.json`/`tokenizer_config.json`/
   `special_tokens_map.json` per `save_pretrained`).
6. **Notable issues.**
   - Default `--name persian_32k` contradicts the default vocab size 8192 — misleading name.
   - Prints target vs actual vocab size but does **not** enforce attainment (no error on mismatch).
   - Broad `except Exception` around training prints traceback and exits 1 — acceptable for a CLI.

---

#### 2.2.2 `tokenize_dataset.py`

1. **Purpose.** Despite the name, this script does **not** tokenize a dataset for training; it is a
   statistical analysis CLI: encodes a `.txt` corpus with a `.htok` tokenizer and writes a JSON report
   (token totals, chars-per-token fertility, vocabulary coverage, sequence-length statistics and
   distribution, top-k tokens, special-token frequencies, throughput, environment).
2. **Main entry points.** `main()` :L628; `analyze_dataset` :L162; `read_corpus` :L76;
   `calculate_percentile` :L99; `length_distribution` :L125; `print_summary` :L568; `json_safe` :L40.
3. **External dependencies.** `hekmat_tokenizer` (`HekmatTokenizer`).
   (stdlib: argparse, json, platform, statistics, sys, time, traceback, collections.Counter,
   datetime, pathlib, typing.)
4. **Hardcoded paths / constants.** None — all via CLI (`--tokenizer`, `--corpus`, `--limit`, `--top-k`,
   `--output`; default output `dataset_tokenization_analysis.json`). Module docstring example references
   `models\zoomit_persian_8k\hekmat.htok` and `corpus\naab_persian_corpus_benchmark.txt`.
5. **Data formats.** Consumes `.htok` + UTF-8 text read as `utf-8-sig` with **one non-empty line = one
   sample**; produces an analysis JSON report.
6. **Notable issues.**
   - Naming collision in spirit with `dataset_builder/v0.1/tokenize_corpus.py` (which *does* produce
     tokenized data). Anyone grepping for "tokenize" finds two scripts with opposite behaviors.
   - Stale docstring: the PowerShell example invokes `analyze_dataset_tokenization.py`, a filename that
     does not exist anywhere in the repo.
   - Encodes samples one-by-one (`tok.encode(sample)` in a Python loop) instead of `encode_batch` —
     much slower than the same library call used elsewhere.
   - `json_safe` / `read_corpus` / percentile helpers are copy-pasted near-identically in
     `benchmark_tokenizer.py` (see 2.2.4).

---

#### 2.2.3 `build_corpus.py`

1. **Purpose.** Flattens one parquet file or a directory tree of parquet files (text column) into a
   single UTF-8 `.txt` corpus, writing each document followed by a blank line, with a console report
   (documents, characters, failed files).
2. **Main entry points.** `main()` :L118; `build_corpus(root, output, batch_size=4096)` :L16;
   `format_size` :L8.
3. **External dependencies.** `pyarrow.parquet`, `tqdm`. (stdlib: argparse, pathlib.)
4. **Hardcoded paths / constants.** None (CLI `--input` required, `--output` defaults to
   `INPUT/corpus.txt`, `--batch-size` default 4096).
5. **Data formats.** Consumes Parquet with a `text` column (skips files without it); produces a
   `.txt` corpus formatted as `document + "\n\n"` per non-empty row, LF line endings
   (`newline="\n"`), 1 MiB write buffer.
6. **Notable issues.**
   - Dead code at :L164–166: `if output == root or root in output.parents:` followed by a comment and
     `pass` — the containment check does nothing.
   - Per-file `except Exception` skips the *rest of that file* after the first failing batch (the
     remaining batches are abandoned), and only logs it at the end — partial corpora possible.
   - Fragile downstream coupling: the corpus is "documents separated by blank lines", but consumers
     (`tokenize_dataset.py`, `benchmark_tokenizer.py`) treat **each non-empty line as one sample**.
     Any source document containing internal newlines is silently split into multiple samples.
   - Output-suffix guard only rejects `.parquet`.

---

#### 2.2.4 `benchmark_tokenizer.py`

1. **Purpose.** Functional test suite + performance benchmark for a native `.htok` tokenizer against a
   corpus: 13 tests (encode/decode ID validity, round-trip vs the tokenizer's own normalization,
   native UTF-8 **byte** offsets, `__call__` **character** offsets, batch == single encode/decode,
   `tokenize`, full-vocabulary byte round-trip + duplicate detection, `get_token_bytes`, special
   tokens, callable interface with padding/masks, deterministic re-encoding, save/reload), followed by
   timed `encode`/`decode`/`encode_batch`/`decode_batch`/`tokenize`/`encode_with_offsets`/callable
   benchmarks. Writes a JSON report; exit code 1 if any test fails.
2. **Main entry points.** `main()` :L146; `run_test` :L94; `timed_benchmark` :L115;
   `normalized_expected` :L78; `read_corpus` :L67; `json_safe` :L44; the 13 test functions are closures
   inside `main` (e.g. `test_vocabulary` with the byte-identity rationale in its docstring).
3. **External dependencies.** `hekmat_tokenizer` (`HekmatTokenizer`, `normalize`).
   (stdlib: argparse, json, platform, statistics, sys, time, traceback, datetime, pathlib, typing;
   `tempfile` imported locally in `test_save_reload`.)
4. **Hardcoded paths / constants.** None (CLI: `--tokenizer`, `--corpus` required; defaults
   `--limit 10000`, `--iterations 10`, `--batch-workers 0`, `--output benchmark_report.json`,
   `--max-diagnostics 10`). Docstring example references `models\zoomit_persian_8k\hekmat.htok` and
   `corpus\naab_persian_corpus_benchmark.txt`.
5. **Data formats.** Consumes `.htok` + UTF-8 corpus (one sample per non-empty line, `utf-8-sig`);
   produces benchmark JSON (metadata incl. `library_version: "1.4.0 (documented API target)"`, `tests`,
   `benchmarks` with corpus-level `characters_per_token` / `utf8_bytes_per_token` /
   `tokens_per_character` and per-operation timings, `environment`, `summary`).
6. **Notable issues.**
   - Dead imports: `math` :L25 and `os` :L26 are imported but never used.
   - Helper duplication with `tokenize_dataset.py` (`json_safe`, `read_corpus`).
   - Careful distinction between byte offsets (native `encode_with_offsets`) and character offsets
     (`__call__`) is documented and tested — a strength; treat it as authoritative API documentation
     for Hekmat 1.4.0-era behavior.

---

#### 2.2.5 `download_datasets.py`

1. **Purpose.** Resilient downloader for the tokenizer's *main* training corpora from Hugging Face:
   streams 7 datasets (English: FineWeb, FineWiki, CulturaX; Persian: CulturaX, FineWiki, Naab, Zoomit
   hub dataset) into `tokenizer_dataset/<name>/part-*.parquet` (50,000 rows per part, zstd) with
   resumable checkpointing — the manifest plus per-part Parquet custom metadata
   (`source_index`, `next_row_offset`, `total_documents`, `part_index`) make committed parts
   authoritative on restart.
2. **Main entry points.** `save_all_datasets` :L721 (script entry); `save_dataset` :L512;
   `stream_source_file` :L431; `extract_text` :L406; `write_batch` :L320; `recover_state` :L245;
   `read_part_metadata` :L208; `initialize_dataset` :L178; `save_manifest` :L155; `load_manifest` :L141;
   `dataset_signature` :L119; `dataset_folder` :L111.
3. **External dependencies.** `datasets` (`load_dataset`), `pyarrow` (`pa`, `pq`), `tqdm.auto`.
   (stdlib: os, gc, json, hashlib, pathlib.)
4. **Hardcoded paths / constants.**
   - `DATASET_LIMITS` :L18–26: `"FineWeb English": 50_000`, `"FineWiki English": 50_000`,
     `"CulturaX English": 50_000`, `"CulturaX Persian": 250_000`, `"FineWiki Persian": 200_000`,
     `"Naab Persian": 300_000`, `"Zoomit Persian": None  # Download all available rows`.
   - `DATASETS` :L29–93 with exact repo ids and file paths:
     `"HuggingFaceFW/fineweb"` → `data/CC-MAIN-2025-26/000_00000.parquet`;
     `"HuggingFaceFW/finewiki"` → `data/enwiki/000_00000.parquet`;
     `"uonlp/CulturaX"` → `en/en_part_00000.parquet`, `fa/fa_part_00001.parquet`, `fa/fa_part_00000.parquet`;
     `"SLPL/naab"` → `data/train-0000{5,4,3,2,1}-of-00126.txt`;
     `"AIgenius1/zoomit-persian-pretraining-dataset"` (type `hub`, split `train`).
   - `HF_TOKEN = os.getenv("HF_TOKEN")` :L95 — token read from environment, **not hardcoded**;
     passed as `token=HF_TOKEN` at :L471 and :L481.
   - `OUTPUT_DIR = Path("tokenizer_dataset")` :L98 — **relative to the current working directory**.
   - `MAX_ROWS_PER_FILE = 50_000` :L102; `PARQUET_BATCH_SIZE = 512` :L104; `COMPRESSION = "zstd"` :L106.
5. **Data formats.** Consumes HF-hub Parquet/text/hub datasets (streaming mode, `hf://` URIs);
   produces `tokenizer_dataset/<name>/part-NNNNNN.parquet` (single `text` column + schema metadata for
   recovery) and `tokenizer_dataset/manifest.json` (per-dataset signature/position/status).
6. **Notable issues.**
   - CWD-relative `OUTPUT_DIR`: running the script from any other directory silently creates a new,
     incomplete dataset tree.
   - `extract_text` fallback (:L406) joins **all** non-empty string fields of a row with newlines when
     no recognized text field (`text/content/article/body/document/raw_text`) exists — for metadata-rich
     datasets this would merge titles/URLs/authors into "training text". Harmless for the configured
     datasets (all have `text`), but a fragile default.
   - Per-dataset config is fingerprinted (`dataset_signature`, SHA-256) — changing the config invalidates
     the manifest entry with a clear error. Good.
   - ~85 % of the file is duplicated in `download_benchmark_datasets.py` (see next entry).

---

#### 2.2.6 `download_benchmark_datasets.py`

1. **Purpose.** Near-identical twin of `download_datasets.py` for the *tokenizer benchmark* corpora:
   6 datasets with 10k-row limits (Naab 100k), different source shards, output to
   `tokenizer_benchmark_dataset/`. Unlike its twin, it **requires** `HF_TOKEN` and hard-fails at
   import time without it.
2. **Main entry points.** `save_all_datasets` :L671; `save_dataset` :L462; `stream_source_file` :L394;
   `write_batch` :L308; `recover_state` :L233; `read_part_metadata` :L196; `initialize_dataset` :L166;
   `save_manifest` :L143; `load_manifest` :L129; `dataset_signature` :L109; `dataset_folder` :L101.
3. **External dependencies.** Same as `download_datasets.py`
   (`datasets.load_dataset`, `pyarrow`, `tqdm.auto`; stdlib os, gc, json, hashlib, pathlib).
4. **Hardcoded paths / constants.**
   - `DATASET_LIMITS` :L17–24: all `"…": 10_000` except `"Naab Persian": 100_000`.
   - `DATASETS` :L27–78 with different shards than the twin:
     `data/CC-MAIN-2025-26/000_00001.parquet`, `data/enwiki/000_00001.parquet`,
     `en/en_part_00001.parquet`, `fa/fa_part_00002.parquet`, `data/fawiki/000_00002.parquet`,
     `data/train-00006-of-00126.txt` (disjoint shards — deliberate, to avoid train/benchmark overlap).
   - `HF_TOKEN = os.getenv("HF_TOKEN")` :L80, then `if not HF_TOKEN: raise EnvironmentError(...)` :L82–84.
   - `OUTPUT_DIR = Path("tokenizer_benchmark_dataset")` :L88 (CWD-relative).
   - `MAX_ROWS_PER_FILE = 50_000` :L92; `PARQUET_BATCH_SIZE = 512` :L94; `COMPRESSION = "zstd"` :L96.
   - `token=HF_TOKEN` passed at :L416 and :L426.
5. **Data formats.** Same as `download_datasets.py`, output folder `tokenizer_benchmark_dataset/`.
6. **Notable issues.**
   - Whole-file copy-paste duplication with `download_datasets.py` — the single largest duplication in
     the audited set (~700 shared lines). Any bugfix must be applied twice.
   - Behavioral inconsistency: the twin runs anonymously (token optional), this one exits at import
     without a token.
   - CWD-relative `OUTPUT_DIR` as above.

---

#### 2.2.7 `inspect_dataset.py`

1. **Purpose.** Console inspection of a single Parquet file: metadata/schema, full pandas DataFrame
   stats (dtype, nulls, empties, string length min/max/avg, numeric ranges), summary, N random sample
   rows and a column-name list.
2. **Main entry points.** `main()` :L168; `inspect_dataset(file_path, samples=5)` :L19; `format_size` :L10.
3. **External dependencies.** `pandas`, `pyarrow.parquet`. (stdlib: argparse, os, sys, `random` —
   imported at :L4 but never used; sampling uses `df.sample(random_state=42)`.
4. **Hardcoded paths / constants.** None (positional `file` arg, `--samples` default 5,
   `random_state=42` for the sample draw).
5. **Data formats.** Consumes any Parquet file; stdout only.
6. **Notable issues.**
   - Loads the *entire* file with `pd.read_parquet` into memory — will OOM on the full-size shards the
     other scripts stream in batches.
   - Dead import `random`.
   - Overlaps in purpose with `parquet_inspector.py` (two ad-hoc inspector scripts kept side by side).

---

### 2.3 `laboratory/training/v0.1/scripts/`

---

#### 2.3.1 `training_pilot.py` (detailed summary as requested)

**Pipeline stages** (all inside `main()` :L1670):

1. **Environment** — `inspect_hardware()` :L474 (CUDA required), then TF32 enabled explicitly
   (`torch.backends.cuda.matmul.allow_tf32 = True`, `torch.backends.cudnn.allow_tf32 = True`).
2. **Dataset metadata & verification** — `load_metadata()` from `jamshid_dataloader` validates
   `manifest.json` + `verification_report.json` (refuses unverified data); context-length checks.
3. **Dataset fingerprints** — SHA-256 of the tokenized manifest plus per-file
   `{file, size_bytes, sha256}` for train and validation `.u13` (`hash_dataset_file` :L311, with a
   path-escape guard that rejects manifest paths leaving `DATA_DIR`).
4. **Model** — `create_model` :L732 builds `GPT2Model(GPT2Config())`, asserts vocab 8192, context 512,
   parameter count exactly 11,705,856, and weight tying (`lm_head.weight is token_embedding.weight`).
5. **Optimizer** — `AdamW(fused=True)` :L1805 area (`lr=LEARNING_RATE`, `weight_decay=WEIGHT_DECAY`) and
   fp16 `GradScaler` (`create_grad_scaler` :L792, raises unless `PRECISION == "fp16"`).
6. **Validation loader** — `create_validation_loader` :L679 (fixed seed, no drop_last).
7. **Resume or initialize** — `load_checkpoint` :L1262 (version 2; refuses to resume if the stored
   `run_config` differs in *any* key — including code fingerprints, hardware, PyTorch version);
   `reconcile_metrics` :L1374 rewrites `metrics.jsonl` dropping records with
   `global_step > checkpoint.global_step` (prevents double-logged steps after a crash);
   if resuming a *completed* checkpoint it regenerates `summary.json` if missing and exits
   (`recover_summary_from_checkpoint` :L1602).
8. **Initial validation at step 0** (fresh runs only): `evaluate` :L1007, metric logged, checkpoint
   saved as best.
9. **Training loop** (`while global_step < MAX_STEPS`): epoch rollover rebuilds the train loader with
   `epoch += 1` and `sampler_offset = 0`; linear LR warmup (`get_learning_rate` :L824 —
   `LEARNING_RATE * min((optimizer_steps+1)/WARMUP_STEPS, 1.0)`, then **constant**, no decay);
   `train_step` :L858 (fp16 autocast, cross-entropy computed in fp32, grad-clip 1.0 with
   `error_if_nonfinite=False` + explicit non-finite handling that verifies GradScaler actually reduced
   its scale, optimizer-skip detection); every `LOG_INTERVAL=50` steps a window-averaged metric record
   is appended to `metrics.jsonl`; every `EVAL_INTERVAL=200` steps (or final step) validation runs,
   best-loss tracking, metric logged; every `CHECKPOINT_INTERVAL=100` steps (or eval or final step) an
   atomic checkpoint is saved (`atomic_torch_save` :L1191 uses `tmp` + `os.replace`).
10. **Final summary** — `build_summary` :L1512 → `summary.json` (atomic write), final log block, cleanup.

**Config constants at top** (exact names/lines):
- Paths: `MODEL_ROOT = LABORATORY_ROOT / "architecture" / "jamshid_12m_v0_0_1"` :L35 (derived from
  `__file__`, not absolute); `DATASET_BUILDER_ROOT`/`DATASET_BUILDER_VERSION_ROOT` :L41/:L46;
  `DATA_DIR = Path(r"E:\Project\Jamshid\dataset\pre-training\tokenized_v1")` :L51 (the only absolute path);
  `RUN_DIR = VERSION_ROOT / "runs" / "jamshid_12m_v0_0_1" / "experiment_004"` :L55;
  `LATEST_CHECKPOINT = RUN_DIR / "latest.pt"` :L62; `BEST_CHECKPOINT = RUN_DIR / "best.pt"` :L63;
  `METRICS_PATH = RUN_DIR / "metrics.jsonl"` :L65; `LOG_PATH = RUN_DIR / "training.log"` :L66;
  `SUMMARY_PATH = RUN_DIR / "summary.json"` :L67. Model and dataloader modules are inserted into
  `sys.path` at :L120–131 after existence checks.
- Experiment: `RUN_NAME = "jamshid_12m_v0_0_1_experiment_004"` :L140; `SEED = 42` :L142;
  `MAX_STEPS = 1000` :L144; `BATCH_SIZE = 24` :L146; `CONTEXT_LENGTH = 512` :L147;
  `PRECISION = "fp16"` :L149; `NUM_WORKERS = 0` :L151; `PIN_MEMORY = True` :L152;
  `LEARNING_RATE = 3e-4` :L154; `WEIGHT_DECAY = 0.01` :L155; `WARMUP_STEPS = 100` :L157;
  `MAX_GRAD_NORM = 1.0` :L159; `EVAL_INTERVAL = 200` :L161; `EVAL_BATCHES = 64` :L165
  (None = whole split); `CHECKPOINT_INTERVAL = 100` :L167; `LOG_INTERVAL = 50` :L169;
  `VOCAB_SIZE = 8192` :L171; `EXPECTED_PARAMETERS = 11_705_856` :L172; `RESUME = True` :L177;
  `CHECKPOINT_VERSION = 2` :L179. Comment notes: no LR decay; LR warms up then stays constant.

**RUN CONFIG keys** (produced by `get_run_config` :L404–472; stored in every checkpoint and compared
for exact equality on resume):
`run_name`, `model` (asdict of `GPT2Config`), `expected_parameters`, `dataset_dir`,
`dataset_manifest_sha256`, `dataset_files` (train/validation `{file, size_bytes, sha256}`),
`code_fingerprints` (SHA-256 of `training_pilot.py`, `architecture/.../jamshid/model.py`,
`jamshid_dataloader.py` — `get_code_fingerprints` :L362), `runtime` (python, pytorch, cuda, gpu,
compute_capability, tf32_matmul, cudnn_tf32 — :L377), `precision`, `batch_size`, `context_length`,
`num_workers`, `pin_memory`, `max_steps`, `learning_rate`, `weight_decay`, `warmup_steps`,
`max_grad_norm`, `eval_interval`, `eval_batches`, `checkpoint_interval`, `log_interval`, `seed`,
`optimizer` ("AdamW"), `loss` ("CrossEntropyLoss"), `loss_semantics` (explanatory string:
DataLoader returns shifted X/Y; model receives X only; CE compares logits directly with Y).

**`ResumableRandomSampler`** (class at :L550–608, `Sampler[int]`):
- `__init__(data_source, seed, start_index=0)` validates `0 <= start_index <= len(data_source)`.
- `__iter__` creates a fresh `torch.Generator` seeded with `self.seed`, generates
  `torch.randperm(len(self.data_source), generator=generator)` and yields
  `indices[self.start_index:]`.
- `__len__` returns `len(data_source) - start_index`.
- Determinism: `create_train_loader` :L611 seeds it with `SEED + epoch`, so every epoch has a
  deterministic but *different* permutation; on resume the same permutation is regenerated and the
  first `sampler_offset` indices are skipped, reproducing the exact batch sequence.
- `sampler_offset` advances by `BATCH_SIZE` after every consumed batch — including GradScaler-skipped
  updates (`sampler_offset += BATCH_SIZE` :L2137, with the comment that the batch was consumed and
  must not repeat). It is stored in every checkpoint.
- The validation loader uses the same class with fixed seed `SEED + 99_999` and `start_index=0`
  (:L679), so validation order is identical at every evaluation; the DataLoader generator gets
  `SEED + epoch + 100_000` (train) / `SEED + 199_999` (validation).

**Exact metrics logged to `metrics.jsonl`** (each record gets `run_name` added by `log_metric` :L1460;
every line is `flush`+`fsync`ed):

- Training record (every 50 steps; :L2210–2232):
  `type="training"`, `global_step`, `optimizer_steps`, `epoch`, `sampler_offset`, `learning_rate`,
  `loss` (window mean), `gradient_norm` (window mean; `null` if every update in the window was
  skipped), `tokens_per_second` (window), `tokens_processed` (window), `grad_scaler_scale`,
  `skipped_updates` (cumulative), `elapsed_seconds` (window), `run_name`.
- Validation record (initial at step 0 :L1966 and every 200 steps :L2323):
  `type="validation"`, `global_step`, `optimizer_steps`, `best_validation_loss`, `improved`, plus the
  `evaluate()` dict: `batches`, `tokens`, `loss` (token-weighted mean CE), `perplexity`
  (`math.exp(loss)`, or `None` if loss ≥ 50), `elapsed_seconds`, `tokens_per_second`, `run_name`.

**`summary.json` fields** (`build_summary` :L1512–1600):
`version` (2), `run_name`, `model` → `{name: "Jamshid 12M v0.0.1", parameters, configuration (asdict of
GPT2Config)}`, `hardware` (from `inspect_hardware`: gpu, compute_capability, total_vram_bytes/mib,
cuda, pytorch, bf16_supported), `training` → `{completed, global_steps, successful_optimizer_steps,
skipped_updates, batch_size, context_length, precision, optimizer, learning_rate, weight_decay,
warmup_steps, best_validation_loss, last_validation_loss, elapsed_seconds}`, `memory` →
`{peak_allocated_bytes, peak_allocated_mib, peak_reserved_bytes, peak_reserved_mib}`,
`checkpoints` → `{latest, best}` (absolute paths), `metrics_file` (absolute path).

**Notable issues (pilot):**
- Resume requires *exact* `run_config` equality; the dict embeds GPU name, PyTorch/CUDA versions and
  TF32 flags, so the checkpoint cannot be resumed on a different GPU or after a PyTorch upgrade.
  This is deliberate reproducibility discipline, but it makes checkpoints machine-bound.
- `sampler_offset += BATCH_SIZE` assumes every yielded batch has exactly `BATCH_SIZE` rows — true
  here because `drop_last=True` and the collate function checks shapes, but it is an implicit contract.
- Validation loss is estimated from only `EVAL_BATCHES=64` batches (1,536 windows) during training;
  `full_validation.py` exists precisely to redo it on the whole split.
- One 2,531-line file contains paths, config, sampler, training, checkpointing, metrics and summary —
  monolithic but internally consistent and heavily defensive.

---

#### 2.3.2 `full_validation.py`

1. **Purpose.** Re-evaluates `experiment_004/best.pt` on the **entire** validation split with the same
   denominator convention as training (`total_loss / total_positions`) and additionally reports a
   "valid target" loss/perplexity (`/ valid tokens ≠ -100`); writes `full_validation.json`.
2. **Main entry points.** `main()` :L495; `run_validation` :L277; `load_model` :L157;
   `extract_state_dict` :L119; `create_validation_loader` :L215;
   `ResumableRandomSampler` :L87 — **copy-pasted duplicate** of `training_pilot.py`'s class
   (same logic: seeded `randperm`, slice from `start_index`).
3. **External dependencies.** `torch`, `torch.nn.functional`, `torch.utils.data` (`DataLoader`, `Sampler`).
   (stdlib: json, sys, time, pathlib.) Imports `jamshid` (`GPT2Config`, `GPT2Model`) and
   `jamshid_dataloader` (`load_metadata`, `JamshidU13Dataset`, `collate_token_windows`) via `sys.path`.
4. **Hardcoded paths / constants.**
   - `LABORATORY_ROOT = Path(r"E:\Project\Jamshid\laboratory")` :L18;
     `PROJECT_ROOT = Path(r"E:\Project\Jamshid")` :L22
   - `CHECKPOINT_PATH = Path(r"E:\Project\Jamshid\laboratory\training\v0.1"`
     `r"\runs\jamshid_12m_v0_0_1\experiment_004\best.pt")` :L26–28
   - `OUTPUT_PATH = ...experiment_004\full_validation.json` :L31–33
   - `BATCH_SIZE = 24` :L57; `NUM_WORKERS = 0` :L58; `EVAL_BATCHES = None` :L59; `SEED = 42` :L60;
     `CONTEXT_LENGTH = 512` :L61; `USE_FP16 = True` :L63; `DEVICE` = cuda-if-available :L65
   - Model architecture hardcoded at :L182–191:
     `GPT2Config(vocab_size=8192, n_positions=512, n_embd=256, n_layer=12, n_head=8, dropout=0.1,
     layer_norm_epsilon=1e-5, initializer_range=0.02)` — **not read from the checkpoint**
     (these literals are the only place the 12M geometry is spelled out in the training scripts).
   - `run_name` literal `"jamshid_12m_v0_0_1_experiment_004"` :L424.
5. **Data formats.** Consumes `best.pt` (torch checkpoint; `extract_state_dict` tries
   `model_state_dict`/`state_dict`/`model`/`model_weights`, then treats the dict itself as a
   state_dict; strips optional `_orig_mod.` prefixes) and the tokenized validation split;
   produces `full_validation.json` (`type: "matched_validation"`, checkpoint path, device, precision,
   validation block, performance block, hardware block).
6. **Notable issues.**
   - Duplicated sampler class (see 2).
   - Architecture hardcoded instead of restored from the checkpoint's stored config; `strict=True`
     `load_state_dict` would catch a mismatch, but the pattern invites drift.
   - `_orig_mod.` handling implies torch.compile checkpoints although the pilot never uses
     `torch.compile` — defensive dead path.
   - With `collate_token_windows` there are no `-100` targets, so `valid_target_loss` always equals
     `training_compatible_loss` — the extra metric is future-proofing, currently redundant.
   - Uses the *validation* sampler seed `SEED + 99_999` identical to the pilot, so the evaluation
     batch order matches training-time validation exactly (that is the point of "matched validation").

---

#### 2.3.3 `flash_attention_benchmark.py`

1. **Purpose.** Micro-benchmark of torch SDPA backends — `automatic` vs forced
   `SDPBackend.FLASH_ATTENTION` — at the exact Jamshid 12M attention shape
   (B=24, H=8, S=512, D=32, fp16, causal, dropout 0.1): forward/backward timing via CUDA events over
   100 steps after 30 warm-up, peak memory, finiteness checks, plus a `torch.profiler` pass to
   identify the actual SDPA kernel chosen. Writes `flash_attention_benchmark.json` (this file exists
   in the scripts directory).
2. **Main entry points.** `main()` :L358; `benchmark_backend` :L153; `profile_backend` :L286;
   `run_sdpa` :L113; `training_step` :L136; `create_inputs` :L74; `print_environment` :L41.
3. **External dependencies.** `torch` (`nn.functional`, `torch.nn.attention.SDPBackend/sdpa_kernel`,
   `torch.profiler`). (stdlib: gc, json, `time` — imported at :L6 but unused (timing uses CUDA events),
   pathlib.)
4. **Hardcoded paths / constants.**
   - `BATCH_SIZE = 24` :L20; `NUM_HEADS = 8` :L21; `SEQ_LENGTH = 512` :L22; `HEAD_DIM = 32` :L23
   - `DTYPE = torch.float16` :L25; `DROPOUT = 0.1` :L26; `IS_CAUSAL = True` :L27
   - `WARMUP_STEPS = 30` :L29; `BENCHMARK_STEPS = 100` :L30; `DEVICE = torch.device("cuda")` :L32
   - `OUTPUT_PATH = Path(__file__).parent / "flash_attention_benchmark.json"` :L34
5. **Data formats.** No external inputs (synthetic `torch.randn` q/k/v, seed 42); produces
   `flash_attention_benchmark.json` (`environment`, `benchmarks{automatic, flash}` with per-step
   ms and `positions_per_second`, `profiles` (matched SDPA kernel events), `comparison`
   with `automatic_over_flash_speedup` and `flash_faster`).
6. **Notable issues.**
   - Objective is synthetic (`output.float().square().mean()`), not a model loss — fine for a kernel
     benchmark, meaningless as a quality metric.
   - Dropout 0.1 is enabled during timing (matches training config; adds RNG kernel cost — deliberate).
   - Dead import `time`.
   - Profiler pass profiles a single step.

---

#### 2.3.4 `flash_attention_test.py`

1. **Purpose.** Minimal standalone compatibility check that forced Flash Attention works with
   backward at the Jamshid shape, then that automatic SDPA works. Console output only; superseded by
   `flash_attention_benchmark.py`.
2. **Main entry points.** None — module-level script; `assert torch.cuda.is_available()` at :L18.
3. **External dependencies.** `torch`, `torch.nn.functional`,
   `torch.nn.attention` (`SDPBackend`, `sdpa_kernel`).
4. **Hardcoded paths / constants.** `BATCH_SIZE = 24` :L11; `N_HEADS = 8` :L12; `SEQ_LEN = 512` :L13;
   `HEAD_DIM = 32` :L14; `DEVICE = "cuda"` :L16; `DTYPE = torch.float16` :L17.
5. **Data formats.** None (synthetic tensors); stdout only.
6. **Notable issues.** Hard `assert` (no graceful message on CPU-only machines); no persistence of
   results; kept in the repo although `flash_attention_benchmark.py` covers and extends it.

---

## 3. Shared dependency: `laboratory/dataset_builder/v0.1/jamshid_dataloader.py` (821 LOC)

Not in the requested list, but imported by `training_preflight.py`, `benchmark_dataloader.py`,
`training_pilot.py` and `full_validation.py`, so it is summarized for completeness:

- **Contents.** `load_metadata` :L79 (validates `manifest.json` + `verification_report.json`:
  format `"jamshid-u13-bitpacked-v1"`, bit width 13, vocab 8192, eos 8191, per-split
  `verified`/`sha256_matches`/`padding_bits_valid`, token-count agreement); `JamshidU13Dataset` :L177
  (memmaps the `.u13` file as uint8, decodes 13-bit LSB-first windows of `context_length + 1` tokens
  vectorized over a whole batch via `__getitems__`, validates file size against
  `tokens*13+7)//8`, pickling-safe `__getstate__`); `collate_token_windows` :L482 (stacks `[B,513]`
  windows → int64 `x = tokens[:, :-1]`, `y = tokens[:, 1:]`); `seed_worker` :L524;
  `create_dataloaders` :L535 (per-split loaders, train shuffled+drop_last, block-count cross-check
  against the manifest); `smoke_test` :L679 (shape/dtype/ID-range/shift assertions).
- **Constants.** `DATA_DIR = Path(r"E:\Project\Jamshid\dataset\pre-training\tokenized_v1")` :L20;
  `BIT_WIDTH = 13` :L27; `VOCAB_SIZE = 8192` :L30; `EOS_ID = 8191` :L31; `BATCH_SIZE = 24` :L33;
  `NUM_WORKERS = 8` :L34; `PREFETCH_FACTOR = 3` :L35; `PIN_MEMORY = True` :L37;
  `RANDOM_SEED = 42` :L39; `EXPECTED_FORMAT = "jamshid-u13-bitpacked-v1"` :L41.
- **Issues.** Module-level `logging.basicConfig` side effect; the *fourth* implementation of the 13-bit
  decoder (canonical one, but the other three copies were never removed); `BATCH_SIZE`/`NUM_WORKERS`
  defaults here differ from what `training_pilot.py` uses (24/0 — pilot defines its own).

---

## 4. Tokenizer artifact: `laboratory/tokenizer/v0.1/models/Jamshid_v0.0.2_8k/tokenizer_config.json`

Hugging Face export next to the native `hekmat.htok` (63,529 bytes), `tokenizer.json` (447,996 bytes)
and `special_tokens_map.json` (64 bytes). This is the tokenizer version hardcoded into
`dataset_builder/v0.1/tokenize_corpus.py:TOKENIZER_PATH`, i.e. the one that produced the
`tokenized_v1` dataset used by all training scripts.

Summary of the JSON (verified at byte level; some values display-masked as `[redacted]` in tool
output, see the verification note at the top):

- `tokenizer_class`: `"PreTrainedTokenizerFast"`
- `model_max_length`: `1000000000000000019884624838656` (the HF default sentinel ≈ 2^100 — i.e. unset)
- `clean_up_tokenization_spaces`: `false`
- `add_prefix_space`: `false`
- `eos_token`: `"<|endoftext|>"`
- `bos_token`: `"<|endoftext|>"` (same string reused; note the pipeline never inserts BOS —
  `tokenize_corpus.py` documents `automatic_bos: false` and manual EOS only)
- `unk_token`: `null`; `pad_token`: `null` (consistent with the packed-stream format: no padding)

---

## 5. Benchmark reports: `laboratory/tokenizer/v0.1/reports/*.json` (9 files, one line each)

All "benchmark" files were produced by `benchmark_tokenizer.py` (13/13 functional tests pass in every
one; `normalization = 207` is the integer flag value of Hekmat's `PERSIAN_FULL`); the two "analysis"
files were produced by `tokenize_dataset.py`. Compression figures are chars-per-token (fertility);
Persian bytes/token are higher simply because Persian UTF-8 uses ~2 bytes/char.

1. `Jamshid_12k_benchmark_on_culturax_corpus_EN.json` — `mixed_12k` tokenizer (12,288 vocab) on the
   CulturaX **English** benchmark corpus (162,785 lines / 35.0M chars): 3.415 chars/token,
   3.43 bytes/token, encode ≈ 16.5M chars/s.
2. `Jamshid_12k_benchmark_on_culturax_corpus_FA.json` — same 12k tokenizer on CulturaX **Persian**
   (169,170 lines / 28.8M chars): 3.704 chars/token, 6.58 bytes/token.
3. `Jamshid_12k_benchmark_on_fineweb_corpus_EN.json` — 12k tokenizer on FineWeb **English**
   (177,940 lines / 36.2M chars): 3.563 chars/token.
4. `Jamshid_12k_benchmark_on_finewiki_corpus_EN.json` — 12k tokenizer on FineWiki **English**
   (410,057 lines / 49.6M chars): 3.763 chars/token.
5. `Jamshid_12k_benchmark_on_naab_corpus_FA.json` — 12k tokenizer on Naab **Persian**
   (10,000 lines / 0.29M chars): 3.073 chars/token, 5.58 bytes/token.
6. `Jamshid_v0.0.1_8k_culturax_analysis.json` — `Jamshid_v0.0.1_8k` (8,192 vocab) **analysis** on
   `corpus/culturax_persian.txt` (4,058,692 lines / 709.4M chars / 208.7M tokens): 3.399 chars/token,
   6.04 bytes/token, vocabulary coverage 99.56 %.
7. `Jamshid_v0.0.1_8k_zoomit_analysis.json` — same 8k tokenizer **analysis** on
   `corpus/zoomit_persian_corpus.txt` (2,599,961 lines / 534.3M chars / 131.7M tokens):
   4.055 chars/token, 7.32 bytes/token, coverage 99.23 % (its own training domain → best fertility).
8. `zoomit_persian_8k_on_cultrurax_benchmark.json` — `zoomit_persian_8k` (8,192 vocab,
   Zoomit-only training) on the CulturaX Persian benchmark (169,170 lines): 3.404 chars/token,
   6.05 bytes/token. *(Filename contains the typo "cultrurax".)*
9. `zoomit_persian_8k_on_naab_benchmark.json` — `zoomit_persian_8k` on the Naab Persian benchmark
   (10,000 lines): 2.667 chars/token, 4.84 bytes/token — the worst fertility in the set,
   i.e. the Zoomit-only vocabulary degrades most on out-of-domain general Persian (Naab).

Comparison takeaways (from the numbers above): the mixed 12k tokenizer beats both 8k models on
English (3.42–3.76 chars/token) and beats `zoomit_persian_8k` on both Persian benchmarks
(3.70 vs 3.40 on CulturaX; 3.07 vs 2.67 on Naab); domain match matters — every tokenizer scores
best on content similar to its training corpus (zoomit 8k: 4.06 on its own Zoomit corpus).

---

## 6. Cross-cutting findings

1. **Duplication is the dominant structural issue.**
   - `download_datasets.py` vs `download_benchmark_datasets.py`: ~700 near-identical lines
     (manifest/recovery/write_batch/stream logic); behavioral difference only in limits, shard paths,
     output dir, and the hard `HF_TOKEN` requirement.
   - The 13-bit packed-stream decoder exists in **four** places:
     `tokenize_corpus.py:pack_u13/unpack_u13_bytes` (:L213/:L304), `verify_tokenized.py:unpack_from_file`
     (:L45), `jamshid_dataloader.py:_decode_indices` (:L177 class), plus the unused-for-production
     `read_u13_slice` (:L368, comment "useful for the future PyTorch Dataset" :L376).
   - `ResumableRandomSampler` duplicated in `training_pilot.py`:L550 and `full_validation.py`:L87.
   - `json_safe`/`read_corpus` duplicated in `tokenize_dataset.py` and `benchmark_tokenizer.py`.
2. **Hardcoded absolute Windows paths** in 6 dataset_builder scripts
   (`E:\Project\Jamshid\dataset\pre-training`), `full_validation.py` (checkpoint + roots), and
   `training_preflight.py` — which additionally uses an **all-caps variant**
   (`E:\PROJECT\JAMSHID\LABORATORY\ARCHITECTURE\JAMSHID_12M_V0_0_1`) that only works because NTFS is
   case-insensitive. The two download scripts use **CWD-relative** `OUTPUT_DIR` instead — running them
   from another directory silently forks the dataset tree. `training_pilot.py` is the only training
   script that derives its roots from `__file__`.
3. **Naming is misleading in several places.**
   - `tokenizer/v0.1/tokenize_dataset.py` analyzes; it does not tokenize (that is
     `dataset_builder/v0.1/tokenize_corpus.py`).
   - Stale docstring references a non-existent `analyze_dataset_tokenization.py`;
     report filename typo `…on_cultrurax_benchmark.json`;
     `train_tokenizer.py` default name `persian_32k` with default vocab 8192;
     the "12M" model is exactly 11,705,856 parameters.
4. **Dead code / dead imports (verified).** `build_corpus.py`:L164–166 no-op containment check;
   `zoomit_source_audit.py`:L510–513 meaningless `if … pass` over a cumulative counter;
   `benchmark_dataloader.py` imports `BATCH_SIZE` then shadows it with `BATCH_SIZE = 8` (:L34) and
   imports `RANDOM_SEED` unused; `benchmark_tokenizer.py` imports `math` (:L25) and `os` (:L26) unused;
   `flash_attention_benchmark.py` imports `time` (:L6) unused; `inspect_dataset.py` imports `random`
   (:L4) unused; `parquet_inspector.py` omits `train_00002.parquet` from its file list.
5. **The data pipeline is engineering-strong where it counts.** SHA-256 fingerprints of tokenizer,
   manifests and code; atomic writes (`tmp` + `os.replace` + `fsync`) for checkpoints/manifests;
   refuse-to-overwrite guards; a mandatory verification gate before training; metrics reconciliation on
   resume; EOS accounting asserted at every level. The main fragility is that `training_pilot.py`
   embeds hardware/runtime details in `run_config` and refuses resume on any change — checkpoints are
   machine-bound by design.
6. **No hardcoded secrets.** The HF token is read from the environment
   (`HF_TOKEN = os.getenv("HF_TOKEN")`) and passed as `token=HF_TOKEN`
   (`download_datasets.py`:L471/:L481, `download_benchmark_datasets.py`:L416/:L426).
   Apparent `[redacted]` strings in some tool output were display masking, not file content (verified
   at byte level).
7. **Line-oriented corpus assumption is implicit and fragile.** `build_corpus.py` writes
   documents separated by blank lines, but `tokenize_dataset.py`/`benchmark_tokenizer.py` treat every
   non-empty *line* as a sample; multi-line documents (Zoomit articles certainly contain newlines)
   are silently split. The main training pipeline avoids this entirely by tokenizing directly from
   Parquet — the legacy .txt corpus path is the risky one.

---

## 7. Suggested next steps (out of scope for this read-only audit)

- Consolidate the four 13-bit codecs into `jamshid_dataloader.py` (or a small `jamshid_u13` module)
  and re-verify via `verify_tokenized.py`.
- Merge the two download scripts behind a parameter (limits/shards/output-dir/token-policy).
- Replace absolute paths with workspace-relative or config-file paths; fix the all-caps path in
  `training_preflight.py`; make download output dirs script-relative.
- Delete or archive `parquet_inspector.py` and `flash_attention_test.py`;
  rename `tokenize_dataset.py` (e.g. `analyze_tokenization.py`) and fix its docstring.
- Carry the pipeline's fingerprint/atomic-write discipline forward when drafting
  `LABORATORY_AUDIT.md`.
