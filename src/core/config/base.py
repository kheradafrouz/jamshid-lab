"""Dataclass configuration system for jamshid_lab.

Configuration is split into three layers:

1. :class:`ModelConfig` -- architecture definition (one per architecture key).
2. :class:`DataConfig` -- dataset location, packing format and batching.
3. :class:`TrainingConfig` / :class:`EvalConfig` -- optimization, logging,
   checkpoints and evaluation behaviour.

They are grouped by :class:`ExperimentConfig`, which is what experiment TOML
files contain and what gets snapshotted into every experiment directory.

The defaults describe the *research regime* of the project: vocab 8192,
context 512, ~11.7M trainable parameters (the GPT-2 baseline budget).
"""

from __future__ import annotations

import dataclasses
import math
import os
from dataclasses import dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------


@dataclass
class ModelConfig:
    """Architecture configuration shared by all models.

    Per-architecture fields are simply left at values that do not influence
    architectures which do not use them (e.g. ``mamba_d_state`` is ignored by
    the GPT-2 baseline). The factory validates which fields are *required*
    for the selected architecture.
    """

    # Registry key: baseline | mamba_gqa | deltanet_gqa_mamba | conv_mamba_gqa
    # | retnet_mamba | pure_mamba | dpgm_hybrid
    architecture: str = "baseline"

    # Execution backend
    # torch = native PyTorch implementation
    # triton = Triton-accelerated implementation
    backend: str = "torch"

    # Global shape
    vocab_size: int = 8192
    context_length: int = 512
    d_model: int = 256
    dropout: float = 0.1
    initializer_range: float = 0.02
    weight_tying: bool = True

    # Layer composition -----------------------------------------------------
    # Total number of blocks. For hybrids, `special_layers` positions come
    # from `gqa_layers` / `conv_layers` / `dualpath_layers` indices; all other
    # layer indices are recurrent (mamba / deltanet / retnet) blocks according
    # to the architecture.
    n_layer: int = 12
    # Attention hybrid layers (A, B, C, F). Empty for baseline/D/E.
    gqa_layers: list[int] = field(default_factory=list)
    # Explicit recurrent (Mamba) layer indices (B, C, D, F); architectures
    # whose non-special layers are all Mamba (A, E) may leave this empty.
    mamba_layers: list[int] = field(default_factory=list)
    # Gated short-convolution layers (C dual use, F dual-path handled separately).
    conv_layers: list[int] = field(default_factory=list)
    # Dual-path (mamba + conv gated parallel) layers (F only).
    dualpath_layers: list[int] = field(default_factory=list)

    # Attention / GQA --------------------------------------------------------
    n_head: int = 8
    n_kv_head: int = 4
    rope_theta: float = 10000.0
    sliding_window: int = 0  # 0 = full attention; >0 = sliding window (F)
    attn_bias: bool = False  # bias on q/k/v/o projections (RMSNorm convention: False)

    # Feed-forward -----------------------------------------------------------
    ffn_hidden: int = 1024
    ffn_type: str = "swiglu"  # swiglu | gelu (gelu used by the baseline)

    # Normalization ----------------------------------------------------------
    norm_type: str = "rmsnorm"  # rmsnorm | layernorm
    layer_norm_epsilon: float = 1e-5
    rms_norm_epsilon: float = 1e-6

    # Mamba (S6 selective state space) ---------------------------------------
    mamba_expand: int = 2
    mamba_d_state: int = 16
    mamba_d_conv: int = 4
    mamba_dt_rank: int = 16  # 0 => ceil(d_model / 16)
    mamba_dt_min: float = 0.001
    mamba_dt_max: float = 0.1

    # Gated DeltaNet ----------------------------------------------------------
    deltanet_heads: int = 4
    deltanet_head_dim: int = 64

    # RetNet ------------------------------------------------------------------
    retnet_heads: int = 8
    retnet_decay_base: float = 2.0  # gamma_h = 1 - base ** -(5 + h)

    # Gated short convolution --------------------------------------------------
    conv_kernel: int = 4
    conv_bias: bool = True

    # Parameter budget (strict; all parameters including tied embeddings) ------
    max_parameters: int = 12_000_000

    # Explicit sequence-operator schedule (used by Models G and H; empty for
    # architectures whose layer assignments come from the index lists above).
    layer_schedule: list[str] = field(default_factory=list)

    # Positional encoding / attention options ---------------------------------
    position_encoding: str = ""  # "" = architecture default ("learned" or "rope")
    head_dim: int = 0  # 0 => d_model // n_head
    partial_rotary_factor: float = 1.0  # 1.0 = full RoPE
    global_rope_theta: float = 0.0  # 0 => rope_theta
    sliding_rope_theta: float = 0.0  # 0 => rope_theta
    qk_norm: bool = False
    attn_gate: bool = False
    use_sandwich_norm: bool = False

    # Baseline (GPT-2) aliases kept for legacy-checkpoint compatibility
    # Zero means "inherit from the canonical fields". This avoids a tiny
    # d_model/context_length being silently overridden by legacy defaults.
    n_positions: int = 0
    n_embd: int = 0
    layer_norm_epsilon_legacy: float = 1e-5

    def __post_init__(self) -> None:
        # Config objects are valid immediately after construction; callers
        # loading overrides can still call resolve()/validate() afterwards.
        self.resolve()
        self.validate()

    def resolve(self) -> "ModelConfig":
        """Fill derived fields (must be called after loading from TOML)."""
        if self.mamba_dt_rank <= 0:
            self.mamba_dt_rank = max(1, -(-self.d_model // 16))
        if self.n_positions <= 0:
            self.n_positions = self.context_length
        if self.n_embd <= 0:
            self.n_embd = self.d_model
        return self

    def validate(self) -> None:
        numeric_values = (
            self.dropout, self.initializer_range, self.rope_theta,
            self.layer_norm_epsilon, self.rms_norm_epsilon,
            self.mamba_dt_min, self.mamba_dt_max, self.retnet_decay_base,
        )
        if not all(math.isfinite(float(value)) for value in numeric_values):
            raise ValueError("Model floating-point settings must be finite")
        
        # Backend validation
        allowed_backends = {"torch", "triton"}

        if self.backend not in allowed_backends:
            raise ValueError(
                f"Unknown backend: {self.backend!r}. "
                f"Supported backends: {sorted(allowed_backends)}"
            )
        
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")
        if self.context_length <= 0 or self.context_length > 1_000_000:
            raise ValueError("context_length must be positive and sane")
        if self.d_model <= 0 or self.n_layer <= 0:
            raise ValueError("d_model and n_layer must be positive")
        if self.n_head <= 0 or self.n_kv_head <= 0:
            raise ValueError("n_head and n_kv_head must be positive")
        if self.n_head % self.n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head")
        if self.ffn_hidden <= 0 or self.initializer_range <= 0:
            raise ValueError("ffn_hidden and initializer_range must be positive")
        if self.n_positions < 0 or self.n_embd < 0:
            raise ValueError("legacy dimensions cannot be negative")
        if self.rope_theta <= 0 or self.sliding_window < 0:
            raise ValueError("rope_theta must be positive and sliding_window non-negative")
        if self.layer_norm_epsilon <= 0 or self.rms_norm_epsilon <= 0:
            raise ValueError("normalization epsilons must be positive")
        if self.conv_kernel <= 0:
            raise ValueError("conv_kernel must be positive")
        if self.max_parameters <= 0:
            raise ValueError("max_parameters must be positive")
        if not math.isfinite(float(self.partial_rotary_factor)) or not 0.0 < self.partial_rotary_factor <= 1.0:
            raise ValueError("partial_rotary_factor must be in (0, 1]")
        if self.global_rope_theta < 0 or self.sliding_rope_theta < 0:
            raise ValueError("RoPE theta values cannot be negative")
        if self.head_dim < 0:
            raise ValueError("head_dim cannot be negative")
        if self.head_dim > 0 and self.d_model % self.head_dim != 0:
            raise ValueError("d_model must be divisible by head_dim")
        if self.layer_schedule:
            allowed_ops = {
                "conv", "sliding_attention", "full_attention", "gqa", "mamba",
                "deltanet", "retnet", "dualpath", "gqa_window", "gqa_global",
            }
            unknown_ops = set(self.layer_schedule) - allowed_ops
            if unknown_ops:
                raise ValueError(f"Unknown layer_schedule operators: {sorted(unknown_ops)}")
            if len(self.layer_schedule) != self.n_layer:
                raise ValueError(
                    f"layer_schedule has {len(self.layer_schedule)} entries but n_layer={self.n_layer}"
                )
        if self.position_encoding not in ("", "learned", "rope", "partial_rope", "hybrid"):
            raise ValueError("position_encoding must be learned, rope, partial_rope or hybrid")
        if self.mamba_expand <= 0 or self.mamba_d_state <= 0 or self.mamba_d_conv <= 0:
            raise ValueError("Mamba expansion/state/convolution dimensions must be positive")
        if self.mamba_dt_rank <= 0:
            raise ValueError("mamba_dt_rank must be positive after resolution")
        if self.mamba_dt_min <= 0 or self.mamba_dt_max <= self.mamba_dt_min:
            raise ValueError("Mamba dt range must satisfy 0 < dt_min < dt_max")
        if self.deltanet_heads <= 0 or self.deltanet_head_dim <= 0:
            raise ValueError("DeltaNet head dimensions must be positive")
        if self.retnet_heads <= 0 or self.retnet_decay_base <= 1.0:
            raise ValueError("RetNet heads must be positive and decay_base > 1")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.architecture != "baseline" and self.d_model % self.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        if self.architecture in (
            "mamba_gqa", "deltanet_gqa_mamba", "conv_mamba_gqa", "dpgm_hybrid"
        ) and (self.d_model // self.n_head) % 2 != 0:
            raise ValueError("GQA head dimension must be even for rotary position embeddings")
        if self.architecture == "baseline":
            if self.n_embd % self.n_head != 0:
                raise ValueError("n_embd must be divisible by n_head")
        if self.architecture == "deltanet_gqa_mamba":
            if self.d_model != self.deltanet_heads * self.deltanet_head_dim:
                raise ValueError(
                    "deltanet_heads * deltanet_head_dim must equal d_model "
                    "for deltanet_gqa_mamba"
                )
        if self.architecture == "retnet_mamba" and self.d_model % self.retnet_heads != 0:
            raise ValueError("d_model must be divisible by retnet_heads for retnet_mamba")
        if self.architecture in ("lfm3", "gated_conv_hybrid"):
            effective_head_dim = self.head_dim or (self.d_model // self.n_head)
            if self.head_dim and self.n_head * self.head_dim != self.d_model and self.architecture == "lfm3":
                # LFM3 uses an explicit head_dim that may differ from d_model // n_head.
                pass
            if effective_head_dim % 2 != 0:
                raise ValueError("head dimension must be even for rotary position embeddings")
        if self.architecture == "lfm3":
            rotary_dims = int(round((self.head_dim or (self.d_model // self.n_head)) * self.partial_rotary_factor))
            if rotary_dims % 2 != 0 or rotary_dims <= 0:
                raise ValueError("partial rotary dimensions must be a positive even number")
        if self.ffn_type not in ("swiglu", "gelu"):
            raise ValueError("ffn_type must be 'swiglu' or 'gelu'")
        if self.norm_type not in ("rmsnorm", "layernorm"):
            raise ValueError("norm_type must be 'rmsnorm' or 'layernorm'")
        seen: set[int] = set()
        for name, layers in (
            ("gqa_layers", self.gqa_layers),
            ("mamba_layers", self.mamba_layers),
            ("conv_layers", self.conv_layers),
            ("dualpath_layers", self.dualpath_layers),
        ):
            for idx in layers:
                if not 0 <= idx < self.n_layer:
                    raise ValueError(f"{name} index {idx} outside [0, {self.n_layer})")
                if idx in seen:
                    raise ValueError(f"layer {idx} assigned more than once")
                seen.add(idx)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        allowed = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown model config fields: {sorted(unknown)}")
        cfg = cls(**{k: v for k, v in data.items() if k in allowed})
        return cfg.resolve()


# ---------------------------------------------------------------------------
# Data configuration
# ---------------------------------------------------------------------------


@dataclass
class DataConfig:
    """Data pipeline configuration.

    ``dataset_dir`` points at a directory holding the packed u13 token stream
    (``train.u13`` / ``validation.u13`` / ``test.u13``) plus ``manifest.json``
    and ``verification_report.json``. When ``synthetic.enabled`` is true, the
    u13 dataset is bypassed and a deterministic synthetic dataset is used
    instead (smoke tests; no on-disk corpus required).
    """

    dataset_dir: str = field(
        default_factory=lambda: os.environ.get("JAMSHID_DATASET_DIR", "data/tokenized")
    )
    # Direct split paths (alternative to dataset_dir + manifest).
    train_data: str = ""
    validation_data: str = ""
    tokenizer_path: str = ""
    data_format: str = "u13"
    pack_sequences: bool = True
    shuffle: bool = True
    # When > 0, restrict each split to at most this many tokens (pilot smoke
    # runs on real data; the manifest token counts are *not* modified).
    max_tokens_per_split: int = 0
    context_length: int = 512
    # Stride between consecutive windows. Default: context_length
    # (non-overlapping blocks, matching the manifest's block accounting).
    stride: int = 0  # 0 => context_length
    train_batch_size: int = 24
    eval_batch_size: int = 32
    num_workers: int = 0
    prefetch_factor: int = 2
    pin_memory: bool = True
    seed: int = 42
    vocab_size: int = 8192
    eos_id: int = 8191
    validate_manifest: bool = True  # enforce manifest + verification checks

    # Synthetic dataset (smoke tests)
    synthetic_enabled: bool = False
    synthetic_n_samples: int = 2048
    synthetic_seq_len: int = 128
    synthetic_vocab_size: int = 1024
    synthetic_pattern: str = "markov"  # markov | zipf | repeat
    synthetic_seed: int = 7

    def resolve(self) -> "DataConfig":
        if self.stride <= 0:
            self.stride = self.context_length
        if self.synthetic_enabled:
            # Synthetic mode uses its own vocabulary everywhere.
            self.vocab_size = self.synthetic_vocab_size
            self.eos_id = self.synthetic_vocab_size - 1
        self.validate()
        return self

    def validate(self) -> None:
        if not str(self.dataset_dir).strip():
            raise ValueError("dataset_dir must not be empty")
        if self.context_length <= 0:
            raise ValueError("data context_length must be positive")
        if self.stride <= 0 or self.stride > self.context_length + 1:
            raise ValueError("stride must be positive and no larger than context_length + 1")
        if self.max_tokens_per_split < 0:
            raise ValueError("max_tokens_per_split cannot be negative")
        if self.train_batch_size <= 0 or self.eval_batch_size <= 0:
            raise ValueError("train/eval batch sizes must be positive")
        if self.seed < 0 or self.synthetic_seed < 0:
            raise ValueError("data and synthetic seeds must be non-negative")
        if self.num_workers < 0 or self.prefetch_factor <= 0:
            raise ValueError("num_workers must be non-negative and prefetch_factor positive")
        if self.vocab_size < 2 or not 0 <= self.eos_id < self.vocab_size:
            raise ValueError("vocab_size/eos_id are inconsistent")
        if self.data_format not in ("u13", "synthetic"):
            raise ValueError("data_format must be 'u13' or 'synthetic'")
        if bool(self.train_data) != bool(self.validation_data):
            raise ValueError("train_data and validation_data must be provided together")
        if self.synthetic_enabled:
            if self.synthetic_n_samples < self.train_batch_size:
                raise ValueError("synthetic_n_samples must be at least train_batch_size")
            if self.synthetic_n_samples <= 0:
                raise ValueError("synthetic_n_samples must be positive")
            if self.synthetic_seq_len < 2:
                raise ValueError("synthetic_seq_len must be at least 2")
            if self.synthetic_vocab_size < 4:
                raise ValueError("synthetic_vocab_size must be at least 4")
            if self.synthetic_pattern not in ("markov", "zipf", "repeat"):
                raise ValueError("synthetic_pattern must be markov, zipf or repeat")
    
    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------------


@dataclass
class TrainingConfig:
    """Optimization, precision, checkpointing and logging configuration."""

    max_steps: int = 1000
    max_tokens: int = 0  # 0 => step-count horizon only
    grad_accum_steps: int = 1
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.95)
    adam_eps: float = 1e-8
    warmup_steps: int = 100
    scheduler: str = "cosine"  # cosine | constant
    min_lr_ratio: float = 0.1
    grad_clip: float = 1.0
    precision: str = "auto"  # auto | fp32 | fp16 | bf16
    gradient_checkpointing: bool = False
    seed: int = 42
    device: str = "auto"  # auto | cuda | cpu

    val_interval: int = 100
    val_batches: int = 50  # 0 => full validation split
    log_interval: int = 10

    ckpt_interval: int = 100
    keep_last_k: int = 2  # rolling checkpoints; 0 = disable rolling snapshots
    save_best: bool = True

    # Early stopping on validation loss (0/None = disabled)
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 0.0

    def resolve(self) -> "TrainingConfig":
        if isinstance(self.betas, list):
            if len(self.betas) != 2:
                raise ValueError("betas must contain exactly two values")
            self.betas = (float(self.betas[0]), float(self.betas[1]))
        self.validate()
        return self

    def validate(self) -> None:
        float_values = (
            self.learning_rate, self.weight_decay, self.adam_eps,
            self.min_lr_ratio, self.grad_clip, self.early_stopping_min_delta,
            *self.betas,
        )
        if not all(math.isfinite(float(value)) for value in float_values):
            raise ValueError("Training floating-point settings must be finite")
        if self.max_steps <= 0 or self.grad_accum_steps <= 0:
            raise ValueError("max_steps and grad_accum_steps must be positive")
        if self.max_tokens < 0:
            raise ValueError("max_tokens cannot be negative")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.adam_eps <= 0:
            raise ValueError("learning_rate/adam_eps must be positive and weight_decay non-negative")
        if len(self.betas) != 2 or any(not 0.0 <= beta < 1.0 for beta in self.betas):
            raise ValueError("AdamW betas must each be in [0, 1)")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps cannot be negative")
        if self.scheduler not in ("cosine", "constant"):
            raise ValueError("scheduler must be 'cosine' or 'constant'")
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must be in [0, 1]")
        if self.grad_clip < 0:
            raise ValueError("grad_clip cannot be negative")
        if self.precision not in ("auto", "fp32", "fp16", "bf16"):
            raise ValueError("precision must be auto, fp32, fp16 or bf16")
        if self.device not in ("auto", "cpu", "cuda") and not self.device.startswith("cuda:"):
            raise ValueError("device must be auto, cpu, cuda or cuda:<index>")
        if self.val_interval <= 0 or self.log_interval <= 0:
            raise ValueError("val_interval and log_interval must be positive")
        if self.val_batches < 0 or self.ckpt_interval < 0 or self.keep_last_k < 0:
            raise ValueError("val_batches, ckpt_interval and keep_last_k cannot be negative")
        if self.early_stopping_patience < 0 or self.early_stopping_min_delta < 0:
            raise ValueError("early-stopping settings cannot be negative")
        if self.early_stopping_min_delta != self.early_stopping_min_delta:
            raise ValueError("early_stopping_min_delta must be finite")


# ---------------------------------------------------------------------------
# Evaluation configuration
# ---------------------------------------------------------------------------


@dataclass
class EvalConfig:
    """Evaluation and generation configuration."""

    eval_split: str = "validation"  # validation | test
    eval_batches: int = 0  # 0 => full split
    benchmark_seq_len: int = 512
    benchmark_batch_size: int = 8
    benchmark_warmup_steps: int = 5
    benchmark_steps: int = 20

    generation_enabled: bool = True
    generation_prompt: str = ""
    generation_max_new_tokens: int = 64
    generation_temperature: float = 1.0
    generation_top_k: int = 50
    generation_seed: int = 1234

    def resolve(self) -> "EvalConfig":
        self.validate()
        return self

    def validate(self) -> None:
        if not math.isfinite(float(self.generation_temperature)):
            raise ValueError("generation_temperature must be finite")
        if self.eval_split not in ("validation", "test"):
            raise ValueError("eval_split must be validation or test")
        if self.eval_batches < 0:
            raise ValueError("eval_batches cannot be negative")
        if self.benchmark_seq_len <= 0 or self.benchmark_batch_size <= 0:
            raise ValueError("benchmark sequence length and batch size must be positive")
        if self.benchmark_warmup_steps < 0 or self.benchmark_steps <= 0:
            raise ValueError("benchmark warmup must be non-negative and steps positive")
        if self.generation_max_new_tokens < 0 or self.generation_temperature < 0:
            raise ValueError("generation token count and temperature cannot be negative")
        if self.generation_top_k < 0:
            raise ValueError("generation_top_k cannot be negative")
        if self.generation_temperature < 0:
            raise ValueError("generation_temperature cannot be negative")


# ---------------------------------------------------------------------------
# Benchmarking configuration
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkConfig:
    """Performance benchmark configuration (no training required)."""

    warmup_iterations: int = 2
    measurement_iterations: int = 5
    batch_sizes: list[int] = field(default_factory=lambda: [4])
    sequence_lengths: list[int] = field(default_factory=lambda: [128])
    precision: str = "auto"
    device: str = "auto"
    measure_memory: bool = True
    repetitions: int = 1

    def resolve(self) -> "BenchmarkConfig":
        self.validate()
        return self

    def validate(self) -> None:
        if self.warmup_iterations < 0 or self.measurement_iterations <= 0:
            raise ValueError("warmup_iterations must be non-negative and measurement_iterations positive")
        if not self.batch_sizes or any(int(b) <= 0 for b in self.batch_sizes):
            raise ValueError("batch_sizes must contain positive integers")
        if not self.sequence_lengths or any(int(s) <= 0 for s in self.sequence_lengths):
            raise ValueError("sequence_lengths must contain positive integers")
        if self.precision not in ("auto", "fp32", "fp16", "bf16"):
            raise ValueError("benchmark precision must be auto, fp32, fp16 or bf16")
        if self.device not in ("auto", "cpu", "cuda") and not str(self.device).startswith("cuda:"):
            raise ValueError("benchmark device must be auto, cpu, cuda or cuda:<index>")
        if self.repetitions <= 0:
            raise ValueError("repetitions must be positive")


# ---------------------------------------------------------------------------
# Checkpointing configuration
# ---------------------------------------------------------------------------


@dataclass
class CheckpointConfig:
    """Checkpoint retention and output configuration.

    ``save_interval == 0`` keeps the value from ``training.ckpt_interval``.
    ``keep_last_k`` / ``save_best`` set to ``None`` keep the training values.
    """

    output_dir: str = ""
    save_interval: int = 0
    keep_last_k: int | None = None
    save_best: bool | None = None
    resume: bool = True

    def resolve(self) -> "CheckpointConfig":
        self.validate()
        return self

    def validate(self) -> None:
        if self.save_interval < 0:
            raise ValueError("save_interval cannot be negative")
        if self.keep_last_k is not None and self.keep_last_k < 0:
            raise ValueError("keep_last_k cannot be negative")


# ---------------------------------------------------------------------------
# Experiment envelope
# ---------------------------------------------------------------------------


@dataclass
class ExperimentConfig:
    """Complete, self-describing configuration of one experiment."""

    experiment_name: str = "unnamed"
    architecture: str = "baseline"
    notes: str = ""
    output_root: str = ""  # resolved by the pipeline (laboratory/experiments)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    benchmarking: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    checkpointing: CheckpointConfig = field(default_factory=CheckpointConfig)

    def resolve(self) -> "ExperimentConfig":
        self.model.resolve()
        self.data.resolve()
        self.training.resolve()
        self.eval.resolve()
        self.benchmarking.resolve()
        self.checkpointing.resolve()
        if self.checkpointing.save_interval > 0:
            self.training.ckpt_interval = self.checkpointing.save_interval
        if self.checkpointing.keep_last_k is not None:
            self.training.keep_last_k = self.checkpointing.keep_last_k
        if self.checkpointing.save_best is not None:
            self.training.save_best = self.checkpointing.save_best
        if self.architecture != self.model.architecture:
            raise ValueError(
                "Top-level architecture and model.architecture disagree: "
                f"{self.architecture!r} vs {self.model.architecture!r}"
            )
        self.model.validate()
        if self.data.vocab_size != self.model.vocab_size:
            raise ValueError(
                "data.vocab_size must match model.vocab_size "
                f"({self.data.vocab_size} != {self.model.vocab_size})"
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "architecture": self.architecture,
            "notes": self.notes,
            "output_root": self.output_root,
            "model": self.model.to_dict(),
            "data": self.data.to_dict(),
            "training": {
                **dataclasses.asdict(self.training),
                "betas": list(self.training.betas),
            },
            "eval": dataclasses.asdict(self.eval),
            "benchmarking": dataclasses.asdict(self.benchmarking),
            "checkpointing": dataclasses.asdict(self.checkpointing),
        }
