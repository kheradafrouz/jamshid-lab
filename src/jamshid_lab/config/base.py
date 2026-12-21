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
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        if self.context_length <= 0 or self.context_length > 1_000_000:
            raise ValueError("context_length must be positive and sane")
        if self.d_model <= 0 or self.n_layer <= 0:
            raise ValueError("d_model and n_layer must be positive")
        if self.n_head <= 0:
            raise ValueError("n_head must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.architecture != "baseline" and self.d_model % self.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        if self.architecture in ("baseline",) :
            if self.n_embd % self.n_head != 0:
                raise ValueError("n_embd must be divisible by n_head")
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

    dataset_dir: str = r"E:\Project\Jamshid\dataset\pre-training\tokenized_v1"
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
            if self.vocab_size != self.synthetic_vocab_size:
                # Synthetic mode uses its own vocabulary everywhere.
                self.vocab_size = self.synthetic_vocab_size
                self.eos_id = self.synthetic_vocab_size - 1
        return self
    
    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------------


@dataclass
class TrainingConfig:
    """Optimization, precision, checkpointing and logging configuration."""

    max_steps: int = 1000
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
    keep_last_k: int = 2  # rolling checkpoints; 0 = keep all
    save_best: bool = True

    # Early stopping on validation loss (0/None = disabled)
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 0.0

    def resolve(self) -> "TrainingConfig":
        if isinstance(self.betas, list):
            self.betas = (float(self.betas[0]), float(self.betas[1]))
        return self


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
        return self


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

    def resolve(self) -> "ExperimentConfig":
        self.model.resolve()
        self.data.resolve()
        self.training.resolve()
        self.eval.resolve()
        if self.architecture != self.model.architecture:
            raise ValueError(
                "Top-level architecture and model.architecture disagree: "
                f"{self.architecture!r} vs {self.model.architecture!r}"
            )
        self.model.validate()
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "architecture": self.architecture,
            "notes": self.notes,
            "model": self.model.to_dict(),
            "data": self.data.to_dict(),
            "training": {
                **dataclasses.asdict(self.training),
                "betas": list(self.training.betas),
            },
            "eval": dataclasses.asdict(self.eval),
        }
