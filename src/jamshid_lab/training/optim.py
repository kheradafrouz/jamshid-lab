"""Optimizer and learning-rate schedule (warmup + optional cosine decay)."""

from __future__ import annotations

import math

import torch


def build_optimizer(model, training_config):
    """AdamW with weight-decay exclusion for norms and embeddings."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lowered_name = name.lower()
        if (
            param.ndim <= 1
            or name.endswith(".bias")
            or "norm" in lowered_name
            or "embedding" in lowered_name
            or "a_log" in lowered_name
        ):
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [
        {"params": decay, "weight_decay": training_config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    first_parameter = next(model.parameters(), None)
    fused = bool(first_parameter is not None and first_parameter.device.type == "cuda")
    try:
        return torch.optim.AdamW(
            groups,
            lr=training_config.learning_rate,
            betas=tuple(training_config.betas),
            eps=training_config.adam_eps,
            fused=fused,
        )
    except (RuntimeError, TypeError):  # pragma: no cover - fused unavailable
        return torch.optim.AdamW(
            groups,
            lr=training_config.learning_rate,
            betas=tuple(training_config.betas),
            eps=training_config.adam_eps,
        )


def learning_rate_at_step(
    step: int,
    base_lr: float,
    warmup_steps: int,
    total_steps: int,
    scheduler: str,
    min_lr_ratio: float = 0.1,
) -> float:
    """LR for optimizer step ``step`` (0-indexed), warmup then decay."""
    if scheduler == "constant":
        return base_lr
    if scheduler != "cosine":
        raise ValueError(f"Unknown scheduler: {scheduler!r}")
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if total_steps <= warmup_steps:
        return base_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    min_lr = base_lr * min_lr_ratio
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
