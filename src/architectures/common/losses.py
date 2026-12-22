"""Numerically stable loss helpers for autoregressive language modeling."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def next_token_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Compute CE for pre-shifted ``(input_ids, targets)`` batches.

    The data pipeline supplies ``input_ids = tokens[:, :-1]`` and
    ``targets = tokens[:, 1:]``.  The model's public ``labels=`` interface
    retains its legacy convention (labels are shifted inside ``forward``),
    so the training/evaluation engines must use this aligned-pair helper.
    """
    if logits.ndim != 3:
        raise ValueError("logits must have shape [batch, sequence, vocabulary]")
    if targets.ndim != 2 or tuple(targets.shape) != tuple(logits.shape[:2]):
        raise ValueError("targets must match the batch and sequence dimensions of logits")
    if targets.dtype != torch.long:
        raise TypeError("targets must have dtype torch.long")
    if targets.numel() == 0:
        raise ValueError("targets must contain at least one token")
    # Cross-entropy in fp32 is substantially more stable for fp16/bf16 logits.
    return F.cross_entropy(logits.float().transpose(1, 2), targets, ignore_index=-100)
