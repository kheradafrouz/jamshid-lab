"""Evaluation engine: validation metrics, throughput benchmarks, generation.

All metrics are computed through the *same* code path for every
architecture (uniform full-sequence forward), so comparisons are fair.
Generation re-encodes the growing prefix at every step: this is slower than
a KV/state cache but is mathematically identical for all model families
(attention, SSM, retention, DeltaNet) and verified by causality tests.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch

from ..utils import get_logger

logger = get_logger("jamshid_lab.evaluation")


@torch.no_grad()
def evaluate_loss(
    model,
    loader,
    device,
    autocast_context,
    max_batches: int | None = None,
) -> dict:
    """Validation loss + perplexity over (a subset of) a split."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    batches = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with autocast_context:
            out = model(x, labels=y)
        loss = out["loss"].float().item()
        total_loss += loss * y.numel()
        total_tokens += y.numel()
        batches += 1
        if max_batches is not None and batches >= max_batches:
            break
    if total_tokens == 0:
        raise RuntimeError("Evaluation loader produced no batches.")
    avg_loss = total_loss / total_tokens
    return {
        "loss": avg_loss,
        "perplexity": math.exp(min(avg_loss, 20)),  # guard overflow
        "valid_target_tokens": total_tokens,
        "batches": batches,
    }


def run_validation(model, loader, device, autocast_context,
                   max_batches: int | None = None) -> dict:
    return evaluate_loss(model, loader, device, autocast_context, max_batches)


@torch.no_grad()
def throughput_benchmark(
    model,
    device,
    vocab_size: int,
    seq_len: int = 512,
    batch_size: int = 8,
    warmup_steps: int = 5,
    measure_steps: int = 20,
    precision_context=None,
) -> dict:
    """Forward/backward throughput and peak memory at fixed shape."""
    model = model.to(device)
    model.train()
    autocast = precision_context if precision_context is not None else _null()
    x = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    y = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)

    # Warmup (also allocates workspace).
    for _ in range(max(1, warmup_steps)):
        with autocast:
            out = model(x, labels=y)
        out["loss"].backward()
        model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize()

    # Forward only.
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    tokens = 0
    for _ in range(measure_steps):
        with autocast:
            out = model(x)
        tokens += x.numel()
    if device.type == "cuda":
        torch.cuda.synchronize()
    forward_seconds = time.time() - start
    peak_fwd = (
        torch.cuda.max_memory_allocated() if device.type == "cuda" else 0
    )

    # Forward + backward.
    start = time.time()
    for _ in range(measure_steps):
        with autocast:
            out = model(x, labels=y)
        out["loss"].backward()
        model.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    full_seconds = time.time() - start
    if device.type == "cuda":
        peak_full = torch.cuda.max_memory_allocated()
    else:
        peak_full = 0

    model.eval()
    return {
        "seq_len": seq_len,
        "batch_size": batch_size,
        "forward_tokens_per_second": tokens / max(forward_seconds, 1e-9),
        "training_tokens_per_second": tokens / max(full_seconds, 1e-9),
        "peak_memory_bytes": peak_full,
        "peak_memory_forward_bytes": peak_fwd,
        "measure_steps": measure_steps,
        "warmup_steps": warmup_steps,
    }


def _null():
    from contextlib import nullcontext

    return nullcontext()


@torch.no_grad()
def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 64,
    temperature: float = 1.0,
    top_k: int = 50,
    seed: int = 1234,
    device: torch.device | None = None,
    context_length: int = 512,
    eos_id: int | None = None,
) -> dict:
    """Autoregressive generation via full-prefix re-encoding (uniform across
    architectures). Greedy when temperature <= 0; top-k sampling otherwise."""
    if tokenizer is None:
        raise ValueError("generate_text requires a tokenizer adapter")
    device = device or next(model.parameters()).device
    model.eval()

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    prompt_ids = tokenizer.encode(prompt) if prompt else []
    ids = list(prompt_ids)
    generated: list[int] = []
    eos_hit = False

    for _ in range(max_new_tokens):
        window = ids[-context_length:]
        x = torch.tensor(window, dtype=torch.long, device=device).unsqueeze(0)
        logits = model(x)["logits"][0, -1].float()
        if temperature <= 0.0:
            next_id = int(torch.argmax(logits))
        else:
            logits = logits / max(temperature, 1e-6)
            if top_k and top_k > 0:
                kth = torch.topk(logits, min(top_k, logits.shape[-1])).values[-1]
                logits = torch.where(logits < kth, torch.full_like(logits, float("-inf")), logits)
            probs = torch.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probs.cpu(), 1, generator=generator))
        ids.append(next_id)
        generated.append(next_id)
        if eos_id is not None and next_id == eos_id:
            eos_hit = True
            break

    text = tokenizer.decode(generated) if generated else ""
    return {
        "prompt": prompt,
        "prompt_token_count": len(prompt_ids),
        "generated_token_count": len(generated),
        "generated_ids": generated,
        "generated_text": text,
        "eos_hit": eos_hit,
        "temperature": temperature,
        "top_k": top_k,
        "seed": seed,
    }


def checkpoint_size_bytes(path: str | Path) -> int:
    return Path(path).stat().st_size
