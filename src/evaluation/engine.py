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

from utilities import get_logger
from architectures.common.losses import next_token_loss

logger = get_logger("jamshid_lab.evaluation")


@torch.no_grad()
def evaluate_loss(
    model,
    loader,
    device,
    autocast_context,
    max_batches: int | None = None,
) -> dict:
    """Validation loss + perplexity over (a subset of) a split.

    Preserve the caller's train/eval mode so validation can be embedded in
    training loops and library code without changing subsequent behaviour.
    """
    if max_batches is not None and max_batches <= 0:
        raise ValueError("max_batches must be positive when provided")
    was_training = model.training
    model.eval()
    try:
        total_loss = None
        total_tokens = 0
        batches = 0
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with autocast_context:
                out = model(x)
            loss = next_token_loss(out["logits"], y)
            if not torch.isfinite(loss.detach().float()):
                raise FloatingPointError("Non-finite validation loss encountered")
            valid_targets = int((y != -100).sum().item())
            if valid_targets == 0:
                raise ValueError("Evaluation batch contains no valid target tokens")
            weighted_loss = loss.detach().float() * valid_targets
            total_loss = weighted_loss if total_loss is None else total_loss + weighted_loss
            total_tokens += valid_targets
            batches += 1
            if max_batches is not None and batches >= max_batches:
                break
        if total_tokens == 0:
            raise RuntimeError("Evaluation loader produced no batches.")
        avg_loss = float(total_loss.item()) / total_tokens
        return {
            "loss": avg_loss,
            "perplexity": math.exp(min(avg_loss, 20)),  # guard overflow
            "valid_target_tokens": total_tokens,
            "batches": batches,
        }
    finally:
        model.train(was_training)


def run_validation(model, loader, device, autocast_context,
                   max_batches: int | None = None) -> dict:
    return evaluate_loss(model, loader, device, autocast_context, max_batches)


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
    """Measure inference and training throughput at a fixed shape."""
    if seq_len <= 0 or batch_size <= 0 or measure_steps <= 0 or warmup_steps < 0:
        raise ValueError("seq_len, batch_size and measure_steps must be positive; warmup_steps non-negative")
    device = torch.device(device)
    model = model.to(device)
    was_training = model.training
    autocast = precision_context if precision_context is not None else _null()
    x = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    y = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    try:
        # Warm up the actual training path so kernels/workspaces are initialized.
        model.train()
        for _ in range(warmup_steps):
            model.zero_grad(set_to_none=True)
            with autocast:
                logits = model(x)["logits"]
                loss = next_token_loss(logits, y)
            loss.backward()
        model.zero_grad(set_to_none=True)
        synchronize()

        # Inference: eval mode, no autograd graph, and no gradient allocation.
        model.eval()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        with torch.inference_mode():
            for _ in range(measure_steps):
                with autocast:
                    model(x)
        synchronize()
        forward_seconds = time.perf_counter() - start
        peak_fwd = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0

        # Training forward + backward uses the same shifted-target loss as Trainer.
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for _ in range(measure_steps):
            model.zero_grad(set_to_none=True)
            with autocast:
                logits = model(x)["logits"]
                loss = next_token_loss(logits, y)
            loss.backward()
        synchronize()
        full_seconds = time.perf_counter() - start
        peak_full = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    finally:
        model.zero_grad(set_to_none=True)
        model.train(was_training)

    tokens = batch_size * seq_len * measure_steps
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
    architectures). Greedy when temperature <= 0; top-k sampling otherwise.

    The model's previous training mode is restored even if tokenization or
    generation fails.
    """
    if tokenizer is None:
        raise ValueError("generate_text requires a tokenizer adapter")
    if max_new_tokens < 0 or context_length <= 0 or top_k < 0:
        raise ValueError("max_new_tokens/top_k must be non-negative and context_length positive")
    if not math.isfinite(float(temperature)):
        raise ValueError("temperature must be finite")
    device = device or next(model.parameters()).device
    was_training = model.training
    model.eval()
    try:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)

        prompt_ids = tokenizer.encode(prompt) if prompt else []
        ids = [int(token_id) for token_id in prompt_ids]
        vocab_size = getattr(getattr(model, "config", None), "vocab_size", None)
        if vocab_size is None and getattr(model, "lm_head", None) is not None:
            vocab_size = model.lm_head.out_features
        if vocab_size is not None and any(
            token_id < 0 or token_id >= int(vocab_size) for token_id in ids
        ):
            raise ValueError("Tokenizer prompt contains token IDs outside the model vocabulary")
        if eos_id is not None and vocab_size is not None and not 0 <= eos_id < int(vocab_size):
            raise ValueError("eos_id is outside the model vocabulary")
        generated: list[int] = []
        eos_hit = False

        for _ in range(max_new_tokens):
            window = ids[-context_length:]
            if not window:
                raise ValueError(
                    "A non-empty prompt is required when generating new tokens."
                )
            x = torch.tensor(window, dtype=torch.long, device=device).unsqueeze(0)
            logits = model(x)["logits"][0, -1].float()
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Model produced non-finite generation logits")
            if temperature <= 0.0:
                next_id = int(torch.argmax(logits))
            else:
                logits = logits / max(temperature, 1e-6)
                if top_k and top_k > 0:
                    kth = torch.topk(logits, min(top_k, logits.shape[-1])).values[-1]
                    logits = torch.where(
                        logits < kth, torch.full_like(logits, float("-inf")), logits
                    )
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
    finally:
        model.train(was_training)


def checkpoint_size_bytes(path: str | Path) -> int:
    return Path(path).stat().st_size
