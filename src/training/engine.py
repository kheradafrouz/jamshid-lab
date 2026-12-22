"""Unified training engine.

One trainer serves every architecture. Features:

- autoregressive next-token training with cross-entropy (shifted targets),
- AdamW + warmup/cosine schedule (per optimizer step),
- gradient accumulation, gradient clipping (after unscale),
- mixed precision: fp32 / fp16 (with GradScaler) / bf16, ``auto`` default,
- optional gradient checkpointing (per block) for the SSM-heavy models,
- validation at configurable intervals (loss + perplexity),
- atomic checkpointing: ``latest.pt`` / ``best.pt`` / rolling steps,
- resume from ``latest.pt`` (v3 schema) with RNG state restoration,
- JSONL metrics log + final ``summary.json`` (experiment record),
- optional early stopping on validation loss,
- reproducible seeding (data workers, sampler, model init).

Experiment isolation: every run gets its own directory; the trainer never
writes outside it (checkpoints, logs, metrics, config snapshot).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
import math

import torch
from torch.utils.data import DataLoader

from core.config.base import ExperimentConfig
from core.experiment import environment_info
from evaluation.engine import run_validation
from architectures.common.losses import next_token_loss
from utilities import (
    append_jsonl,
    get_logger,
    make_autocast_context,
    resolve_device,
    resolve_precision,
    set_seed,
    write_json_atomic,
)
from checkpointing.checkpoint import CheckpointManager, load_checkpoint_payload, load_for_resume
from .optim import build_optimizer, learning_rate_at_step

logger = logging.getLogger("jamshid_lab.training")


class Trainer:
    def __init__(
        self,
        config: ExperimentConfig,
        model: torch.nn.Module,
        loaders: dict[str, DataLoader],
        run_dir: str | Path,
        *,
        trusted_checkpoints: bool = False,
    ):
        self.config = config
        self.loaders = loaders
        self.trusted_checkpoints = bool(trusted_checkpoints)
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.device = resolve_device(config.training.device)
        self.precision = resolve_precision(config.training.precision, self.device)
        self.autocast = make_autocast_context(self.precision, self.device)
        # Move the module before optimizer construction; otherwise CUDA runs
        # feed GPU batches into a CPU model and fail on the first forward pass.
        self.model = model.to(self.device)
        self.scaler = None
        if self.precision == "fp16" and self.device.type == "cuda":
            try:
                self.scaler = torch.amp.GradScaler("cuda")
            except (AttributeError, TypeError):  # pragma: no cover - torch 2.1
                self.scaler = torch.cuda.amp.GradScaler()

        self.optimizer = build_optimizer(self.model, config.training)
        self.checkpoints = CheckpointManager(
            self.run_dir,
            keep_last_k=config.training.keep_last_k,
            save_best=config.training.save_best,
        )
        self.log_path = self.run_dir / "training.log"
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.log = get_logger(
            f"jamshid_lab.train.{config.experiment_name}", self.log_path
        )

        if config.training.gradient_checkpointing:
            if hasattr(self.model, "set_gradient_checkpointing"):
                self.model.set_gradient_checkpointing(True)
            else:  # pragma: no cover
                raise ValueError(
                    "gradient_checkpointing=True but model lacks the toggle"
                )
            self.log.info("Gradient checkpointing enabled.")

        # Reproducibility.
        set_seed(config.training.seed)

        self.global_step = 0
        self.optimizer_steps = 0
        self.tokens_seen = 0
        self.epoch = 0
        self.best_val_loss = float("inf")
        self.skipped_updates = 0
        self.completed = False
        self._train_iter = None
        self._resume_checkpoint = None
        self.steps_without_improvement = 0
        self.batches_in_epoch = 0

    def close(self) -> None:
        """Flush and close this trainer's file handler (safe to call repeatedly)."""
        target = self.log_path.resolve()
        for handler in list(self.log.handlers):
            if isinstance(handler, logging.FileHandler):
                try:
                    same_path = Path(handler.baseFilename).resolve() == target
                except OSError:
                    same_path = False
                if same_path:
                    self.log.removeHandler(handler)
                    handler.flush()
                    handler.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    # ------------------------------------------------------------------ utils

    def _start_train_iterator(self):
        """Start a reproducible epoch iterator and skip its saved batch cursor."""
        loader = self.loaders["train"]
        generator = getattr(loader, "generator", None)
        if self.batches_in_epoch < 0 or self.batches_in_epoch > len(loader):
            raise RuntimeError(
                "Saved DataLoader batch cursor is outside the current epoch length; "
                "the dataset or batch configuration may have changed."
            )
        if generator is not None:
            # Each epoch's shuffle is a pure function of the data seed and epoch.
            # Re-seeding makes the same permutation reproducible after resume.
            generator.manual_seed(self.config.data.seed + self.epoch)
        iterator = iter(loader)
        for _ in range(self.batches_in_epoch):
            try:
                next(iterator)
            except StopIteration as exc:
                raise RuntimeError(
                    "Saved DataLoader batch cursor exceeds the current epoch length; "
                    "the dataset or batch configuration may have changed."
                ) from exc
        self._train_iter = iterator

    def _next_train_batch(self):
        if self._train_iter is None:
            self._start_train_iterator()
        try:
            batch = next(self._train_iter)
        except StopIteration:
            self.epoch += 1
            self.batches_in_epoch = 0
            self._train_iter = None
            self._start_train_iterator()
            try:
                batch = next(self._train_iter)
            except StopIteration as exc:
                raise RuntimeError("Training DataLoader contains no batches.") from exc
        self.batches_in_epoch += 1
        return batch

    def _training_signature(self) -> dict:
        config = self.config
        training_signature = dict(config.to_dict()["training"])
        # max_steps is a run horizon, not a model/optimizer compatibility
        # setting; allowing it to increase is required for checkpoint resume.
        training_signature.pop("max_steps", None)
        return {
            "architecture": config.architecture,
            "model": config.model.to_dict(),
            "data": config.data.to_dict(),
            "training": training_signature,
        }

    def maybe_resume(self) -> None:
        latest = self.run_dir / "latest.pt"
        if not latest.exists():
            return
        payload = load_checkpoint_payload(
            latest, trusted=self.trusted_checkpoints
        )
        saved_signature = payload.get("run_config", {}).get("_signature")
        current_signature = self._training_signature()
        if saved_signature is not None:
            # Older v3 checkpoints predate data-pipeline signatures. Preserve
            # their resume compatibility, but compare every field they did
            # record and make the missing dataset verification explicit.
            if "data" not in saved_signature:
                legacy_current = {
                    key: value for key, value in current_signature.items()
                    if key != "data"
                }
                signature_matches = saved_signature == legacy_current
                if signature_matches:
                    self.log.warning(
                        "Resuming a legacy checkpoint without a saved data "
                        "signature; dataset identity/settings cannot be verified."
                    )
            else:
                signature_matches = saved_signature == current_signature
            if not signature_matches:
                raise RuntimeError(
                    "Refusing to resume: model, data or training signature differs "
                    "from the saved checkpoint. Model and optimizer were left unchanged."
                )
        self._resume_checkpoint = load_for_resume(
            latest,
            self.model,
            optimizer=self.optimizer,
            scaler=self.scaler,
            expect_config=None,
            trusted=self.trusted_checkpoints,
            checkpoint_data=payload,
        )
        checkpoint = self._resume_checkpoint
        self.global_step = checkpoint["global_step"]
        self.optimizer_steps = checkpoint["optimizer_steps"]
        self.epoch = checkpoint["epoch"]
        self.best_val_loss = checkpoint["best_val_loss"]
        # A checkpoint marked completed may still be extended by increasing
        # max_steps. Its completion is relative to the previous run horizon.
        self.completed = bool(checkpoint["completed"]) and self.global_step >= self.config.training.max_steps
        extra_state = checkpoint.get("extra_state", {})
        self.steps_without_improvement = int(
            extra_state.get("steps_without_improvement", 0)
        )
        self.tokens_seen = int(extra_state.get("tokens_seen", 0))
        if "batches_in_epoch" in extra_state:
            self.batches_in_epoch = int(extra_state["batches_in_epoch"])
        elif self.global_step > 0:
            self.log.warning(
                "Checkpoint predates exact DataLoader cursor tracking; resume will "
                "restart the current epoch's sample order."
            )
        if self.completed:
            self.log.info("Previous run already completed; nothing to resume.")
        elif checkpoint.get("completed", False):
            self.log.info(
                "Extending completed run from step %d to new max_steps=%d.",
                self.global_step, self.config.training.max_steps,
            )

    # ------------------------------------------------------------------ steps

    def _train_step(self) -> dict:
        config = self.config.training
        model = self.model
        accum = config.grad_accum_steps
        total_loss = 0.0
        tokens = 0
        grad_norm_value = None

        # The schedule is indexed by successful optimizer updates and must be
        # applied before the update, not after it.
        lr = learning_rate_at_step(
            self.optimizer_steps,
            config.learning_rate,
            config.warmup_steps,
            config.max_steps,
            config.scheduler,
            config.min_lr_ratio,
        )
        for group in self.optimizer.param_groups:
            group["lr"] = lr

        model.train()
        self.optimizer.zero_grad(set_to_none=True)

        for micro in range(accum):
            x, y = self._next_train_batch()
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            with self.autocast:
                out = model(x)
                micro_loss = next_token_loss(out["logits"], y)
                loss = micro_loss / accum
            if not torch.isfinite(loss.detach().float()):
                raise FloatingPointError(
                    f"Non-finite training loss at micro-step {micro} "
                    f"(global step {self.global_step}): {loss.item()}"
                )
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            # Keep the unscaled loss for accurate metrics; dividing it again
            # here would under-report loss by grad_accum_steps.
            total_loss += micro_loss.detach().float()
            tokens += x.numel()

        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        # clip_grad_norm_ also computes the total norm when max_norm is +inf.
        # This lets us reject NaN/Inf gradients even when clipping is disabled.
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), config.grad_clip if config.grad_clip > 0 else math.inf
        )
        grad_norm_value = float(grad_norm)
        if not math.isfinite(grad_norm_value):
            self.optimizer.zero_grad(set_to_none=True)
            self.skipped_updates += 1
            self.log.warning(
                "Non-finite gradient norm at step %d; update skipped.",
                self.global_step,
            )
            return {
                "loss": float(total_loss.item()) / accum,
                "tokens": tokens,
                "grad_norm": None,
                "lr": lr,
                "skipped": True,
            }

        did_update = True
        if self.scaler is not None:
            old_scale = float(self.scaler.get_scale())
            self.scaler.step(self.optimizer)
            self.scaler.update()
            # GradScaler lowers its scale when it skips an update due to Inf/NaN.
            did_update = float(self.scaler.get_scale()) >= old_scale
        else:
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

        if did_update:
            self.optimizer_steps += 1
        else:
            self.skipped_updates += 1
            self.log.warning(
                "AMP skipped optimizer update at global step %d.", self.global_step
            )

        return {
            "loss": float(total_loss.item()) / accum,
            "tokens": tokens,
            "grad_norm": grad_norm_value,
            "lr": lr,
            "skipped": not did_update,
        }

    # ------------------------------------------------------------------ loop

    def train(self) -> dict:
        """Run training and release the run-specific log file on every exit."""
        try:
            return self._train_impl()
        finally:
            self.close()

    def _train_impl(self) -> dict:
        config = self.config.training
        started = time.time()
        val_loss = None
        resumed = self._resume_checkpoint is not None

        self.log.info(
            "Experiment %s | arch=%s | device=%s | precision=%s | steps=%d",
            self.config.experiment_name, self.config.architecture,
            self.device, self.precision, config.max_steps,
        )

        if resumed and self.global_step >= config.max_steps:
            self.log.info("Already at/after max_steps; skipping training loop.")
            self.completed = True

        if self.global_step == 0:
            val_loss = self._validate_and_record(initial=True)
            self.best_val_loss = val_loss
            if config.save_best:
                self.checkpoints.save(
                    self.model, self.optimizer, self.scaler,
                    self._run_config_record(), self.global_step,
                    self.optimizer_steps, self.epoch,
                    self.best_val_loss, False, kind="best",
                    extra_state=self._checkpoint_extra_state(),
                )

        while self.global_step < config.max_steps and not self.completed:
            if config.max_tokens > 0 and self.tokens_seen >= config.max_tokens:
                self.completed = True
                self.log.info(
                    "Token budget reached (%d >= %d tokens); stopping.",
                    self.tokens_seen, config.max_tokens,
                )
                break
            step_started = time.time()
            step_stats = self._train_step()
            step_seconds = time.time() - step_started
            self.global_step += 1
            self.tokens_seen += int(step_stats.get("tokens", 0))

            record = {
                "step": self.global_step,
                "optimizer_steps": self.optimizer_steps,
                **step_stats,
                "step_seconds": step_seconds,
                "tokens_per_second": step_stats["tokens"] / max(step_seconds, 1e-9),
                "tokens_seen": self.tokens_seen,
                "epoch": self.epoch,
            }
            append_jsonl(record, self.metrics_path)
            if self.global_step % config.log_interval == 0:
                grad_text = (
                    f"{record['grad_norm']:.3f}"
                    if record["grad_norm"] is not None else "n/a"
                )
                self.log.info(
                    "step %d/%d | loss %.4f | lr %.3e | grad_norm %s | tok/s %.0f",
                    self.global_step, config.max_steps, record["loss"], record["lr"],
                    grad_text, record["tokens_per_second"],
                )

            is_validation_step = (
                self.global_step % config.val_interval == 0
                or self.global_step == config.max_steps
            )
            is_best = False
            if is_validation_step:
                val_loss = self._validate_and_record()
                is_best = val_loss < (self.best_val_loss - config.early_stopping_min_delta)
                if is_best:
                    self.best_val_loss = val_loss
                    self.steps_without_improvement = 0
                else:
                    self.steps_without_improvement += 1

                if config.save_best and is_best:
                    self.checkpoints.save(
                        self.model, self.optimizer, self.scaler,
                        self._run_config_record(), self.global_step,
                        self.optimizer_steps, self.epoch,
                        self.best_val_loss, False, kind="best",
                        extra_state=self._checkpoint_extra_state(),
                    )

            should_checkpoint = (
                config.ckpt_interval > 0
                and self.global_step % config.ckpt_interval == 0
            ) or self.global_step == config.max_steps or is_validation_step
            if should_checkpoint:
                self.checkpoints.save(
                    self.model, self.optimizer, self.scaler,
                    self._run_config_record(), self.global_step,
                    self.optimizer_steps, self.epoch,
                    self.best_val_loss, False, kind="latest",
                    extra_state=self._checkpoint_extra_state(),
                )

            if (
                config.early_stopping_patience > 0
                and self.steps_without_improvement >= config.early_stopping_patience
                and is_validation_step
            ):
                self.log.info(
                    "Early stopping at step %d (no improvement for %d validations).",
                    self.global_step, self.steps_without_improvement,
                )
                break

        self.completed = True
        self.checkpoints.save(
            self.model, self.optimizer, self.scaler,
            self._run_config_record(), self.global_step,
            self.optimizer_steps, self.epoch,
            self.best_val_loss, True, kind="latest",
            extra_state=self._checkpoint_extra_state(),
        )
        elapsed = time.time() - started
        summary = self.build_summary(elapsed, val_loss)
        write_json_atomic(summary, self.run_dir / "summary.json")
        self.log.info("Training complete in %.1fs. Summary written.", elapsed)
        return summary

    def _checkpoint_extra_state(self) -> dict:
        return {
            "steps_without_improvement": self.steps_without_improvement,
            "batches_in_epoch": self.batches_in_epoch,
            "tokens_seen": self.tokens_seen,
        }

    def _run_config_record(self) -> dict:
        record = self.config.to_dict()
        record["_signature"] = self._training_signature()
        return record

    def _validate_and_record(self, initial: bool = False) -> float:
        val_config = self.config
        max_batches = (
            val_config.training.val_batches if val_config.training.val_batches > 0
            else None
        )
        model_for_val = self.model
        was_training = model_for_val.training
        metrics = run_validation(
            model_for_val,
            self.loaders["validation"],
            self.device,
            self.autocast,
            max_batches=max_batches,
        )
        if was_training:
            model_for_val.train()
        tag = "initial" if initial else "validation"
        record = {"step": self.global_step, "kind": tag, **metrics}
        append_jsonl(record, self.metrics_path)
        self.log.info(
            "%s | step %d | val_loss %.4f | ppl %.2f",
            tag.capitalize(), self.global_step, metrics["loss"], metrics["perplexity"],
        )
        return metrics["loss"]

    def build_summary(self, elapsed: float, last_val_loss: float | None) -> dict:
        from core.model_factory import count_parameters, count_trainable_parameters

        config = self.config
        summary = {
            "version": 3,
            "experiment_name": config.experiment_name,
            "architecture": config.architecture,
            "environment": environment_info(),
            "model": {
                "total_parameters": count_parameters(self.model),
                "trainable_parameters": count_trainable_parameters(self.model),
                "configuration": config.model.to_dict(),
            },
            "hardware": {
                "device": str(self.device),
                "precision": self.precision,
                **_hardware_snapshot(),
            },
            "training": {
                "completed": self.completed,
                "global_steps": self.global_step,
                "optimizer_steps": self.optimizer_steps,
                "tokens_seen": self.tokens_seen,
                "max_tokens": config.training.max_tokens,
                "skipped_updates": self.skipped_updates,
                "batch_size": config.data.train_batch_size,
                "grad_accum_steps": config.training.grad_accum_steps,
                "context_length": config.data.context_length,
                "precision": self.precision,
                "optimizer": "AdamW",
                "learning_rate": config.training.learning_rate,
                "weight_decay": config.training.weight_decay,
                "warmup_steps": config.training.warmup_steps,
                "scheduler": config.training.scheduler,
                "best_validation_loss": (
                    self.best_val_loss if self.best_val_loss != float("inf") else None
                ),
                "last_validation_loss": last_val_loss,
                "elapsed_seconds": elapsed,
                "resumed": self._resume_checkpoint is not None,
            },
            "paths": {
                "run_dir": str(self.run_dir),
                "latest_checkpoint": str(self.run_dir / "latest.pt"),
                "best_checkpoint": str(self.run_dir / "best.pt"),
                "metrics": str(self.metrics_path),
            },
        }
        return summary


def _hardware_snapshot() -> dict:
    if not torch.cuda.is_available():
        return {"gpu": None}
    props = torch.cuda.get_device_properties(0)
    return {"gpu": props.name, "total_vram_bytes": props.total_memory}
