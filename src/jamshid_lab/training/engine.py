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

import torch
from torch.utils.data import DataLoader

from ..config.base import ExperimentConfig
from ..evaluation.engine import run_validation
from ..utils import (
    append_jsonl,
    get_logger,
    make_autocast_context,
    resolve_device,
    resolve_precision,
    set_seed,
    write_json_atomic,
)
from .checkpoint import CheckpointManager, load_for_resume
from .optim import build_optimizer, learning_rate_at_step

logger = logging.getLogger("jamshid_lab.training")


class Trainer:
    def __init__(
        self,
        config: ExperimentConfig,
        model: torch.nn.Module,
        loaders: dict[str, DataLoader],
        run_dir: str | Path,
    ):
        self.config = config
        self.model = model
        self.loaders = loaders
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.device = resolve_device(config.training.device)
        self.precision = resolve_precision(config.training.precision, self.device)
        self.autocast = make_autocast_context(self.precision, self.device)
        self.scaler = (
            torch.amp.GradScaler("cuda")
            if (self.precision == "fp16" and self.device.type == "cuda")
            else None
        )

        self.optimizer = build_optimizer(model, config.training)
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
            if hasattr(model, "set_gradient_checkpointing"):
                model.set_gradient_checkpointing(True)
            else:  # pragma: no cover
                raise ValueError(
                    "gradient_checkpointing=True but model lacks the toggle"
                )
            self.log.info("Gradient checkpointing enabled.")

        # Reproducibility.
        set_seed(config.training.seed)
        self.generator = torch.Generator()
        self.generator.manual_seed(config.training.seed)

        self.global_step = 0
        self.optimizer_steps = 0
        self.epoch = 0
        self.best_val_loss = float("inf")
        self.skipped_updates = 0
        self.completed = False
        self._train_iter = None
        self._resume_checkpoint = None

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

    def _next_train_batch(self):
        if self._train_iter is None:
            self._train_iter = iter(self.loaders["train"])
        try:
            return next(self._train_iter)
        except StopIteration:
            self.epoch += 1
            self._train_iter = iter(self.loaders["train"])
            return next(self._train_iter)

    def _training_signature(self) -> dict:
        config = self.config
        training_signature = dict(config.to_dict()["training"])
        # max_steps is a run horizon, not a model/optimizer compatibility
        # setting; allowing it to increase is required for checkpoint resume.
        training_signature.pop("max_steps", None)
        return {
            "architecture": config.architecture,
            "model": config.model.to_dict(),
            "training": training_signature,
        }

    def maybe_resume(self) -> None:
        latest = self.run_dir / "latest.pt"
        if not latest.exists():
            return
        self._resume_checkpoint = load_for_resume(
            latest,
            self.model,
            optimizer=self.optimizer,
            scaler=self.scaler,
            expect_config=None,
        )
        checkpoint = self._resume_checkpoint
        saved_signature = checkpoint.get("run_config", {}).get("_signature")
        if saved_signature is not None and saved_signature != self._training_signature():
            raise RuntimeError(
                "Refusing to resume: training/model signature differs from the "
                "saved checkpoint."
            )
        self.global_step = checkpoint["global_step"]
        self.optimizer_steps = checkpoint["optimizer_steps"]
        self.epoch = checkpoint["epoch"]
        self.best_val_loss = checkpoint["best_val_loss"]
        self.completed = checkpoint["completed"]
        if self.completed:
            self.log.info("Previous run already completed; nothing to resume.")

    # ------------------------------------------------------------------ steps

    def _train_step(self) -> dict:
        config = self.config.training
        model = self.model
        accum = max(1, config.grad_accum_steps)
        total_loss = 0.0
        tokens = 0
        grad_norm_value = None

        model.train()
        self.optimizer.zero_grad(set_to_none=True)

        for micro in range(accum):
            x, y = self._next_train_batch()
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            with self.autocast:
                out = model(x, labels=y)
                loss = out["loss"] / accum
            if not torch.isfinite(loss.detach().float()):
                raise FloatingPointError(
                    f"Non-finite training loss at micro-step {micro} "
                    f"(global step {self.global_step}): {loss.item()}"
                )
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            total_loss += loss.detach().float().item()
            tokens += x.numel()

        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        if config.grad_clip > 0:
            grad_norm_value = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.grad_clip
            )
            grad_norm_value = float(grad_norm_value)
            if not torch.isfinite(torch.tensor(grad_norm_value)):
                self.optimizer.zero_grad(set_to_none=True)
                self.skipped_updates += 1
                self.log.warning(
                    "Non-finite gradient norm at step %d; update skipped.",
                    self.global_step,
                )
                return {
                    "loss": total_loss / accum,
                    "tokens": tokens,
                    "grad_norm": None,
                    "lr": learning_rate_at_step(
                        self.global_step, config.learning_rate, config.warmup_steps,
                        config.max_steps, config.scheduler, config.min_lr_ratio,
                    ),
                    "skipped": True,
                }

        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

        self.optimizer_steps += 1
        lr = learning_rate_at_step(
            self.optimizer_steps - 1, config.learning_rate, config.warmup_steps,
            config.max_steps, config.scheduler, config.min_lr_ratio,
        )
        for group in self.optimizer.param_groups:
            group["lr"] = lr

        return {
            "loss": total_loss / accum,
            "tokens": tokens,
            "grad_norm": grad_norm_value,
            "lr": lr,
            "skipped": False,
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
        steps_without_improvement = 0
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
            self._validate_and_record(initial=True)

        while self.global_step < config.max_steps and not self.completed:
            step_started = time.time()
            step_stats = self._train_step()
            step_seconds = time.time() - step_started
            self.global_step += 1

            record = {
                "step": self.global_step,
                "optimizer_steps": self.optimizer_steps,
                **step_stats,
                "step_seconds": step_seconds,
                "tokens_per_second": step_stats["tokens"] / max(step_seconds, 1e-9),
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

            if (
                self.global_step % config.val_interval == 0
                or self.global_step == config.max_steps
            ):
                val_loss = self._validate_and_record()
                is_best = val_loss < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_loss
                    steps_without_improvement = 0
                else:
                    steps_without_improvement += 1

                self.checkpoints.save(
                    self.model, self.optimizer, self.scaler,
                    self._run_config_record(), self.global_step,
                    self.optimizer_steps, self.epoch,
                    self.best_val_loss, False, kind="latest",
                )
                if config.save_best and is_best:
                    self.checkpoints.save(
                        self.model, self.optimizer, self.scaler,
                        self._run_config_record(), self.global_step,
                        self.optimizer_steps, self.epoch,
                        self.best_val_loss, False, kind="best",
                    )

                if (
                    config.early_stopping_patience > 0
                    and steps_without_improvement >= config.early_stopping_patience
                ):
                    self.log.info(
                        "Early stopping at step %d (no improvement for %d validations).",
                        self.global_step, steps_without_improvement,
                    )
                    break

        self.completed = True
        elapsed = time.time() - started
        summary = self.build_summary(elapsed, val_loss)
        write_json_atomic(summary, self.run_dir / "summary.json")
        self.log.info("Training complete in %.1fs. Summary written.", elapsed)
        return summary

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
        from ..models import count_trainable_parameters

        config = self.config
        summary = {
            "version": 3,
            "experiment_name": config.experiment_name,
            "architecture": config.architecture,
            "model": {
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
