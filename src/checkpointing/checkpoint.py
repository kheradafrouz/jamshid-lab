"""Checkpoint management (atomic save, resume, best tracking).

The new pipeline's checkpoint schema (version 3)::

    {
      "version": 3,
      "architecture": "<registry key>",
      "model_config": {...},          # full ModelConfig snapshot
      "run_config": {...},            # full ExperimentConfig snapshot
      "global_step", "optimizer_steps", "epoch",
      "best_val_loss", "completed",
      "model": state_dict,
      "optimizer": optimizer.state_dict(),
      "scaler": GradScaler.state_dict() | None,
      "rng": capture_rng_state(),
    }

Legacy checkpoints (version 2, produced by ``training_pilot.py`` for the
GPT-2 baseline) are readable through :func:`load_state_from_checkpoint` for
*evaluation*; resuming legacy training runs with the new engine is not
supported (documented limitation).
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path

import torch

from utilities import capture_rng_state, restore_rng_state

logger = logging.getLogger("jamshid_lab.training")

CHECKPOINT_VERSION = 3


class CheckpointManager:
    """Saves ``latest.pt`` / ``best.pt`` / rolling ``step_XXXXXX.pt`` atomically.

    ``latest.pt`` always reflects the newest saved state. When
    ``keep_last_k`` > 0 every "latest" save also writes ``step_{step}.pt``
    and prunes older step snapshots beyond the K most recent.
    """

    def __init__(self, run_dir: str | Path, keep_last_k: int = 2,
                 save_best: bool = True):
        if keep_last_k < 0:
            raise ValueError("keep_last_k must be non-negative")
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.keep_last_k = keep_last_k
        self.save_best = save_best
        self._rolling: list[Path] = sorted(self.run_dir.glob("step_*.pt"))

    def _atomic_save(self, payload: dict, path: Path) -> None:
        # Unique temporary file avoids collisions between concurrent writers.
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            torch.save(payload, tmp)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    def save(
        self,
        model,
        optimizer,
        scaler,
        run_config: dict,
        global_step: int,
        optimizer_steps: int,
        epoch: int,
        best_val_loss: float,
        completed: bool,
        kind: str = "latest",
        extra_state: dict | None = None,
    ) -> Path:
        payload = {
            "version": CHECKPOINT_VERSION,
            "architecture": run_config.get("architecture", "unknown"),
            "model_config": run_config.get("model", {}),
            "run_config": run_config,
            "global_step": global_step,
            "optimizer_steps": optimizer_steps,
            "epoch": epoch,
            "best_val_loss": best_val_loss,
            "completed": completed,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "rng": capture_rng_state(),
            "extra_state": extra_state or {},
        }
        if kind == "latest":
            path = self.run_dir / "latest.pt"
        elif kind == "best":
            path = self.run_dir / "best.pt"
        else:
            path = self.run_dir / f"step_{global_step:08d}.pt"
        self._atomic_save(payload, path)

        if kind == "latest" and self.keep_last_k > 0:
            step_path = self.run_dir / f"step_{global_step:08d}.pt"
            if step_path != path:
                self._atomic_save(payload, step_path)
            self._rolling = sorted(
                set(self._rolling) | {step_path},
                key=lambda p: p.name,
            )
            while len(self._rolling) > self.keep_last_k:
                self._rolling.pop(0).unlink(missing_ok=True)
        logger.info("Checkpoint saved (%s) at step %d -> %s", kind, global_step, path)
        return path


def load_checkpoint_payload(
    checkpoint_path: str | Path,
    *,
    trusted: bool = False,
) -> dict:
    """Load a checkpoint safely unless the caller explicitly trusts its source.

    Version-3 checkpoints written by this release contain only tensors and
    primitive metadata and therefore load with ``weights_only=True``. Older
    checkpoints may pickle NumPy objects; loading those requires the explicit
    ``trusted=True`` opt-in because pickle can execute arbitrary code.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    try:
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        if not trusted:
            raise RuntimeError(
                "Checkpoint is not compatible with safe weights-only loading. "
                "Only set trusted=True for a checkpoint from a source you control."
            ) from exc
        logger.warning(
            "Loading trusted checkpoint with pickle deserialization: %s",
            checkpoint_path,
        )
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise RuntimeError(f"Invalid checkpoint file: {checkpoint_path}")
    return payload


def load_for_resume(
    checkpoint_path: str | Path,
    model,
    optimizer=None,
    scaler=None,
    expect_config: dict | None = None,
    trusted: bool = False,
    checkpoint_data: dict | None = None,
) -> dict:
    """Load a v3 checkpoint into (model, optimizer[, scaler]) and restore RNG."""
    checkpoint = (
        checkpoint_data
        if checkpoint_data is not None
        else load_checkpoint_payload(checkpoint_path, trusted=trusted)
    )
    if not isinstance(checkpoint, dict) or checkpoint.get("version") != CHECKPOINT_VERSION:
        raise RuntimeError(
            "Resume requires a version-3 jamshid_lab checkpoint; legacy "
            "checkpoints (version 2) can be evaluated but not resumed."
        )
    if expect_config is not None:
        if checkpoint.get("run_config") != expect_config:
            raise RuntimeError(
                "Checkpoint configuration mismatch; refusing to resume with "
                "different settings."
            )
    model.load_state_dict(checkpoint["model"], strict=True)
    if optimizer is not None and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scaler is not None and checkpoint.get("scaler") is not None:
        scaler.state_dict()  # keep linter quiet
        scaler.load_state_dict(checkpoint["scaler"])
    restore_rng_state(checkpoint["rng"])
    logger.info("Resumed from %s (global step %d)", checkpoint_path, checkpoint["global_step"])
    return checkpoint


def load_state_from_checkpoint(
    checkpoint_path: str | Path,
    model,
    strict: bool = True,
    trusted: bool = False,
    checkpoint_data: dict | None = None,
) -> dict:
    """Load model weights from a v3 (new) or v2 (legacy baseline) checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint = (
        checkpoint_data
        if checkpoint_data is not None
        else load_checkpoint_payload(checkpoint_path, trusted=trusted)
    )
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Invalid checkpoint file: {checkpoint_path}")
    version = checkpoint.get("version")
    if version == CHECKPOINT_VERSION:
        state = checkpoint["model"]
        metadata = {
            "architecture": checkpoint.get("architecture"),
            "model_config": checkpoint.get("model_config"),
            "global_step": checkpoint.get("global_step"),
            "legacy": False,
        }
    elif version == 2:
        state = checkpoint["model"]
        metadata = {
            "architecture": "baseline",
            "model_config": checkpoint.get("run_config", {}).get("model"),
            "global_step": checkpoint.get("global_step"),
            "legacy": True,
        }
    else:
        raise RuntimeError(
            f"Unrecognized checkpoint version {version!r} in {checkpoint_path}"
        )
    model.load_state_dict(state, strict=strict)
    logger.info(
        "Loaded %s checkpoint from %s (step %s)",
        "legacy" if metadata["legacy"] else "v3",
        checkpoint_path,
        metadata["global_step"],
    )
    return metadata
