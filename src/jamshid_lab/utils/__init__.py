"""Utility helpers: seeding, logging, hardware inspection, JSON IO."""

from __future__ import annotations

import json
import logging
import os
import random
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed python, numpy and torch (CPU + CUDA)."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:  # pragma: no cover - slows down training
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def capture_rng_state() -> dict:
    """Capture RNG state using weights-only-serializable Python values/tensors."""
    numpy_state = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": str(numpy_state[0]),
            "state": numpy_state[1].astype(np.uint32, copy=False).tolist(),
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    if isinstance(numpy_state, dict):
        numpy_state = (
            numpy_state["bit_generator"],
            np.asarray(numpy_state["state"], dtype=np.uint32),
            int(numpy_state["position"]),
            int(numpy_state["has_gauss"]),
            float(numpy_state["cached_gaussian"]),
        )
    # Tuple form remains supported for existing version-3 checkpoints.
    np.random.set_state(numpy_state)
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def get_logger(name: str, log_file: str | Path | None = None,
               level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    # Keep exactly one console handler. FileHandler subclasses StreamHandler,
    # so explicitly exclude it from this check.
    has_console = any(
        isinstance(handler, logging.StreamHandler)
        and not isinstance(handler, logging.FileHandler)
        for handler in logger.handlers
    )
    if not has_console:
        stream = logging.StreamHandler(stream=sys.stdout)
        stream.setFormatter(formatter)
        logger.addHandler(stream)

    if log_file is not None:
        target = Path(log_file).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)

        # A reused experiment logger must not keep writing to a previous
        # run directory. Close obsolete file handlers before installing this one.
        for handler in list(logger.handlers):
            if isinstance(handler, logging.FileHandler):
                try:
                    same_path = Path(handler.baseFilename).resolve() == target
                except OSError:
                    same_path = False
                if not same_path:
                    logger.removeHandler(handler)
                    handler.flush()
                    handler.close()

        has_target = any(
            isinstance(handler, logging.FileHandler)
            and Path(handler.baseFilename).resolve() == target
            for handler in logger.handlers
        )
        if not has_target:
            file_handler = logging.FileHandler(target, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger


def inspect_hardware() -> dict:
    """Hardware/runtime fingerprint for experiment records."""
    info = {
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            {
                "gpu": props.name,
                "compute_capability": [props.major, props.minor],
                "total_vram_bytes": props.total_memory,
                "gpu_count": torch.cuda.device_count(),
                "bf16_supported": bool(
                    torch.cuda.is_bf16_supported()
                ),
            }
        )
    try:
        import cpuinfo

        info["cpu"] = cpuinfo.get_cpu_info().get("brand_raw", "unknown")
    except Exception:  # pragma: no cover - optional
        info["cpu"] = "unknown"
    return info


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    requested = torch.device(device)
    if requested.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available on this machine.")
    return requested


def resolve_precision(precision: str, device: torch.device) -> str:
    """Resolve AMP precision and reject explicit modes unsupported by device."""
    if precision not in ("auto", "fp32", "fp16", "bf16"):
        raise ValueError(f"Unknown precision: {precision!r}")
    if precision == "auto":
        if device.type != "cuda":
            return "fp32"
        return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    if device.type != "cuda" and precision in ("fp16", "bf16"):
        raise ValueError(f"{precision} autocast is only supported on CUDA in this trainer")
    if device.type == "cuda" and precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("bf16 was requested, but this CUDA device does not support it")
    return precision


def make_autocast_context(precision: str, device: torch.device):
    """Context manager factory for the selected precision."""
    from contextlib import nullcontext

    if precision == "fp32":
        return nullcontext()
    if device.type != "cuda":
        raise ValueError(f"AMP precision {precision!r} is not supported on {device.type}")
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype)


def write_json_atomic(data: dict, path: str | Path) -> Path:
    """Write JSON through a unique same-directory temp file and atomic replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def append_jsonl(record: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def human_bytes(count: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if count < 1024 or unit == "TiB":
            return f"{count:.1f} {unit}"
        count /= 1024
    return f"{count:.1f} TiB"  # pragma: no cover
