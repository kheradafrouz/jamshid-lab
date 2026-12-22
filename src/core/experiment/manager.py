"""Experiment directory management and reproducibility metadata."""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from utilities import write_json_atomic


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def git_commit_hash() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[3],
            capture_output=True, text=True, timeout=5, check=False,
        )
        value = result.stdout.strip()
        return value or None
    except (OSError, subprocess.SubprocessError):  # pragma: no cover
        return None


def hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "device": "cpu",
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update({
            "device": "cuda",
            "gpu": props.name,
            "compute_capability": [props.major, props.minor],
            "total_vram_bytes": props.total_memory,
            "gpu_count": torch.cuda.device_count(),
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        })
    return info


def environment_info() -> dict[str, Any]:
    return {
        "timestamp_utc": utc_now(),
        "git_commit": git_commit_hash(),
        "python": sys.version.split()[0],
        "pytorch": torch.__version__,
        "numpy": _numpy_version(),
        "hardware": hardware_info(),
    }


def _numpy_version() -> str | None:
    try:
        import numpy

        return numpy.__version__
    except ImportError:  # pragma: no cover
        return None


def make_experiment_id(prefix: str, *, tag: str | None = None) -> str:
    prefix = str(prefix).strip().replace(" ", "_") or "experiment"
    return f"{prefix}_{tag or utc_stamp()}"


class ExperimentManager:
    """Create one isolated experiment directory and write its metadata."""

    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir = self.run_dir / "reports"
        self.reports_dir.mkdir(exist_ok=True)
        self.checkpoints_dir = self.run_dir / "checkpoints"
        self.checkpoints_dir.mkdir(exist_ok=True)
        self.started_at = utc_now()
        self._write_toml_snapshot()
        write_json_atomic(environment_info(), self.run_dir / "environment.json")

    def _write_toml_snapshot(self) -> None:
        # config.toml is the exact model TOML resolved for this run.
        self.config_toml = self.run_dir / "config.toml"

    def write_resolved_config(self, config: Any, source_toml: str | Path | None = None) -> Path:
        payload = config.to_dict() if hasattr(config, "to_dict") else dict(config)
        if source_toml is not None and Path(source_toml).is_file():
            Path(self.config_toml).write_bytes(Path(source_toml).read_bytes())
        return write_json_atomic(payload, self.run_dir / "resolved_config.json")

    def write_model_metadata(self, metadata: dict[str, Any]) -> Path:
        return write_json_atomic(metadata, self.run_dir / "model_metadata.json")

    def write_summary(self, summary: dict[str, Any]) -> Path:
        summary.setdefault("environment", environment_info())
        summary.setdefault("started_at_utc", self.started_at)
        summary.setdefault("ended_at_utc", utc_now())
        return write_json_atomic(summary, self.run_dir / "summary.json")

    def write_report(self, name: str, content: str) -> Path:
        path = self.reports_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    @property
    def metrics_path(self) -> Path:
        return self.run_dir / "metrics.jsonl"


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


__all__ = [
    "ExperimentManager",
    "environment_info",
    "git_commit_hash",
    "hardware_info",
    "make_experiment_id",
    "read_json",
    "utc_now",
    "utc_stamp",
]
