"""Model configuration files and discovery.

``configs/models/*.toml`` are the single source of truth for model shapes.
Each file has a short ``id`` (base, model_a, ... model_h) and an
``architecture`` identifier that selects the implementation in the registry.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from core.config.base import ModelConfig

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODELS_DIR = REPO_ROOT / "configs" / "models"


class ModelConfigError(ValueError):
    """Raised for malformed model TOML files."""


def _read_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ModelConfigError(f"Model config not found: {path}")
    with path.open("rb") as handle:
        return tomllib.load(handle)


def model_config_from_dict(data: dict[str, Any], *, architecture: str | None = None) -> ModelConfig:
    allowed_top = {
        "id", "architecture", "notes", "description", "family", "model",
        "extends", "status",
    }
    unknown = set(data) - allowed_top
    if unknown:
        raise ModelConfigError(f"Unknown model config fields: {sorted(unknown)}")
    model_table = dict(data.get("model", {}))
    arch = model_table.get("architecture") or architecture or data.get("architecture")
    if not arch:
        raise ModelConfigError("Model config must define 'architecture'")
    model_table["architecture"] = arch
    allowed_model = {f.name for f in ModelConfig.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    unknown_model = set(model_table) - allowed_model
    if unknown_model:
        raise ModelConfigError(f"Unknown [model] fields: {sorted(unknown_model)}")
    try:
        return ModelConfig(**model_table)
    except (TypeError, ValueError) as exc:
        raise ModelConfigError(str(exc)) from exc


def load_model_config(path: str | Path) -> ModelConfig:
    """Load a model TOML file into a validated ModelConfig."""
    data = _read_toml(Path(path))
    return model_config_from_dict(data)


def list_model_files(models_dir: str | Path | None = None) -> list[Path]:
    directory = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
    return sorted(directory.glob("*.toml"))


def find_model_file(identifier: str, models_dir: str | Path | None = None) -> Path:
    """Find a model TOML by file stem, ``id`` or architecture identifier."""
    identifier = str(identifier).strip()
    candidate = Path(identifier)
    if candidate.suffix == ".toml" and candidate.is_file():
        return candidate
    directory = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
    direct = directory / f"{identifier}.toml"
    if direct.is_file():
        return direct
    search_names = {identifier}
    try:
        from core.registry import resolve_architecture_name

        search_names.add(resolve_architecture_name(identifier))
    except Exception:
        pass
    for path in list_model_files(directory):
        data = _read_toml(path)
        aliases = {path.stem, str(data.get("id", "")), str(data.get("architecture", ""))}
        if aliases & search_names:
            return path
    available = ", ".join(p.stem for p in list_model_files(directory))
    raise ModelConfigError(
        f"Unknown model configuration {identifier!r}. Available: {available}"
    )


def load_model_config_by_id(
    identifier: str,
    models_dir: str | Path | None = None,
    overrides: Iterable[str] = (),
) -> ModelConfig:
    path = find_model_file(identifier, models_dir)
    config = load_model_config(path)
    for pair in overrides:
        if "=" not in pair:
            raise ModelConfigError(f"Model override must be field=value: {pair!r}")
        key, value = pair.split("=", 1)
        if not hasattr(config, key.strip()):
            raise ModelConfigError(f"Unknown model field override: {key!r}")
        from core.config.loading import _coerce_scalar

        setattr(config, key.strip(), _coerce_scalar(value))
    config.resolve()
    config.validate()
    return config


def available_model_ids(models_dir: str | Path | None = None) -> list[str]:
    ids = []
    for path in list_model_files(models_dir):
        ids.append(path.stem)
    return ids


__all__ = [
    "DEFAULT_MODELS_DIR",
    "ModelConfigError",
    "available_model_ids",
    "find_model_file",
    "list_model_files",
    "load_model_config",
    "load_model_config_by_id",
    "model_config_from_dict",
]
