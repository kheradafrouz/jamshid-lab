"""Data pipeline: packed u13 corpus, synthetic corpora, dataloaders."""

from .loaders import build_dataloaders
from .synthetic import SyntheticLMDataset, collate_windows, synthetic_dataloaders
from .u13_dataset import (
    U13Dataset,
    U13ValidationError,
    collate_token_windows,
    load_manifest,
    load_verification,
    split_token_counts,
    validate_dataset_metadata,
)

__all__ = [
    "SyntheticLMDataset",
    "U13Dataset",
    "U13ValidationError",
    "build_dataloaders",
    "collate_token_windows",
    "collate_windows",
    "load_manifest",
    "load_verification",
    "split_token_counts",
    "synthetic_dataloaders",
    "validate_dataset_metadata",
]
