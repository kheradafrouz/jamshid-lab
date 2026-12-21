"""jamshid_lab: unified research laboratory for compact language models.

Subpackages
-----------
- ``jamshid_lab.config``      dataclass configuration, TOML loading, overrides
- ``jamshid_lab.modules``     reusable building blocks (attention, SSM, retention, ...)
- ``jamshid_lab.models``      full language-model architectures + model factory
- ``jamshid_lab.data``        u13 packed dataset, synthetic datasets, dataloaders
- ``jamshid_lab.tokenization`` tokenizer adapters (Hekmat)
- ``jamshid_lab.training``    training engine, optimization, checkpointing
- ``jamshid_lab.evaluation``  evaluation engine and text generation
- ``jamshid_lab.utils``       seeds, logging, hardware inspection, IO helpers
"""

from .config.base import (
    DataConfig,
    EvalConfig,
    ExperimentConfig,
    ModelConfig,
    TrainingConfig,
)

__version__ = "0.1.0"

__all__ = [
    "DataConfig",
    "EvalConfig",
    "ExperimentConfig",
    "ModelConfig",
    "TrainingConfig",
    "__version__",
]
