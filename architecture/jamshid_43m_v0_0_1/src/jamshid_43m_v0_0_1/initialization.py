import torch
import torch.nn as nn


def initialize_module(
    module: nn.Module,
    initializer_range: float = 0.02,
):
    if isinstance(module, nn.Linear):
        nn.init.normal_(
            module.weight,
            mean=0.0,
            std=initializer_range,
        )

        if module.bias is not None:
            nn.init.zeros_(module.bias)

    elif isinstance(module, nn.Embedding):
        nn.init.normal_(
            module.weight,
            mean=0.0,
            std=initializer_range,
        )

    elif module.__class__.__name__ == "RMSNorm":
        if hasattr(module, "weight"):
            nn.init.ones_(module.weight)

        if hasattr(module, "bias") and module.bias is not None:
            nn.init.zeros_(module.bias)


def initialize_model(
    model: nn.Module,
    initializer_range: float = 0.02,
):
    model.apply(
        lambda module: initialize_module(
            module,
            initializer_range,
        )
    )

    return model
