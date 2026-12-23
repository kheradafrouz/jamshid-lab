"""Full Architecture A integration test: PyTorch vs Triton Mamba backend."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from architectures.common.ssm import MambaCore
from core.config.model_files import load_model_config_by_id
from core.model_factory.factory import create_model


pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="Architecture A Triton integration requires CUDA.",
    ),
]


def extract_logits(output: object) -> torch.Tensor:
    """Extract logits from the model's supported output representation."""
    if isinstance(output, torch.Tensor):
        return output

    if isinstance(output, dict):
        logits = output.get("logits")
        if isinstance(logits, torch.Tensor):
            return logits

    if isinstance(output, (tuple, list)) and output:
        if isinstance(output[0], torch.Tensor):
            return output[0]

    logits = getattr(output, "logits", None)
    if isinstance(logits, torch.Tensor):
        return logits

    raise TypeError(
        f"Unsupported model output type: {type(output).__name__}"
    )


def build_model(backend: str) -> torch.nn.Module:
    config = load_model_config_by_id("model_a")
    config.backend = backend

    model = create_model(config)
    return model.cuda()


def get_mamba_cores(model: torch.nn.Module) -> list[MambaCore]:
    return [
        module
        for module in model.modules()
        if isinstance(module, MambaCore)
    ]


def assert_finite(tensor: torch.Tensor, name: str) -> None:
    assert torch.isfinite(tensor).all(), f"{name} contains NaN or Inf"


def test_model_a_torch_triton_integration():
    torch.manual_seed(1234)

    device = torch.device("cuda")
    batch_size = 1
    sequence_length = 32
    vocab_size = 8192

    # Build both models from the actual Model A configuration.
    torch_model = build_model("torch")
    triton_model = build_model("triton")

    torch_model.eval()
    triton_model.eval()

    # Verify the expected architecture composition.
    torch_cores = get_mamba_cores(torch_model)
    triton_cores = get_mamba_cores(triton_model)

    assert len(torch_cores) == 8
    assert len(triton_cores) == 8

    assert {core.backend for core in torch_cores} == {"torch"}
    assert {core.backend for core in triton_cores} == {"triton"}

    # Verify parameter-count invariance.
    torch_params = sum(p.numel() for p in torch_model.parameters())
    triton_params = sum(p.numel() for p in triton_model.parameters())

    assert torch_params == triton_params
    assert torch_params <= 12_000_000

    # Transfer identical weights.
    triton_model.load_state_dict(
        torch_model.state_dict(),
        strict=True,
    )

    for key, value in torch_model.state_dict().items():
        assert torch.equal(
            value,
            triton_model.state_dict()[key],
        ), f"State mismatch: {key}"

    # Verify tied embeddings if the model exposes them.
    if hasattr(torch_model, "lm_head") and hasattr(
        torch_model, "embeddings"
    ):
        embedding = getattr(
            torch_model.embeddings,
            "token_embedding",
            None,
        )
        if embedding is not None:
            assert (
                torch_model.lm_head.weight.data_ptr()
                == embedding.weight.data_ptr()
            )
            assert (
                triton_model.lm_head.weight.data_ptr()
                == triton_model.embeddings.token_embedding.weight.data_ptr()
            )

    # Identical input and next-token targets.
    input_ids = torch.randint(
        0,
        vocab_size,
        (batch_size, sequence_length),
        device=device,
    )

    labels = torch.randint(
        0,
        vocab_size,
        (batch_size, sequence_length),
        device=device,
    )

    # Forward parity.
    torch_logits = extract_logits(torch_model(input_ids))
    triton_logits = extract_logits(triton_model(input_ids))

    assert torch_logits.shape == (
        batch_size,
        sequence_length,
        vocab_size,
    )
    assert triton_logits.shape == torch_logits.shape

    assert_finite(torch_logits, "PyTorch logits")
    assert_finite(triton_logits, "Triton logits")

    torch.testing.assert_close(
        triton_logits,
        torch_logits,
        atol=2e-5,
        rtol=2e-4,
    )

    # Next-token loss parity.
    torch_loss = F.cross_entropy(
        torch_logits[:, :-1].reshape(-1, vocab_size),
        labels[:, 1:].reshape(-1),
    )

    triton_loss = F.cross_entropy(
        triton_logits[:, :-1].reshape(-1, vocab_size),
        labels[:, 1:].reshape(-1),
    )

    torch.testing.assert_close(
        triton_loss,
        torch_loss,
        atol=2e-5,
        rtol=2e-4,
    )

    # Backward parity.
    torch_model.zero_grad(set_to_none=True)
    triton_model.zero_grad(set_to_none=True)

    torch_loss.backward()
    triton_loss.backward()

    torch_parameters = dict(torch_model.named_parameters())
    triton_parameters = dict(triton_model.named_parameters())

    assert torch_parameters.keys() == triton_parameters.keys()

    for name in torch_parameters:
        torch_grad = torch_parameters[name].grad
        triton_grad = triton_parameters[name].grad

        assert (torch_grad is None) == (triton_grad is None), (
            f"Gradient presence mismatch: {name}"
        )

        if torch_grad is None:
            continue

        assert_finite(torch_grad, f"PyTorch gradient: {name}")
        assert_finite(triton_grad, f"Triton gradient: {name}")

        torch.testing.assert_close(
            triton_grad,
            torch_grad,
            atol=5e-5,
            rtol=5e-4,
            msg=lambda msg: f"Gradient mismatch for {name}: {msg}",
        )

    # Explicitly verify that the two models produce usable gradients.
    assert any(
        parameter.grad is not None
        and parameter.grad.abs().sum().item() > 0
        for parameter in triton_model.parameters()
    )
