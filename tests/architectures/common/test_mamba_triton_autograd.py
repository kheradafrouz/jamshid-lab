from __future__ import annotations

import pytest
import torch

from architectures.common.kernels.mamba.autograd import (
    selective_scan_triton,
)


def torch_selective_scan_reference(
    x: torch.Tensor,
    dt: torch.Tensor,
    A_log: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
) -> torch.Tensor:
    """Simple differentiable PyTorch reference implementation."""

    batch_size, seq_len, inner_dim = x.shape
    state_dim = A_log.shape[-1]

    a = -torch.exp(A_log.float())
    h = torch.zeros(
        (batch_size, inner_dim, state_dim),
        device=x.device,
        dtype=torch.float32,
    )

    outputs = []

    for t in range(seq_len):
        x_t = x[:, t, :].float()
        dt_t = dt[:, t, :].float()
        B_t = B[:, t, :].float()
        C_t = C[:, t, :].float()

        dA = torch.exp(
            dt_t.unsqueeze(-1) * a.unsqueeze(0)
        )

        dBx = (
            dt_t.unsqueeze(-1)
            * B_t.unsqueeze(1)
            * x_t.unsqueeze(-1)
        )

        h = dA * h + dBx

        y_t = (h * C_t.unsqueeze(1)).sum(dim=-1)
        outputs.append(y_t)

    y = torch.stack(outputs, dim=1)
    y = y + x.float() * D.float()

    return y.to(dtype=x.dtype)


def make_inputs(
    batch_size: int,
    seq_len: int,
    inner_dim: int,
    state_dim: int,
    device: torch.device,
):
    shapes = {
        "x": (batch_size, seq_len, inner_dim),
        "dt": (batch_size, seq_len, inner_dim),
        "A_log": (inner_dim, state_dim),
        "B": (batch_size, seq_len, state_dim),
        "C": (batch_size, seq_len, state_dim),
        "D": (inner_dim,),
    }

    inputs = {}

    for name, shape in shapes.items():
        tensor = torch.randn(
            shape,
            device=device,
            dtype=torch.float32,
        )

        if name == "dt":
            tensor = torch.sigmoid(tensor)

        if name == "A_log":
            tensor = tensor.clamp(min=-3.0, max=1.0)

        inputs[name] = tensor.requires_grad_(True)

    return inputs


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Triton autograd tests require CUDA.",
)
@pytest.mark.parametrize(
    "batch_size,seq_len,inner_dim,state_dim",
    [
        (1, 7, 4, 4),
        (2, 35, 8, 8),
        (2, 37, 8, 16),
    ],
)
def test_selective_scan_triton_loss_backward(
    batch_size: int,
    seq_len: int,
    inner_dim: int,
    state_dim: int,
):
    device = torch.device("cuda")

    triton_inputs = make_inputs(
        batch_size,
        seq_len,
        inner_dim,
        state_dim,
        device,
    )

    reference_inputs = {
        name: tensor.detach().clone().requires_grad_(True)
        for name, tensor in triton_inputs.items()
    }

    torch.manual_seed(1234)
    grad_output = torch.randn(
        (batch_size, seq_len, inner_dim),
        device=device,
        dtype=torch.float32,
    )

    # Triton path: exercise the custom autograd Function.
    triton_y = selective_scan_triton(
        triton_inputs["x"],
        triton_inputs["dt"],
        triton_inputs["A_log"],
        triton_inputs["B"],
        triton_inputs["C"],
        triton_inputs["D"],
        chunk_size=16,
    )

    triton_loss = (triton_y * grad_output).sum()
    triton_loss.backward()

    # PyTorch reference path.
    reference_y = torch_selective_scan_reference(
        reference_inputs["x"],
        reference_inputs["dt"],
        reference_inputs["A_log"],
        reference_inputs["B"],
        reference_inputs["C"],
        reference_inputs["D"],
    )

    reference_loss = (reference_y * grad_output).sum()
    reference_loss.backward()

    torch.testing.assert_close(
        triton_y,
        reference_y,
        atol=3e-4,
        rtol=3e-4,
    )

    for name in (
        "x",
        "dt",
        "A_log",
        "B",
        "C",
        "D",
    ):
        actual_grad = triton_inputs[name].grad
        expected_grad = reference_inputs[name].grad

        assert actual_grad is not None, (
            f"Missing gradient for {name}"
        )
        assert expected_grad is not None, (
            f"Reference gradient missing for {name}"
        )

        torch.testing.assert_close(
            actual_grad,
            expected_grad,
            atol=3e-4,
            rtol=3e-4,
            msg=f"Gradient mismatch for {name}",
        )