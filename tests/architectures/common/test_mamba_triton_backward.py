"""Numerical tests for the Triton Mamba S6 backward kernel."""

from __future__ import annotations

import pytest
import torch

from src.architectures.common.ssm import selective_scan
from src.architectures.common.kernels.mamba.forward import (
    selective_scan_forward,
)
from src.architectures.common.kernels.mamba.backward import (
    selective_scan_backward,
)


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Triton Mamba tests require CUDA.",
)


def make_inputs(
    batch: int,
    seq_len: int,
    inner_dim: int,
    state_dim: int,
    device: str = "cuda",
):
    """Create deterministic FP32 inputs."""

    generator = torch.Generator(device=device)
    generator.manual_seed(1234)

    x = (
        torch.randn(
            batch,
            seq_len,
            inner_dim,
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
        * 0.2
    ).requires_grad_()

    dt = (
        torch.rand(
            batch,
            seq_len,
            inner_dim,
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
        * 0.05
        + 0.001
    ).requires_grad_()

    A_log = (
        torch.log(
            torch.arange(
                1,
                state_dim + 1,
                device=device,
                dtype=torch.float32,
            )
        )
        .unsqueeze(0)
        .expand(inner_dim, -1)
        .contiguous()
        .requires_grad_()
    )

    B = (
        torch.randn(
            batch,
            seq_len,
            state_dim,
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
        * 0.2
    ).requires_grad_()

    C = (
        torch.randn(
            batch,
            seq_len,
            state_dim,
            generator=generator,
            device=device,
            dtype=torch.float32,
        )
        * 0.2
    ).requires_grad_()

    D = torch.ones(
        inner_dim,
        device=device,
        dtype=torch.float32,
        requires_grad=True,
    )

    return x, dt, A_log, B, C, D


def assert_gradient_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    name: str,
):
    """Compare one gradient against the PyTorch reference."""

    assert actual.shape == expected.shape, (
        f"{name}: shape mismatch: "
        f"{actual.shape} != {expected.shape}"
    )

    assert actual.dtype == expected.dtype, (
        f"{name}: dtype mismatch: "
        f"{actual.dtype} != {expected.dtype}"
    )

    assert torch.isfinite(actual).all(), (
        f"{name}: Triton gradient contains NaN or Inf."
    )

    assert torch.isfinite(expected).all(), (
        f"{name}: PyTorch gradient contains NaN or Inf."
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=3e-4,
        rtol=3e-4,
        msg=f"Gradient mismatch: {name}",
    )


@pytest.mark.parametrize(
    "batch,seq_len,inner_dim,state_dim,chunk_size",
    [
        (1, 7, 4, 4, 16),
        (2, 35, 8, 8, 16),
        (2, 37, 8, 16, 16),
    ],
)
def test_triton_backward_matches_pytorch(
    batch,
    seq_len,
    inner_dim,
    state_dim,
    chunk_size,
):
    """Compare all six Triton gradients against PyTorch autograd."""

    inputs = make_inputs(
        batch,
        seq_len,
        inner_dim,
        state_dim,
    )

    x, dt, A_log, B, C, D = inputs

    # ---------------------------------------------------------
    # Reference forward and backward.
    # ---------------------------------------------------------

    expected_y = selective_scan(
        x,
        dt,
        A_log,
        B,
        C,
        D,
        chunk_size=chunk_size,
    )

    generator = torch.Generator(device="cuda")
    generator.manual_seed(5678)

    grad_y = torch.randn(
        expected_y.shape,
        generator=generator,
        device=expected_y.device,
        dtype=expected_y.dtype,
    )

    expected_grads = torch.autograd.grad(
        outputs=expected_y,
        inputs=inputs,
        grad_outputs=grad_y,
    )

    # ---------------------------------------------------------
    # Triton forward with checkpoints.
    # ---------------------------------------------------------

    with torch.no_grad():
        triton_y, checkpoints = selective_scan_forward(
            x.detach(),
            dt.detach(),
            A_log.detach(),
            B.detach(),
            C.detach(),
            D.detach(),
            chunk_size=chunk_size,
            return_checkpoints=True,
        )

        # The forward output should also match the reference.
        torch.testing.assert_close(
            triton_y,
            expected_y.detach(),
            atol=2e-4,
            rtol=2e-4,
        )

        # -----------------------------------------------------
        # Triton backward.
        # -----------------------------------------------------

        actual_grads = selective_scan_backward(
            x.detach(),
            dt.detach(),
            A_log.detach(),
            B.detach(),
            C.detach(),
            D.detach(),
            grad_y,
            checkpoints,
            chunk_size=chunk_size,
        )

    # ---------------------------------------------------------
    # Compare every gradient.
    # ---------------------------------------------------------

    names = (
        "x",
        "dt",
        "A_log",
        "B",
        "C",
        "D",
    )

    for name, actual, expected in zip(
        names,
        actual_grads,
        expected_grads,
    ):
        assert_gradient_close(
            actual,
            expected,
            name,
        )