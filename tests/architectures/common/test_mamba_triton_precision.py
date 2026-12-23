from __future__ import annotations

import pytest
import torch

from src.architectures.common.kernels.mamba.autograd import (
    selective_scan_triton,
)


def reference_selective_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    A_log: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
) -> torch.Tensor:
    """Differentiable FP32 reference implementation."""

    batch, seq_len, inner_dim = x.shape
    state_dim = B.shape[-1]

    A = -torch.exp(A_log.float())

    h = torch.zeros(
        (batch, inner_dim, state_dim),
        device=x.device,
        dtype=torch.float32,
    )

    outputs = []

    for t in range(seq_len):
        x_t = x[:, t, :].float()
        dt_t = dt[:, t, :].float()

        B_t = B[:, t, :].float()
        C_t = C[:, t, :].float()

        deltaA = torch.exp(
            dt_t.unsqueeze(-1) * A.unsqueeze(0)
        )

        deltaB = (
            dt_t.unsqueeze(-1)
            * B_t.unsqueeze(1)
            * x_t.unsqueeze(-1)
        )

        h = deltaA * h + deltaB

        y_t = (
            h * C_t.unsqueeze(1)
        ).sum(dim=-1)

        y_t = y_t + D.unsqueeze(0) * x_t

        outputs.append(y_t)

    return torch.stack(outputs, dim=1)



def create_inputs(
    batch: int,
    seq_len: int,
    inner_dim: int,
    state_dim: int,
    dtype: torch.dtype,
    device: torch.device,
):
    """Create numerically stable test inputs."""

    x = torch.randn(
        batch, seq_len, inner_dim,
        device=device,
        dtype=dtype,
    ) * 0.2

    dt = torch.rand(
        batch, seq_len, inner_dim,
        device=device,
        dtype=dtype,
    ) * 0.05 + 0.01

    A_log = torch.randn(
        inner_dim, state_dim,
        device=device,
        dtype=dtype,
    ) * 0.1

    B = torch.randn(
        batch, seq_len, state_dim,
        device=device,
        dtype=dtype,
    ) * 0.2

    C = torch.randn(
        batch, seq_len, state_dim,
        device=device,
        dtype=dtype,
    ) * 0.2

    D = torch.randn(
        inner_dim,
        device=device,
        dtype=dtype,
    ) * 0.2

    return [
        v.detach().requires_grad_(True)
        for v in (x, dt, A_log, B, C, D)
    ]



def compare_gradients(
    actual: torch.Tensor,
    expected: torch.Tensor,
    name: str,
    atol: float,
    rtol: float,
):
    actual_fp32 = actual.float()
    expected_fp32 = expected.float()

    abs_error = (
        actual_fp32 - expected_fp32
    ).abs()

    max_abs = abs_error.max().item()

    denominator = expected_fp32.abs().clamp_min(1e-6)

    relative_error = abs_error / denominator
    max_rel = relative_error.max().item()

    print(
        f"{name:8s} | "
        f"max_abs={max_abs:.6e} | "
        f"max_rel={max_rel:.6e}"
    )

    torch.testing.assert_close(
        actual_fp32,
        expected_fp32,
        atol=atol,
        rtol=rtol,
        msg=f"{name} gradient mismatch",
    )


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.bfloat16,
    ],
    ids=["fp16", "bf16"],
)
@pytest.mark.parametrize(
    "shape",
    [
        (1, 17, 8, 8),
        (2, 35, 16, 16),
        (2, 65, 16, 32),
    ],
    ids=[
        "small",
        "medium",
        "multi-chunk",
    ],
)
def test_mamba_triton_low_precision(
    dtype: torch.dtype,
    shape: tuple[int, int, int, int],
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    device = torch.device("cuda")

    batch, seq_len, inner_dim, state_dim = shape

    torch.manual_seed(42)

    inputs = create_inputs(
        batch=batch,
        seq_len=seq_len,
        inner_dim=inner_dim,
        state_dim=state_dim,
        dtype=dtype,
        device=device,
    )

    x, dt, A_log, B, C, D = inputs

    # Use identical output gradients for both implementations.
    grad_output = torch.randn(
        batch,
        seq_len,
        inner_dim,
        device=device,
        dtype=dtype,
    )

    # ---------------------------------------------------------
    # Triton implementation
    # ---------------------------------------------------------

    y_triton = selective_scan_triton(
        x=x,
        dt=dt,
        A_log=A_log,
        B=B,
        C=C,
        D=D,
        chunk_size=16,
    )

    grads_triton = torch.autograd.grad(
        outputs=y_triton,
        inputs=inputs,
        grad_outputs=grad_output,
    )

    # ---------------------------------------------------------
    # PyTorch FP32 reference
    # ---------------------------------------------------------

    reference_inputs = [
        value.detach().float().requires_grad_(True)
        for value in inputs
    ]

    x_ref, dt_ref, A_log_ref, B_ref, C_ref, D_ref = (
        reference_inputs
    )

    y_reference = reference_selective_scan(
        x_ref,
        dt_ref,
        A_log_ref,
        B_ref,
        C_ref,
        D_ref,
    )

    grads_reference = torch.autograd.grad(
        outputs=y_reference,
        inputs=reference_inputs,
        grad_outputs=grad_output.float(),
    )

    # ---------------------------------------------------------
    # Output comparison
    # ---------------------------------------------------------

    print(
        f"\nPrecision: {dtype}, "
        f"Shape: {shape}"
    )

    torch.testing.assert_close(
        y_triton.float(),
        y_reference.float(),
        atol=2e-2,
        rtol=2e-2,
        msg="Forward output mismatch",
    )

    # ---------------------------------------------------------
    # Gradient comparison
    # ---------------------------------------------------------

    names = [
        "x",
        "dt",
        "A_log",
        "B",
        "C",
        "D",
    ]

    # Low-precision input gradients are cast back to the
    # corresponding input dtype by the Triton wrapper.
    # Therefore, tolerances are intentionally looser than FP32.
    if dtype == torch.float16:
        atol = 3e-3
        rtol = 3e-2
    else:
        atol = 1.5e-2
        rtol = 5e-2

    for name, actual, expected in zip(
        names,
        grads_triton,
        grads_reference,
    ):
        compare_gradients(
            actual=actual,
            expected=expected,
            name=name,
            atol=atol,
            rtol=rtol,
        )
