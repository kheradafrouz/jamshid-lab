"""Numerical tests for the Triton Mamba S6 forward kernel."""

from __future__ import annotations

import pytest
import torch

from src.architectures.common.ssm import selective_scan
from src.architectures.common.kernels.mamba.forward import selective_scan_forward

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Triton Mamba tests require CUDA.",
)


def make_inputs(
    batch: int,
    seq_len: int,
    inner_dim: int,
    state_dim: int,
    dtype: torch.dtype,
    device: str = "cuda",
):
    """Create deterministic inputs for selective scan."""

    generator = torch.Generator(device=device)
    generator.manual_seed(42)

    x = torch.randn(
        batch, seq_len, inner_dim,
        generator=generator,
        device=device,
        dtype=dtype,
    ) * 0.2

    dt = torch.rand(
        batch, seq_len, inner_dim,
        generator=generator,
        device=device,
        dtype=dtype,
    ) * 0.05 + 0.001

    A_log = torch.log(
        torch.arange(
            1, state_dim + 1,
            device=device,
            dtype=torch.float32,
        )
    ).unsqueeze(0).expand(inner_dim, -1).contiguous()

    B = torch.randn(
        batch, seq_len, state_dim,
        generator=generator,
        device=device,
        dtype=dtype,
    ) * 0.2

    C = torch.randn(
        batch, seq_len, state_dim,
        generator=generator,
        device=device,
        dtype=dtype,
    ) * 0.2

    D = torch.ones(
        inner_dim,
        device=device,
        dtype=torch.float32,
    )

    return x, dt, A_log, B, C, D


def assert_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    dtype: torch.dtype,
):
    """Use precision-aware tolerances."""

    tolerances = {
        torch.float32: (2e-4, 2e-4),
        torch.float16: (3e-3, 3e-3),
        torch.bfloat16: (2e-2, 2e-2),
    }

    atol, rtol = tolerances[dtype]

    torch.testing.assert_close(
        actual,
        expected,
        atol=atol,
        rtol=rtol,
    )


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        torch.float16,
        torch.bfloat16,
    ],
)
@pytest.mark.parametrize(
    "batch,seq_len,inner_dim,state_dim",
    [
        (1, 16, 32, 16),
        (2, 128, 256, 64),
        (2, 512, 512, 64),
    ],
)
def test_triton_forward_matches_pytorch(
    dtype,
    batch,
    seq_len,
    inner_dim,
    state_dim,
):
    """Compare Triton output against the PyTorch reference."""

    inputs = make_inputs(
        batch,
        seq_len,
        inner_dim,
        state_dim,
        dtype,
    )

    x, dt, A_log, B, C, D = inputs

    with torch.no_grad():
        expected = selective_scan(
            x,
            dt,
            A_log,
            B,
            C,
            D,
        )

        actual = selective_scan_forward(
            x,
            dt,
            A_log,
            B,
            C,
            D,
        )

    assert actual.shape == expected.shape
    assert actual.dtype == x.dtype
    assert actual.device == x.device

    assert torch.isfinite(actual).all()
    assert torch.isfinite(expected).all()

    assert_close(actual, expected, dtype)


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        torch.float16,
        torch.bfloat16,
    ],
)
def test_triton_forward_non_contiguous(dtype):
    """Verify support for non-contiguous input tensors."""

    batch = 2
    seq_len = 128
    inner_dim = 256
    state_dim = 64

    x, dt, A_log, B, C, D = make_inputs(
        batch,
        seq_len,
        inner_dim,
        state_dim,
        dtype,
    )

    # Make x and dt non-contiguous along their inner dimension.
    x = x.transpose(1, 2).contiguous().transpose(1, 2)
    dt = dt.transpose(1, 2).contiguous().transpose(1, 2)

    # Make B and C non-contiguous along their state dimension.
    B = B.transpose(1, 2).contiguous().transpose(1, 2)
    C = C.transpose(1, 2).contiguous().transpose(1, 2)

    with torch.no_grad():
        expected = selective_scan(
            x,
            dt,
            A_log,
            B,
            C,
            D,
        )

        actual = selective_scan_forward(
            x,
            dt,
            A_log,
            B,
            C,
            D,
        )

    assert not x.is_contiguous()
    assert not dt.is_contiguous()
    assert not B.is_contiguous()
    assert not C.is_contiguous()

    assert_close(actual, expected, dtype)


def test_triton_forward_model_a_configuration():
    """Test the exact Model A scan dimensions."""

    batch = 2
    seq_len = 512
    inner_dim = 512
    state_dim = 64

    dtype = torch.bfloat16

    x, dt, A_log, B, C, D = make_inputs(
        batch,
        seq_len,
        inner_dim,
        state_dim,
        dtype,
    )

    with torch.no_grad():
        expected = selective_scan(
            x,
            dt,
            A_log,
            B,
            C,
            D,
        )

        actual = selective_scan_forward(
            x,
            dt,
            A_log,
            B,
            C,
            D,
        )

    assert actual.shape == (batch, seq_len, inner_dim)
    assert_close(actual, expected, dtype)


@pytest.mark.parametrize(
    "invalid_chunk",
    [0, -1],
)
def test_reference_rejects_invalid_chunk_size(invalid_chunk):
    """Ensure the PyTorch reference rejects invalid chunk sizes."""

    x, dt, A_log, B, C, D = make_inputs(
        1, 8, 16, 8, torch.float32
    )

    with pytest.raises(ValueError):
        selective_scan(
            x,
            dt,
            A_log,
            B,
            C,
            D,
            chunk_size=invalid_chunk,
        )


def test_triton_forward_returns_checkpoints():
    """Verify checkpoint values against the PyTorch recurrence."""

    from src.architectures.common.ssm import _scan_chunk_forward

    batch = 2
    seq_len = 512
    inner_dim = 512
    state_dim = 64
    chunk_size = 64

    x, dt, A_log, B, C, D = make_inputs(
        batch,
        seq_len,
        inner_dim,
        state_dim,
        torch.float32,
    )

    with torch.no_grad():
        y, checkpoints = selective_scan_forward(
            x,
            dt,
            A_log,
            B,
            C,
            D,
            chunk_size=chunk_size,
            return_checkpoints=True,
        )

        A = -torch.exp(A_log.float())

        h = torch.zeros(
            batch,
            inner_dim,
            state_dim,
            device=x.device,
            dtype=torch.float32,
        )

        expected_checkpoints = []

        for start in range(0, seq_len, chunk_size):
            end = min(start + chunk_size, seq_len)

            _, h = _scan_chunk_forward(
                h,
                dt[:, start:end].float(),
                x[:, start:end].float(),
                B[:, start:end].float(),
                C[:, start:end].float(),
                A,
            )

            if end < seq_len:
                expected_checkpoints.append(h.clone())

        expected_checkpoints = torch.stack(
            expected_checkpoints,
            dim=1,
        )

    assert checkpoints.shape == (
        batch,
        7,
        inner_dim,
        state_dim,
    )

    assert checkpoints.dtype == torch.float32

    torch.testing.assert_close(
        checkpoints,
        expected_checkpoints,
        atol=2e-4,
        rtol=2e-4,
    )

    assert torch.isfinite(y).all()
    assert torch.isfinite(checkpoints).all()
