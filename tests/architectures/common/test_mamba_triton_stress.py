from __future__ import annotations

import pytest
import torch

from src.architectures.common.kernels.mamba.autograd import (
    selective_scan_triton,
)


# ============================================================
# Configuration
# ============================================================

DEVICE = torch.device("cuda")

DTYPES = [
    pytest.param(torch.float32, id="fp32"),
    pytest.param(torch.float16, id="fp16"),
    pytest.param(torch.bfloat16, id="bf16"),
]

SHAPES = [
    (1, 128, 32, 16),
    (2, 512, 64, 32),
    (2, 1024, 64, 64),
]


# ============================================================
# Reference
# ============================================================

def reference_scan(x, dt, A_log, B, C, D):
    """
    Reference implementation.

    Shapes:
        x:     [batch, seq_len, inner_dim]
        dt:    [batch, seq_len, inner_dim]
        A_log: [inner_dim, state_dim]
        B:     [batch, seq_len, state_dim]
        C:     [batch, seq_len, state_dim]
        D:     [inner_dim]

    Computation is performed in FP32.
    """

    batch, seq_len, inner_dim = x.shape
    state_dim = B.shape[-1]

    A = -torch.exp(A_log.float())

    h = torch.zeros(
        batch,
        inner_dim,
        state_dim,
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
            dt_t.unsqueeze(-1) * A.unsqueeze(0)
        )

        dBx = (
            dt_t.unsqueeze(-1)
            * B_t.unsqueeze(1)
            * x_t.unsqueeze(-1)
        )

        h = dA * h + dBx

        y_t = (
            h * C_t.unsqueeze(1)
        ).sum(dim=-1)

        y_t = y_t + D.float().unsqueeze(0) * x_t

        outputs.append(y_t)

    y = torch.stack(outputs, dim=1)

    return y.to(x.dtype)


# ============================================================
# Input generation
# ============================================================

def make_inputs(
    batch,
    seq_len,
    inner_dim,
    state_dim,
    dtype,
    non_contiguous=False,
    scale=0.2,
):
    def tensor(shape, multiplier=1.0):
        return (
            torch.randn(
                *shape,
                device=DEVICE,
                dtype=dtype,
            )
            * multiplier
        )

    x = tensor(
        (batch, seq_len, inner_dim),
        scale,
    )

    dt = (
        torch.rand(
            batch,
            seq_len,
            inner_dim,
            device=DEVICE,
            dtype=dtype,
        )
        * 0.05
        + 0.01
    )

    A_log = tensor(
        (inner_dim, state_dim),
        0.1,
    )

    # B and C are shared across inner channels.
    # Required shape: [batch, seq_len, state_dim]
    B = tensor(
        (batch, seq_len, state_dim),
        scale,
    )

    C = tensor(
        (batch, seq_len, state_dim),
        scale,
    )

    D = tensor(
        (inner_dim,),
        scale,
    )

    if non_contiguous:
        # x: [batch, seq_len, inner_dim]
        x = tensor(
            (batch, seq_len, inner_dim * 2),
            scale,
        )[..., ::2]

        # dt: [batch, seq_len, inner_dim]
        dt = (
            torch.rand(
                batch,
                seq_len,
                inner_dim * 2,
                device=DEVICE,
                dtype=dtype,
            )
            * 0.05
            + 0.01
        )[..., ::2]

        # A_log: [inner_dim, state_dim]
        # Keep A_log contiguous.
        # The non-contiguous test focuses on the other inputs.
        A_log = tensor(
            (inner_dim, state_dim),
            0.1,
        )

        # B and C: [batch, seq_len, state_dim]
        # Take strided views to make them non-contiguous.
        B = tensor(
            (batch, seq_len, state_dim * 2),
            scale,
        )[..., ::2]

        C = tensor(
            (batch, seq_len, state_dim * 2),
            scale,
        )[..., ::2]

        # D: [inner_dim]
        D = tensor(
            (inner_dim * 2,),
            scale,
        )[::2]

    return [
        value.detach().requires_grad_(True)
        for value in (x, dt, A_log, B, C, D)
    ]


# ============================================================
# Validation helpers
# ============================================================

def assert_finite(name, tensor):
    assert torch.isfinite(tensor).all().item(), (
        f"{name} contains NaN or Inf"
    )


def compare(name, actual, expected, atol, rtol):
    actual = actual.float()
    expected = expected.float()

    assert_finite(name, actual)
    assert_finite(f"{name}_reference", expected)

    abs_error = (actual - expected).abs()

    max_abs = abs_error.max().item()

    rel_error = (
        abs_error / expected.abs().clamp_min(1e-6)
    )
    max_rel = rel_error.max().item()

    print(
        f"{name:10s} "
        f"max_abs={max_abs:.6e} "
        f"max_rel={max_rel:.6e} "
        f"atol={atol:.2e} "
        f"rtol={rtol:.2e}"
    )

    torch.testing.assert_close(
        actual,
        expected,
        atol=atol,
        rtol=rtol,
        msg=f"{name} mismatch",
    )

def tolerances(dtype):
    if dtype == torch.float32:
        return 3e-4, 3e-4

    if dtype == torch.float16:
        return 3e-3, 3e-2

    if dtype == torch.bfloat16:
        return 1.5e-2, 5e-2

    raise ValueError(f"Unsupported dtype: {dtype}")


def check_cuda_dtype(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    if (
        dtype == torch.bfloat16
        and not torch.cuda.is_bf16_supported()
    ):
        pytest.skip("BF16 unsupported")


# ============================================================
# Main stress test
# ============================================================

@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "shape",
    SHAPES,
    ids=["short", "model-scale", "long"],
)
@pytest.mark.parametrize(
    "chunk_size",
    [16, 32, 64, 128],
)
def test_stress_shapes_and_chunks(
    dtype,
    shape,
    chunk_size,
):
    check_cuda_dtype(dtype)

    batch, seq_len, inner_dim, state_dim = shape

    torch.manual_seed(1234)

    inputs = make_inputs(
        batch,
        seq_len,
        inner_dim,
        state_dim,
        dtype,
    )

    x, dt, A_log, B, C, D = inputs

    grad_output = torch.randn_like(x)

    # --------------------------------------------------------
    # Triton forward + backward
    # --------------------------------------------------------

    y_triton = selective_scan_triton(
        x,
        dt,
        A_log,
        B,
        C,
        D,
        chunk_size=chunk_size,
    )

    grads_triton = torch.autograd.grad(
        y_triton,
        inputs,
        grad_outputs=grad_output,
    )

    assert_finite("Triton output", y_triton)

    for name, grad in zip(
        [
            "grad_x",
            "grad_dt",
            "grad_A_log",
            "grad_B",
            "grad_C",
            "grad_D",
        ],
        grads_triton,
    ):
        assert_finite(name, grad)

    # --------------------------------------------------------
    # PyTorch reference
    # --------------------------------------------------------

    reference_inputs = [
        value.detach().float().requires_grad_(True)
        for value in inputs
    ]

    xr, dtr, Ar, Br, Cr, Dr = reference_inputs

    y_reference = reference_scan(
        xr,
        dtr,
        Ar,
        Br,
        Cr,
        Dr,
    )

    grads_reference = torch.autograd.grad(
        y_reference,
        reference_inputs,
        grad_outputs=grad_output.float(),
    )

    # --------------------------------------------------------
    # Comparison
    # --------------------------------------------------------

    atol, rtol = tolerances(dtype)

    print(
        f"\nStress: dtype={dtype}, "
        f"shape={shape}, chunk={chunk_size}"
    )

    compare(
        "output",
        y_triton,
        y_reference,
        atol,
        rtol,
    )

    names = [
        "grad_x",
        "grad_dt",
        "grad_A_log",
        "grad_B",
        "grad_C",
        "grad_D",
    ]

    for name, actual, expected in zip(
        names,
        grads_triton,
        grads_reference,
    ):
        compare(
            name,
            actual,
            expected,
            atol,
            rtol,
        )


# ============================================================
# Non-contiguous stress test
# ============================================================

@pytest.mark.parametrize("dtype", DTYPES)
def test_stress_non_contiguous(dtype):
    check_cuda_dtype(dtype)

    batch = 2
    seq_len = 128
    inner_dim = 32
    state_dim = 16
    chunk_size = 32

    torch.manual_seed(2026)

    inputs = make_inputs(
        batch,
        seq_len,
        inner_dim,
        state_dim,
        dtype,
        non_contiguous=True,
    )

    x, dt, A_log, B, C, D = inputs

    for name, value in zip(
        ["x", "dt", "A_log", "B", "C", "D"],
        inputs,
    ):
        print(
            f"{name}: shape={tuple(value.shape)}, "
            f"stride={value.stride()}, "
            f"contiguous={value.is_contiguous()}"
        )

    grad_output = torch.randn_like(x)

    y = selective_scan_triton(
        x,
        dt,
        A_log,
        B,
        C,
        D,
        chunk_size=chunk_size,
    )

    grads = torch.autograd.grad(
        y,
        inputs,
        grad_outputs=grad_output,
    )

    # --------------------------------------------------------
    # Reference
    # --------------------------------------------------------

    ref_inputs = [
        value.detach().float().requires_grad_(True)
        for value in inputs
    ]

    yr = reference_scan(*ref_inputs)

    ref_grads = torch.autograd.grad(
        yr,
        ref_inputs,
        grad_outputs=grad_output.float(),
    )

    atol, rtol = tolerances(dtype)

    compare(
        "output",
        y,
        yr,
        atol,
        rtol,
    )

    for name, actual, expected in zip(
        ["x", "dt", "A_log", "B", "C", "D"],
        grads,
        ref_grads,
    ):
        compare(
            name,
            actual,
            expected,
            atol,
            rtol,
        )


# ============================================================
# Numerical extremes
# ============================================================

@pytest.mark.parametrize(
    "scale",
    [1e-4, 1.0, 5.0],
    ids=["near-zero", "normal", "large"],
)
def test_stress_numerical_scales(scale):
    check_cuda_dtype(torch.float32)

    dtype = torch.float32

    batch = 1
    seq_len = 128
    inner_dim = 32
    state_dim = 16

    torch.manual_seed(9876)

    inputs = make_inputs(
        batch,
        seq_len,
        inner_dim,
        state_dim,
        dtype,
        scale=scale,
    )

    x, dt, A_log, B, C, D = inputs

    y = selective_scan_triton(
        x,
        dt,
        A_log,
        B,
        C,
        D,
        chunk_size=32,
    )

    assert_finite("output", y)

    loss = y.square().mean()

    grads = torch.autograd.grad(
        loss,
        inputs,
    )

    for name, grad in zip(
        ["x", "dt", "A_log", "B", "C", "D"],
        grads,
    ):
        assert_finite(name, grad)


# ============================================================
# Boundary tests
# ============================================================

@pytest.mark.parametrize(
    "seq_len",
    [15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129],
)
@pytest.mark.parametrize(
    "chunk_size",
    [16, 32, 64],
)
def test_stress_chunk_boundaries(seq_len, chunk_size):
    check_cuda_dtype(torch.float32)

    batch = 1
    inner_dim = 8
    state_dim = 8
    dtype = torch.float32

    torch.manual_seed(seq_len + chunk_size)

    inputs = make_inputs(
        batch,
        seq_len,
        inner_dim,
        state_dim,
        dtype,
    )

    x, dt, A_log, B, C, D = inputs

    grad_output = torch.randn_like(x)

    y = selective_scan_triton(
        x,
        dt,
        A_log,
        B,
        C,
        D,
        chunk_size=chunk_size,
    )

    grads = torch.autograd.grad(
        y,
        inputs,
        grad_outputs=grad_output,
    )

    # --------------------------------------------------------
    # Reference
    # --------------------------------------------------------

    ref_inputs = [
        value.detach().float().requires_grad_(True)
        for value in inputs
    ]

    yr = reference_scan(*ref_inputs)

    ref_grads = torch.autograd.grad(
        yr,
        ref_inputs,
        grad_outputs=grad_output,
    )

    compare(
        "output",
        y,
        yr,
        3e-4,
        3e-4,
    )

    for name, actual, expected in zip(
        ["x", "dt", "A_log", "B", "C", "D"],
        grads,
        ref_grads,
    ):
        compare(
            name,
            actual,
            expected,
            3e-4,
            3e-4,
        )
