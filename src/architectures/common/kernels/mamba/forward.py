"""Fused Triton implementation of the Mamba S6 selective scan.

Implements:

    A = -exp(A_log)

    h_t = exp(dt_t * A) * h_(t-1)
          + dt_t * B_t * x_t

    y_t = sum(h_t * C_t, dim=-1) + D * x_t

The recurrence is sequential over time inside each Triton program.
Batch and inner dimensions are processed in parallel.

All internal arithmetic is performed in FP32.

Features:
    - FP32, FP16 and BF16 input support
    - Non-contiguous input support
    - Arbitrary positive sequence lengths
    - Arbitrary batch, inner and state dimensions
    - Configurable state checkpointing
    - No full recurrent-state history allocation

Checkpoint format:

    [batch, num_checkpoints, inner, state]

Each checkpoint stores the state immediately after a chunk,
except for the final chunk. The initial state is always zero.

This allows backward to reconstruct each chunk from its
incoming state without storing every intermediate state.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _selective_scan_forward_kernel(
    X,
    DT,
    A_LOG,
    B,
    C,
    D,
    Y,
    CHECKPOINTS,

    # X strides: [batch, sequence, inner]
    stride_xb,
    stride_xt,
    stride_xe,

    # DT strides: [batch, sequence, inner]
    stride_dtb,
    stride_dtt,
    stride_dte,

    # A_LOG strides: [inner, state]
    stride_ab,
    stride_an,

    # B strides: [batch, sequence, state]
    stride_bb,
    stride_bt,
    stride_bn,

    # C strides: [batch, sequence, state]
    stride_cb,
    stride_ct,
    stride_cn,

    # D stride
    stride_de,

    SEQ_LEN: tl.constexpr,
    INNER_DIM: tl.constexpr,
    STATE_DIM: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    NUM_CHECKPOINTS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused recurrent selective scan with boundary checkpoints.

    Grid:
        (batch_size, inner_dim)

    Each program owns one (batch, inner) pair and maintains
    its recurrent state vector of size STATE_DIM.

    The state is stored after each completed chunk, excluding
    the final chunk because its boundary is not required for
    reconstructing the forward computation.
    """

    batch_idx = tl.program_id(0)
    inner_idx = tl.program_id(1)

    n = tl.arange(0, BLOCK_N)
    state_mask = n < STATE_DIM

    # ---------------------------------------------------------
    # Load state transition parameters
    # ---------------------------------------------------------

    a_log = tl.load(
        A_LOG
        + inner_idx * stride_ab
        + n * stride_an,
        mask=state_mask,
        other=0.0,
    ).to(tl.float32)

    A = -tl.exp(a_log)

    d_value = tl.load(
        D + inner_idx * stride_de
    ).to(tl.float32)

    # ---------------------------------------------------------
    # Initial recurrent state
    # ---------------------------------------------------------

    h = tl.zeros((BLOCK_N,), dtype=tl.float32)

    # ---------------------------------------------------------
    # Sequential scan
    # ---------------------------------------------------------

    for t in range(SEQ_LEN):

        # Input offsets.
        x_offset = (
            batch_idx * stride_xb
            + t * stride_xt
            + inner_idx * stride_xe
        )

        dt_offset = (
            batch_idx * stride_dtb
            + t * stride_dtt
            + inner_idx * stride_dte
        )

        b_offset = (
            batch_idx * stride_bb
            + t * stride_bt
            + n * stride_bn
        )

        c_offset = (
            batch_idx * stride_cb
            + t * stride_ct
            + n * stride_cn
        )

        # Load scalar inputs.
        x_t = tl.load(X + x_offset).to(tl.float32)
        dt_t = tl.load(DT + dt_offset).to(tl.float32)

        # Load selective state parameters.
        b_t = tl.load(
            B + b_offset,
            mask=state_mask,
            other=0.0,
        ).to(tl.float32)

        c_t = tl.load(
            C + c_offset,
            mask=state_mask,
            other=0.0,
        ).to(tl.float32)

        # -----------------------------------------------------
        # State transition
        # -----------------------------------------------------

        decay = tl.exp(dt_t * A)
        injection = dt_t * b_t * x_t

        h = decay * h + injection

        # -----------------------------------------------------
        # Readout
        # -----------------------------------------------------

        state_output = tl.sum(h * c_t, axis=0)
        y_t = state_output + d_value * x_t

        y_offset = (
            batch_idx * SEQ_LEN * INNER_DIM
            + t * INNER_DIM
            + inner_idx
        )

        tl.store(Y + y_offset, y_t)

        # -----------------------------------------------------
        # Boundary checkpoint
        # -----------------------------------------------------

        # Store only completed intermediate chunk boundaries.
        #
        # Example:
        #   seq_len = 512
        #   chunk_size = 64
        #
        #   checkpoints are stored after:
        #       t = 63, 127, 191, 255, 319, 383, 447
        #
        # The final state after t=511 is not needed for
        # reconstructing any forward chunk.

        if (
            NUM_CHECKPOINTS > 0
            and (t + 1) % CHUNK_SIZE == 0
            and (t + 1) < SEQ_LEN
        ):

            checkpoint_idx = t // CHUNK_SIZE

            checkpoint_offset = (
                batch_idx
                * NUM_CHECKPOINTS
                * INNER_DIM
                * STATE_DIM
                + checkpoint_idx
                * INNER_DIM
                * STATE_DIM
                + inner_idx * STATE_DIM
                + n
            )

            tl.store(
                CHECKPOINTS + checkpoint_offset,
                h,
                mask=state_mask,
            )


def selective_scan_forward(
    x: torch.Tensor,
    dt: torch.Tensor,
    A_log: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    chunk_size: int = 64,
    return_checkpoints: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Launch the Triton selective scan forward kernel.

    Args:
        x:
            [batch, sequence, inner]

        dt:
            [batch, sequence, inner]

        A_log:
            [inner, state]

        B:
            [batch, sequence, state]

        C:
            [batch, sequence, state]

        D:
            [inner]

        chunk_size:
            Number of timesteps per checkpoint interval.

        return_checkpoints:
            If False, return only y.

            If True, return (y, checkpoints).

    Returns:
        y:
            [batch, sequence, inner]

        checkpoints (optional):
            [batch, num_checkpoints, inner, state]

    Internal computation:
        FP32

    Output dtype:
        Same as x.dtype

    Checkpoint dtype:
        FP32
    """

    # ---------------------------------------------------------
    # Input validation
    # ---------------------------------------------------------

    if not x.is_cuda:
        raise ValueError(
            "Triton selective scan requires CUDA tensors."
        )

    tensors = (dt, A_log, B, C, D)

    if any(t.device != x.device for t in tensors):
        raise ValueError(
            "All selective scan tensors must share one device."
        )

    if not all(
        torch.is_floating_point(t)
        for t in (x, *tensors)
    ):
        raise TypeError(
            "All selective scan inputs must be floating-point tensors."
        )

    if x.ndim != 3:
        raise ValueError(
            "x must have shape [batch, sequence, inner]."
        )

    if dt.shape != x.shape:
        raise ValueError(
            "dt must have the same shape as x."
        )

    if chunk_size <= 0:
        raise ValueError(
            "chunk_size must be positive."
        )

    batch_size, seq_len, inner_dim = x.shape

    if batch_size <= 0 or inner_dim <= 0:
        raise ValueError(
            "Batch and inner dimensions must be positive."
        )

    if seq_len == 0:
        raise ValueError(
            "Selective scan requires a non-empty sequence."
        )

    if A_log.ndim != 2:
        raise ValueError(
            "A_log must have shape [inner, state]."
        )

    if A_log.shape[0] != inner_dim:
        raise ValueError(
            "A_log inner dimension does not match x."
        )

    state_dim = A_log.shape[1]

    if state_dim <= 0:
        raise ValueError(
            "State dimension must be positive."
        )

    expected_bc_shape = (
        batch_size,
        seq_len,
        state_dim,
    )

    if B.shape != expected_bc_shape:
        raise ValueError(
            f"B must have shape {expected_bc_shape}, "
            f"got {tuple(B.shape)}."
        )

    if C.shape != expected_bc_shape:
        raise ValueError(
            f"C must have shape {expected_bc_shape}, "
            f"got {tuple(C.shape)}."
        )

    if D.shape != (inner_dim,):
        raise ValueError(
            f"D must have shape {(inner_dim,)}, "
            f"got {tuple(D.shape)}."
        )

    # ---------------------------------------------------------
    # Checkpoint configuration
    # ---------------------------------------------------------

    num_chunks = triton.cdiv(seq_len, chunk_size)

    # The final chunk's ending state is not needed.
    num_checkpoints = max(0, num_chunks - 1)

    # The kernel must not write checkpoints unless requested.
    kernel_num_checkpoints = (
        num_checkpoints if return_checkpoints else 0
    )

    # ---------------------------------------------------------
    # Output allocation
    # ---------------------------------------------------------

    y = torch.empty(
        (batch_size, seq_len, inner_dim),
        device=x.device,
        dtype=x.dtype,
    )

    if return_checkpoints:
        checkpoints = torch.empty(
            (
                batch_size,
                num_checkpoints,
                inner_dim,
                state_dim,
            ),
            device=x.device,
            dtype=torch.float32,
        )
    else:
        # A valid CUDA pointer is still passed to the kernel.
        # It is never accessed when NUM_CHECKPOINTS == 0.
        checkpoints = torch.empty(
            (0,),
            device=x.device,
            dtype=torch.float32,
        )

    # ---------------------------------------------------------
    # Kernel configuration
    # ---------------------------------------------------------

    block_n = triton.next_power_of_2(state_dim)

    grid = (
        batch_size,
        inner_dim,
    )

    # ---------------------------------------------------------
    # Launch
    # ---------------------------------------------------------

    _selective_scan_forward_kernel[grid](
        x,
        dt,
        A_log,
        B,
        C,
        D,
        y,
        checkpoints,

        # X strides
        x.stride(0),
        x.stride(1),
        x.stride(2),

        # DT strides
        dt.stride(0),
        dt.stride(1),
        dt.stride(2),

        # A_log strides
        A_log.stride(0),
        A_log.stride(1),

        # B strides
        B.stride(0),
        B.stride(1),
        B.stride(2),

        # C strides
        C.stride(0),
        C.stride(1),
        C.stride(2),

        # D stride
        D.stride(0),

        SEQ_LEN=seq_len,
        INNER_DIM=inner_dim,
        STATE_DIM=state_dim,
        CHUNK_SIZE=chunk_size,
        NUM_CHECKPOINTS=kernel_num_checkpoints,
        BLOCK_N=block_n,

        num_warps=4,
    )

    if return_checkpoints:
        return y, checkpoints

    return y
