"""Optimized Triton backward implementation for Mamba S6.

Algorithm:
    1. Load the state entering the current chunk.
    2. Reconstruct every state in the chunk exactly once.
    3. Store reconstructed states in a reusable per-(batch, inner)
       workspace.
    4. Synchronize the CTA.
    5. Traverse the chunk in reverse and compute gradients.

Properties:
    - O(T) state reconstruction per sequence instead of O(T * C).
    - FP32 internal arithmetic and gradient accumulation.
    - Reusable chunk-local state workspace.
    - No full-sequence recurrent-state history.
    - Supports non-contiguous input tensors.
    - Atomic reductions for shared B, C, A_log and D gradients.

The workspace is private to each (batch, inner) program and reused
for every chunk.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _selective_scan_backward_kernel(
    X,
    DT,
    A_LOG,
    B,
    C,
    D,
    GRAD_Y,
    CHECKPOINTS,
    HISTORY,

    GRAD_X,
    GRAD_DT,
    GRAD_A_LOG,
    GRAD_B,
    GRAD_C,
    GRAD_D,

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

    # GRAD_Y strides: [batch, sequence, inner]
    stride_gyb,
    stride_gyt,
    stride_gye,

    SEQ_LEN: tl.constexpr,
    INNER_DIM: tl.constexpr,
    STATE_DIM: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
    NUM_CHUNKS: tl.constexpr,
    NUM_CHECKPOINTS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Compute gradients for one (batch, inner) pair."""

    batch_idx = tl.program_id(0)
    inner_idx = tl.program_id(1)

    n = tl.arange(0, BLOCK_N)
    state_mask = n < STATE_DIM

    # ---------------------------------------------------------
    # Load transition parameters.
    # ---------------------------------------------------------

    a_log = tl.load(
        A_LOG + inner_idx * stride_ab + n * stride_an,
        mask=state_mask,
        other=0.0,
    ).to(tl.float32)

    A = -tl.exp(a_log)

    d_value = tl.load(
        D + inner_idx * stride_de
    ).to(tl.float32)

    # Gradient propagated from the next timestep.
    carry = tl.zeros(
        (BLOCK_N,),
        dtype=tl.float32,
    )

    # Accumulated gradients for shared parameters.
    grad_a_acc = tl.zeros(
        (BLOCK_N,),
        dtype=tl.float32,
    )

    grad_d_acc = tl.full(
        (),
        0.0,
        dtype=tl.float32,
    )

    # ---------------------------------------------------------
    # Process chunks in reverse order.
    # ---------------------------------------------------------

    for chunk_offset in range(NUM_CHUNKS):

        chunk_idx = NUM_CHUNKS - 1 - chunk_offset

        chunk_start = chunk_idx * CHUNK_SIZE

        chunk_end = tl.minimum(
            chunk_start + CHUNK_SIZE,
            SEQ_LEN,
        )

        chunk_len = chunk_end - chunk_start

        # -----------------------------------------------------
        # Load the state entering this chunk.
        # -----------------------------------------------------

        if chunk_idx > 0 and NUM_CHECKPOINTS > 0:

            checkpoint_offset = (
                batch_idx
                * NUM_CHECKPOINTS
                * INNER_DIM
                * STATE_DIM
                + (chunk_idx - 1)
                * INNER_DIM
                * STATE_DIM
                + inner_idx * STATE_DIM
                + n
            )

            h_initial = tl.load(
                CHECKPOINTS + checkpoint_offset,
                mask=state_mask,
                other=0.0,
            ).to(tl.float32)

        else:

            h_initial = tl.zeros(
                (BLOCK_N,),
                dtype=tl.float32,
            )

        # -----------------------------------------------------
        # PASS 1: Reconstruct the states once.
        # -----------------------------------------------------

        h = h_initial

        for local_idx in range(CHUNK_SIZE):

            if local_idx < chunk_len:

                t = chunk_start + local_idx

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

                x_t = tl.load(
                    X + x_offset
                ).to(tl.float32)

                dt_t = tl.load(
                    DT + dt_offset
                ).to(tl.float32)

                b_t = tl.load(
                    B + b_offset,
                    mask=state_mask,
                    other=0.0,
                ).to(tl.float32)

                decay = tl.exp(dt_t * A)

                injection = dt_t * b_t * x_t

                h = decay * h + injection

                # Workspace layout:
                # [batch, inner, chunk_size, state]

                history_offset = (
                    (
                        batch_idx * INNER_DIM
                        + inner_idx
                    )
                    * CHUNK_SIZE
                    + local_idx
                ) * STATE_DIM + n

                tl.store(
                    HISTORY + history_offset,
                    h,
                    mask=state_mask,
                )

        # Ensure all state stores are complete before reverse reads.
        tl.debug_barrier()

        # -----------------------------------------------------
        # PASS 2: Reverse recurrence.
        # -----------------------------------------------------

        for reverse_offset in range(CHUNK_SIZE):

            local_idx = chunk_len - 1 - reverse_offset

            if local_idx >= 0:

                t = chunk_start + local_idx

                # ---------------------------------------------
                # Load reconstructed h_t.
                # ---------------------------------------------

                history_offset = (
                    (
                        batch_idx * INNER_DIM
                        + inner_idx
                    )
                    * CHUNK_SIZE
                    + local_idx
                ) * STATE_DIM + n

                h_t = tl.load(
                    HISTORY + history_offset,
                    mask=state_mask,
                    other=0.0,
                ).to(tl.float32)

                # ---------------------------------------------
                # Load h_(t-1).
                # ---------------------------------------------

                if local_idx > 0:

                    previous_history_offset = (
                        (
                            batch_idx * INNER_DIM
                            + inner_idx
                        )
                        * CHUNK_SIZE
                        + local_idx - 1
                    ) * STATE_DIM + n

                    h_prev = tl.load(
                        HISTORY + previous_history_offset,
                        mask=state_mask,
                        other=0.0,
                    ).to(tl.float32)

                else:

                    h_prev = h_initial

                # ---------------------------------------------
                # Load timestep inputs.
                # ---------------------------------------------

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

                gy_offset = (
                    batch_idx * stride_gyb
                    + t * stride_gyt
                    + inner_idx * stride_gye
                )

                x_t = tl.load(
                    X + x_offset
                ).to(tl.float32)

                dt_t = tl.load(
                    DT + dt_offset
                ).to(tl.float32)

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

                grad_y_t = tl.load(
                    GRAD_Y + gy_offset
                ).to(tl.float32)

                # ---------------------------------------------
                # Backward recurrence.
                # ---------------------------------------------

                decay = tl.exp(dt_t * A)

                grad_h = grad_y_t * c_t + carry

                # Gradient with respect to x.
                grad_x_t = (
                    grad_y_t * d_value
                    + tl.sum(
                        grad_h * dt_t * b_t,
                        axis=0,
                    )
                )

                # Gradient with respect to dt.
                grad_dt_t = tl.sum(
                    grad_h * (
                        A * decay * h_prev
                        + b_t * x_t
                    ),
                    axis=0,
                )

                # Gradient with respect to B.
                grad_b_t = grad_h * dt_t * x_t

                # Gradient with respect to C.
                grad_c_t = grad_y_t * h_t

                # Gradient with respect to A_log.
                grad_a_acc += (
                    grad_h
                    * decay
                    * dt_t
                    * A
                    * h_prev
                )

                # Gradient with respect to D.
                grad_d_acc += grad_y_t * x_t

                # Propagate gradient to the previous state.
                carry = grad_h * decay

                # ---------------------------------------------
                # Store x and dt gradients.
                # ---------------------------------------------

                grad_x_offset = (
                    batch_idx * SEQ_LEN * INNER_DIM
                    + t * INNER_DIM
                    + inner_idx
                )

                tl.store(
                    GRAD_X + grad_x_offset,
                    grad_x_t,
                )

                tl.store(
                    GRAD_DT + grad_x_offset,
                    grad_dt_t,
                )

                # ---------------------------------------------
                # Reduce B and C gradients over inner_dim.
                # ---------------------------------------------

                grad_b_offset = (
                    batch_idx * SEQ_LEN * STATE_DIM
                    + t * STATE_DIM
                    + n
                )

                grad_c_offset = (
                    batch_idx * SEQ_LEN * STATE_DIM
                    + t * STATE_DIM
                    + n
                )

                tl.atomic_add(
                    GRAD_B + grad_b_offset,
                    grad_b_t,
                    mask=state_mask,
                    sem="relaxed",
                )

                tl.atomic_add(
                    GRAD_C + grad_c_offset,
                    grad_c_t,
                    mask=state_mask,
                    sem="relaxed",
                )

        # The workspace can now be reused by the next chunk.
        # Every CTA owns a distinct (batch, inner) workspace.

    # ---------------------------------------------------------
    # Accumulate A_log gradients over batch.
    # ---------------------------------------------------------

    grad_a_offset = (
        inner_idx * stride_ab
        + n * stride_an
    )

    tl.atomic_add(
        GRAD_A_LOG + grad_a_offset,
        grad_a_acc,
        mask=state_mask,
        sem="relaxed",
    )

    # ---------------------------------------------------------
    # Accumulate D gradients over batch and sequence.
    # ---------------------------------------------------------

    tl.atomic_add(
        GRAD_D + inner_idx,
        grad_d_acc,
        sem="relaxed",
    )


def selective_scan_backward(
    x: torch.Tensor,
    dt: torch.Tensor,
    A_log: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    grad_y: torch.Tensor,
    checkpoints: torch.Tensor,
    chunk_size: int = 64,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Compute gradients of the Mamba S6 selective scan.

    Args:
        x: [batch, sequence, inner]
        dt: [batch, sequence, inner]
        A_log: [inner, state]
        B: [batch, sequence, state]
        C: [batch, sequence, state]
        D: [inner]
        grad_y: [batch, sequence, inner]
        checkpoints: [batch, num_checkpoints, inner, state]
        chunk_size: Checkpoint interval.

    Returns:
        grad_x, grad_dt, grad_A_log, grad_B, grad_C, grad_D

    Internal calculations and accumulation use FP32.
    Returned gradients use the corresponding input dtypes.
    """

    # ---------------------------------------------------------
    # Validation
    # ---------------------------------------------------------

    if not x.is_cuda:
        raise ValueError(
            "Triton backward requires CUDA tensors."
        )

    tensors = (
        dt,
        A_log,
        B,
        C,
        D,
        grad_y,
        checkpoints,
    )

    if any(t.device != x.device for t in tensors):
        raise ValueError(
            "All tensors must share the same CUDA device."
        )

    if chunk_size <= 0:
        raise ValueError(
            "chunk_size must be positive."
        )

    if x.ndim != 3:
        raise ValueError(
            "x must have shape [batch, sequence, inner]."
        )

    batch_size, seq_len, inner_dim = x.shape

    if (
        batch_size <= 0
        or seq_len <= 0
        or inner_dim <= 0
    ):
        raise ValueError(
            "Batch, sequence and inner dimensions must be positive."
        )

    if dt.shape != x.shape or grad_y.shape != x.shape:
        raise ValueError(
            "dt and grad_y must have the same shape as x."
        )

    if A_log.ndim != 2 or A_log.shape[0] != inner_dim:
        raise ValueError(
            "A_log must have shape [inner, state]."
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

    if B.shape != expected_bc_shape or C.shape != expected_bc_shape:
        raise ValueError(
            f"B and C must have shape {expected_bc_shape}."
        )

    if D.shape != (inner_dim,):
        raise ValueError(
            f"D must have shape {(inner_dim,)}."
        )

    differentiable_inputs = (
        x,
        dt,
        A_log,
        B,
        C,
        D,
        grad_y,
    )

    if not all(
        torch.is_floating_point(t)
        for t in differentiable_inputs
    ):
        raise TypeError(
            "All differentiable inputs must be floating-point tensors."
        )

    if checkpoints.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise TypeError(
            "Unsupported checkpoint dtype."
        )

    if checkpoints.ndim != 4:
        raise ValueError(
            "checkpoints must have four dimensions."
        )

    num_chunks = triton.cdiv(
        seq_len,
        chunk_size,
    )

    num_checkpoints = max(
        0,
        num_chunks - 1,
    )

    expected_checkpoint_shape = (
        batch_size,
        num_checkpoints,
        inner_dim,
        state_dim,
    )

    if checkpoints.shape != expected_checkpoint_shape:
        raise ValueError(
            f"checkpoints must have shape "
            f"{expected_checkpoint_shape}, "
            f"got {tuple(checkpoints.shape)}."
        )

    # ---------------------------------------------------------
    # Allocate FP32 gradient buffers.
    # ---------------------------------------------------------

    grad_x_fp32 = torch.empty(
        (batch_size, seq_len, inner_dim),
        device=x.device,
        dtype=torch.float32,
    )

    grad_dt_fp32 = torch.empty_like(
        grad_x_fp32
    )

    grad_A_log_fp32 = torch.zeros(
        A_log.shape,
        device=x.device,
        dtype=torch.float32,
    )

    grad_B_fp32 = torch.zeros(
        B.shape,
        device=x.device,
        dtype=torch.float32,
    )

    grad_C_fp32 = torch.zeros(
        C.shape,
        device=x.device,
        dtype=torch.float32,
    )

    grad_D_fp32 = torch.zeros(
        D.shape,
        device=x.device,
        dtype=torch.float32,
    )

    # ---------------------------------------------------------
    # Reusable chunk-local workspace.
    #
    # Shape:
    # [batch, inner, chunk_size, state]
    #
    # FP32 is required because reconstructed states are FP32.
    # ---------------------------------------------------------

    history = torch.empty(
        (
            batch_size,
            inner_dim,
            chunk_size,
            state_dim,
        ),
        device=x.device,
        dtype=torch.float32,
    )

    # ---------------------------------------------------------
    # Launch kernel.
    # ---------------------------------------------------------

    grid = (
        batch_size,
        inner_dim,
    )

    _selective_scan_backward_kernel[grid](
        x,
        dt,
        A_log,
        B,
        C,
        D,
        grad_y,
        checkpoints,
        history,

        grad_x_fp32,
        grad_dt_fp32,
        grad_A_log_fp32,
        grad_B_fp32,
        grad_C_fp32,
        grad_D_fp32,

        x.stride(0),
        x.stride(1),
        x.stride(2),

        dt.stride(0),
        dt.stride(1),
        dt.stride(2),

        A_log.stride(0),
        A_log.stride(1),

        B.stride(0),
        B.stride(1),
        B.stride(2),

        C.stride(0),
        C.stride(1),
        C.stride(2),

        D.stride(0),

        grad_y.stride(0),
        grad_y.stride(1),
        grad_y.stride(2),

        SEQ_LEN=seq_len,
        INNER_DIM=inner_dim,
        STATE_DIM=state_dim,
        CHUNK_SIZE=chunk_size,
        NUM_CHUNKS=num_chunks,
        NUM_CHECKPOINTS=num_checkpoints,
        BLOCK_N=triton.next_power_of_2(state_dim),

        num_warps=4,
    )

    # ---------------------------------------------------------
    # Return gradients in original input dtypes.
    # ---------------------------------------------------------

    return (
        grad_x_fp32.to(x.dtype),
        grad_dt_fp32.to(dt.dtype),
        grad_A_log_fp32.to(A_log.dtype),
        grad_B_fp32.to(B.dtype),
        grad_C_fp32.to(C.dtype),
        grad_D_fp32.to(D.dtype),
    )
