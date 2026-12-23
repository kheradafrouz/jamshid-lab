from __future__ import annotations

import torch
import triton
import triton.language as tl

from .gated_delta_rule import (
    _validate_inputs,
    gated_delta_backward,
)


@triton.jit
def _gated_delta_grouped_forward_kernel(
    Q,
    K,
    V,
    BETA,
    ALPHA,
    OUT,
    STATES,
    T: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
):
    row_block = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)

    rows = row_block * ROWS_PER_PROGRAM + tl.arange(
        0, ROWS_PER_PROGRAM
    )
    cols = tl.arange(0, D)

    row_mask = rows < D

    state = tl.full(
        (ROWS_PER_PROGRAM, D),
        0.0,
        dtype=tl.float32,
    )

    state_base = (
        ((batch * (T + 1)) * H + head) * D * D
    )

    state_offsets = (
        state_base
        + rows[:, None] * D
        + cols[None, :]
    )

    tl.store(
        STATES + state_offsets,
        state,
        mask=row_mask[:, None],
    )

    for t in tl.range(0, T):

        base = ((batch * T + t) * H + head) * D
        gate_offset = (batch * T + t) * H + head

        # Q and K are shared by all rows in this program.
        q = tl.load(
            Q + base + cols
        ).to(tl.float32)

        k = tl.load(
            K + base + cols
        ).to(tl.float32)

        # Each row has its own value component.
        v_rows = tl.load(
            V + base + rows,
            mask=row_mask,
            other=0.0,
        ).to(tl.float32)

        beta = tl.load(
            BETA + gate_offset
        ).to(tl.float32)

        alpha = tl.load(
            ALPHA + gate_offset
        ).to(tl.float32)

        # A_t = alpha_t * S_(t-1)
        state = alpha * state

        # Delta-rule correction.
        sk = tl.sum(
            state * k[None, :],
            axis=1,
        )

        state = (
            state
            - beta * sk[:, None] * k[None, :]
        )

        # Write new association.
        state = (
            state
            + beta * v_rows[:, None] * k[None, :]
        )

        # Read memory.
        out_rows = tl.sum(
            state * q[None, :],
            axis=1,
        )

        output_base = base + rows

        tl.store(
            OUT + output_base,
            out_rows,
            mask=row_mask,
        )

        # Save S_t for the backward kernel.
        state_base = (
            ((batch * (T + 1) + (t + 1)) * H + head)
            * D * D
        )

        state_offsets = (
            state_base
            + rows[:, None] * D
            + cols[None, :]
        )

        tl.store(
            STATES + state_offsets,
            state,
            mask=row_mask[:, None],
        )


def gated_delta_grouped_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    alpha: torch.Tensor,
    rows_per_program: int = 4,
):
    B, T, H, D = _validate_inputs(
        q, k, v, beta, alpha
    )

    if rows_per_program not in (1, 2, 4, 8, 16):
        raise ValueError(
            "rows_per_program must be one of 1, 2, 4, 8, 16."
        )

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    beta = beta.squeeze(-1).contiguous()
    alpha = alpha.squeeze(-1).contiguous()

    output = torch.empty_like(q)

    states = torch.empty(
        (B, T + 1, H, D, D),
        device=q.device,
        dtype=torch.float32,
    )

    grid = (
        triton.cdiv(D, rows_per_program),
        H,
        B,
    )

    _gated_delta_grouped_forward_kernel[grid](
        q,
        k,
        v,
        beta,
        alpha,
        output,
        states,
        T=T,
        H=H,
        D=D,
        ROWS_PER_PROGRAM=rows_per_program,
        num_warps=4,
    )

    return output, states


class GatedDeltaGroupedFunction(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        beta,
        alpha,
        rows_per_program,
    ):
        output, states = gated_delta_grouped_forward(
            q,
            k,
            v,
            beta,
            alpha,
            rows_per_program=rows_per_program,
        )

        ctx.save_for_backward(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            beta.contiguous(),
            alpha.contiguous(),
            states,
        )

        return output

    @staticmethod
    def backward(ctx, grad_output):

        q, k, v, beta, alpha, states = ctx.saved_tensors

        gradients = gated_delta_backward(
            q,
            k,
            v,
            beta,
            alpha,
            states,
            grad_output.contiguous(),
        )

        grad_q, grad_k, grad_v, grad_beta, grad_alpha = gradients

        return (
            grad_q,
            grad_k,
            grad_v,
            grad_beta,
            grad_alpha,
            None,
        )


def gated_delta_recurrent_optimized(
    q,
    k,
    v,
    beta,
    alpha,
    rows_per_program=4,
):
    """Grouped-row recurrent DeltaNet with custom backward."""

    return GatedDeltaGroupedFunction.apply(
        q,
        k,
        v,
        beta,
        alpha,
        rows_per_program,
    )
