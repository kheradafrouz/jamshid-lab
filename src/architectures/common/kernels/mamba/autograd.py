"""PyTorch autograd integration for the Triton Mamba selective scan."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.autograd import Function

from .forward import selective_scan_forward
from .backward import selective_scan_backward


class _SelectiveScanTritonFunction(Function):
    """Selective scan with a Triton forward and Triton backward."""

    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        dt: Tensor,
        A_log: Tensor,
        B: Tensor,
        C: Tensor,
        D: Tensor,
        chunk_size: int,
    ) -> Tensor:
        if chunk_size <= 0:
            raise ValueError(
                f"chunk_size must be positive, got {chunk_size}"
            )

        y, checkpoints = selective_scan_forward(
            x=x,
            dt=dt,
            A_log=A_log,
            B=B,
            C=C,
            D=D,
            chunk_size=chunk_size,
            return_checkpoints=True,
        )

        ctx.save_for_backward(
            x,
            dt,
            A_log,
            B,
            C,
            D,
            checkpoints,
        )
        ctx.chunk_size = chunk_size

        return y

    @staticmethod
    def backward(ctx, grad_y: Tensor):
        (
            x,
            dt,
            A_log,
            B,
            C,
            D,
            checkpoints,
        ) = ctx.saved_tensors

        if grad_y is None:
            return (None, None, None, None, None, None, None)

        (
            grad_x,
            grad_dt,
            grad_A_log,
            grad_B,
            grad_C,
            grad_D,
        ) = selective_scan_backward(
            x=x,
            dt=dt,
            A_log=A_log,
            B=B,
            C=C,
            D=D,
            grad_y=grad_y,
            checkpoints=checkpoints,
            chunk_size=ctx.chunk_size,
        )

        return (
            grad_x,
            grad_dt,
            grad_A_log,
            grad_B,
            grad_C,
            grad_D,
            None,  # chunk_size is not differentiable
        )


def selective_scan_triton(
    x: Tensor,
    dt: Tensor,
    A_log: Tensor,
    B: Tensor,
    C: Tensor,
    D: Tensor,
    chunk_size: int = 64,
) -> Tensor:
    """Run the Triton selective scan with PyTorch autograd support.

    Args:
        x: Input tensor, shape (batch, sequence, inner).
        dt: Delta tensor, shape (batch, sequence, inner).
        A_log: Log transition parameters, shape (inner, state).
        B: Input-dependent B tensor, shape (batch, sequence, state).
        C: Input-dependent C tensor, shape (batch, sequence, state).
        D: Skip connection parameter, shape (inner,).
        chunk_size: Number of sequence positions per checkpoint chunk.

    Returns:
        Output tensor, shape (batch, sequence, inner).
    """
    return _SelectiveScanTritonFunction.apply(
        x,
        dt,
        A_log,
        B,
        C,
        D,
        chunk_size,
    )