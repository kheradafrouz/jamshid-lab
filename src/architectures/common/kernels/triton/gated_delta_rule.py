from __future__ import annotations

import torch
import triton
import triton.language as tl


# ============================================================
# Forward
# ============================================================

@triton.jit
def _gated_delta_forward_kernel(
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
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    batch = tl.program_id(2)

    d = tl.arange(0, D)

    state = tl.full((D,), 0.0, dtype=tl.float32)

    # Store initial state S_0.
    state_base = (
        ((batch * (T + 1)) * H + head) * D + row
    ) * D

    tl.store(STATES + state_base + d, state)

    for t in tl.range(0, T):

        base = ((batch * T + t) * H + head) * D
        gate_offset = (batch * T + t) * H + head

        q = tl.load(Q + base + d).to(tl.float32)
        k = tl.load(K + base + d).to(tl.float32)
        v_row = tl.load(V + base + row).to(tl.float32)

        beta = tl.load(BETA + gate_offset).to(tl.float32)
        alpha = tl.load(ALPHA + gate_offset).to(tl.float32)

        # A_t = alpha_t * S_(t-1)
        state = alpha * state

        # Delta-rule correction.
        sk = tl.sum(state * k, axis=0)
        state = state - beta * sk * k

        # Write new association.
        state = state + beta * v_row * k

        # Read memory.
        out_row = tl.sum(state * q, axis=0)

        tl.store(OUT + base + row, out_row)

        # Store S_t.
        state_base = (
            ((batch * (T + 1) + (t + 1)) * H + head) * D
            + row
        ) * D

        tl.store(STATES + state_base + d, state)


# ============================================================
# Backward
# One CTA handles one complete (batch, head) state matrix.
# ============================================================


@triton.jit
def _gated_delta_backward_kernel(
    Q,
    K,
    V,
    BETA,
    ALPHA,
    STATES,
    GRAD_OUT,
    GRAD_Q,
    GRAD_K,
    GRAD_V,
    GRAD_BETA,
    GRAD_ALPHA,
    T: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
):
    head = tl.program_id(0)
    batch = tl.program_id(1)

    d = tl.arange(0, D)
    rows = d[:, None]
    cols = d[None, :]

    # Gradient of recurrent state.
    grad_state = tl.full(
        (D, D),
        0.0,
        dtype=tl.float32,
    )

    # Reverse-time recurrence.
    for t in tl.range(T - 1, -1, -1):

        base = ((batch * T + t) * H + head) * D
        gate_offset = (batch * T + t) * H + head

        # Previous state: S_(t-1)
        state_base = (
            ((batch * (T + 1) + t) * H + head)
            * D * D
        )

        previous_state = tl.load(
            STATES + state_base + rows * D + cols
        ).to(tl.float32)

        # Load Q, K and V independently.
        q = tl.load(
            Q + base + d
        ).to(tl.float32)

        k = tl.load(
            K + base + d
        ).to(tl.float32)

        v = tl.load(
            V + base + d
        ).to(tl.float32)

        # Upstream output gradient.
        grad_o = tl.load(
            GRAD_OUT + base + d
        ).to(tl.float32)

        beta = tl.load(
            BETA + gate_offset
        ).to(tl.float32)

        alpha = tl.load(
            ALPHA + gate_offset
        ).to(tl.float32)

        # Current state: S_t
        current_state_base = (
            ((batch * (T + 1) + (t + 1)) * H + head)
            * D * D
        )

        current_state = tl.load(
            STATES
            + current_state_base
            + rows * D
            + cols
        ).to(tl.float32)

        # ------------------------------------------------
        # Gradient from output:
        # O_t = S_t @ q_t
        # ------------------------------------------------

        grad_state = (
            grad_state
            + grad_o[:, None] * q[None, :]
        )

        # ------------------------------------------------
        # Forward residual:
        # r = v - alpha * (S_prev @ k)
        # ------------------------------------------------

        previous_prediction = tl.sum(
            previous_state * k[None, :],
            axis=1,
        )

        previous_prediction = (
            alpha * previous_prediction
        )

        residual = v - previous_prediction

        # u = G @ k
        u = tl.sum(
            grad_state * k[None, :],
            axis=1,
        )

        # ------------------------------------------------
        # Gradient Q
        # ------------------------------------------------

        grad_q = tl.sum(
            current_state * grad_o[:, None],
            axis=0,
        )

        # ------------------------------------------------
        # Gradient V
        # ------------------------------------------------

        grad_v = beta * u

        # ------------------------------------------------
        # Gradient beta
        # ------------------------------------------------

        grad_beta = tl.sum(
            residual * u,
            axis=0,
        )

        # ------------------------------------------------
        # Gradient K
        # ------------------------------------------------

        grad_k_first = tl.sum(
            grad_state * residual[:, None],
            axis=0,
        )

        grad_k_second = tl.sum(
            previous_state * u[:, None],
            axis=0,
        )

        grad_k = beta * (
            grad_k_first
            - alpha * grad_k_second
        )

        # ------------------------------------------------
        # Gradient of state transition
        # ------------------------------------------------

        d_state = (
            grad_state
            - beta * u[:, None] * k[None, :]
        )

        # ------------------------------------------------
        # Gradient alpha
        # ------------------------------------------------

        grad_alpha = tl.sum(
            d_state * previous_state,
            axis=0,
        )

        grad_alpha = tl.sum(
            grad_alpha,
            axis=0,
        )

        # ------------------------------------------------
        # Propagate gradient to previous state
        # ------------------------------------------------

        grad_state = alpha * d_state

        # ------------------------------------------------
        # Store gradients
        # ------------------------------------------------

        tl.store(
            GRAD_Q + base + d,
            grad_q,
        )

        tl.store(
            GRAD_K + base + d,
            grad_k,
        )

        tl.store(
            GRAD_V + base + d,
            grad_v,
        )

        tl.store(
            GRAD_BETA + gate_offset,
            grad_beta,
        )

        tl.store(
            GRAD_ALPHA + gate_offset,
            grad_alpha,
        )



# ============================================================
# Python wrappers
# ============================================================


def _validate_inputs(q, k, v, beta, alpha):

    tensors = {
        "q": q,
        "k": k,
        "v": v,
        "beta": beta,
        "alpha": alpha,
    }

    # All inputs must be CUDA tensors on the same device.
    if not q.is_cuda:
        raise ValueError("Triton kernel requires CUDA tensors.")

    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor."
            )

        if not tensor.is_cuda:
            raise ValueError(
                f"{name} must be a CUDA tensor."
            )

        if tensor.device != q.device:
            raise ValueError(
                f"{name} is on {tensor.device}, "
                f"expected {q.device}."
            )

    # Validate q shape.
    if q.ndim != 4:
        raise ValueError(
            "q must have shape [B, T, H, D]."
        )

    B, T, H, D = q.shape

    if D != 64:
        raise ValueError(
            f"Expected D=64, got {D}."
        )

    # q, k and v must have identical shapes.
    if k.shape != q.shape or v.shape != q.shape:
        raise ValueError(
            "q, k and v must have identical shapes."
        )

    # Validate gate shapes.
    expected_gate_shape = (B, T, H, 1)

    if beta.shape != expected_gate_shape:
        raise ValueError(
            f"Invalid beta shape: {tuple(beta.shape)}, "
            f"expected {expected_gate_shape}."
        )

    if alpha.shape != expected_gate_shape:
        raise ValueError(
            f"Invalid alpha shape: {tuple(alpha.shape)}, "
            f"expected {expected_gate_shape}."
        )

    # Supported floating-point dtypes.
    allowed_dtypes = (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    )

    for name, tensor in tensors.items():
        if tensor.dtype not in allowed_dtypes:
            raise TypeError(
                f"{name} has unsupported dtype: {tensor.dtype}."
            )

    # q, k and v must share the same dtype.
    if not (q.dtype == k.dtype == v.dtype):
        raise ValueError(
            "q, k and v must have the same dtype: "
            f"q={q.dtype}, k={k.dtype}, v={v.dtype}."
        )

    # beta and alpha may use different floating-point dtypes.
    # Their values are converted to FP32 inside the Triton kernel.

    return B, T, H, D


def gated_delta_forward_with_states(q, k, v, beta, alpha):

    B, T, H, D = _validate_inputs(
        q, k, v, beta, alpha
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

    grid = (D, H, B)

    _gated_delta_forward_kernel[grid](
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
        num_warps=4,
    )

    return output, states


def gated_delta_backward(
    q,
    k,
    v,
    beta,
    alpha,
    states,
    grad_output,
):

    B, T, H, D = _validate_inputs(
        q, k, v, beta, alpha
    )

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    beta = beta.squeeze(-1).contiguous()
    alpha = alpha.squeeze(-1).contiguous()

    grad_output = grad_output.contiguous()

    grad_q = torch.empty_like(q)
    grad_k = torch.empty_like(k)
    grad_v = torch.empty_like(v)

    grad_beta = torch.empty(
        (B, T, H),
        device=q.device,
        dtype=torch.float32,
    )

    grad_alpha = torch.empty_like(grad_beta)

    grid = (H, B)

    _gated_delta_backward_kernel[grid](
        q,
        k,
        v,
        beta,
        alpha,
        states,
        grad_output,
        grad_q,
        grad_k,
        grad_v,
        grad_beta,
        grad_alpha,
        T=T,
        H=H,
        D=D,
        num_warps=8,
    )

    return (
        grad_q,
        grad_k,
        grad_v,
        grad_beta.unsqueeze(-1).to(beta.dtype),
        grad_alpha.unsqueeze(-1).to(alpha.dtype),
    )


# ============================================================
# Custom Autograd Function
# ============================================================

class GatedDeltaRuleFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, beta, alpha):

        output, states = gated_delta_forward_with_states(
            q, k, v, beta, alpha
        )

        ctx.save_for_backward(
            q,
            k,
            v,
            beta,
            alpha,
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
            grad_output,
        )

        return gradients


def gated_delta_recurrent(q, k, v, beta, alpha):
    """Autograd-enabled Triton recurrent Delta Rule."""

    return GatedDeltaRuleFunction.apply(
        q, k, v, beta, alpha
    )
