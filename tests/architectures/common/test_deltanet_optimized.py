from __future__ import annotations

import pytest
import torch

from architectures.common.deltanet import GatedDeltaNetCore
from architectures.common.kernels.triton.recurrent_optimized import (
    gated_delta_recurrent_optimized,
)


def reference_recurrence(q, k, v, beta, alpha):
    batch, seq_len, heads, head_dim = q.shape

    state = torch.zeros(
        batch,
        heads,
        head_dim,
        head_dim,
        device=q.device,
        dtype=torch.float32,
    )

    outputs = []

    for t in range(seq_len):
        # q[:, t], k[:, t], v[:, t] are already [B, H, D].
        qt = q[:, t].float()
        kt = k[:, t].float()
        vt = v[:, t].float()

        # [B, H, 1, 1]
        bt = beta[:, t].float().unsqueeze(-1)
        at = alpha[:, t].float().unsqueeze(-1)

        # A_t = alpha_t * S_(t-1)
        state = at * state

        # A_t @ k_t
        sk = torch.matmul(state, kt.unsqueeze(-1))

        # S_t = A_t - beta_t * (A_t @ k_t) @ k_t^T
        state = state - bt * torch.matmul(
            sk,
            kt.unsqueeze(-2),
        )

        # S_t += beta_t * v_t @ k_t^T
        state = state + bt * torch.matmul(
            vt.unsqueeze(-1),
            kt.unsqueeze(-2),
        )

        # o_t = S_t @ q_t
        out = torch.matmul(
            state,
            qt.unsqueeze(-1),
        ).squeeze(-1)

        outputs.append(out)

    return torch.stack(outputs, dim=1).to(q.dtype)


@pytest.mark.parametrize(
    "rows_per_program",
    [1, 2, 4, 8, 16],
)
@pytest.mark.parametrize(
    "batch_size,seq_len",
    [
        (1, 16),
        (1, 128),
        (1, 512),
        (2, 128),
    ],
)
def test_optimized_forward_matches_reference(
    rows_per_program,
    batch_size,
    seq_len,
):
    torch.manual_seed(1234)

    q = torch.randn(
        batch_size, seq_len, 4, 64,
        device="cuda",
    )

    k = torch.randn_like(q)
    v = torch.randn_like(q)

    q = torch.nn.functional.normalize(q, p=2, dim=-1)
    k = torch.nn.functional.normalize(k, p=2, dim=-1)

    beta = torch.sigmoid(
        torch.randn(batch_size, seq_len, 4, 1, device="cuda")
    )

    alpha = torch.sigmoid(
        torch.randn(batch_size, seq_len, 4, 1, device="cuda")
    )

    from architectures.common.kernels.triton.gated_delta_rule import (
        gated_delta_forward_with_states,
    )

    with torch.inference_mode():
        expected, _ = gated_delta_forward_with_states(
            q, k, v, beta, alpha
        )

        actual = gated_delta_recurrent_optimized(
            q,
            k,
            v,
            beta,
            alpha,
            rows_per_program=rows_per_program,
        )

    torch.cuda.synchronize()

    torch.testing.assert_close(
        actual,
        expected,
        rtol=2e-3,
        atol=2e-4,
    )


@pytest.mark.parametrize(
    "rows_per_program",
    [1, 2, 4, 8, 16],
)
def test_optimized_backward_matches_reference(rows_per_program):
    torch.manual_seed(5678)

    batch_size = 1
    seq_len = 16

    inputs_ref = [
        torch.randn(
            batch_size,
            seq_len,
            4,
            64,
            device="cuda",
            requires_grad=True,
        )
        for _ in range(3)
    ]

    beta_ref = torch.sigmoid(
        torch.randn(
            batch_size, seq_len, 4, 1,
            device="cuda",
            requires_grad=True,
        )
    )
    alpha_ref = torch.sigmoid(
        torch.randn(
            batch_size, seq_len, 4, 1,
            device="cuda",
            requires_grad=True,
        )
    )

    # Make beta and alpha leaf tensors for gradient comparison.
    beta_ref = beta_ref.detach().requires_grad_(True)
    alpha_ref = alpha_ref.detach().requires_grad_(True)

    q_ref, k_ref, v_ref = inputs_ref

    q_opt = q_ref.detach().clone().requires_grad_(True)
    k_opt = k_ref.detach().clone().requires_grad_(True)
    v_opt = v_ref.detach().clone().requires_grad_(True)
    beta_opt = beta_ref.detach().clone().requires_grad_(True)
    alpha_opt = alpha_ref.detach().clone().requires_grad_(True)

    from architectures.common.kernels.triton.gated_delta_rule import (
        gated_delta_forward_with_states,
    )

    y_ref = reference_recurrence(
        q_ref,
        k_ref,
        v_ref,
        beta_ref,
        alpha_ref,
    )

    y_opt = gated_delta_recurrent_optimized(
        q_opt,
        k_opt,
        v_opt,
        beta_opt,
        alpha_opt,
        rows_per_program=rows_per_program,
    )

    upstream = torch.randn_like(y_ref)

    y_ref.backward(upstream)
    y_opt.backward(upstream)

    torch.cuda.synchronize()

    for actual, expected in (
        (q_opt.grad, q_ref.grad),
        (k_opt.grad, k_ref.grad),
        (v_opt.grad, v_ref.grad),
        (beta_opt.grad, beta_ref.grad),
        (alpha_opt.grad, alpha_ref.grad),
    ):
        torch.testing.assert_close(
            actual,
            expected,
            rtol=5e-3,
            atol=5e-4,
        )


def test_optimized_output_is_finite():
    q = torch.randn(1, 128, 4, 64, device="cuda")
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    beta = torch.rand(1, 128, 4, 1, device="cuda")
    alpha = torch.rand(1, 128, 4, 1, device="cuda")

    with torch.inference_mode():
        output = gated_delta_recurrent_optimized(
            q, k, v, beta, alpha, rows_per_program=4
        )

    assert torch.isfinite(output).all()


def test_reference_finite():
    torch.manual_seed(42)

    B, T, H, D = 1, 512, 2, 64

    q = torch.randn(B, T, H, D, device="cuda")
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    q = torch.nn.functional.normalize(q, p=2, dim=-1)
    k = torch.nn.functional.normalize(k, p=2, dim=-1)

    beta = torch.rand(B, T, H, 1, device="cuda")
    alpha = torch.rand(B, T, H, 1, device="cuda")

    ref = reference_recurrence(
        q, k, v, beta, alpha
    )

    print("reference finite:", torch.isfinite(ref).all().item())
    print("reference max:", ref.abs().max().item())
    print("alpha range:", alpha.min().item(), alpha.max().item())
    print("beta range:", beta.min().item(), beta.max().item())

    assert torch.isfinite(ref).all()


def test_gated_delta_net_core_triton_forward_backward():
    torch.manual_seed(1234)

    device = "cuda"
    batch_size = 2
    seq_len = 128
    d_model = 4 * 64

    model = GatedDeltaNetCore(
        d_model=d_model,
        n_head=4,
        head_dim=64,
        backend="triton",
    ).to(device)

    x = torch.randn(
        batch_size,
        seq_len,
        d_model,
        device=device,
        requires_grad=True,
    )

    output = model(x)

    assert output.shape == x.shape
    assert torch.isfinite(output).all()

    loss = output.float().square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name
