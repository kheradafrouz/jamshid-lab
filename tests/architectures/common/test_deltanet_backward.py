from __future__ import annotations

import pytest
import torch

from architectures.common.deltanet import GatedDeltaNetCore


@pytest.fixture
def models():
    reference = GatedDeltaNetCore(
        d_model=256,
        n_head=4,
        head_dim=64,
        dropout=0.0,
        backend="reference",
    ).cuda().eval()

    triton_model = GatedDeltaNetCore(
        d_model=256,
        n_head=4,
        head_dim=64,
        dropout=0.0,
        backend="triton",
    ).cuda().eval()

    triton_model.load_state_dict(reference.state_dict())

    return reference, triton_model


@pytest.mark.parametrize(
    "batch_size,seq_len",
    [
        (1, 8),
        (1, 16),
        (1, 32),
        (2, 16),
    ],
)
def test_forward_and_backward_match(
    models,
    batch_size,
    seq_len,
):
    reference, triton_model = models

    torch.manual_seed(1234)

    x_ref = torch.randn(
        batch_size,
        seq_len,
        256,
        device="cuda",
        dtype=torch.float32,
        requires_grad=True,
    )

    x_tri = x_ref.detach().clone().requires_grad_(True)

    y_ref = reference(x_ref)
    y_tri = triton_model(x_tri)

    torch.testing.assert_close(
        y_tri,
        y_ref,
        rtol=2e-3,
        atol=2e-4,
    )

    # Use the same upstream gradient for both models.
    upstream = torch.randn_like(y_ref)

    y_ref.backward(upstream)
    y_tri.backward(upstream)

    torch.cuda.synchronize()

    # Input gradient.
    torch.testing.assert_close(
        x_tri.grad,
        x_ref.grad,
        rtol=5e-3,
        atol=5e-4,
    )

    # Parameter gradients.
    ref_params = dict(reference.named_parameters())
    tri_params = dict(triton_model.named_parameters())

    assert ref_params.keys() == tri_params.keys()

    for name in ref_params:
        grad_ref = ref_params[name].grad
        grad_tri = tri_params[name].grad

        assert grad_ref is not None, f"Missing reference gradient: {name}"
        assert grad_tri is not None, f"Missing Triton gradient: {name}"

        assert torch.isfinite(grad_tri).all(), (
            f"Non-finite Triton gradient: {name}"
        )

        torch.testing.assert_close(
            grad_tri,
            grad_ref,
            rtol=5e-3,
            atol=5e-4,
            msg=f"Gradient mismatch: {name}",
        )


def test_triton_backward_produces_finite_gradients(models):
    _, triton_model = models

    x = torch.randn(
        1,
        16,
        256,
        device="cuda",
        requires_grad=True,
    )

    output = triton_model(x)
    loss = output.square().mean()

    loss.backward()

    torch.cuda.synchronize()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    for name, parameter in triton_model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


def test_triton_training_mode(models):
    _, triton_model = models

    triton_model.train()

    x = torch.randn(
        1,
        16,
        256,
        device="cuda",
        requires_grad=True,
    )

    output = triton_model(x)
    loss = output.square().mean()

    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize(
    "batch_size,seq_len",
    [
        (1, 128),
        (1, 512),
    ],
)
def test_long_sequence_backward(models, batch_size, seq_len):
    reference, triton_model = models

    torch.manual_seed(2026)

    x_ref = torch.randn(
        batch_size,
        seq_len,
        256,
        device="cuda",
        requires_grad=True,
    )

    x_tri = x_ref.detach().clone().requires_grad_(True)

    y_ref = reference(x_ref)
    y_tri = triton_model(x_tri)

    upstream = torch.randn_like(y_ref)

    y_ref.backward(upstream)
    y_tri.backward(upstream)

    torch.cuda.synchronize()

    torch.testing.assert_close(
        x_tri.grad,
        x_ref.grad,
        rtol=5e-3,
        atol=5e-4,
    )

    for (name_ref, p_ref), (name_tri, p_tri) in zip(
        reference.named_parameters(),
        triton_model.named_parameters(),
    ):
        assert name_ref == name_tri

        torch.testing.assert_close(
            p_tri.grad,
            p_ref.grad,
            rtol=5e-3,
            atol=5e-4,
            msg=f"Gradient mismatch: {name_ref}",
        )