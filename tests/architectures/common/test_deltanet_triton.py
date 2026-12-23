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
        (1, 128),
        (1, 512),
        (2, 128),
        (2, 512),
    ],
)
def test_forward_correctness(models, batch_size, seq_len):

    reference, triton_model = models

    x = torch.randn(
        batch_size,
        seq_len,
        256,
        device="cuda",
        dtype=torch.float32,
    )

    with torch.inference_mode():

        expected = reference(x)
        actual = triton_model(x)

    torch.cuda.synchronize()

    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype

    torch.testing.assert_close(
        actual,
        expected,
        rtol=2e-3,
        atol=2e-4,
    )


def test_triton_output_is_finite(models):

    _, triton_model = models

    x = torch.randn(
        1,
        128,
        256,
        device="cuda",
    )

    with torch.inference_mode():
        output = triton_model(x)

    assert torch.isfinite(output).all()


def test_causality(models):

    _, triton_model = models

    x1 = torch.randn(
        1,
        128,
        256,
        device="cuda",
    )

    x2 = x1.clone()

    # Modify only future tokens.
    x2[:, 64:, :] = torch.randn_like(x2[:, 64:, :])

    with torch.inference_mode():

        y1 = triton_model(x1)
        y2 = triton_model(x2)

    torch.cuda.synchronize()

    # Earlier outputs must remain unchanged.
    torch.testing.assert_close(
        y1[:, :64, :],
        y2[:, :64, :],
        rtol=1e-4,
        atol=1e-5,
    )


def test_reference_and_triton_use_same_parameters(models):

    reference, triton_model = models

    ref_params = dict(reference.named_parameters())
    tri_params = dict(triton_model.named_parameters())

    assert ref_params.keys() == tri_params.keys()

    for name in ref_params:
        torch.testing.assert_close(
            ref_params[name],
            tri_params[name],
            rtol=0,
            atol=0,
        )

def test_reference_supports_backward(models):

    reference, _ = models

    x = torch.randn(
        1,
        32,
        256,
        device="cuda",
        requires_grad=True,
    )

    output = reference(x)
    loss = output.square().mean()

    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    for parameter in reference.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()