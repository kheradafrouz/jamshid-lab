
import pytest
import torch

from jamshid_43m_v0_0_1.config import JamshidConfig
from jamshid_43m_v0_0_1.model import JamshidModel


@pytest.fixture
def small_config():
    return JamshidConfig(
        vocab_size=256,
        hidden_size=64,
        num_layers=2,
        num_heads=4,
        intermediate_size=128,
        max_position_embeddings=128,
    )


@pytest.fixture
def small_model(small_config):
    return JamshidModel(small_config)


def test_forward_shape(small_model):
    input_ids = torch.randint(0, 256, (2, 16))

    output = small_model(input_ids)

    assert output["logits"].shape == (2, 16, 256)
    assert output["loss"] is None


def test_loss_is_computed(small_model):
    input_ids = torch.randint(0, 256, (2, 16))

    output = small_model(
        input_ids,
        labels=input_ids,
    )

    assert output["loss"] is not None
    assert output["loss"].ndim == 0
    assert torch.isfinite(output["loss"])


def test_gradient_flow(small_model):
    input_ids = torch.randint(0, 256, (2, 16))

    output = small_model(
        input_ids,
        labels=input_ids,
    )

    output["loss"].backward()

    assert small_model.token_embeddings.weight.grad is not None

    for parameter in small_model.parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()


def test_weight_tying(small_model):
    assert (
        small_model.token_embeddings.weight
        is small_model.lm_head.weight
    )


def test_parameter_count(small_model):
    actual = small_model.get_num_parameters()
    expected = small_model.config.parameter_count

    assert actual == expected


def test_invalid_input_shape(small_model):
    input_ids = torch.randint(0, 256, (16,))

    with pytest.raises(ValueError):
        small_model(input_ids)


def test_sequence_limit(small_model):
    input_ids = torch.randint(0, 256, (1, 129))

    with pytest.raises(ValueError):
        small_model(input_ids)


def test_invalid_token_id(small_model):
    input_ids = torch.tensor([[0, 1, 2, 256]])

    with pytest.raises(ValueError):
        small_model(input_ids)


def test_label_shape_mismatch(small_model):
    input_ids = torch.randint(0, 256, (2, 16))
    labels = torch.randint(0, 256, (2, 15))

    with pytest.raises(ValueError):
        small_model(input_ids, labels=labels)


def test_ignore_index(small_model):
    input_ids = torch.randint(0, 256, (2, 16))
    labels = input_ids.clone()

    labels[:, 1:5] = -100

    output = small_model(input_ids, labels=labels)

    assert torch.isfinite(output["loss"])


def test_no_nan_or_inf(small_model):
    input_ids = torch.randint(0, 256, (2, 32))

    output = small_model(
        input_ids,
        labels=input_ids,
    )

    assert torch.isfinite(output["logits"]).all()
    assert torch.isfinite(output["loss"])


def test_full_model_parameter_count():
    config = JamshidConfig()

    model = JamshidModel(config)

    assert model.get_num_parameters() == 42_904_512
    assert model.get_num_trainable_parameters() == 42_904_512
