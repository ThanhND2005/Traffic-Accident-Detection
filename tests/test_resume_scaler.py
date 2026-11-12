"""Exercise AMP resume with real CPU scalers, without requiring a CUDA GPU."""
import warnings

import pytest
import torch

from src.training.train import _restore_scaler


@pytest.mark.parametrize("saved_state", [{}, None])
def test_empty_scaler_resume_can_take_training_step(saved_state):
    scaler = torch.amp.GradScaler("cpu")
    initial_state = scaler.state_dict().copy()
    with pytest.warns(RuntimeWarning, match="fresh scaler"):
        _restore_scaler(scaler, saved_state)
    assert scaler.state_dict() == initial_state

    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    scaler.scale(parameter.square()).backward()
    scaler.step(optimizer)
    scaler.update()
    assert parameter.item() == pytest.approx(0.8)


def test_nonempty_scaler_state_is_restored():
    saved_state = torch.amp.GradScaler("cpu", init_scale=128, growth_interval=7).state_dict()
    scaler = torch.amp.GradScaler("cpu")
    _restore_scaler(scaler, saved_state)
    assert scaler.state_dict() == saved_state


@pytest.mark.parametrize("saved_state", [{}, None, {"scale": 128}])
def test_disabled_scaler_resume_does_not_warn(saved_state):
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _restore_scaler(scaler, saved_state)
    assert not caught
    assert scaler.state_dict() == {}


def test_malformed_nonempty_state_is_not_silently_discarded():
    with pytest.raises(KeyError):
        _restore_scaler(torch.amp.GradScaler("cpu"), {"scale": 128})
