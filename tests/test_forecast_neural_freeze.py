# SPDX-License-Identifier: SUL-1.0
"""Checks selective updates on independent copies of pretrained networks."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("torch")


def _history():
    days = np.arange(24)
    return pd.DataFrame(
        {
            "unique_id": "A",
            "ds": pd.date_range("2026-01-01", periods=24),
            "y": np.sin(days / 2) + days * 0.15,
        }
    )


def _train(architecture="lstm"):
    return forecast.neural(
        architecture, context=6, block_size=2, hidden_size=4, epochs=1
    ).fit(_history().head(18))


def _state(model):
    # pylint: disable-next=protected-access
    params = model._network.named_parameters()
    return {name: tensor.detach().clone() for name, tensor in params}


@pytest.mark.parametrize("architecture", ["mlp", "lstm", "tft"])
def test_frozen_parameters(architecture, tmp_path):
    """Updating one bias leaves every other weight and the parent intact."""
    path = tmp_path / "parent.npz"
    _train(architecture).save(path)
    parent = forecast.load_neural(path)
    before = _state(parent)
    assert tuple(before) == parent.parameter_names
    target = parent.parameter_names[-1]
    child = parent.fine_tune(
        _history(), new_only=True, parameters={"unfreeze": [target]}
    )
    assert child.cutoff > parent.cutoff
    after = _state(child)
    unchanged = _state(parent)
    for name, value in before.items():
        assert value.equal(unchanged[name])
        assert value.equal(after[name]) == (name != target)
    child.save(tmp_path / "child.npz")
    restored = forecast.load_neural(tmp_path / "child.npz")
    pd.testing.assert_frame_equal(
        restored.predict(_history(), horizon=2),
        child.predict(_history(), horizon=2),
    )
    updated = child.fine_tune(_history())
    assert any(
        not after[name].equal(value)
        for name, value in _state(updated).items()
        if name != target
    )


def test_freeze_with_custom_optimizer():
    """Optimizer factories get only trainable parameters, in network order."""
    torch = pytest.importorskip("torch")
    parent = _train()
    observed = []

    def optimizer(params, **kwargs):
        observed.extend(params)
        assert all(param.requires_grad for param in observed)
        return torch.optim.SGD(observed, **kwargs)

    child = parent.fine_tune(
        _history(),
        parameters={"freeze": ("head.*", "head.?.bias")},
        training_options=forecast.TrainingOptions(optimizer=optimizer),
    )
    before = _state(parent)
    after = _state(child)
    assert len(observed) == sum(not n.startswith("head.") for n in before)
    changed = {n for n in before if not before[n].equal(after[n])}
    assert changed and all(not n.startswith("head.") for n in changed)


def test_selection_checkpoint(tmp_path):
    """Only the same resolved selection can resume an update."""
    parent = _train()
    path = tmp_path / "epoch.npz"
    selected = {"unfreeze": ["head.*"]}
    parent.fine_tune(
        _history(), new_only=True, parameters=selected, checkpoint=path
    )
    with pytest.raises(ValueError, match="Changed: .* parameters to train"):
        parent.fine_tune(
            _history(),
            new_only=True,
            epochs=2,
            parameters={"freeze": ["head.*"]},
            checkpoint=path,
            resume=True,
        )
    resumed = parent.fine_tune(
        _history(),
        new_only=True,
        epochs=2,
        parameters={"unfreeze": ["head.*.bias", "head.*.weight"]},
        checkpoint=path,
        resume=True,
    )
    expected = parent.fine_tune(
        _history(), new_only=True, epochs=2, parameters=selected
    )
    after = _state(resumed)
    for name, value in _state(expected).items():
        assert value.equal(after[name])


@pytest.mark.parametrize(
    "selection",
    [
        [],
        {},
        {"freeze": ["*"], "unfreeze": ["head.*"]},
        {"frozen": ["*"]},
        {"freeze": "*"},
        {"freeze": ["*"]},
        {"freeze": ["head.*", ""]},
        {"unfreeze": [1]},
        {"unfreeze": []},
        {"unfreeze": ["head.*", "Head.*"]},
    ],
)
def test_invalid_selection(selection):
    """Reject ambiguous rules, silent typos and no-op updates."""
    with pytest.raises(ValueError, match="parameter|patterns"):
        _train().fine_tune(_history(), parameters=selection)
